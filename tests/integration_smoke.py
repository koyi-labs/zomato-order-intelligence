"""Integration test: scikit-learn pipelines and ChromaDB in one process.

Run from the repository root:
    PYTHONPATH=. python tests/integration_smoke.py [safe|unsafe]

In Part E, one process uses the scikit-learn pipelines and the support assistant
with ChromaDB. The result depends on the import order:

    safe   - ChromaDB first, then sklearn   -> exit 0
    unsafe - sklearn first, then ChromaDB   -> exit 139, segmentation fault

The application uses the `safe` order, which must exit with code 0. The `unsafe`
order reproduces the crash and is expected to fail.

The eight steps are run in the same order as in Part E. Mixed calls are then
repeated, because a native crash may not occur with the first call.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MODE = sys.argv[1] if len(sys.argv) > 1 else "safe"
ROUNDS = 10


def log(step, msg):
    print(f"  [{step}] {msg}", flush=True)


def main():
    print(f"mode: {MODE}")

    if MODE == "unsafe":
        log("setup", "importing sklearn FIRST (expected to crash on query)")
        from sklearn.pipeline import Pipeline  # noqa: F401
        import chromadb  # noqa: F401
    else:
        from src.runtime import preload, sklearn_already_imported
        assert not sklearn_already_imported(), "sklearn imported before preload()"
        preload(with_model=True)
        log("setup", "src.runtime.preload() done: ChromaDB loaded before sklearn")

    import json

    import joblib
    import pandas as pd

    # 1 + 2: saved sklearn pipelines, loaded once
    eta = joblib.load("models/eta_pipeline.joblib")
    log(1, f"ETA pipeline loaded: {[n for n, _ in eta.steps]}")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    log(2, f"cancellation pipeline loaded: {[n for n, _ in cancel.steps]}")
    threshold = json.loads(
        Path("models/cancel_threshold.json").read_text(encoding="utf-8")
    )["threshold"]

    # 3 + 4: embedding model and persistent index
    from src.retrieval import get_collection, get_model, retrieve
    model = get_model()
    log(3, f"MiniLM loaded, dim {model.get_sentence_embedding_dimension()}")
    collection = get_collection()
    log(4, f"Chroma collection opened, count {collection.count()}")

    test = pd.read_csv("data/test.csv", parse_dates=["order_ts"])
    row = test.iloc[[0]]

    # 5 + 6: predictions
    eta_pred = float(eta.predict(row)[0])
    log(5, f"ETA prediction: {eta_pred:.4f} min")
    proba = float(cancel.predict_proba(row)[:, 1][0])
    log(6, f"cancellation probability: {proba:.6f} (threshold {threshold})")

    # 7: retrieval query
    hits = retrieve("How long does a refund take?", k=3)
    log(7, f"retrieval returned {[h['doc_id'] for h in hits]}")

    # 8: mixed operations, repeated
    log(8, f"mixed ML + RAG operations, {ROUNDS} rounds")
    for i in range(ROUNDS):
        r = test.iloc[[i % len(test)]]
        e = float(eta.predict(r)[0])
        p = float(cancel.predict_proba(r)[:, 1][0])
        h = retrieve("refund for a cancelled order", k=3)
        assert 0.0 <= p <= 1.0 and e > 0 and h, "invalid output in mixed loop"
        if i % 5 == 0:
            log(8, f"  round {i}: eta {e:.2f} | proba {p:.4f} | top {h[0]['doc_id']}")
    log(8, "mixed operations completed")

    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
