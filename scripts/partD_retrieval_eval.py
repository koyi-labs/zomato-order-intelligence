"""Part D task 3: evaluation of the four retrieval methods on the golden set.

Run from the repository root (create the index first):
    PYTHONPATH=. python scripts/partD_build_index.py
    PYTHONPATH=. python scripts/partD_retrieval_eval.py

The four required methods are evaluated with the 16 golden questions:

  (a) dense    - cosine similarity of normalized embeddings in the persistent
                 ChromaDB collection
  (b) bm25     - Okapi BM25 over [a-z0-9]+ tokens, positive scores only
  (c) hybrid   - reciprocal rank fusion of the top 10 of both rankings, k = 60
  (d) reranked - the hybrid top 10 reordered by a cross-encoder
                 (cross-encoder/ms-marco-MiniLM-L-6-v2)

For each question and method, the script reports the rank of expected_doc_id, or "miss"
if the document is not in the top 10. Hit Rate at 3 and Mean Reciprocal Rank are
calculated from this table. A miss contributes 0 to the MRR.

The first TF-IDF version was removed. Its results are in the verification log and in
the Git history.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.runtime import preload

preload(with_model=True)

from src.lexical import hit_rate_and_mrr, rank_of    # noqa: E402
from src.retrieval import METHODS, all_rankings, load_corpus  # noqa: E402
from src.support_pipeline import DEFAULT_METHOD      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TOP_N = 10          # a lower rank counts as a miss
HIT_RATE_K = 3


def main():
    docs = load_corpus()
    doc_ids = [d["doc_id"] for d in docs]
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text(encoding="utf-8"))
    print(f"docs {len(docs)} | golden questions {len(golden)}")
    print("dense: ChromaDB cosine collection, all-MiniLM-L6-v2, normalized")
    print("reranked: cross-encoder/ms-marco-MiniLM-L-6-v2 over the hybrid top 10\n")

    rows = []
    for item in golden:
        question, expected = item["question"], item["expected_doc_id"]
        expected_idx = doc_ids.index(expected)
        rankings = all_rankings(question, docs)
        row = {"question": question, "expected": expected}
        for m in METHODS:
            row[m] = rank_of(rankings[m], expected_idx, TOP_N)
            row[m + "_top3"] = [doc_ids[i] for i in rankings[m][:3]]
        rows.append(row)

    print("Rank of the expected document (miss = absent from the top 10)")
    print("| # | Question | Expected | " + " | ".join(METHODS) + " |")
    print("| ---: | --- | --- | " + " | ".join("---:" for _ in METHODS) + " |")
    for i, r in enumerate(rows, 1):
        cells = " | ".join("miss" if r[m] is None else str(r[m]) for m in METHODS)
        print(f"| {i} | {r['question'][:52]} | {r['expected']} | {cells} |")

    print("\nMetrics computed from the table above (a miss scores 0 in the MRR)")
    print(f"| Retriever | Hit Rate@{HIT_RATE_K} | MRR |")
    print("| --- | ---: | ---: |")
    results = {}
    for m in METHODS:
        ranks = [r[m] for r in rows]
        hit_rate, mrr = hit_rate_and_mrr(ranks, HIT_RATE_K)
        results[m] = {"hit_rate_at_3": hit_rate, "mrr": mrr,
                      "misses": sum(1 for p in ranks if p is None)}
        print(f"| {m} | {hit_rate:.4f} | {mrr:.4f} |")
    print()
    for m in METHODS:
        print(f"  {m}: {results[m]['misses']} miss(es) outside the top {TOP_N}")

    served = max(METHODS, key=lambda m: results[m]["mrr"])
    print(f"\nHighest Hit Rate@{HIT_RATE_K}: "
          f"{max(METHODS, key=lambda m: results[m]['hit_rate_at_3'])} | "
          f"highest MRR: {served}")
    print(f"The assistant quotes only the first policy, so the method with the highest "
          f"MRR is used: {served}")
    assert served == DEFAULT_METHOD, "the assistant uses a different method"

    print("\nDoes cross-encoder reranking change the hybrid ordering?")
    changed = [r for r in rows if r["hybrid_top3"] != r["reranked_top3"]]
    if changed:
        print(f"  yes: the top 3 differs on {len(changed)} of {len(rows)} questions")
        for r in changed:
            print(f"    {r['question'][:50]}")
            print(f"      hybrid   {r['hybrid_top3']}")
            print(f"      reranked {r['reranked_top3']}")
    else:
        print("  no: the cross-encoder left every top 3 unchanged, so rows (c)")
        print("  and (d) score identically on this corpus.")

    print("\nFailure analysis: expected document outside the top 3 for at least one method")
    misses = [r for r in rows
              if any(r[m] is None or r[m] > HIT_RATE_K for m in METHODS)]
    for r in misses:
        print(f"\n  {r['question']}")
        print(f"    expected {r['expected']} | "
              + " | ".join(f"{m} {r[m] or 'miss'}" for m in METHODS))
        print(f"    top 3 of {served}: {r[served + '_top3']}")
    return results


if __name__ == "__main__":
    main()
