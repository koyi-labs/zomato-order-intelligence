"""Part D task 3: golden-set evaluation of all four retrievers.

Run from the repository root (build the index first):
    PYTHONPATH=. python scripts/partD_build_index.py
    PYTHONPATH=. python scripts/partD_retrieval_eval.py

Evaluates the four required retrievers over the 16 golden questions:

  (a) dense    - cosine similarity over normalised embeddings, served from the
                 persisted ChromaDB cosine collection
  (b) bm25     - Okapi BM25 over [a-z0-9]+ tokens, positive scores only
  (c) hybrid   - reciprocal rank fusion of the top 10 of each, k = 60
  (d) reranked - the hybrid top 10 re-ordered by a genuine cross-encoder
                 (cross-encoder/ms-marco-MiniLM-L-6-v2)

Reporting follows the brief: for each question and retriever, the rank at which
expected_doc_id appears, or "miss" when it is absent from the top 10; Hit Rate
at 3 and Mean Reciprocal Rank are computed from that table, with a miss scoring
0 in the MRR.

The earlier TF-IDF variant in scripts/partD_retrieval.py is kept as a baseline
and is not replaced by this script.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.runtime import preload

preload(with_model=True)

from src.retrieval import all_rankings, load_corpus  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
METHODS = ["dense", "bm25", "hybrid", "reranked"]
TOP_N = 10          # beyond this the expected document counts as a miss
HIT_RATE_K = 3


def main():
    docs = load_corpus()
    doc_ids = [d["doc_id"] for d in docs]
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text(encoding="utf-8"))
    print(f"docs {len(docs)} | golden questions {len(golden)}")
    print("dense: ChromaDB cosine collection, all-MiniLM-L6-v2, normalised")
    print("reranked: cross-encoder/ms-marco-MiniLM-L-6-v2 over the hybrid top 10\n")

    rows = []
    for item in golden:
        question, expected = item["question"], item["expected_doc_id"]
        expected_idx = doc_ids.index(expected)
        rankings = all_rankings(question, docs)
        row = {"question": question, "expected": expected}
        for m in METHODS:
            ranking = rankings[m]
            if expected_idx in ranking:
                pos = ranking.index(expected_idx) + 1
                # Absent from the top 10 is a miss, whatever the position.
                row[m] = pos if pos <= TOP_N else None
            else:
                # BM25 returns only positive-scoring documents, so a document it
                # never matched is simply not in the ranking at all.
                row[m] = None
            row[m + "_top3"] = [doc_ids[i] for i in ranking[:3]]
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
        hits = sum(1 for p in ranks if p is not None and p <= HIT_RATE_K)
        mrr = sum(0.0 if p is None else 1.0 / p for p in ranks) / len(ranks)
        results[m] = {"hit_rate_at_3": hits / len(ranks), "mrr": mrr,
                      "misses": sum(1 for p in ranks if p is None)}
        print(f"| {m} | {hits / len(ranks):.4f} | {mrr:.4f} |")
    print()
    for m in METHODS:
        print(f"  {m}: {results[m]['misses']} miss(es) outside the top {TOP_N}")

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

    print("\nFailure analysis: expected document outside the top 3 after reranking")
    misses = [r for r in rows
              if r["reranked"] is None or r["reranked"] > HIT_RATE_K]
    if not misses:
        ranked = sorted(rows, key=lambda r: -(r["reranked"] or TOP_N + 1))
        misses = ranked[:2]
        print("  (none outside the top 3, so the two lowest-ranked are shown)")
    for r in misses:
        pos = "miss" if r["reranked"] is None else r["reranked"]
        print(f"\n  {r['question']}")
        print(f"    expected {r['expected']} at rank {pos} after reranking")
        print(f"    dense {r['dense']} | bm25 {r['bm25']} | hybrid {r['hybrid']}")
        print(f"    retrieved top 3: {r['reranked_top3']}")
    return results


if __name__ == "__main__":
    main()
