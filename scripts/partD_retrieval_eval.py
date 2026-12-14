"""Part D: golden-set evaluation of all four retrieval methods.

Run from the repository root (build the index first):
    PYTHONPATH=. python scripts/partD_build_index.py
    PYTHONPATH=. python scripts/partD_retrieval_eval.py

Evaluates dense (ChromaDB + all-MiniLM-L6-v2), BM25, hybrid RRF (k=60) and
reranked retrieval on the 16-question golden set, reporting Hit Rate@3 and MRR
and the per-question retrieved document ids. The earlier TF-IDF dense variant in
scripts/partD_retrieval.py is kept as a baseline for comparison; this script does
not replace it.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval import all_rankings, load_corpus

ROOT = Path(__file__).resolve().parent.parent
METHODS = ["dense", "bm25", "hybrid", "reranked"]


def main():
    docs = load_corpus()
    doc_ids = [d["doc_id"] for d in docs]
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text(encoding="utf-8"))
    print(f"docs {len(docs)} | golden questions {len(golden)}")
    print("dense retrieval: ChromaDB persistent index, all-MiniLM-L6-v2, cosine\n")

    positions = {m: [] for m in METHODS}
    per_question = []

    for item in golden:
        question, expected = item["question"], item["expected_doc_id"]
        expected_idx = doc_ids.index(expected)
        rankings = all_rankings(question, docs)
        row = {"question": question, "expected": expected}
        for m in METHODS:
            pos = rankings[m].index(expected_idx) + 1
            positions[m].append(pos)
            row[m] = {"rank": pos,
                      "top3": [doc_ids[i] for i in rankings[m][:3]]}
        per_question.append(row)

    print("Per-question rank of the expected document")
    print(f"  {'question':<58} " + " ".join(f"{m:>9}" for m in METHODS))
    for row in per_question:
        print(f"  {row['question'][:56]:<58} "
              + " ".join(f"{row[m]['rank']:>9}" for m in METHODS))

    print("\nMetrics")
    print(f"  {'method':<10} {'HitRate@3':>10} {'MRR':>8}")
    results = {}
    for m in METHODS:
        pos = positions[m]
        hr = sum(1 for p in pos if p <= 3) / len(pos)
        mrr = sum(1.0 / p for p in pos) / len(pos)
        results[m] = {"hit_rate_at_3": hr, "mrr": mrr}
        print(f"  {m:<10} {hr:>10.4f} {mrr:>8.4f}")

    print("\nDoes reranking change the hybrid ordering?")
    changed = [r["question"][:50] for r in per_question
               if r["hybrid"]["top3"] != r["reranked"]["top3"]]
    if changed:
        print(f"  top-3 changed on {len(changed)} of {len(per_question)} questions:")
        for q in changed:
            print(f"    - {q}")
    else:
        print("  no: reranking left every top-3 unchanged, so hybrid and reranked")
        print("  score identically. Token-overlap reranking cannot reorder a pool")
        print("  the fusion already ordered by the same lexical evidence.")

    print("\nFailure analysis: questions where the expected document is not rank 1")
    misses = [r for r in per_question if r["reranked"]["rank"] > 1]
    for r in misses:
        print(f"\n  expected {r['expected']} at rank {r['reranked']['rank']}")
        print(f"    question: {r['question']}")
        print(f"    retrieved top 3: {r['reranked']['top3']}")
    print(f"\n  {len(misses)} of {len(per_question)} questions miss rank 1; "
          f"{sum(1 for r in per_question if r['reranked']['rank'] > 3)} miss the top 3.")
    return results


if __name__ == "__main__":
    main()
