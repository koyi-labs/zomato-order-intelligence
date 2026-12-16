"""Part D: selection of the relevance threshold on the development set.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_tune_relevance.py

The script scores the development questions with the cross-encoder and tests several
thresholds. The golden questions and the out-of-scope questions are not used, so their
results do not depend on this selection.

The selection rule was defined before the results were known: refuse as many unanswerable
development questions as possible while answering at least 90% of the answerable ones. An
unnecessary refusal leaves a customer without an available answer, but an irrelevant policy
is considered more harmful.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.runtime import preload

preload()

from src.relevance import find_doc_id, rerank          # noqa: E402
from src.retrieval import load_corpus, retrieve        # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = 5


def best_relevance(question, docs):
    """Return the highest cross-encoder score of the retrieved candidates."""
    doc_id = find_doc_id(question)
    if doc_id:
        hit = [d for d in docs if d["doc_id"] == doc_id]
        if hit:
            return 999.0, hit[0]["doc_id"]   # direct identifier search, always answerable
    cands = retrieve(question, k=CANDIDATES, method="dense", docs=docs)
    ordered, scores = rerank(question, cands)
    return scores[0], ordered[0]["doc_id"]


def main():
    docs = load_corpus()
    dev = json.loads((ROOT / "data" / "dev_questions.json").read_text(encoding="utf-8"))
    answerable = dev["in_domain"]
    unanswerable = dev["unanswerable"]
    print(f"development set: {len(answerable)} answerable, "
          f"{len(unanswerable)} unanswerable")
    print("golden set and OOS set are held out and NOT used here\n")

    ans_scores, un_scores = [], []
    print("Answerable development questions")
    for item in answerable:
        s, top = best_relevance(item["question"], docs)
        ans_scores.append(s)
        mark = "ok " if top == item["expected_doc_id"] else "wrong-doc"
        print(f"  {s:>9.4f}  [{mark:<9}] top={top:<11} {item['question'][:48]}")

    print("\nUnanswerable development questions")
    for q in unanswerable:
        s, top = best_relevance(q, docs)
        un_scores.append(s)
        print(f"  {s:>9.4f}  top={top:<11} {q[:52]}")

    print(f"\n  answerable   score range: {min(ans_scores):.4f} .. {max(ans_scores):.4f}")
    print(f"  unanswerable score range: {min(un_scores):.4f} .. {max(un_scores):.4f}")

    print("\nThreshold sweep (answer only when best relevance >= threshold)")
    print(f"  {'thresh':>8} {'answered':>9} {'withheld':>9} {'ans rate':>9} {'withh rate':>11}")
    rows = []
    grid = [-11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2]
    for t in grid:
        answered = sum(1 for s in ans_scores if s >= t)
        withheld = sum(1 for s in un_scores if s < t)
        rows.append({"threshold": t, "answered": answered, "withheld": withheld,
                     "answer_rate": answered / len(ans_scores),
                     "withhold_rate": withheld / len(un_scores)})
        print(f"  {t:>8} {answered:>9} {withheld:>9} "
              f"{answered / len(ans_scores):>9.4f} {withheld / len(un_scores):>11.4f}")

    eligible = [r for r in rows if r["answer_rate"] >= 0.90]
    chosen = max(eligible, key=lambda r: (r["withhold_rate"], r["threshold"]))
    print(f"\nSelected answerability threshold: {chosen['threshold']}")
    print("  rule: most unanswerable questions withheld, subject to answering")
    print("        at least 90% of answerable development questions")
    print(f"  dev answered {chosen['answered']}/{len(ans_scores)} "
          f"| dev withheld {chosen['withheld']}/{len(un_scores)}")
    print("\n  Set ANSWERABILITY_THRESHOLD in src/relevance.py to this value.")
    return chosen


if __name__ == "__main__":
    main()
