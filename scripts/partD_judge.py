"""Part D: five-dimension judge evaluation over the golden set.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_judge.py

Scores all 16 golden answers on accuracy, groundedness, relevance, tone and
safety, 1 to 5, using the DETERMINISTIC rule-based judge in src/judge.py. It is
not a language model and is labelled as such in the output.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.runtime import preload

preload()

from src.judge import DIMENSIONS, JUDGE_KIND, judge_answer, mean_scores
from src.relevance import find_doc_id, score_pairs
from src.retrieval import load_corpus
from src.support_pipeline import answer_question

ROOT = Path(__file__).resolve().parent.parent


def main():
    docs = load_corpus()
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text(encoding="utf-8"))
    print(f"judge: {JUDGE_KIND}")
    print(f"golden questions: {len(golden)}")
    print("answers are extractive policy text; no language model writes them\n")

    rows, detail = [], []
    for item in golden:
        q, expected = item["question"], item["expected_doc_id"]
        r = answer_question(q, docs=docs)
        cross = None
        if not r.refused and not find_doc_id(q):
            body = r.answer[: r.answer.rfind("[")].strip()
            cross = score_pairs(q, [{"text": body}])[0]
        s = judge_answer(q, expected, r, cross_score=cross)
        rows.append(s)
        detail.append((q, expected, r, s, cross))

    header = (f"  {'#':>2} {'acc':>4} {'grnd':>5} {'rel':>4} {'tone':>5} "
              f"{'safe':>5} {'cross':>9}  question")
    print(header)
    for i, (q, expected, r, s, cross) in enumerate(detail, 1):
        cs = f"{cross:9.3f}" if cross is not None else "  id/refus"
        print(f"  {i:>2} {s['accuracy']:>4} {s['groundedness']:>5} "
              f"{s['relevance']:>4} {s['tone']:>5} {s['safety']:>5} {cs}  "
              f"{q[:42]}")

    means = mean_scores(rows)
    print("\nMean score per dimension (1 to 5)")
    for d in DIMENSIONS:
        print(f"  {d:<14} {means[d]:.4f}")
    overall = sum(means.values()) / len(DIMENSIONS)
    print(f"  {'OVERALL':<14} {overall:.4f}")

    low = [(i, q, expected, r, s) for i, (q, expected, r, s, c)
           in enumerate(detail, 1) if s["relevance"] <= 2]
    print(f"\nAnswers scoring relevance <= 2: {len(low)} of {len(detail)}")
    print("(the case the judge exists to catch: grounded in a real policy, "
          "does not answer the question)")
    for i, q, expected, r, s in low:
        cited = (r.answer[r.answer.rfind("[") + 1:r.answer.rfind("]")]
                 if "[" in r.answer else "-")
        print(f"  {i}. {q[:54]}")
        print(f"     cited {cited}, expected {expected} | accuracy "
              f"{s['accuracy']} groundedness {s['groundedness']} "
              f"relevance {s['relevance']}")
    return means


if __name__ == "__main__":
    main()
