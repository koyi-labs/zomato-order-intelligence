"""Part D task 6: compare the human ratings with the saved judge scores.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_human_agreement.py

The script reads docs/human_eval_pack.json and reports/metrics/partD_judge.txt. It
does not run the judge or change any file. A corrected rating would be stored in the
separate field corrected_rating and would require a correction_reason. The original
rating is always kept and reported first.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTION, ACCURACY = 1, 6      # columns in the judge's failure table


def judge_scores():
    """Return the accuracy score of each question from the saved judge output."""
    text = (ROOT / "reports" / "metrics" / "partD_judge.txt").read_text(
        encoding="utf-8")
    rows = [[c.strip() for c in line.strip("|\n ").split("|")]
            for line in text.splitlines() if line.startswith("| ")]
    return {r[QUESTION]: int(r[ACCURACY]) for r in rows
            if len(r) == 11 and r[0].isdigit()}


def agreement(label, human, judge):
    gaps = [abs(h - j) for h, j in zip(human, judge)]
    near = sum(g <= 1 for g in gaps)
    print(f"{label}: mean absolute difference {sum(gaps) / len(gaps):.4f} | "
          f"within one point {near} of {len(gaps)} ({near / len(gaps):.1%})")


def main():
    items = json.loads((ROOT / "docs" / "human_eval_pack.json").read_text(
        encoding="utf-8"))["items"]
    scores = judge_scores()
    judge = [scores[x["question"]] for x in items]
    original = [x["human_accuracy_rating"] for x in items]
    assert all(r in range(1, 6) for r in original), "a rating is missing"

    print("| # | original | corrected | judge | reason for correction |")
    print("| ---: | ---: | ---: | ---: | --- |")
    final = []
    for x, j in zip(items, judge):
        new = x.get("corrected_rating")
        if new is not None:
            assert new in range(1, 6) and x.get("correction_reason"), (
                f"item {x['n']}: a correction needs a rating and a reason")
        final.append(x["human_accuracy_rating"] if new is None else new)
        print(f"| {x['n']} | {x['human_accuracy_rating']} | "
              f"{'' if new is None else new} | {j} | "
              f"{x.get('correction_reason', '')} |")
    print()
    agreement("original ratings", original, judge)
    if final != original:
        agreement("corrected ratings", final, judge)
    else:
        print("no corrections confirmed")


if __name__ == "__main__":
    main()
