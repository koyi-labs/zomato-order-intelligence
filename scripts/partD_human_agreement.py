"""Part D task 6: compare the human ratings with the judge.

Run from the repository root (the policy index must exist):
    PYTHONPATH=. python scripts/partD_human_agreement.py

The ratings in docs/human_eval_pack.json were given by a person to eight specific
answers. The file contains these answers, so the judge scores the same texts here and
the comparison stays valid if the pipeline changes later.

The script then runs the current pipeline on the same eight questions. A rating applies
to the current pipeline only if the answer is identical. For every changed answer, an
entry without a rating is written to docs/human_eval_pack_changed.json, and a person can
add the rating. Ratings in that file are kept if the answer is still the same. The
script never creates or changes a rating.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.runtime import preload                              # noqa: E402

preload()

from src.judge import judge_answer                           # noqa: E402
from src.retrieval import load_corpus                        # noqa: E402
from src.support_pipeline import answer                      # noqa: E402

PACK = ROOT / "docs" / "human_eval_pack.json"
CHANGED = ROOT / "docs" / "human_eval_pack_changed.json"
NOTE = ("These answers differ from the answers that were rated in "
        "docs/human_eval_pack.json. Enter a rating from 1 to 5 with the same scale. "
        "A null value means that a person has not rated the answer yet.")


def judge_accuracy(question, expected, text, source_ids, policies):
    """Score a stored or current answer with the accuracy rule of the judge."""
    response = SimpleNamespace(
        answer=text, refused=False, guardrails={},
        sources=[{"doc_id": i, "text": policies[i]} for i in source_ids])
    return judge_answer(question, expected, response)["accuracy"]


def agreement(label, human, judge):
    gaps = [abs(h - j) for h, j in zip(human, judge)]
    near = sum(g <= 1 for g in gaps)
    print(f"{label}: mean absolute difference {sum(gaps) / len(gaps):.4f} | "
          f"within one point {near} of {len(gaps)} ({near / len(gaps):.1%})")


def main():
    policies = {d["doc_id"]: d["text"] for d in load_corpus()}
    items = json.loads(PACK.read_text(encoding="utf-8"))["items"]
    human = [x["human_accuracy_rating"] for x in items]
    assert all(r in range(1, 6) for r in human), "a rating is missing"
    judge = [judge_accuracy(x["question"], x["expected_doc_id"],
                            x["generated_answer"], x["retrieved_sources"], policies)
             for x in items]

    print("Rated answers")
    print("| # | cited | expected | human rating | judge |")
    print("| ---: | --- | --- | ---: | ---: |")
    for x, h, j in zip(items, human, judge):
        print(f"| {x['n']} | {x['cited_doc_id']} | {x['expected_doc_id']} | {h} | {j} |")
    print()
    agreement("All eight rated answers", human, judge)

    saved = {}
    if CHANGED.exists():
        saved = {x["question"]: x for x in
                 json.loads(CHANGED.read_text(encoding="utf-8"))["items"]}
    print("\nCurrent pipeline")
    print("| # | answer | cited now | expected | human rating | judge |")
    print("| ---: | --- | --- | --- | ---: | ---: |")
    changed, rated, scores = [], [], []
    for x, original in zip(items, human):
        now = answer(x["question"])
        ids = [s["doc_id"] for s in now.sources]
        score = judge_accuracy(x["question"], x["expected_doc_id"], now.answer, ids,
                               policies)
        same = now.answer == x["generated_answer"]
        rating = original
        if not same:
            old = saved.get(x["question"], {})
            rating = (old.get("human_accuracy_rating")
                      if old.get("generated_answer") == now.answer else None)
            assert rating is None or rating in range(1, 6)
            changed.append({
                "n": x["n"], "question": x["question"],
                "generated_answer": now.answer, "cited_doc_id": ids[0],
                "expected_doc_id": x["expected_doc_id"],
                "expected_policy_text": x["expected_policy_text"],
                "human_accuracy_rating": rating})
        print(f"| {x['n']} | {'unchanged' if same else 'changed'} | {ids[0]} | "
              f"{x['expected_doc_id']} | {'not rated' if rating is None else rating} | "
              f"{score} |")
        if rating is not None:
            rated.append(rating)
            scores.append(score)
    CHANGED.write_text(json.dumps({"_note": NOTE, "items": changed}, indent=1,
                                  ensure_ascii=False) + "\n",
                       encoding="utf-8", newline="\n")
    print()
    agreement(f"Current answers with a human rating ({len(rated)} of {len(items)})",
              rated, scores)


if __name__ == "__main__":
    main()
