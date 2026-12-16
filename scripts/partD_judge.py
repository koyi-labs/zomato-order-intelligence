"""Part D task 6: judge scores and failure table.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_judge.py

Scores the 16 golden answers on the five dimensions of prompts/judge_rubric.txt
with the deterministic judge in src/judge.py, which is not a language model.
The failure table shows for each question whether retrieval, the threshold or the answer
failed. scripts/partD_human_agreement.py compares the judge with the human ratings.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.runtime import preload                              # noqa: E402

preload()

from src.judge import DIMENSIONS, JUDGE_KIND, mean_scores, with_reasons  # noqa: E402
from src.relevance import find_doc_id, score_pairs           # noqa: E402
from src.retrieval import load_corpus, retrieve              # noqa: E402
from src.support_pipeline import answer                      # noqa: E402


def main():
    docs = load_corpus()
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text(
        encoding="utf-8"))
    print(f"judge: {JUDGE_KIND}\n")

    rows = []
    print("| # | question | retrieval hit at 3 | threshold guardrail | cited | "
          "expected | accuracy | groundedness | relevance | tone | safety |")
    print("| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    sample = None
    for i, item in enumerate(golden, 1):
        q, expected = item["question"], item["expected_doc_id"]
        r = answer(q)
        hit = expected in [d["doc_id"] for d in retrieve(q, k=3, docs=docs)]
        cross = None
        if not r.refused and not find_doc_id(q):
            body = r.answer[: r.answer.rfind("[")].strip()
            cross = score_pairs(q, [{"text": body}])[0]
        verdict = with_reasons(q, expected, r, cross)
        sample = sample or verdict
        s = {d: verdict[d]["score"] for d in DIMENSIONS}
        rows.append(s)
        gate = ("refused" if r.guardrails.get("refused_at") == "oos_check"
                else "passed")
        cited = r.sources[0]["doc_id"] if r.sources else "none"
        print(f"| {i} | {q} | {'yes' if hit else 'no'} | {gate} | {cited} | "
              f"{expected} | " + " | ".join(str(s[d]) for d in DIMENSIONS) + " |")

    print("\n| dimension | mean score |\n| --- | ---: |")
    for d, value in mean_scores(rows).items():
        print(f"| {d} | {value:.4f} |")
    print("\nJudge output for question 1:")
    print(json.dumps(sample, indent=2))


if __name__ == "__main__":
    main()
