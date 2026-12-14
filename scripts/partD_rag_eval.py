"""Part D: end-to-end RAG evaluation through the reusable support pipeline.

Run from the repository root (index must exist):
    PYTHONPATH=. python scripts/partD_rag_eval.py

Runs all 16 golden questions through src/support_pipeline.answer_question and
reports citation accuracy, groundedness, refusal behaviour and guardrail
decisions for each retrieval method, so the production choice is made on
measured end-to-end behaviour rather than on retrieval metrics alone.

Baseline for comparison, from the original TF-IDF implementation
(scripts/partD_rag.py): 15 answered, 1 refused, 10 of 15 correct citations.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.support_pipeline import answer_question
from src.retrieval import load_corpus

ROOT = Path(__file__).resolve().parent.parent
METHODS = ["dense", "bm25", "hybrid", "reranked"]


def main():
    docs = load_corpus()
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text(encoding="utf-8"))
    print(f"golden questions: {len(golden)}")
    print("baseline (original TF-IDF pipeline): 15 answered, 1 refused, "
          "10 of 15 correct citations\n")

    summary = {}
    for method in METHODS:
        answered = refused = correct = grounded = 0
        in_top3 = 0
        rows = []
        for item in golden:
            r = answer_question(item["question"], method=method, docs=docs)
            expected = item["expected_doc_id"]
            if r.refused:
                refused += 1
                rows.append((item["question"], "REFUSED", r.refusal_reason))
                continue
            answered += 1
            cited = r.answer[r.answer.rfind("[") + 1:r.answer.rfind("]")]
            source_ids = [s["doc_id"] for s in r.sources]
            if cited == expected:
                correct += 1
            if expected in source_ids:
                in_top3 += 1
            # Grounded = the answer body is verbatim text of the cited source.
            body = r.answer[: r.answer.rfind("[")].strip()
            by_id = {s["doc_id"]: s["text"] for s in r.sources}
            if cited in by_id and body == by_id[cited]:
                grounded += 1
            rows.append((item["question"], cited, expected))

        summary[method] = {
            "answered": answered, "refused": refused,
            "correct_citation": correct, "expected_in_sources": in_top3,
            "grounded": grounded,
        }
        print(f"{method}")
        print(f"  answered {answered} | refused {refused}")
        print(f"  correct citation (top-1) {correct} of {answered} answered "
              f"= {correct / max(answered, 1):.4f}")
        print(f"  expected doc present in returned sources {in_top3} of {answered}")
        print(f"  answers grounded verbatim in the cited source {grounded} "
              f"of {answered}")
        wrong = [(q, c, e) for q, c, e in rows if c not in ("REFUSED",) and c != e]
        if wrong:
            print(f"  wrong top-1 citation on {len(wrong)}:")
            for q, c, e in wrong:
                print(f"    expected {e}, cited {c}: {q[:56]}")
        print()

    print("Comparison (citation accuracy on answered questions)")
    print(f"  {'method':<10} {'answered':>9} {'refused':>8} {'correct':>8} {'rate':>7}")
    for m, s in summary.items():
        print(f"  {m:<10} {s['answered']:>9} {s['refused']:>8} "
              f"{s['correct_citation']:>8} "
              f"{s['correct_citation'] / max(s['answered'], 1):>7.4f}")
    print("\n  baseline TF-IDF pipeline: 15 answered, 1 refused, 10 correct "
          "= 0.6667")
    return summary


if __name__ == "__main__":
    main()
