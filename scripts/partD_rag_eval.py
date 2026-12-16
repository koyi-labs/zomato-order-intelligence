"""Part D: evaluation of the complete support pipeline.

Run from the repository root (the index must exist):
    PYTHONPATH=. python scripts/partD_rag_eval.py

The script runs all 16 golden questions through
src/support_pipeline.answer_question and reports three different metrics:

  * answer coverage               - answered / 16
  * precision among answered      - correct citations / answered
  * OVERALL correct citation rate - correct citations / 16

Precision can be increased by refusing more questions. Only the overall rate allows a
fair comparison of configurations with different coverage.

Every retrieval method is evaluated in the complete pipeline, so the first policy of
each ranking is quoted. The pipeline is also evaluated with the optional relevance
threshold, which increases precision but reduces coverage.

The original TF-IDF pipeline serves as the baseline on the same 16 questions: 15
answered, 1 refused and 10 correct. Its coverage is 0.9375, its precision is 0.6667
and its overall rate is 0.6250.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.support_pipeline import answer_question
from src.retrieval import METHODS, load_corpus

ROOT = Path(__file__).resolve().parent.parent
GATE_OFF = None          # the optional relevance check is not used


def evaluate(golden, docs, method, threshold):
    answered = refused = correct = grounded = in_sources = 0
    wrong, refusals = [], []
    for item in golden:
        r = answer_question(item["question"], method=method, docs=docs,
                            relevance_threshold=threshold)
        expected = item["expected_doc_id"]
        if r.refused:
            refused += 1
            refusals.append((item["question"], r.refusal_reason))
            continue
        answered += 1
        cited = r.answer[r.answer.rfind("[") + 1:r.answer.rfind("]")]
        source_ids = [s["doc_id"] for s in r.sources]
        if cited == expected:
            correct += 1
        else:
            wrong.append((item["question"], expected, cited))
        if expected in source_ids:
            in_sources += 1
        body = r.answer[: r.answer.rfind("[")].strip()
        by_id = {s["doc_id"]: s["text"] for s in r.sources}
        if cited in by_id and body == by_id[cited]:
            grounded += 1
    total = len(golden)
    return {
        "answered": answered, "refused": refused, "correct": correct,
        "grounded": grounded, "in_sources": in_sources,
        "coverage": answered / total,
        "precision": correct / max(answered, 1),
        "overall": correct / total,
        "wrong": wrong, "refusals": refusals,
    }


def main():
    docs = load_corpus()
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text(encoding="utf-8"))
    total = len(golden)
    print(f"golden questions: {total}\n")

    from src.relevance import ANSWERABILITY_THRESHOLD
    configs = [("relevance gate OFF", GATE_OFF),
               (f"relevance gate ON (threshold {ANSWERABILITY_THRESHOLD})",
                ANSWERABILITY_THRESHOLD)]

    results = {}
    for label, thr in configs:
        print(f"=== {label} ===")
        print(f"  {'method':<10} {'answd':>6} {'refus':>6} {'corr':>5} "
              f"{'coverage':>9} {'prec|ans':>9} {'OVERALL':>8}")
        for m in METHODS:
            r = evaluate(golden, docs, m, thr)
            results[(label, m)] = r
            print(f"  {m:<10} {r['answered']:>6} {r['refused']:>6} "
                  f"{r['correct']:>5} {r['coverage']:>9.4f} "
                  f"{r['precision']:>9.4f} {r['overall']:>8.4f}")
        print()

    print("=== baseline (original TF-IDF pipeline, same 16 questions) ===")
    print("  answered 15, refused 1, correct 10")
    print("  coverage 0.9375 | precision among answered 0.6667 | OVERALL 0.6250\n")

    gate_label = configs[1][0]
    print(f"=== detail: dense, {gate_label} ===")
    r = results[(gate_label, "dense")]
    print(f"  grounded verbatim {r['grounded']}/{r['answered']} | "
          f"expected doc in sources {r['in_sources']}/{r['answered']}")
    if r["wrong"]:
        print("  wrong citation:")
        for q, e, c in r["wrong"]:
            print(f"    expected {e}, cited {c}: {q[:52]}")
    if r["refusals"]:
        print("  refused:")
        for q, reason in r["refusals"]:
            print(f"    {q[:50]} -> {reason[:58]}")
    return results


if __name__ == "__main__":
    main()
