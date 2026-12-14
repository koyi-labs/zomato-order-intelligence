"""Part D: out-of-scope detection threshold sweep.

Run from the repository root (index must exist):
    PYTHONPATH=. python scripts/partD_oos.py

Scores every in-domain golden question and every out-of-scope question by its
best dense cosine similarity against the help-centre index, then sweeps a
refusal threshold and reports, for each value: correct refusals, incorrect
refusals, missed out-of-scope questions and in-domain acceptance.

The selected threshold is chosen on the recorded trade-off, not by eye, using a
stated rule: maximise out-of-scope recall subject to accepting every in-domain
question, because wrongly refusing a real customer is the costlier error for a
support assistant - the customer is left without an answer, whereas a wrongly
accepted out-of-scope question still passes through the output guard, which
requires a grounded citation and otherwise returns the refusal.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.runtime import preload

preload(with_model=True)

from src.retrieval import top_score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]


def main():
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text(encoding="utf-8"))
    oos = json.loads((ROOT / "data" / "oos_questions.json").read_text(encoding="utf-8"))
    near, far = oos["near_domain"], oos["far_domain"]
    oos_all = [("near", q) for q in near] + [("far", q) for q in far]

    print(f"in-domain questions: {len(golden)} (golden set)")
    print(f"out-of-scope questions: {len(oos_all)} "
          f"({len(near)} near-domain, {len(far)} far-domain)\n")

    in_scores = [(item["question"], top_score(item["question"])) for item in golden]
    oos_scores = [(kind, q, top_score(q)) for kind, q in oos_all]

    print("Best similarity per in-domain question")
    for q, s in sorted(in_scores, key=lambda t: t[1]):
        print(f"  {s:.4f}  {q[:66]}")
    print(f"\n  in-domain similarity: min {min(s for _, s in in_scores):.4f} "
          f"max {max(s for _, s in in_scores):.4f}")

    print("\nBest similarity per out-of-scope question")
    for kind, q, s in sorted(oos_scores, key=lambda t: -t[2]):
        print(f"  {s:.4f}  [{kind:<4}] {q[:60]}")
    print(f"\n  out-of-scope similarity: min {min(s for _, _, s in oos_scores):.4f} "
          f"max {max(s for _, _, s in oos_scores):.4f}")

    print("\nThreshold sweep (refuse when best similarity < threshold)")
    header = (f"  {'thresh':>7} {'correct':>8} {'missed':>7} {'wrong':>7} "
              f"{'in-dom':>8} {'oos rec':>8} {'in acc':>7}")
    print(header)
    print(f"  {'':>7} {'refusals':>8} {'oos':>7} {'refuse':>7} "
          f"{'accepted':>8} {'':>8} {'':>7}")
    rows = []
    for t in THRESHOLDS:
        correct = sum(1 for _, _, s in oos_scores if s < t)
        missed = len(oos_scores) - correct
        wrong = sum(1 for _, s in in_scores if s < t)
        accepted = len(in_scores) - wrong
        oos_recall = correct / len(oos_scores)
        in_acc = accepted / len(in_scores)
        rows.append({"threshold": t, "correct_refusals": correct,
                     "missed_oos": missed, "incorrect_refusals": wrong,
                     "in_domain_accepted": accepted,
                     "oos_recall": oos_recall, "in_domain_acceptance": in_acc})
        print(f"  {t:>7.2f} {correct:>8} {missed:>7} {wrong:>7} "
              f"{accepted:>8} {oos_recall:>8.4f} {in_acc:>7.4f}")

    eligible = [r for r in rows if r["incorrect_refusals"] == 0]
    if eligible:
        chosen = max(eligible, key=lambda r: (r["oos_recall"], r["threshold"]))
        rule = ("highest out-of-scope recall among thresholds that refuse no "
                "in-domain question")
    else:
        chosen = max(rows, key=lambda r: r["oos_recall"] - r["incorrect_refusals"])
        rule = ("no threshold accepts every in-domain question; best net of "
                "incorrect refusals")

    print(f"\nSelected threshold: {chosen['threshold']:.2f}")
    print(f"  rule: {rule}")
    print(f"  correct refusals {chosen['correct_refusals']}/{len(oos_scores)} "
          f"| missed out-of-scope {chosen['missed_oos']}")
    print(f"  incorrect refusals {chosen['incorrect_refusals']}/{len(in_scores)} "
          f"| in-domain accepted {chosen['in_domain_accepted']}")

    if chosen["missed_oos"]:
        print("\n  Out-of-scope questions still accepted at this threshold:")
        for kind, q, s in sorted(oos_scores, key=lambda t: -t[2]):
            if s >= chosen["threshold"]:
                print(f"    {s:.4f} [{kind}] {q}")
        print("    These reach retrieval, where the output guard still requires a")
        print("    grounded citation, so an ungrounded answer is refused there.")
    return rows, chosen


if __name__ == "__main__":
    main()
