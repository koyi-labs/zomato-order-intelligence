"""Part D: selection of the threshold for out-of-scope questions.

Run from the repository root (the index must exist):
    PYTHONPATH=. python scripts/partD_build_index.py
    PYTHONPATH=. python scripts/partD_oos.py

The official evaluation uses the 16 golden questions and 8 out-of-scope questions (4
near-domain and 4 far-domain). The threshold is selected by the combined rate of
correct behavior:

    combined = (golden questions answered + OOS questions refused) / 24

The thresholds 0.25, 0.30, 0.35, 0.40, 0.45 and 0.50 are tested. The threshold with
the highest combined rate is selected. In the event of a tie, the lower threshold is
used because it refuses fewer customers.

The earlier set of 12 out-of-scope questions is stored in
data/oos_questions_extended.json and is reported separately. It does not influence the
selected threshold.

The similarity is the highest dense cosine similarity with a policy. Chroma returns
the cosine distance, so the similarity is 1 - distance.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.runtime import preload

preload(with_model=True)

from guardrails.output_guard import REFUSAL  # noqa: E402
from src.retrieval import load_corpus, top_score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
TOTAL = 24  # 16 golden + 8 official OOS


def load_oos(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return ([("near", q) for q in data["near_domain"]]
            + [("far", q) for q in data["far_domain"]])


def sweep(in_scores, oos_scores, total):
    """Return one row for each threshold with the combined rate."""
    rows = []
    for t in THRESHOLDS:
        answered = sum(1 for _, s in in_scores if s >= t)
        refused = sum(1 for _, _, s in oos_scores if s < t)
        rows.append({
            "threshold": t,
            "golden_answered": answered,
            "golden_wrongly_refused": len(in_scores) - answered,
            "oos_refused": refused,
            "oos_missed": len(oos_scores) - refused,
            "combined": (answered + refused) / total,
        })
    return rows


def main():
    docs = load_corpus()
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text(encoding="utf-8"))
    official = load_oos(ROOT / "data" / "oos_questions.json")

    print(f"refusal message in use: {REFUSAL!r}")
    print(f"golden questions: {len(golden)} | official OOS: {len(official)} "
          f"({sum(1 for k, _ in official if k == 'near')} near-domain, "
          f"{sum(1 for k, _ in official if k == 'far')} far-domain)")
    print(f"combined correct-behavior rate measured over {len(golden)} + "
          f"{len(official)} = {len(golden) + len(official)} questions\n")
    assert len(golden) + len(official) == TOTAL, "combined denominator must be 24"

    in_scores = [(item["question"], top_score(item["question"], docs))
                 for item in golden]
    oos_scores = [(kind, q, top_score(q, docs)) for kind, q in official]

    print("Best similarity, golden questions (ascending)")
    for q, s in sorted(in_scores, key=lambda t: t[1]):
        print(f"  {s:.4f}  {q[:64]}")
    print("\nBest similarity, official out-of-scope questions (descending)")
    for kind, q, s in sorted(oos_scores, key=lambda t: -t[2]):
        print(f"  {s:.4f}  [{kind:<4}] {q[:58]}")

    rows = sweep(in_scores, oos_scores, TOTAL)
    print("\nOfficial threshold sweep (refuse when best similarity < threshold)")
    print(f"  {'thresh':>7} {'golden':>8} {'wrongly':>8} {'oos':>6} {'oos':>5} "
          f"{'combined':>9}")
    print(f"  {'':>7} {'answered':>8} {'refused':>8} {'refus':>6} {'miss':>5} "
          f"{'rate':>9}")
    for r in rows:
        print(f"  {r['threshold']:>7.2f} {r['golden_answered']:>8} "
              f"{r['golden_wrongly_refused']:>8} {r['oos_refused']:>6} "
              f"{r['oos_missed']:>5} {r['combined']:>9.4f}")

    best = max(r["combined"] for r in rows)
    tied = [r for r in rows if r["combined"] == best]
    chosen = min(tied, key=lambda r: r["threshold"])   # lower threshold in the event of a tie
    print(f"\nSelected threshold: {chosen['threshold']:.2f}")
    print(f"  combined correct-behavior rate "
          f"{chosen['golden_answered'] + chosen['oos_refused']}/{TOTAL} "
          f"= {chosen['combined']:.4f}")
    print(f"  golden answered {chosen['golden_answered']}/{len(golden)} | "
          f"wrongly refused {chosen['golden_wrongly_refused']}")
    print(f"  out-of-scope refused {chosen['oos_refused']}/{len(official)} | "
          f"missed {chosen['oos_missed']}")
    if len(tied) > 1:
        print(f"  tie between {[r['threshold'] for r in tied]}, "
              f"lower threshold chosen as the rule requires")

    if chosen["oos_missed"]:
        print("\n  Out-of-scope questions still accepted at this threshold:")
        for kind, q, s in sorted(oos_scores, key=lambda t: -t[2]):
            if s >= chosen["threshold"]:
                print(f"    {s:.4f} [{kind}] {q}")
        print("    These reach retrieval, where the output guard still requires")
        print("    a grounded citation, so an ungrounded answer is refused there.")

    # ---- extended evaluation, not used to select the threshold ----
    ext_path = ROOT / "data" / "oos_questions_extended.json"
    if ext_path.exists():
        extended = load_oos(ext_path)
        ext_scores = [(kind, q, top_score(q, docs)) for kind, q in extended]
        ext_rows = sweep(in_scores, ext_scores, len(golden) + len(extended))
        print(f"\n=== Additional evaluation: extended {len(extended)}-question "
              f"out-of-scope set (not used for threshold selection) ===")
        print(f"  {'thresh':>7} {'golden':>8} {'oos refus':>10} {'oos miss':>9} "
              f"{'combined':>9}")
        for r in ext_rows:
            print(f"  {r['threshold']:>7.2f} {r['golden_answered']:>8} "
                  f"{r['oos_refused']:>10} {r['oos_missed']:>9} "
                  f"{r['combined']:>9.4f}")
        at_chosen = next(r for r in ext_rows
                         if r["threshold"] == chosen["threshold"])
        print(f"  at the selected threshold {chosen['threshold']:.2f}: "
              f"{at_chosen['oos_refused']}/{len(extended)} refused, "
              f"combined {at_chosen['combined']:.4f}")

    return rows, chosen


if __name__ == "__main__":
    main()
