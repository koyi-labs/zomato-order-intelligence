"""Part E task 6(iv): human-oversight bands for the cancellation-risk model.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_oversight.py

Both band edges come from the Part B Stage 2 sweep (training out-of-fold
probabilities, 0.05 to 0.95 in steps of 0.01, INR 120 per missed cancellation
and INR 15 per false flag):

  lower edge  the saved cost-minimising threshold.
  upper edge  the lowest swept threshold where an order in the flagged group
              has an expected avoidable loss of at least CALL_MULTIPLE times
              the INR 15 contact cost, i.e. precision >= 15 * multiple / 120.

CALL_MULTIPLE is a policy assumption, not a measured cost: the brief prices a
confirmation contact but not a support call. The sensitivity table shows how
the bands move if it is wrong. The test set is used only to report volumes.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib                                                     # noqa: E402
import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402
from sklearn.base import clone                                    # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

MISS_COST, CONTACT_COST, CALL_MULTIPLE = 120, 15, 3


def main():
    model = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    saved = json.loads((ROOT / "models" / "cancel_threshold.json")
                       .read_text(encoding="utf-8"))
    train = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["order_ts"])
    test = pd.read_csv(ROOT / "data" / "test.csv", parse_dates=["order_ts"])
    y = train["cancelled"].to_numpy()
    yt = test["cancelled"].to_numpy()
    oof = cross_val_predict(
        clone(model), train, y, method="predict_proba",
        cv=StratifiedKFold(5, shuffle=True, random_state=42))[:, 1]
    pt = model.predict_proba(test)[:, 1]

    sweep = []
    for t in np.round(np.arange(0.05, 0.951, 0.01), 2):
        f = oof >= t
        cost = (MISS_COST * (~f & (y == 1)).sum()
                + CONTACT_COST * (f & (y == 0)).sum()) / len(y) * 1000
        sweep.append((float(t), cost, y[f].mean() if f.any() else 0.0))
    low, low_cost, _ = min(sweep, key=lambda s: s[1])
    assert low == saved["threshold"], "sweep no longer matches the saved one"
    assert round(low_cost, 2) == saved["cost_inr_per_1000_train_oof"]

    def upper(multiple):
        need = CONTACT_COST * multiple / MISS_COST
        return next((t for t, _, p in sweep if p >= need), None), need

    high, need = upper(CALL_MULTIPLE)
    print(f"lower edge {low:.2f}: minimum of the sweep, INR {low_cost:.2f} "
          f"per 1,000 orders")
    print(f"upper edge {high:.2f}: first threshold with out-of-fold precision "
          f">= {need:.3f} (INR {CONTACT_COST * CALL_MULTIPLE} / {MISS_COST})\n")

    call_cost = CONTACT_COST * CALL_MULTIPLE
    bands = [("low", f"p < {low:.2f}", "no action", 0, pt < low),
             ("medium", f"{low:.2f} <= p < {high:.2f}",
              "proactive confirmation message", CONTACT_COST,
              (pt >= low) & (pt < high)),
             ("high", f"p >= {high:.2f}", "human support call", call_cost,
              pt >= high)]
    per = 1000 / len(yt)
    print("| band | probability | action | orders per 1,000 | cancellations "
          "per 1,000 | cancel rate | action cost INR per 1,000 | loss at stake "
          "INR per 1,000 |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    total = spend = stake = 0
    for name, rng, action, unit, m in bands:
        n, k = int(m.sum()), int(yt[m].sum())
        total += n
        if unit:
            spend += n * per * unit
            stake += k * per * MISS_COST
        print(f"| {name} | {rng} | {action} | {n * per:.1f} | {k * per:.1f} | "
              f"{k / n:.4f} | {n * per * unit:.0f} | {k * per * MISS_COST:.0f} |")
    assert total == len(yt), "bands must partition the test set"
    print(f"\nContact cost INR {spend:.0f} per 1,000 orders, aimed at INR {stake:.0f} "
          f"of expected loss. Break-even success rate {spend / stake:.1%}")

    print("\nSensitivity of the upper edge to the assumed call cost")
    print("| assumed call cost INR | upper edge | calls per 1,000 test orders |")
    print("| ---: | ---: | ---: |")
    for multiple in (2, 3, 4):
        edge, _ = upper(multiple)
        print(f"| {CONTACT_COST * multiple} | {edge:.2f} | "
              f"{(pt >= edge).sum() * per:.1f} |")


if __name__ == "__main__":
    main()
