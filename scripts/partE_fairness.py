"""Part E task 6(i): fairness of the cancellation-risk model across cities.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_fairness.py

At the saved threshold, on the test set, reports per city the sample count,
positive count, selection rate, true-positive rate, false-positive rate and
precision, then the demographic parity difference, the equal-opportunity
difference and the selection ratio (lowest selection rate divided by highest,
flagged below 0.80).

City is the only attribute in this dataset that can stand in for a protected
characteristic. It is not itself protected, but it correlates with geography and
therefore potentially with income and access, so it is the honest place to look.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib                      # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
RATIO_FLAG = 0.80


def group_metrics(y_true, flag):
    n = len(y_true)
    positives = int(y_true.sum())
    selected = int(flag.sum())
    tp = int(((flag == 1) & (y_true == 1)).sum())
    fp = int(((flag == 1) & (y_true == 0)).sum())
    fn = int(((flag == 0) & (y_true == 1)).sum())
    tn = int(((flag == 0) & (y_true == 0)).sum())
    return {
        "n": n,
        "positives": positives,
        "selected": selected,
        "selection_rate": selected / n if n else float("nan"),
        "tpr": tp / (tp + fn) if (tp + fn) else float("nan"),
        "fpr": fp / (fp + tn) if (fp + tn) else float("nan"),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def main():
    threshold = json.loads(
        (ROOT / "models" / "cancel_threshold.json").read_text(encoding="utf-8")
    )["threshold"]
    model = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    test = pd.read_csv(ROOT / "data" / "test.csv", parse_dates=["order_ts"])

    proba = model.predict_proba(test)[:, 1]
    flag = (proba >= threshold).astype(int)
    y = test["cancelled"].to_numpy()

    overall = group_metrics(y, flag)
    print(f"cancellation-risk fairness at the saved threshold {threshold}")
    print(f"test set {overall['n']} orders, {overall['positives']} cancellations "
          f"({overall['positives'] / overall['n']:.4f})\n")

    print("| city | n | positives | selection rate | TPR | FPR | precision |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    rows = {}
    for city in CITIES:
        mask = (test["city"] == city).to_numpy()
        m = group_metrics(y[mask], flag[mask])
        rows[city] = m
        print(f"| {city} | {m['n']} | {m['positives']} | "
              f"{m['selection_rate']:.4f} | {m['tpr']:.4f} | {m['fpr']:.4f} | "
              f"{m['precision']:.4f} |")
    print(f"| **overall** | {overall['n']} | {overall['positives']} | "
          f"{overall['selection_rate']:.4f} | {overall['tpr']:.4f} | "
          f"{overall['fpr']:.4f} | {overall['precision']:.4f} |")

    sel = {c: rows[c]["selection_rate"] for c in CITIES}
    tpr = {c: rows[c]["tpr"] for c in CITIES}
    dpd = max(sel.values()) - min(sel.values())
    eod = max(tpr.values()) - min(tpr.values())
    ratio = min(sel.values()) / max(sel.values())

    print("\n### Group fairness measures")
    print(f"| measure | value |")
    print(f"| --- | ---: |")
    print(f"| demographic parity difference (max - min selection rate) | {dpd:.4f} |")
    print(f"| equal-opportunity difference (max - min TPR) | {eod:.4f} |")
    print(f"| selection ratio (min / max selection rate) | {ratio:.4f} |")
    print(f"\n  lowest selection rate : {min(sel, key=sel.get)} {min(sel.values()):.4f}")
    print(f"  highest selection rate: {max(sel, key=sel.get)} {max(sel.values()):.4f}")
    print(f"  selection ratio below {RATIO_FLAG:.2f}: "
          f"{'YES - FLAGGED' if ratio < RATIO_FLAG else 'no'}")

    print("\n### Statistical reliability")
    print("  Positive counts per city are small, so per-city TPR and precision "
          "are estimated from very few events:")
    for city in CITIES:
        m = rows[city]
        # Wald interval on TPR, shown to make the uncertainty explicit.
        p, k = m["tpr"], m["positives"]
        se = (p * (1 - p) / k) ** 0.5 if k else float("nan")
        print(f"    {city:<11} positives {m['positives']:>3} | TPR {p:.4f} "
              f"+- {1.96 * se:.4f} (95% Wald)")
    print("  A difference of one or two cancelled orders moves a city's TPR by "
          "several percentage points, so the equal-opportunity difference above "
          "should not be read as a stable property of the model.")
    return rows, {"dpd": dpd, "eod": eod, "ratio": ratio}


if __name__ == "__main__":
    main()
