"""Part E task 6(i): fairness of the cancellation model across cities.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_fairness.py

For each city, the script reports the number of orders and cancellations, the selection
rate, the true-positive rate, the false-positive rate and the precision. The results use
the saved threshold and the test set. The script then calculates the demographic parity
difference, the equal-opportunity difference and the selection ratio, which is the lowest
selection rate divided by the highest. A ratio below 0.80 is flagged. The same metrics are
printed for each payment mode and are used in the model card.

The data contains no protected characteristics. City is the main attribute of this analysis
because location can be related to income and access to services.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib                      # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
from sklearn.base import clone    # noqa: E402
from sklearn.metrics import average_precision_score               # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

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
    train, test = (pd.read_csv(ROOT / "data" / f"{n}.csv", parse_dates=["order_ts"])
                   for n in ("train", "test"))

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
        # Wald interval of the TPR, which shows the uncertainty.
        p, k = m["tpr"], m["positives"]
        se = (p * (1 - p) / k) ** 0.5 if k else float("nan")
        print(f"    {city:<11} positives {m['positives']:>3} | TPR {p:.4f} "
              f"+- {1.96 * se:.4f} (95% Wald)")
    print("  A difference of one or two canceled orders moves a city's TPR by "
          "several percentage points, so the equal-opportunity difference above "
          "should not be read as a stable property of the model.")
    print("\n### Test cancellation rate by city")
    print("  " + ", ".join(f"{c} {rows[c]['positives'] / rows[c]['n']:.4f}"
                           for c in CITIES))
    print("\n### The same measures by payment mode")
    print("| payment mode | n | positives | selection rate | TPR | FPR | precision |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mode in ("cod", "card", "upi", "wallet"):
        mask = (test["payment_mode"] == mode).to_numpy()
        m = group_metrics(y[mask], flag[mask])
        print(f"| {mode} | {m['n']} | {m['positives']} | "
              f"{m['selection_rate']:.4f} | {m['tpr']:.4f} | {m['fpr']:.4f} | "
              f"{m['precision']:.4f} |")
    city_effect(model, train, test, threshold)
    return rows, {"dpd": dpd, "eod": eod, "ratio": ratio}


def city_effect(model, train, test, threshold):
    """Analyze the cause of the difference and the effect of removing city.

    `city` is a direct input of the saved model. The model trained here is used
    only to measure the effect and is not saved.
    """
    names = model[1].get_feature_names_out()
    print("\n### Is city a model input?")
    for name, coef in zip(names, model[-1].coef_.ravel()):
        if "city" in name:
            print(f"  {name.replace('cat__', ''):<16} {coef:+.4f} log-odds "
                  "against Bengaluru")

    print("\n### Same test orders, only the city value changed")
    print("| city assigned to every order | selection rate |")
    print("| --- | ---: |")
    for city in CITIES:
        rate = (model.predict_proba(test.assign(city=city))[:, 1]
                >= threshold).mean()
        print(f"| {city} | {rate:.4f} |")

    # A constant city in training and prediction removes its information.
    y, yt = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    print("\n### Mitigation measured: model refitted without city")
    print("| model | CV PR-AUC | OOF cost per 1,000 | test PR-AUC | test cost "
          "per 1,000 | selection ratio |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    blind_tr, blind_te = (d.assign(city="Bengaluru") for d in (train, test))
    costs = []
    for label, tr, te in (("saved (with city)", train, test),
                          ("without city", blind_tr, blind_te)):
        oof = cross_val_predict(clone(model), tr, y, cv=folds,
                                method="predict_proba")[:, 1]
        cv_ap = np.mean([average_precision_score(y[i], oof[i])
                         for _, i in folds.split(tr, y)])
        p = clone(model).fit(tr, y).predict_proba(te)[:, 1]
        rates = [(p[(test["city"] == c).to_numpy()] >= threshold).mean()
                 for c in CITIES]
        print(f"| {label} | {cv_ap:.4f} | {cost(y, oof, threshold):.2f} | "
              f"{average_precision_score(yt, p):.4f} | "
              f"{cost(yt, p, threshold):.2f} | {min(rates) / max(rates):.4f} |")
        costs.append((cost(y, oof, threshold), cost(yt, p, threshold)))
    print(f"\nCost change without city, INR per 1,000: training out-of-fold "
          f"{costs[1][0] - costs[0][0]:+.2f}, test {costs[1][1] - costs[0][1]:+.2f}")


def cost(y, proba, threshold):
    f = proba >= threshold
    return (120 * (~f & (y == 1)).sum() + 15 * (f & (y == 0)).sum()) / len(y) * 1000


if __name__ == "__main__":
    main()
