"""Part E task 4: confidence value for delivery time predictions.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_eta_confidence.py

A regression model does not provide a probability. The confidence is therefore defined as
the proportion of out-of-fold training predictions in the same range of predicted times that
were within 5 minutes of the actual delivery time. Only training data is used. The saved
model is copied for the cross-validation folds and is not changed. Rows with a missing model
input are excluded, because the API rejects such requests.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
TOLERANCE_MIN = 5.0
N_BANDS = 5
USED = ["items", "order_value_inr", "distance_km", "prep_time_min",
        "rider_load", "weather", "payment_mode", "promo_used", "city"]


def banded(pred, hit, edges):
    band = np.searchsorted(edges, pred, side="left")
    return [(int((band == b).sum()), float(hit[band == b].mean()))
            for b in range(len(edges) + 1)]


def main():
    model = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    train = pd.read_csv(ROOT / "data" / "train.csv", parse_dates=["order_ts"])
    test = pd.read_csv(ROOT / "data" / "test.csv", parse_dates=["order_ts"])
    y = train["delivery_time_min"].to_numpy()
    oof = cross_val_predict(clone(model), train, y,
                            cv=KFold(5, shuffle=True, random_state=42))
    keep = train[USED].notna().all(axis=1).to_numpy()
    pred, hit = oof[keep], np.abs(oof - y)[keep] <= TOLERANCE_MIN
    edges = [round(float(e), 2) for e in
             np.quantile(pred, np.arange(1, N_BANDS) / N_BANDS)]
    cal = banded(pred, hit, edges)

    tk = test[USED].notna().all(axis=1).to_numpy()
    tp = model.predict(test)[tk]
    th = np.abs(tp - test["delivery_time_min"].to_numpy()[tk]) <= TOLERANCE_MIN
    held = banded(tp, th, edges)

    print(f"training rows used: {int(keep.sum())} of {len(train)}")
    print("| predicted ETA band (min) | train OOF n | confidence | "
          "test n | test share within 5 min |")
    print("| --- | ---: | ---: | ---: | ---: |")
    bands = []
    for i, ((n, conf), (tn, ts)) in enumerate(zip(cal, held)):
        upper = edges[i] if i < len(edges) else None
        label = (f"up to {upper}" if i == 0 else f"above {edges[i - 1]}"
                 if upper is None else f"{edges[i - 1]} to {upper}")
        print(f"| {label} | {n} | {conf:.4f} | {tn} | {ts:.4f} |")
        bands.append({"upper_eta": upper, "confidence": round(conf, 4)})
    doc = {"definition": "share of out-of-fold training predictions in the "
                         "band within 5 minutes of the actual time",
           "tolerance_minutes": TOLERANCE_MIN, "bands": bands}
    (ROOT / "models" / "eta_confidence.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("wrote models/eta_confidence.json")


if __name__ == "__main__":
    main()
