"""Model loading and prediction services for the API.

Separated from routing so the same code paths can be exercised offline, which is
what makes the offline/API parity check meaningful.

Two rules enforced here:

* **Models load once per process**, at startup, never per request. Nothing in
  this module fits or retrains anything, and nothing writes to `models/`.
* **ChromaDB loads before scikit-learn.** `src.runtime.preload()` is called at
  import time, before joblib or pandas pull scikit-learn in; see
  docs/verification_log.md Stage 2 for the segmentation fault this avoids.
"""

import hashlib
import json
from pathlib import Path

# Must come before anything that imports scikit-learn. `warm=True` instantiates
# the embedding model, the Chroma collection and the cross-encoder now, because
# loading any of them lazily after scikit-learn segfaults the process - which is
# exactly what a first /support/ask request used to do.
from src.runtime import preload

preload(with_model=True, warm=True)

import joblib          # noqa: E402
import pandas as pd    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ETA_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
ETA_CONFIDENCE_PATH = ROOT / "models" / "eta_confidence.json"
TRAIN_PATH = ROOT / "data" / "train.csv"

# Columns the saved pipelines expect; build_features drops what it does not use.
REQUEST_COLUMNS = [
    "order_id", "customer_id", "restaurant_id", "order_ts", "city", "items",
    "order_value_inr", "distance_km", "prep_time_min", "rider_load", "weather",
    "payment_mode", "promo_used", "delivery_time_min", "cancelled",
    "refund_issued", "is_value_outlier",
]


def _sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    return digest[:limit] if limit else digest


class ModelBundle:
    """Everything the API needs, loaded once."""

    def __init__(self):
        self.eta = joblib.load(ETA_PATH)
        self.cancel = joblib.load(CANCEL_PATH)
        threshold_doc = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
        self.threshold = float(threshold_doc["threshold"])
        self.threshold_doc = threshold_doc
        self.eta_confidence_bands = json.loads(
            ETA_CONFIDENCE_PATH.read_text(encoding="utf-8"))["bands"]
        self.eta_version = _sha256(ETA_PATH, 12)
        self.cancel_version = _sha256(CANCEL_PATH, 12)
        self.data_version = _sha256(TRAIN_PATH)
        # Frequency counts are already frozen inside the saved pipelines as
        # FunctionTransformer kw_args; this is only read for /info reporting, so
        # inference can never recompute counts from request data.
        ft = self.eta.named_steps["features"]
        self.freq_counts_size = len((ft.kw_args or {}).get("freq_counts", {}))
        # Feature lists come from the same module training used, so /info
        # cannot drift from what the pipelines actually consume.
        from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
        self.numeric_features = list(NUMERIC_FEATURES)
        self.categorical_features = list(CATEGORICAL_FEATURES)

    def to_frame(self, features):
        """Turn one validated request into the single-row frame the pipeline wants.

        Target and outcome columns are present but null: `build_features` drops
        them, and supplying them keeps the column set identical to training so
        no transformer sees a missing column.
        """
        row = {c: None for c in REQUEST_COLUMNS}
        row.update({
            "order_id": 0,
            "customer_id": 0,
            "restaurant_id": features.restaurant_id,
            "order_ts": features.order_ts,
            "city": features.city.value,
            "items": features.items,
            "order_value_inr": features.order_value_inr,
            "distance_km": features.distance_km,
            "prep_time_min": features.prep_time_min,
            "rider_load": features.rider_load,
            "weather": features.weather.value,
            "payment_mode": features.payment_mode.value,
            "promo_used": features.promo_used,
            "is_value_outlier": False,
        })
        frame = pd.DataFrame([row], columns=REQUEST_COLUMNS)
        frame["order_ts"] = pd.to_datetime(frame["order_ts"])
        return frame

    def predict_eta(self, features):
        return float(self.eta.predict(self.to_frame(features))[0])

    def eta_confidence(self, eta):
        """Out-of-fold share of similar training ETAs within the tolerance.

        Monitoring only: it is logged, never returned or used to change the
        prediction. Built by scripts/partE_eta_confidence.py.
        """
        for band in self.eta_confidence_bands:
            if band["upper_eta"] is None or eta <= band["upper_eta"]:
                return band["confidence"]

    def predict_cancel(self, features):
        proba = float(self.cancel.predict_proba(self.to_frame(features))[:, 1][0])
        return proba, bool(proba >= self.threshold)


_bundle = None


def get_bundle():
    """Process-wide singleton. Raises if called before startup loaded it."""
    if _bundle is None:
        raise RuntimeError("models not loaded; application startup did not run")
    return _bundle


def load_bundle():
    global _bundle
    if _bundle is None:
        _bundle = ModelBundle()
    return _bundle
