"""Model loading and predictions for the API.

This code is separate from the endpoints, so API and offline predictions can be
compared.

Two rules apply:

* **The models are loaded once at startup** and not for every request. This module
  does not train a model or write to `models/`.
* **ChromaDB is loaded before scikit-learn.** `src.runtime.preload()` is called before
  joblib and pandas are imported. This prevents the segmentation fault described in
  docs/verification_log.md, Stage 2.
"""

import hashlib
import json
from pathlib import Path

# This call must precede any import of scikit-learn. `warm=True` initializes the
# embedding model, the Chroma collection and the cross-encoder at startup, because
# loading them after scikit-learn can crash the process.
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

# Columns that the saved pipelines expect. `build_features` removes unused columns.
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
    """All models and settings that the API needs, loaded once."""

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
        # The restaurant frequencies are stored in the saved pipelines. They are
        # read here only for /info and are not calculated from request data.
        ft = self.eta.named_steps["features"]
        self.freq_counts_size = len((ft.kw_args or {}).get("freq_counts", {}))
        # The feature lists come from the module that was used for training, so
        # /info always matches the pipelines.
        from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
        self.numeric_features = list(NUMERIC_FEATURES)
        self.categorical_features = list(CATEGORICAL_FEATURES)

    def to_frame(self, features):
        """Convert a validated request into a table with one row.

        The target and outcome columns are included without values, so that the
        table has the same columns as the training data. `build_features` removes
        them.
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
        """Return the proportion of similar training predictions within 5 minutes.

        The value is used only in the log and does not change the prediction. It
        was calculated by scripts/partE_eta_confidence.py.
        """
        for band in self.eta_confidence_bands:
            if band["upper_eta"] is None or eta <= band["upper_eta"]:
                return band["confidence"]

    def predict_cancel(self, features):
        proba = float(self.cancel.predict_proba(self.to_frame(features))[:, 1][0])
        return proba, bool(proba >= self.threshold)


_bundle = None


def get_bundle():
    """Return the loaded models. Raises an error before startup is complete."""
    if _bundle is None:
        raise RuntimeError("models not loaded; application startup did not run")
    return _bundle


def load_bundle():
    global _bundle
    if _bundle is None:
        _bundle = ModelBundle()
    return _bundle
