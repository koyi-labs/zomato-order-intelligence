"""Feature engineering for the Zomato Order Intelligence capstone.

Part B Stage 1 — ETA (delivery-time) regression.

build_features(df, freq_counts) is the first step of every saved ETA
pipeline, wrapped as
    FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts},
                        validate=False)
where freq_counts = train["restaurant_id"].value_counts().to_dict()
computed once from the training set. It:

  (a) left-joins restaurants.csv on restaurant_id (cuisine, rating,
      avg_prep_min, price_tier);
  (b) extracts hour from order_ts and a peak-hour flag (19-21 inclusive);
  (c) encodes hour cyclically with sin/cos;
  (d) frequency-encodes restaurant_id from freq_counts (training-order
      counts); a restaurant id absent from freq_counts maps to 0;
  (e) adds one interaction feature (distance_km x rain indicator) and one
      binned feature (distance_band: short / medium / long).

Columns that must never reach a model are dropped here: the identifiers
(order_id, customer_id, raw restaurant_id), the raw timestamp (order_ts),
the target (delivery_time_min), the post-outcome columns (cancelled,
refund_issued) and the Part A outlier flag (is_value_outlier, which adds
nothing beyond order_value_inr). See the leakage register in
reports/partB_eta_model.md for the reason for each exclusion, including
the availability decisions for prep_time_min and rider_load.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RESTAURANTS_PATH = Path(__file__).resolve().parent.parent / "data" / "restaurants.csv"

# Columns dropped inside build_features (never model inputs).
DROP_COLUMNS = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
    "is_value_outlier",
]

# Distance-band cut points (km), shared with the residual analysis so the
# bands in the report match the feature exactly.
DISTANCE_BAND_EDGES = [-np.inf, 3.0, 7.0, np.inf]
DISTANCE_BAND_LABELS = ["short", "medium", "long"]

# Numeric / categorical split of the frame build_features returns. The
# ColumnTransformer in scripts/partB_eta.py uses these lists.
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "hour_sin",
    "hour_cos",
    "is_peak",
    "restaurant_freq",
    "distance_x_rain",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]


def build_features(df, freq_counts):
    """Engineer ETA features from a raw orders frame.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw orders rows (data/train.csv or data/test.csv shape): order_ts
        may be text or datetime; weather may contain missing values.
    freq_counts : dict
        {restaurant_id: number of training orders for that restaurant}.

    Returns
    -------
    pandas.DataFrame with only model-ready feature columns.
    """
    df = df.copy()
    restaurants = pd.read_csv(RESTAURANTS_PATH)
    df = df.merge(restaurants, on="restaurant_id", how="left")

    # (b) hour and peak-hour flag from order_ts.
    order_ts = pd.to_datetime(df["order_ts"])
    df["hour"] = order_ts.dt.hour.astype(float)
    df["is_peak"] = ((df["hour"] >= 19) & (df["hour"] <= 21)).astype(float)

    # (c) cyclical hour.
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)

    # (d) frequency encoding of restaurant_id (absent id -> 0).
    df["restaurant_freq"] = (
        df["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    )

    # (e) interaction: distance_km x rain indicator (rain or heavy_rain).
    # is_rain is an intermediate only: it equals the sum of the rain and
    # heavy_rain weather dummies, so exposing it as its own column would
    # make the linear-family design matrix rank-deficient. It is used here
    # solely to build distance_x_rain and is not returned.
    is_rain = df["weather"].isin(["rain", "heavy_rain"]).astype(float)
    df["distance_x_rain"] = df["distance_km"] * is_rain

    # (e) binned feature: distance band (missing distance -> missing band,
    # handled downstream by the categorical imputer).
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=DISTANCE_BAND_EDGES,
        labels=DISTANCE_BAND_LABELS,
    ).astype(object)

    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


# Extended numeric lists for the Stage 1 improvement attempt
# (scripts/partB_eta_improve.py). These do NOT change build_features
# itself, so Stage 1's pipeline and numbers are unaffected.
NUMERIC_FEATURES_IND = NUMERIC_FEATURES + ["is_distance_missing"]
NUMERIC_FEATURES_EXTRA = NUMERIC_FEATURES + [
    "distance_sq",
    "distance_x_prep",
    "distance_x_load",
]


def build_features_with_missing_indicator(df, freq_counts):
    """build_features plus an explicit is_distance_missing flag (1 when
    distance_km is missing). Used by the ETA improvement attempt to test
    whether telling the model that the distance is missing helps the
    missing-distance segment."""
    X = build_features(df, freq_counts)
    X = X.copy()
    X["is_distance_missing"] = df["distance_km"].isna().astype(float)
    return X


def build_features_with_interactions(df, freq_counts):
    """build_features plus extra interaction terms: distance_km squared,
    distance_km x prep_time_min and distance_km x rider_load. Used by
    the ETA improvement attempt."""
    X = build_features(df, freq_counts)
    X = X.copy()
    X["distance_sq"] = X["distance_km"] ** 2
    X["distance_x_prep"] = X["distance_km"] * X["prep_time_min"]
    X["distance_x_load"] = X["distance_km"] * X["rider_load"]
    return X


class DistanceModelImputer(BaseEstimator, TransformerMixin):
    """Fill missing distance_km with predictions from a Ridge trained on
    the other numeric features, using only rows whose distance is known.
    Used by the ETA improvement attempt (challenger C2). It also rebuilds
    distance_x_rain and distance_band from the filled distance so the
    downstream features stay consistent.

    NOTE: in this data the distance is generated independently of every
    other column, so a model cannot predict it better than the mean —
    this transformer is expected to show no gain, and the attempt
    documents that rather than assuming it.
    """

    # Columns that depend on distance_km and must not be used to predict it.
    _EXCLUDE = ("distance_km", "distance_x_rain", "distance_band")

    def fit(self, X, y=None):
        from sklearn.impute import SimpleImputer as _SI
        from sklearn.linear_model import Ridge as _Ridge

        self.num_cols_ = [
            c for c in NUMERIC_FEATURES if c not in self._EXCLUDE
        ]
        known = X["distance_km"].notna().to_numpy()
        self.imputer_ = _SI(strategy="median")
        X_num = self.imputer_.fit_transform(X.loc[known, self.num_cols_])
        self.model_ = _Ridge(alpha=1.0, random_state=42)
        self.model_.fit(X_num, X.loc[known, "distance_km"].to_numpy())
        return self

    def transform(self, X):
        X = X.copy()
        missing = X["distance_km"].isna()
        if missing.any():
            X_num = self.imputer_.transform(X.loc[missing, self.num_cols_])
            X.loc[missing, "distance_km"] = self.model_.predict(X_num)
        is_rain = X["weather"].isin(["rain", "heavy_rain"]).astype(float)
        X["distance_x_rain"] = X["distance_km"] * is_rain
        X["distance_band"] = pd.cut(
            X["distance_km"],
            bins=DISTANCE_BAND_EDGES,
            labels=DISTANCE_BAND_LABELS,
        ).astype(object)
        return X
