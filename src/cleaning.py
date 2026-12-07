"""Part A — data cleaning for the Zomato Order Intelligence capstone.

clean_orders(df) applies the four cleaning steps in order:
  1. remove exact duplicate rows (keep first)
  2. standardise strings (strip, city to title case, "Bangalore" -> "Bengaluru",
     text "NA" in weather -> true missing value)
  3. correct types (order_value_inr text -> float; order_ts parsed with an
     explicit format string per date format)
  4. remove impossible values (items == 0, distance_km < 0)

Missing values in distance_km, prep_time_min, rider_load and weather are left
in place after cleaning; order_value_inr and items are not altered, so the
extreme baskets stay intact for Part C.

flag_outliers / impute_train_test operate on the Part A train/test split.
All statistics (IQR fences, medians, mode) are computed on the training set
only and applied to both sets.
"""

import numpy as np
import pandas as pd

MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def missing_cell_count(df):
    """Total missing cells across the four columns tracked in the audit log."""
    return int(df[MISSING_COLS].isna().sum().sum())


def _parse_order_ts(series):
    """Parse order_ts using an explicit format per date format.

    Year-first strings use %Y-%m-%d %H:%M; day-first strings use
    %d/%m/%Y %H:%M. Parsing each format separately avoids the silent
    day/month swaps that pd.to_datetime(format="mixed") produces.
    """
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    year_first = series.str.match(r"^\d{4}-\d{2}-\d{2} ")
    out[year_first] = pd.to_datetime(
        series[year_first], format="%Y-%m-%d %H:%M", errors="raise"
    )
    out[~year_first] = pd.to_datetime(
        series[~year_first], format="%d/%m/%Y %H:%M", errors="raise"
    )
    return out


def clean_orders(df):
    """Apply cleaning steps 1-4 in order.

    Returns (cleaned_df, log) where log is a list of dicts with keys
    step, rows, missing_cells — one entry per step plus the raw starting
    point, for the audit table in reports/partA_data_audit.md.
    """
    log = []

    def record(step):
        log.append(
            {
                "step": step,
                "rows": len(df),
                "missing_cells": missing_cell_count(df),
            }
        )

    record("Raw")

    # Step 1: remove exact duplicate rows, keep first.
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    record("1. Remove exact duplicates")

    # Step 2: standardise strings.
    df["city"] = df["city"].astype(str).str.strip().str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].astype(str).str.strip()
    df.loc[df["weather"] == "NA", "weather"] = np.nan
    record("2. Standardise strings")

    # Step 3: correct types.
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )
    df["order_ts"] = _parse_order_ts(df["order_ts"].astype(str))
    record("3. Correct types")

    # Step 4: remove impossible values.
    df = df[(df["items"] != 0) & ~(df["distance_km"] < 0)].reset_index(drop=True)
    record("4. Remove impossible values")

    return df, log


def assert_cleaned(df):
    """Assertion checks that run after cleaning and fail loudly."""
    assert not df.duplicated().any(), "duplicate rows remain after cleaning"
    assert set(df["city"].unique()) == EXPECTED_CITIES, (
        f"unexpected cities: {sorted(set(df['city'].unique()))}"
    )
    assert (df["items"] >= 1).all(), "items below 1 remain"
    assert (df.loc[df["distance_km"].notna(), "distance_km"] > 0).all(), (
        "non-positive distance_km remains"
    )
    assert df["order_ts"].notna().all(), "unparsed order_ts remains"
    assert (df["order_ts"] >= pd.Timestamp("2026-01-01 00:00")).all(), (
        "order_ts before 2026-01-01"
    )
    assert (df["order_ts"] <= pd.Timestamp("2026-04-30 23:59")).all(), (
        "order_ts after 2026-04-30 23:59"
    )
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), (
        "order_value_inr is not numeric"
    )


def flag_outliers(train, test):
    """Add is_value_outlier using IQR fences computed on the TRAIN set only.

    Fences: Q1 - 1.5*IQR and Q3 + 1.5*IQR of order_value_inr.
    Flagged rows are kept, not removed or capped.
    Returns (train, test, n_train_flagged, n_test_flagged).
    """
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train = train.copy()
    test = test.copy()
    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower) | (train["order_value_inr"] > upper)
    ).astype(int)
    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower) | (test["order_value_inr"] > upper)
    ).astype(int)
    return train, test, int(train["is_value_outlier"].sum()), int(
        test["is_value_outlier"].sum()
    )


def impute_train_test(train, test):
    """Impute missing values with TRAIN-only statistics.

    Medians for numeric columns, mode for weather. Asserts zero missing
    values afterwards in the four tracked columns.
    Returns (train_imputed, test_imputed).
    """
    train = train.copy()
    test = test.copy()
    numeric_cols = [c for c in MISSING_COLS if c != "weather"]
    medians = train[numeric_cols].median()
    weather_mode = train["weather"].mode(dropna=True).iloc[0]
    for col in numeric_cols:
        train[col] = train[col].fillna(medians[col])
        test[col] = test[col].fillna(medians[col])
    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)
    assert missing_cell_count(train) == 0, "missing values remain in train"
    assert missing_cell_count(test) == 0, "missing values remain in test"
    return train, test
