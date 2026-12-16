"""Part E task 5: drift detection with the Kolmogorov-Smirnov test and PSI.

Run from the repository root:
    PYTHONPATH=. python mlops/drift.py

The reference data is `data/train.csv`. The script makes two comparisons:
  (a) `data/test.csv` without changes
  (b) a shifted copy of the test set, created as the assignment specifies

Six numeric inputs are monitored: items, order_value_inr, distance_km,
prep_time_min, rider_load and promo_used. Missing values are ignored.

PSI uses 10 bins whose limits are the quantiles of the reference data, and empty
bins receive 1e-4. PSI is the sum over all bins of
(actual share - expected share) * ln(actual share / expected share). Features
with few different values can have identical quantiles. Duplicate limits are
removed, and the number of bins used is reported for every feature. The feature
promo_used has only one bin, so its PSI is 0 by definition.

For `weather`, PSI uses the categories clear, rain, heavy_rain and missing, so
missing values form a separate category.

Interpretation: a PSI below 0.1 indicates no drift, 0.1 to 0.2 requires
monitoring, and a value above 0.2 indicates significant drift.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                     # noqa: E402
import pandas as pd                    # noqa: E402
from scipy.stats import ks_2samp       # noqa: E402

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min",
                  "rider_load", "promo_used"]
# Inputs whose availability is discussed in the Part B leakage register.
NOT_MODEL_FEATURE = set()
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
N_BINS = 10
EMPTY_BIN = 1e-4
SHIFT_DISTANCE_KM = 4.0
TARGET_HEAVY_RAIN_SHARE = 0.25
SEED = 42


def psi_numeric(reference, actual, n_bins=N_BINS):
    """Calculate PSI with reference quantiles as limits. Returns (psi, bins_used)."""
    ref = pd.Series(reference).dropna().to_numpy(dtype=float)
    act = pd.Series(actual).dropna().to_numpy(dtype=float)
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))   # remove duplicate limits
    if len(edges) < 2:
        # All quantiles are identical, so there is one bin and PSI is 0.
        return 0.0, 1
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)
    expected = ref_counts / ref_counts.sum()
    observed = act_counts / act_counts.sum()
    expected = np.where(expected == 0, EMPTY_BIN, expected)
    observed = np.where(observed == 0, EMPTY_BIN, observed)
    psi = float(np.sum((observed - expected) * np.log(observed / expected)))
    return psi, len(edges) - 1


def psi_categorical(reference, actual, categories):
    """Calculate PSI for fixed categories. Missing is a separate category."""
    def shares(series):
        filled = pd.Series(series).fillna("missing").astype(str)
        counts = np.array([(filled == c).sum() for c in categories], dtype=float)
        return counts / counts.sum(), counts

    expected, exp_counts = shares(reference)
    observed, obs_counts = shares(actual)
    expected = np.where(expected == 0, EMPTY_BIN, expected)
    observed = np.where(observed == 0, EMPTY_BIN, observed)
    psi = float(np.sum((observed - expected) * np.log(observed / expected)))
    return psi, exp_counts, obs_counts


def band(psi):
    if psi > 0.2:
        return "significant drift"
    if psi >= 0.1:
        return "monitor"
    return "no drift"


def build_shifted(test, rng_seed=SEED):
    """Create the shifted test set as the assignment specifies.

    The distance is increased by 4 km. Randomly selected rows with any other
    weather value, including missing values, are then changed to heavy_rain
    (seed 42) until heavy_rain represents 25 percent of the rows, rounded to the
    nearest whole row.
    """
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + SHIFT_DISTANCE_KM

    n = len(shifted)
    target = int(round(TARGET_HEAVY_RAIN_SHARE * n))
    is_heavy = shifted["weather"] == "heavy_rain"
    current = int(is_heavy.sum())
    need = target - current

    eligible = shifted.index[~is_heavy].to_numpy()   # includes missing weather
    rng = np.random.default_rng(rng_seed)
    chosen = rng.choice(eligible, size=need, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"

    return shifted, {"rows": n, "target": target, "before": current,
                     "relabeled": need, "after": int((shifted["weather"] == "heavy_rain").sum())}


def report(reference, actual, label):
    print(f"\n### {label}")
    print("| feature | KS statistic | KS p-value | PSI | bins | band | note |")
    print("| --- | ---: | ---: | ---: | ---: | --- | --- |")
    results = {}
    for col in NUMERIC_INPUTS:
        ref = reference[col].dropna()
        act = actual[col].dropna()
        ks = ks_2samp(ref, act)
        psi, bins = psi_numeric(ref, act)
        note = "not a model feature" if col in NOT_MODEL_FEATURE else ""
        results[col] = {"ks": ks.statistic, "p": ks.pvalue, "psi": psi,
                        "bins": bins, "band": band(psi)}
        print(f"| {col} | {ks.statistic:.4f} | {ks.pvalue:.3e} | {psi:.4f} | "
              f"{bins} | {band(psi)} | {note} |")

    psi_w, exp_counts, obs_counts = psi_categorical(
        reference["weather"], actual["weather"], WEATHER_CATEGORIES)
    results["weather"] = {"psi": psi_w, "band": band(psi_w)}
    print(f"| weather (categorical) | - | - | {psi_w:.4f} | "
          f"{len(WEATHER_CATEGORIES)} | {band(psi_w)} | PSI over "
          f"clear/rain/heavy_rain/missing |")

    print(f"\n  weather counts, reference: " + ", ".join(
        f"{c} {int(v)}" for c, v in zip(WEATHER_CATEGORIES, exp_counts)))
    print(f"  weather counts, actual   : " + ", ".join(
        f"{c} {int(v)}" for c, v in zip(WEATHER_CATEGORIES, obs_counts)))
    return results


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    print(f"reference: data/train.csv ({len(train)} rows)")
    print(f"actual   : data/test.csv ({len(test)} rows)")
    print(f"PSI: {N_BINS} bins at reference quantiles, {EMPTY_BIN} added to "
          f"empty bins, duplicate edges removed")

    print("\nDistinct values in the reference, which decides how many bins "
          "survive:")
    for col in NUMERIC_INPUTS:
        print(f"  {col:<18} {train[col].nunique()} distinct")

    normal = report(train, test, "(a) data/test.csv against data/train.csv")

    shifted, info = build_shifted(test)
    print(f"\nShifted set construction: distance_km + {SHIFT_DISTANCE_KM:g}; "
          f"heavy_rain {info['before']}/{info['rows']} -> target "
          f"{info['target']} ({TARGET_HEAVY_RAIN_SHARE:.0%}), "
          f"{info['relabeled']} rows relabeled, final "
          f"{info['after']}/{info['rows']}")
    shifted_results = report(train, shifted, "(b) shifted test set against data/train.csv")

    print("\n### Expected behavior check")
    d_normal = normal["distance_km"]["psi"]
    d_shift = shifted_results["distance_km"]["psi"]
    print(f"  distance_km PSI: normal {d_normal:.4f} ({normal['distance_km']['band']}) "
          f"-> shifted {d_shift:.4f} ({shifted_results['distance_km']['band']})")
    print(f"  shifted distance_km above 0.2: {d_shift > 0.2}")
    w_normal = normal["weather"]["psi"]
    w_shift = shifted_results["weather"]["psi"]
    print(f"  weather PSI: normal {w_normal:.4f} -> shifted {w_shift:.4f}")
    significant_normal = [c for c, r in normal.items() if r["band"] == "significant drift"]
    print(f"  features flagged as significant drift on the normal test set: "
          f"{significant_normal if significant_normal else 'none'}")

    print("\n### Retraining rule")
    print("  Retrain when any model input shows significant drift (PSI above "
          "0.2) in two consecutive daily checks, or when a single input exceeds "
          "0.2 at the same time as the ETA or cancellation gate falls below its "
          "release threshold on new labeled data.")
    print("  A single day above 0.2 raises a monitor alert and a data-quality "
          "investigation rather than an automatic retrain, because a one-day "
          "spike may come from an upstream pipeline fault, and retraining on a "
          "corrupted day "
          "would bake the fault into the model.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
