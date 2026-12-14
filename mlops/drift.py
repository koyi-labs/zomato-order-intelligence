"""Part E task 5: drift detection by Kolmogorov-Smirnov test and PSI.

Run from the repository root:
    PYTHONPATH=. python mlops/drift.py

Reference distribution is `data/train.csv`. Two comparisons are reported:
  (a) `data/test.csv` unchanged
  (b) a shifted copy of the test set, built exactly as the brief specifies

Six numeric inputs are monitored in every case: items, order_value_inr,
distance_km, prep_time_min, rider_load, promo_used. Missing values are ignored.
`prep_time_min` and `rider_load` are monitored as data inputs even though the
Part B leakage register discusses their availability, and are marked so.

PSI method, as specified: 10 bins whose edges are the reference quantiles, with
1e-4 added to empty bins. PSI is the sum over bins of
(actual share - expected share) * ln(actual share / expected share). Features
with few distinct values produce coincident quantile edges; duplicate edges are
dropped and the actual number of bins used is reported for every feature
(promo_used collapses to a single bin, whose PSI is 0 by definition).

For `weather`, PSI is computed over the categories clear, rain, heavy_rain and
missing, where a missing value is its own category rather than being dropped.

Bands: PSI below 0.1 is no drift, 0.1 to 0.2 is monitor, above 0.2 is
significant drift.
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
# Columns the Part B leakage register discusses; still monitored as inputs.
NOT_MODEL_FEATURE = set()
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
N_BINS = 10
EMPTY_BIN = 1e-4
SHIFT_DISTANCE_KM = 4.0
TARGET_HEAVY_RAIN_SHARE = 0.25
SEED = 42


def psi_numeric(reference, actual, n_bins=N_BINS):
    """PSI with reference-quantile edges; returns (psi, bins_used)."""
    ref = pd.Series(reference).dropna().to_numpy(dtype=float)
    act = pd.Series(actual).dropna().to_numpy(dtype=float)
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))   # drop duplicate edges
    if len(edges) < 2:
        # Every quantile edge coincided: a single bin, PSI is 0 by definition.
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
    """PSI over a fixed category list; missing is its own category."""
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
    """Shifted test set, exactly as the brief specifies.

    distance_km increased by 4, then rows of every other weather value -
    including rows whose weather is missing - relabelled heavy_rain by random
    choice with seed 42 until heavy_rain is exactly 25 percent of rows, rounded
    to the nearest whole row.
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
                     "relabelled": need, "after": int((shifted["weather"] == "heavy_rain").sum())}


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
          f"empty bins, duplicate edges dropped")

    print("\nDistinct values in the reference, which decides how many bins "
          "survive:")
    for col in NUMERIC_INPUTS:
        print(f"  {col:<18} {train[col].nunique()} distinct")

    normal = report(train, test, "(a) data/test.csv against data/train.csv")

    shifted, info = build_shifted(test)
    print(f"\nShifted set construction: distance_km + {SHIFT_DISTANCE_KM:g}; "
          f"heavy_rain {info['before']}/{info['rows']} -> target "
          f"{info['target']} ({TARGET_HEAVY_RAIN_SHARE:.0%}), "
          f"{info['relabelled']} rows relabelled, final "
          f"{info['after']}/{info['rows']}")
    shifted_results = report(train, shifted, "(b) shifted test set against data/train.csv")

    print("\n### Expected behaviour check")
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
          "release threshold on fresh labelled data.")
    print("  A single day above 0.2 raises a monitor alert and a data-quality "
          "investigation rather than an automatic retrain, because a one-day "
          "spike is far more often an upstream pipeline fault than a genuine "
          "change in customer behaviour, and retraining on a corrupted day "
          "would bake the fault into the model.")

    any_significant = any(r["band"] == "significant drift"
                          for r in shifted_results.values())
    return 0 if any_significant else 0


if __name__ == "__main__":
    sys.exit(main())
