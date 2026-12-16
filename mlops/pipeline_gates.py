"""Part E task 3: release gates.

Run from the repository root:
    PYTHONPATH=. python mlops/pipeline_gates.py
    PYTHONPATH=. python mlops/pipeline_gates.py --train-csv <path>   (failing example)

Each of the three gates returns a pass or fail result with reasons. The script
exits with an error code if any gate fails, so it can prevent a release in an
automated process.

  data quality gate   data/train.csv after imputation in the pipeline: no missing
                      values, the expected number of features, a binary cancelled
                      target, no constant feature, and a minority class share of
                      at least 5 percent
  model gate          ETA test RMSE at least 30 percent below the training mean
                      baseline, cancellation PR-AUC at least twice the positive
                      rate, and no NaN in the predicted probabilities
  output gate         cancellation labels only 0 or 1, and all ETA predictions
                      positive

The minimum share of 5 percent is configurable. Cancellations represent only about
6.5 percent of the orders, so a stricter limit could reject valid data. The gate
detects a missing or incorrectly labeled target and does not enforce a particular
class balance.
"""

import argparse
import sys
from pathlib import Path

# This script does not use ChromaDB, so src.runtime.preload() is not required.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib                    # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402
from sklearn.metrics import average_precision_score, mean_squared_error  # noqa: E402

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES  # noqa: E402

EXPECTED_FEATURE_COUNT = len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)
MIN_MINORITY_SHARE = 0.05          # configurable, see the module docstring
ETA_IMPROVEMENT_REQUIRED = 0.30    # test RMSE at least 30% below baseline
PR_AUC_MULTIPLE_REQUIRED = 2.0     # at least twice the positive rate


class GateResult:
    def __init__(self, name):
        self.name = name
        self.reasons = []

    def require(self, label, condition, detail=""):
        self.reasons.append((label, bool(condition), detail))
        return bool(condition)

    @property
    def passed(self):
        return all(ok for _, ok, _ in self.reasons)

    def report(self):
        status = "PASS" if self.passed else "FAIL"
        print(f"\n[{status}] {self.name}")
        for label, ok, detail in self.reasons:
            mark = "ok  " if ok else "FAIL"
            print(f"  {mark} {label}" + (f": {detail}" if detail else ""))
        return self.passed


def data_quality_gate(train_path):
    gate = GateResult(f"data-quality gate on {train_path}")
    train = pd.read_csv(train_path, parse_dates=["order_ts"])

    # The saved pipelines perform the imputation, so the gate checks the
    # output of the pipeline and not the original data.
    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    features = eta.named_steps["features"].transform(train)
    model_columns = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES
                     if c in features.columns]
    # The preprocessing step requires the output of the feature engineering
    # step, so the new columns must exist before imputation.
    imputed = eta.named_steps["pre"].transform(features)
    if hasattr(imputed, "toarray"):
        imputed = imputed.toarray()

    n_missing = int(np.isnan(np.asarray(imputed, dtype=float)).sum())
    gate.require("no missing values after imputation", n_missing == 0,
                 f"{n_missing} missing cells in the transformed matrix")

    gate.require("expected feature count",
                 len(model_columns) == EXPECTED_FEATURE_COUNT,
                 f"{len(model_columns)} model features, expected "
                 f"{EXPECTED_FEATURE_COUNT}")

    target_values = set(train["cancelled"].dropna().unique().tolist())
    gate.require("cancelled target is binary", target_values <= {0, 1},
                 f"values {sorted(target_values)}")

    constant = [c for c in model_columns if features[c].nunique(dropna=False) <= 1]
    gate.require("no constant feature", not constant,
                 f"constant columns: {constant}" if constant else "none")

    # The minority class is the smaller of the two classes, whichever it is.
    positive_rate = float(train["cancelled"].mean())
    share = min(positive_rate, 1 - positive_rate)
    gate.require(f"minority-class share at least {MIN_MINORITY_SHARE:.0%}",
                 share >= MIN_MINORITY_SHARE,
                 f"share {share:.4f}, positive rate {positive_rate:.4f}")
    return gate


def model_gate(train_path):
    gate = GateResult("model gate")
    train = pd.read_csv(train_path, parse_dates=["order_ts"])
    test = pd.read_csv(ROOT / "data" / "test.csv", parse_dates=["order_ts"])

    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")

    baseline = float(train["delivery_time_min"].mean())
    y_test = test["delivery_time_min"].to_numpy()
    baseline_rmse = float(np.sqrt(mean_squared_error(
        y_test, np.full_like(y_test, baseline, dtype=float))))
    eta_pred = eta.predict(test)
    model_rmse = float(np.sqrt(mean_squared_error(y_test, eta_pred)))
    improvement = (baseline_rmse - model_rmse) / baseline_rmse
    gate.require(f"ETA test RMSE at least {ETA_IMPROVEMENT_REQUIRED:.0%} below baseline",
                 improvement >= ETA_IMPROVEMENT_REQUIRED,
                 f"baseline {baseline_rmse:.4f}, model {model_rmse:.4f}, "
                 f"improvement {improvement:.4f}")

    proba = cancel.predict_proba(test)[:, 1]
    positive_rate = float(test["cancelled"].mean())
    pr_auc = float(average_precision_score(test["cancelled"], proba))
    gate.require(f"cancel-risk PR-AUC at least {PR_AUC_MULTIPLE_REQUIRED:g}x the positive rate",
                 pr_auc >= PR_AUC_MULTIPLE_REQUIRED * positive_rate,
                 f"PR-AUC {pr_auc:.4f}, positive rate {positive_rate:.4f}, "
                 f"required {PR_AUC_MULTIPLE_REQUIRED * positive_rate:.4f}")

    n_nan = int(np.isnan(proba).sum())
    gate.require("predicted probabilities contain no NaN", n_nan == 0,
                 f"{n_nan} NaN probabilities")
    return gate, eta_pred, proba


def output_gate(eta_pred, proba, threshold):
    gate = GateResult("output gate")
    labels = (proba >= threshold).astype(int)
    unique = set(np.unique(labels).tolist())
    gate.require("cancel-risk labels are only 0 or 1", unique <= {0, 1},
                 f"values {sorted(unique)}")
    n_nonpositive = int((eta_pred <= 0).sum())
    gate.require("ETA predictions are all positive", n_nonpositive == 0,
                 f"{n_nonpositive} non-positive predictions, "
                 f"min {float(np.min(eta_pred)):.4f}")
    return gate


def main():
    parser = argparse.ArgumentParser(description="Release gates")
    parser.add_argument("--train-csv", default=str(ROOT / "data" / "train.csv"),
                        help="training CSV to gate; override for a failing demo")
    args = parser.parse_args()

    import json
    threshold = json.loads(
        (ROOT / "models" / "cancel_threshold.json").read_text(encoding="utf-8")
    )["threshold"]

    print(f"Release gates | train file: {args.train_csv}")
    print(f"expected feature count: {EXPECTED_FEATURE_COUNT} "
          f"({len(NUMERIC_FEATURES)} numeric + {len(CATEGORICAL_FEATURES)} categorical)")

    gates = []
    dq = data_quality_gate(args.train_csv)
    gates.append(dq)
    mg, eta_pred, proba = model_gate(args.train_csv)
    gates.append(mg)
    gates.append(output_gate(eta_pred, proba, threshold))

    all_passed = True
    for gate in gates:
        all_passed &= gate.report()

    failed = [g.name for g in gates if not g.passed]
    print(f"\n{'ALL GATES PASSED' if all_passed else 'RELEASE BLOCKED'}")
    if failed:
        print(f"  failing gates: {failed}")
        for gate in gates:
            for label, ok, detail in gate.reasons:
                if not ok:
                    print(f"  reason: {gate.name} -> {label} ({detail})")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
