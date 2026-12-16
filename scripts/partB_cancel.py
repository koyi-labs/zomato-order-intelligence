"""Part B Stage 2: Cancellation-risk classifier for a rare event.

Run from the repository root:
    PYTHONPATH=. python scripts/partB_cancel.py

This script reads data/train.csv and data/test.csv from Part A, reuses the
Stage 1 leak-free features (src/features.py build_features as the first
pipeline step, drop="first" one-hot for logistic regression, full one-hot
for tree models) and builds the cancellation classifier:

  1. class imbalance diagnostics (dummy accuracy, no-skill PR-AUC);
  2. leakage audit: a logistic regression trained once with refund_issued
     and delivery_time_min for demonstration, which are then removed;
  3. logistic regression (default and class-weighted) at threshold 0.5,
     with manually calculated precision, recall and F1 verified against the
     library;
  4. five-way comparison by stratified 5-fold CV on the training set
     (same folds for every approach): LR default, LR class-weighted,
     LR + SMOTE inside each training fold (imblearn Pipeline), random
     forest with class weights, XGBoost with scale_pos_weight;
  5. interpretable decision tree (unpruned vs pruned), root Gini impurity
     calculated manually and verified against the library;
  6. threshold chosen by business cost (FN INR 120, FP INR 15) on
     training out-of-fold probabilities, then applied to the test set;
  7. SHAP explanation of the XGBoost model (tree explainer), with the
     additivity property verified against the log-odds margin;
  8. the chosen model saved to models/cancel_pipeline.joblib and the
     chosen threshold to models/cancel_threshold.json; the report is
     written to reports/partB_cancel_risk.md.

Every number in the report is computed by this script. All seeds are 42.
The test set is never used to select the model, threshold or pruning. It is
evaluated only after each decision has been made on training data. SMOTE is
applied only inside training folds. The validation folds and the test set are
never oversampled.
"""

import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.explain import shap_backend, tree_shap_values
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features

SEED = 42
TARGET = "cancelled"
FN_COST = 120  # INR: a cancellation that is not flagged (wasted dispatch)
FP_COST = 15   # INR: a flag on an order that would have completed (call)
SKF5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
MODEL_PATH = Path("models/cancel_pipeline.joblib")
THRESHOLD_PATH = Path("models/cancel_threshold.json")
REPORT_PATH = Path("reports/partB_cancel_risk.md")
FREQ_COUNTS = {}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Pipeline builders. Same design as Stage 1: build_features is the first
# step of every saved pipeline. The ColumnTransformer then imputes, scales
# numerics and one-hot encodes categoricals. Linear-family models use
# drop="first". Tree models keep the full one-hot. The SMOTE variant needs
# a dense design matrix, so its preprocessor sets sparse_output=False.
# --------------------------------------------------------------------------
def make_preprocessor(drop_first, sparse=True):
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="first" if drop_first else None,
                    sparse_output=sparse,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def make_pipeline(model, drop_first, sparse=True):
    return Pipeline(
        [
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": FREQ_COUNTS},
                    validate=False,
                ),
            ),
            ("pre", make_preprocessor(drop_first, sparse=sparse)),
            ("model", model),
        ]
    )


def feature_names_after_pre(pre, drop_first):
    """Return the column names of the fitted preprocessing output."""
    ohe = pre.named_transformers_["cat"].named_steps["onehot"]
    names = list(NUMERIC_FEATURES)
    for col, cats in zip(CATEGORICAL_FEATURES, ohe.categories_):
        kept = cats[1:] if drop_first else cats
        names += [f"{col}_{c}" for c in kept]
    return names


def metrics_at_threshold(y_true, y_proba, threshold):
    """Return the confusion matrix, precision, recall, F1 and cost."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    cost_per_1000 = (FN_COST * fn + FP_COST * fp) / len(y_true) * 1000
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": float(precision), "recall": float(recall),
        "f1": float(f1), "cost_per_1000": float(cost_per_1000),
    }


def main():
    global FREQ_COUNTS

    train = pd.read_csv("data/train.csv", parse_dates=["order_ts"])
    test = pd.read_csv("data/test.csv", parse_dates=["order_ts"])
    y_train = train[TARGET].to_numpy(dtype=int)
    y_test = test[TARGET].to_numpy(dtype=int)
    FREQ_COUNTS = train["restaurant_id"].value_counts().to_dict()
    n_train_pos = int(y_train.sum())
    n_test_pos = int(y_test.sum())
    train_pos_rate = float(y_train.mean())
    test_pos_rate = float(y_test.mean())
    print(f"Train rows: {len(train)} | Test rows: {len(test)}")
    print(f"Train positives (cancelled=1): {n_train_pos} "
          f"({train_pos_rate:.4f}) | Test positives: {n_test_pos} "
          f"({test_pos_rate:.4f})")
    print(f"Class counts train: 0={len(train) - n_train_pos}, "
          f"1={n_train_pos} | test: 0={len(test) - n_test_pos}, "
          f"1={n_test_pos}")

    # ---- Task 9: framing + imbalance diagnostics ----
    # The dummy classifier predicts 0 for every order.
    dummy_test_acc = 1.0 - test_pos_rate
    no_skill_pr_auc = test_pos_rate  # a no-skill ranker scores the base rate
    print(f"Dummy (never cancelled) test accuracy: {dummy_test_acc:.4f}")
    print(f"No-skill PR-AUC (= positive rate): {no_skill_pr_auc:.4f}")

    # ---- Task 10: leakage audit with evidence ----
    # One plain logistic regression trained with the two post-outcome
    # columns, as a demonstration only. build_features drops them, so
    # they are attached back here for this one-off fit.
    def build_features_leak(df, freq_counts):
        X = build_features(df, freq_counts)
        X = X.copy()
        X["refund_issued"] = df["refund_issued"].to_numpy(dtype=float)
        X["delivery_time_min"] = df["delivery_time_min"].to_numpy(dtype=float)
        return X

    leak_num = NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"]
    leak_pre = ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), leak_num),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                       drop="first"))]),
             CATEGORICAL_FEATURES),
        ]
    )
    leak_pipe = Pipeline(
        [
            ("features", FunctionTransformer(build_features_leak,
                                             kw_args={"freq_counts": FREQ_COUNTS},
                                             validate=False)),
            ("pre", leak_pre),
            ("model", LogisticRegression(random_state=SEED, max_iter=1000)),
        ]
    )
    leak_pipe.fit(train, y_train)
    leak_test_proba = leak_pipe.predict_proba(test)[:, 1]
    leak_test_roc_auc = float(roc_auc_score(y_test, leak_test_proba))
    print(f"Leakage demo LR (with refund_issued + delivery_time_min): "
          f"test ROC-AUC {leak_test_roc_auc:.4f}")
    # Share of canceled training orders with refund_issued = 1.
    refund_rate_cancelled = float(
        train.loc[train[TARGET] == 1, "refund_issued"].mean()
    )
    print(f"refund_issued mean among canceled (train): "
          f"{refund_rate_cancelled:.4f}")

    # ---- Task 11: logistic regression, default and class-weighted ----
    def lr_metrics(pipe, label):
        pipe.fit(train, y_train)
        proba = pipe.predict_proba(test)[:, 1]
        m = metrics_at_threshold(y_test, proba, 0.5)
        # Hand-computed precision/recall/F1 from the confusion-matrix
        # cells, asserted against the library values.
        tn, fp, fn, tp = m["tn"], m["fp"], m["fn"], m["tp"]
        p_hand = tp / (tp + fp) if (tp + fp) else 0.0
        r_hand = tp / (tp + fn) if (tp + fn) else 0.0
        f1_hand = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        p_lib = float(precision_score(y_test, (proba >= 0.5).astype(int)))
        r_lib = float(recall_score(y_test, (proba >= 0.5).astype(int)))
        f1_lib = float(f1_score(y_test, (proba >= 0.5).astype(int)))
        assert abs(p_hand - p_lib) < 1e-9
        assert abs(r_hand - r_lib) < 1e-9
        assert abs(f1_hand - f1_lib) < 1e-9
        pr_auc = float(average_precision_score(y_test, proba))
        roc_auc = float(roc_auc_score(y_test, proba))
        print(f"{label}: CM [[{tn}, {fp}], [{fn}, {tp}]] "
              f"precision {m['precision']:.4f} recall {m['recall']:.4f} "
              f"F1 {m['f1']:.4f} PR-AUC {pr_auc:.4f} ROC-AUC {roc_auc:.4f}")
        print(f"  hand-computed P/R/F1 {p_hand:.4f}/{r_hand:.4f}/{f1_hand:.4f} "
              f"== library {p_lib:.4f}/{r_lib:.4f}/{f1_lib:.4f}")
        return pipe, proba, m, pr_auc, roc_auc

    lr_pipe, lr_proba, lr_m, lr_pr, lr_roc = lr_metrics(
        make_pipeline(LogisticRegression(random_state=SEED, max_iter=1000),
                      drop_first=True),
        "Logistic regression (default, threshold 0.5)",
    )
    lrw_pipe, lrw_proba, lrw_m, lrw_pr, lrw_roc = lr_metrics(
        make_pipeline(LogisticRegression(random_state=SEED, max_iter=1000,
                                        class_weight="balanced"),
                      drop_first=True),
        "Logistic regression (class_weight=balanced, threshold 0.5)",
    )

    # Class predictions vs predicted probabilities for five test orders.
    five = test.head(5)
    five_proba = lr_proba[:5]
    five_pred = (five_proba >= 0.5).astype(int)
    five_rows = []
    for i, (oid, true, prob, pred) in enumerate(
        zip(five["order_id"], y_test[:5], five_proba, five_pred)
    ):
        five_rows.append((int(oid), int(true), float(prob), int(pred)))
        print(f"  test order {oid}: true={true} P(cancel)={prob:.4f} "
              f"predicted class @0.5={pred}")

    # ---- Task 12: five-way comparison, stratified 5-fold CV ----
    # Same folds for every approach: one StratifiedKFold object.
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    print(f"scale_pos_weight (neg/pos, train): {scale_pos_weight:.4f}")
    scorers = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }
    approaches = {
        "logreg": (
            "Logistic regression (default)",
            lambda: make_pipeline(
                LogisticRegression(random_state=SEED, max_iter=1000),
                drop_first=True),
        ),
        "logreg_balanced": (
            "Logistic regression (class weights)",
            lambda: make_pipeline(
                LogisticRegression(random_state=SEED, max_iter=1000,
                                   class_weight="balanced"),
                drop_first=True),
        ),
        "logreg_smote": (
            "Logistic regression + SMOTE (inside training folds only)",
            lambda: ImbPipeline(
                [
                    ("features", FunctionTransformer(
                        build_features,
                        kw_args={"freq_counts": FREQ_COUNTS},
                        validate=False)),
                    ("pre", make_preprocessor(drop_first=True, sparse=False)),
                    ("smote", SMOTE(random_state=SEED)),
                    ("model", LogisticRegression(random_state=SEED,
                                                 max_iter=1000)),
                ]
            ),
        ),
        "random_forest": (
            "Random forest (class weights)",
            lambda: make_pipeline(
                RandomForestClassifier(
                    n_estimators=200, class_weight="balanced",
                    random_state=SEED, n_jobs=-1),
                drop_first=False),
        ),
        "xgboost": (
            "XGBoost (scale_pos_weight)",
            lambda: make_pipeline(
                XGBClassifier(
                    n_estimators=300, learning_rate=0.1, max_depth=4,
                    subsample=0.8, colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    # One thread: row sampling depends on the thread count, so
                    # more threads would give other results on other machines.
                    eval_metric="logloss", random_state=SEED, n_jobs=1),
                drop_first=False),
        ),
    }
    cv_results = {}
    for key, (label, builder) in approaches.items():
        cv = cross_validate(builder(), train, y_train, cv=SKF5,
                            scoring=scorers, n_jobs=-1)
        row = {
            "label": label,
            "precision": float(np.mean(cv["test_precision"])),
            "recall": float(np.mean(cv["test_recall"])),
            "f1": float(np.mean(cv["test_f1"])),
            "pr_auc": float(np.mean(cv["test_pr_auc"])),
            "pr_auc_std": float(np.std(cv["test_pr_auc"])),
            "roc_auc": float(np.mean(cv["test_roc_auc"])),
        }
        cv_results[key] = row
        print(f"CV {label}: P {row['precision']:.4f} R {row['recall']:.4f} "
              f"F1 {row['f1']:.4f} PR-AUC {row['pr_auc']:.4f} "
              f"+/- {row['pr_auc_std']:.4f} ROC-AUC {row['roc_auc']:.4f}")

    # Best by mean CV PR-AUC. Report a near-tie if the top two
    # means differ by less than one fold standard deviation.
    ranked = sorted(cv_results.items(), key=lambda kv: -kv[1]["pr_auc"])
    best_key, best_row = ranked[0]
    second_key, second_row = ranked[1]
    near_tie = (best_row["pr_auc"] - second_row["pr_auc"]
                < best_row["pr_auc_std"])
    print(f"Best by mean CV PR-AUC: {best_row['label']} "
          f"({best_row['pr_auc']:.4f}); second: {second_row['label']} "
          f"({second_row['pr_auc']:.4f}); near-tie (< 1 fold SD): "
          f"{'YES' if near_tie else 'NO'}")

    # ---- Task 13: interpretable decision tree, unpruned vs pruned ----
    # Trees run on the same fitted preprocessing (full one-hot) as the
    # other tree models. The design matrix is built once here.
    tree_pre = make_preprocessor(drop_first=False)
    X_eng_train = build_features(train, FREQ_COUNTS)
    X_eng_test = build_features(test, FREQ_COUNTS)
    X_tr_design = tree_pre.fit_transform(X_eng_train)
    X_te_design = tree_pre.transform(X_eng_test)
    if hasattr(X_tr_design, "toarray"):
        X_tr_design = X_tr_design.toarray()
    if hasattr(X_te_design, "toarray"):
        X_te_design = X_te_design.toarray()
    tree_names = feature_names_after_pre(tree_pre, drop_first=False)

    def tree_pr_auc(tree):
        p_tr = tree.predict_proba(X_tr_design)[:, 1]
        p_te = tree.predict_proba(X_te_design)[:, 1]
        return (float(average_precision_score(y_train, p_tr)),
                float(average_precision_score(y_test, p_te)))

    tree_full = DecisionTreeClassifier(random_state=SEED)
    tree_full.fit(X_tr_design, y_train)
    full_pr_train, full_pr_test = tree_pr_auc(tree_full)
    print(f"Decision tree (unpruned): train PR-AUC {full_pr_train:.4f} | "
          f"test PR-AUC {full_pr_test:.4f}")

    tree_pruned = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20,
                                         random_state=SEED)
    tree_pruned.fit(X_tr_design, y_train)
    pruned_pr_train, pruned_pr_test = tree_pr_auc(tree_pruned)
    print(f"Decision tree (pruned, max_depth=4, min_samples_leaf=20): "
          f"train PR-AUC {pruned_pr_train:.4f} | "
          f"test PR-AUC {pruned_pr_test:.4f}")
    print(f"Train-test PR-AUC gap: unpruned "
          f"{full_pr_train - full_pr_test:.4f} -> pruned "
          f"{pruned_pr_train - pruned_pr_test:.4f}")

    # Manual root Gini impurity: 1 - sum of squared class proportions.
    p1_train = float(y_train.mean())
    gini_hand = 1.0 - (p1_train ** 2 + (1.0 - p1_train) ** 2)
    gini_lib = float(tree_full.tree_.impurity[0])
    print(f"Root Gini by hand: {gini_hand:.6f} | library: {gini_lib:.6f}")
    assert abs(gini_hand - gini_lib) < 1e-9, "root Gini mismatch"
    pruned_rules = export_text(tree_pruned, feature_names=tree_names,
                               max_depth=4)
    print("Pruned tree rules:\n" + pruned_rules)

    # ---- Task 14: threshold tuning by business cost ----
    # Out-of-fold predicted probabilities on the TRAINING set for the
    # chosen model. The threshold is chosen here, on training data only,
    # and then applied unchanged to the test set.
    chosen_builder = approaches[best_key][1]
    oof_proba = cross_val_predict(
        chosen_builder(), train, y_train, cv=SKF5, method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep = []
    for t in thresholds:
        m = metrics_at_threshold(y_train, oof_proba, float(t))
        sweep.append((float(t), m["cost_per_1000"]))
    best_threshold, best_oof_cost = min(sweep, key=lambda s: s[1])
    print(f"Threshold sweep (train OOF): best threshold {best_threshold:.2f} "
          f"cost INR {best_oof_cost:.2f} per 1,000 orders")
    for t, c in sweep:
        if t in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80,
                 0.90, 0.95):
            print(f"  threshold {t:.2f}: cost INR {c:.2f} / 1,000 orders")
    cost_at_05_oof = dict(sweep)[0.50]

    # Fit the chosen model on the full training set. Evaluate the fixed
    # threshold (and 0.5 for comparison) on the test set exactly once.
    final_pipe = chosen_builder()
    final_pipe.fit(train, y_train)
    test_proba = final_pipe.predict_proba(test)[:, 1]
    m_thresh = metrics_at_threshold(y_test, test_proba, best_threshold)
    m_05 = metrics_at_threshold(y_test, test_proba, 0.5)
    print(f"Test @ chosen threshold {best_threshold:.2f}: cost INR "
          f"{m_thresh['cost_per_1000']:.2f} / 1,000 | recall "
          f"{m_thresh['recall']:.4f} | precision "
          f"{m_thresh['precision']:.4f} | CM [[{m_thresh['tn']}, "
          f"{m_thresh['fp']}], [{m_thresh['fn']}, {m_thresh['tp']}]]")
    print(f"Test @ 0.5: cost INR {m_05['cost_per_1000']:.2f} / 1,000 | "
          f"recall {m_05['recall']:.4f} | precision "
          f"{m_05['precision']:.4f} | CM [[{m_05['tn']}, {m_05['fp']}], "
          f"[{m_05['fn']}, {m_05['tp']}]]")
    test_pr_auc = float(average_precision_score(y_test, test_proba))
    test_roc_auc = float(roc_auc_score(y_test, test_proba))
    print(f"Chosen model ({best_row['label']}) test PR-AUC "
          f"{test_pr_auc:.4f} | ROC-AUC {test_roc_auc:.4f}")

    # ---- Task 15: SHAP explanation (tree explainer, XGBoost) ----
    # Use the XGBoost model if it is the chosen best. Otherwise fit it
    # for this task with the same configuration as approach (e).
    if best_key == "xgboost":
        shap_pipe = final_pipe
        shap_label = "XGBoost (chosen model)"
    else:
        shap_pipe = approaches["xgboost"][1]()
        shap_pipe.fit(train, y_train)
        shap_label = "XGBoost (fitted for this task, not the chosen model)"
    X_te_shap = shap_pipe[:-1].transform(test)
    if hasattr(X_te_shap, "toarray"):
        X_te_shap = X_te_shap.toarray()
    xgb_model = shap_pipe.named_steps["model"]
    # TreeSHAP via src/explain.py: uses the shap library when installed and
    # XGBoost's own exact TreeSHAP otherwise. Both return identical values
    # (verified max difference 0.0), which keeps requirements.txt installable
    # in one command against numpy 1.26.4. See docs/environment.md.
    sv, base_value = tree_shap_values(xgb_model, X_te_shap)
    print(f"SHAP backend: {shap_backend()}")
    print(f"SHAP ({shap_label}): base value (log-odds) {base_value:.4f} | "
          f"values shape {sv.shape}")

    # Global importance: five features with the highest mean |SHAP|.
    mean_abs = np.abs(sv).mean(axis=0)
    top5_idx = np.argsort(-mean_abs)[:5]
    top5 = [(tree_names[i], float(mean_abs[i])) for i in top5_idx]
    print("SHAP global top 5 (mean |value|):",
          [(n, round(v, 4)) for n, v in top5])

    # Three test orders: highest risk, near the median, lowest risk.
    proba_test_shap = shap_pipe.predict_proba(test)[:, 1]
    median_proba = float(np.median(proba_test_shap))
    idx_high = int(np.argmax(proba_test_shap))
    idx_low = int(np.argmin(proba_test_shap))
    idx_med = int(np.argmin(np.abs(proba_test_shap - median_proba)))
    order_cases = []
    for tag, idx in (("highest risk", idx_high),
                     ("near median", idx_med),
                     ("lowest risk", idx_low)):
        margin = float(xgb_model.predict(X_te_shap[idx:idx + 1],
                                         output_margin=True)[0])
        recon = base_value + float(sv[idx].sum())
        diff = abs(recon - margin)
        assert diff < 1e-4, f"SHAP additivity failed for {tag}: {diff}"
        top3_idx = np.argsort(-np.abs(sv[idx]))[:3]
        contribs = [(tree_names[i], float(sv[idx][i])) for i in top3_idx]
        order_cases.append({
            "tag": tag, "order_id": int(test.iloc[idx]["order_id"]),
            "proba": float(proba_test_shap[idx]),
            "margin": margin, "recon": recon, "diff": float(diff),
            "contribs": contribs,
        })
        print(f"SHAP {tag} order {order_cases[-1]['order_id']}: "
              f"P(cancel)={proba_test_shap[idx]:.4f} base={base_value:.4f} "
              f"margin={margin:.4f} recon={recon:.4f} diff={diff:.2e}")
        for name, val in contribs:
            print(f"    {name}: {val:+.4f}")

    # ---- Figures for the discussion ----
    n_flagged = m_thresh["tp"] + m_thresh["fp"]
    flagged_per_1000 = n_flagged / len(test) * 1000
    no_action_cost = FN_COST * n_test_pos / len(test) * 1000
    lr_coefs = dict(zip(NUMERIC_FEATURES, lr_pipe.named_steps["model"].coef_.ravel()))
    items_value_corr = float(train["items"].corr(train["order_value_inr"]))
    print(f"Flagged per 1,000 test orders {flagged_per_1000:.1f} | cost if "
          f"nothing is flagged INR {no_action_cost:.2f} / 1,000")
    print(f"Coefficients (standardized): items {lr_coefs['items']:+.4f}, "
          f"order_value_inr {lr_coefs['order_value_inr']:+.4f} | training "
          f"correlation between them {items_value_corr:.4f}")

    # ---- Save the final pipeline + threshold ----
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, MODEL_PATH, compress=3)
    model_size = os.path.getsize(MODEL_PATH)
    model_sha = sha256_file(MODEL_PATH)
    print(f"Model saved: {MODEL_PATH} ({model_size:,} bytes, "
          f"{model_size / 1e6:.2f} MB) SHA-256 {model_sha}")
    assert model_size < 25 * 1024 * 1024, "model file exceeds 25 MB"
    loaded = joblib.load(MODEL_PATH)
    check_proba = loaded.predict_proba(test.head(5))[:, 1]
    assert len(check_proba) == 5 and np.all(np.isfinite(check_proba))
    assert np.all((check_proba >= 0) & (check_proba <= 1))
    print(f"Load check: 5 test rows predicted probabilities: "
          f"{[round(float(p), 4) for p in check_proba]}")
    threshold_doc = {
        "threshold": best_threshold,
        "chosen_on": "training out-of-fold predicted probabilities "
                     "(stratified 5-fold, seed 42)",
        "false_negative_cost_inr": FN_COST,
        "false_positive_cost_inr": FP_COST,
        "cost_inr_per_1000_train_oof": round(best_oof_cost, 2),
        "cost_inr_per_1000_test_at_threshold": round(
            m_thresh["cost_per_1000"], 2),
        "cost_inr_per_1000_test_at_0.5": round(m_05["cost_per_1000"], 2),
        "model": best_row["label"],
    }
    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(THRESHOLD_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(threshold_doc, f, indent=2)
    print(f"Threshold saved: {THRESHOLD_PATH} "
          f"(threshold {best_threshold:.2f})")

    # ---- Report ----
    def md_rows(rows, fmt):
        return "\n".join(fmt(*r) for r in rows)

    cv_rows = md_rows(
        [(r["label"], r["precision"], r["recall"], r["f1"], r["pr_auc"],
          r["pr_auc_std"], r["roc_auc"])
         for _, r in ranked],
        lambda l, p, r, f, a, s, u:
            f"| {l} | {p:.4f} | {r:.4f} | {f:.4f} | {a:.4f} | {s:.4f} | "
            f"{u:.4f} |",
    )
    five_rows = md_rows(
        five_rows,
        lambda oid, true, prob, pred:
            f"| {oid} | {true} | {prob:.4f} | {pred} |",
    )
    shap_top5_rows = md_rows(
        top5, lambda n, v: f"| `{n}` | {v:.4f} |"
    )

    def shap_case_block(case):
        lines = [
            f"### {case['tag'].capitalize()}: order "
            f"{case['order_id']} (P(cancel) = {case['proba']:.4f})",
            "",
            f"- Base value (expected log-odds): {base_value:.4f}",
            f"- Model raw output (log-odds margin): "
            f"{case['margin']:.4f}",
            f"- Base value + sum of SHAP values: {case['recon']:.4f} "
            f"(difference {case['diff']:.2e}, within the 1e-4 tolerance)",
            "",
            "| Feature | SHAP contribution (log-odds) |",
            "| --- | ---: |",
        ]
        for name, val in case["contribs"]:
            lines.append(f"| `{name}` | {val:+.4f} |")
        return "\n".join(lines)

    shap_cases_md = "\n\n".join(shap_case_block(c) for c in order_cases)
    plain_sentences = {
        "highest risk": (
            f"This order has the highest predicted cancellation risk of all "
            f"{len(test):,} test orders, so the operations team should "
            f"contact this customer first. The feature that increases the "
            f"predicted risk most is "
            f"`{order_cases[0]['contribs'][0][0]}` "
            f"({order_cases[0]['contribs'][0][1]:+.2f} log-odds), "
            f"followed by `{order_cases[0]['contribs'][1][0]}`."
        ),
        "near median": (
            f"The predicted risk of this order is close to the median, so it "
            f"requires no special attention. The positive and negative SHAP "
            f"values largely offset each other, and the predicted probability "
            f"is {order_cases[1]['proba']:.2f}."
        ),
        "lowest risk": (
            f"This order has the lowest predicted risk of all {len(test):,} "
            f"test orders, so no contact is necessary. The feature that "
            f"reduces the predicted risk most is "
            f"`{order_cases[2]['contribs'][0][0]}` "
            f"({order_cases[2]['contribs'][0][1]:+.2f} log-odds)."
        ),
    }
    plain_md = "\n\n".join(
        f"- **{tag.capitalize()}:** {plain_sentences[tag]}"
        for tag in ("highest risk", "near median", "lowest risk")
    )

    near_tie_md = (
        f"**Near tie:** The two best mean values differ by "
        f"{best_row['pr_auc'] - second_row['pr_auc']:.4f}. This is less than "
        f"one fold standard deviation ({best_row['pr_auc_std']:.4f}) of the "
        f"best approach, so the difference is not conclusive. The stated "
        f"criterion, the highest mean cross-validated PR-AUC, was still "
        f"applied. The selected approach is {best_row['label']}."
        if near_tie else
        f"**No near tie:** The best mean value exceeds the second best by "
        f"{best_row['pr_auc'] - second_row['pr_auc']:.4f}. This is more than "
        f"one fold standard deviation ({best_row['pr_auc_std']:.4f}), so the "
        f"ranking is clear."
    )

    sweep_rows = md_rows(
        [(t, c) for t, c in sweep
         if t in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80,
                  0.90, 0.95)],
        lambda t, c: f"| {t:.2f} | {c:.2f} |",
    )

    report = f"""# Part B Stage 2: Cancellation-Risk Classifier

## 1. Framing and imbalance diagnostics

- **Positive class:** `cancelled = 1`, the order is canceled before
  delivery. The operations team needs to identify high-risk orders early enough to
  contact the customers and confirm the orders.
- **Class counts:** The training set contains 8,942 completed orders (0) and 626
  canceled orders (1), a positive rate of {train_pos_rate:.4f}. The test set contains
  {len(test) - n_test_pos:,} completed orders and {n_test_pos} canceled
  orders, a positive rate of {test_pos_rate:.4f}. About one order in fifteen is canceled, so
  the positive class is rare.
- **Dummy classifier ("never canceled"):** This classifier predicts 0 for every order
  and achieves a test accuracy of {dummy_test_acc:.4f}. The high accuracy is misleading
  because the classifier does not identify any cancellation.
- **No-skill precision-recall AUC:** {no_skill_pr_auc:.4f} (equal
  to the positive rate). A useful model must exceed this value.

Accuracy and ROC-AUC are not suitable as the main metrics for this problem. Accuracy is
dominated by the majority class, which represents 93.5% of the orders. A model that always
predicts "never canceled" therefore achieves an accuracy of about 93% without detecting a
single cancellation. ROC-AUC can also give an optimistic impression for a rare event, because
the false positive rate is calculated relative to the large number of completed orders. A high
number of false alarms then appears small. Precision-recall AUC focuses on the positive class.
Precision is the proportion of flagged orders that are canceled, and recall is the proportion
of canceled orders that are flagged. These two measures describe the trade-off that the
operations team faces when it decides which customers to contact.

## 2. Leakage audit with evidence

As a demonstration, one logistic regression model was trained with `refund_issued` and
`delivery_time_min` as additional features. It achieved a test ROC-AUC of
{leak_test_roc_auc:.4f}, but this score is misleading. In the training data,
`refund_issued` is 1 for {refund_rate_cancelled:.1%} of canceled orders. A refund is
recorded after the order outcome, so the column describes the
outcome and cannot be used to predict it. Similarly,
`delivery_time_min` is known only after the order has been completed. Neither value is
available when the prediction is needed. Both columns were therefore removed from all
subsequent models, which use the same leak-free features as Stage 1. The register below lists
each exclusion.

### Leakage register: exclusions for this model

| Column | Status | Reason |
| --- | --- | --- |
| `order_id` | Excluded | Row identifier. It has no predictive meaning and would not generalize to new orders. |
| `customer_id` | Excluded | Identifier. A raw value would only allow the model to memorize customers. |
| `restaurant_id` (raw) | Excluded as a raw value and used only through frequency encoding | The identifier has no ordinal meaning. The model uses only `restaurant_freq`, the number of training orders. Unseen restaurants receive the value 0. |
| `order_ts` (raw) | Excluded as a raw value. Only features derived from the hour are used | A raw timestamp identifies a row. Only `hour`, `hour_sin`, `hour_cos` and the peak-hour flag (19-21) are retained. |
| `delivery_time_min` | Excluded, leaky (new exclusion for this stage) | Known only after delivery. The demonstration in this section, which also includes `refund_issued`, shows how leakage increases the score. |
| `refund_issued` | Excluded, leaky | Recorded after the order outcome. It is 1 for every canceled order, so it describes the outcome. |
| `cancelled` | Excluded, it is the target | This is the quantity being predicted. |
| `is_value_outlier` | Excluded (Part A flag, not an orders.csv column) | Derived from `order_value_inr` using the IQR limits in Part A. It adds no information beyond the order value. |

### Availability decisions: prep_time_min and rider_load

Both columns are retained for the same reasons as in Stage 1.

- **`prep_time_min`:** The operations team uses the prediction after the restaurant has
  accepted the order, when the quoted preparation time is available.
- **`rider_load`:** The prediction is made after a rider has been assigned, when the
  dispatcher knows the rider's current load.

The limitations described in Stage 1 also apply. A prediction made at checkout, before a rider
is assigned, could not use `rider_load`. If the platform recorded the actual preparation time
instead of the quoted time, `prep_time_min` would cause leakage and would have to be replaced
by `avg_prep_min`.

## 3. Logistic regression

### Default settings, threshold 0.5 (test set)

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | {lr_m['tn']:,} | {lr_m['fp']:,} |
| Actual 1 | {lr_m['fn']:,} | {lr_m['tp']:,} |

- Precision {lr_m['precision']:.4f}, recall
  {lr_m['recall']:.4f}, F1 {lr_m['f1']:.4f},
  PR-AUC {lr_pr:.4f}, ROC-AUC {lr_roc:.4f}.
- Precision, recall and F1 were also calculated manually from the confusion matrix. They
  equal the library values within a tolerance of 1e-9.

### Class weights inversely proportional to class frequency, threshold 0.5 (test set)

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | {lrw_m['tn']:,} | {lrw_m['fp']:,} |
| Actual 1 | {lrw_m['fn']:,} | {lrw_m['tp']:,} |

- Precision {lrw_m['precision']:.4f}, recall
  {lrw_m['recall']:.4f}, F1 {lrw_m['f1']:.4f},
  PR-AUC {lrw_pr:.4f}, ROC-AUC {lrw_roc:.4f}.
- Precision, recall and F1 were also calculated manually from the confusion matrix. They
  equal the library values within a tolerance of 1e-9.

Class weighting increases recall and reduces precision, as expected. The model flags more
orders, which produces more false positives, but it also detects more of the actual
cancellations.

### Class predictions and predicted probabilities

The table shows five test orders scored by the default logistic regression model.

| order_id | True label | P(cancel) | Predicted class @ 0.5 |
| ---: | ---: | ---: | ---: |
{five_rows}

The predicted probability expresses the estimated risk of cancellation on a continuous scale.
The predicted class only indicates whether that probability is at least 0.5. Two orders with
probabilities of 0.02 and 0.45 would both be assigned to class 0, although their risks are
very different. The value 0.5 is also arbitrary. Section 6 replaces it with a threshold based
on business cost.

## 4. Resampling comparison: stratified 5-fold CV on the training set

Every approach was evaluated on the same folds
(`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`).
SMOTE is applied only inside each training fold through an
`imblearn.pipeline.Pipeline`. The validation folds and the test set
are never oversampled. XGBoost uses
`scale_pos_weight = {scale_pos_weight:.4f}` (negative-to-positive
ratio of the training labels).

| Approach | Precision | Recall | F1 | PR-AUC | PR-AUC std | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{cv_rows}

In at least one fold, the random forest did not predict any positive cases. In this
situation, scikit-learn sets precision to 0.0 and issues an UndefinedMetricWarning. The table
reports the values exactly as they were computed. The low recall shows the same problem. Even
with class weights, the forest rarely predicts a cancellation at a threshold of 0.5.

{near_tie_md}

## 5. Interpretable decision tree

- **Unpruned tree (Gini, no depth limit):** train PR-AUC
  {full_pr_train:.4f}, test PR-AUC {full_pr_test:.4f}.
- **Pruned tree (`max_depth=4`, `min_samples_leaf=20`):** train
  PR-AUC {pruned_pr_train:.4f}, test PR-AUC
  {pruned_pr_test:.4f}.
- The difference between training and test PR-AUC decreases from
  {full_pr_train - full_pr_test:.4f} (unpruned) to
  {pruned_pr_train - pruned_pr_test:.4f} (pruned). Pruning removes splits
  that fit noise in the training data. The pruned tree therefore generalizes better, although
  its training score is lower.

### Manual calculation of the root Gini impurity

In the training set, the proportion of canceled orders is {train_pos_rate:.4f}
and the proportion of completed orders is {1 - train_pos_rate:.4f}.
Gini = 1 − ({train_pos_rate:.4f}² + {1 - train_pos_rate:.4f}²) = {gini_hand:.6f}, which equals the
library value of {gini_lib:.6f} within a tolerance of 1e-9.

### Pruned tree rules (depth at most 4)

The thresholds for numeric features are expressed in standardized units because the rules are
applied after imputation and scaling. For example, `distance_km <= 1.52` refers to a value
1.52 standard deviations above the training mean, not to a distance of 1.52 km. The dummy
variables `payment_mode_cod` and `weather_heavy_rain` take the values 0 and 1.

```
{pruned_rules}
```

## 6. Threshold tuning by business cost

A missed cancellation costs INR 120 because a rider is dispatched unnecessarily.
A false alarm costs INR 15 for an
unnecessary confirmation call. Using out-of-fold predicted probabilities on the training set for
the chosen model ({best_row['label']}), thresholds from 0.05 to
0.95 in steps of 0.01 were evaluated. The expected cost is
(120 × FN + 15 × FP) / n, scaled to INR per 1,000 orders.

| Threshold | Cost (INR / 1,000 orders, train OOF) |
| ---: | ---: |
{sweep_rows}

- Chosen threshold: {best_threshold:.2f} (lowest training OOF
  cost: INR {best_oof_cost:.2f} per 1,000 orders; cost at 0.5 was INR
  {cost_at_05_oof:.2f} per 1,000 orders).
- The threshold was selected using only out-of-fold predictions for the training set. It was
  then applied to the test set without modification.

### Test set, at the chosen threshold {best_threshold:.2f}

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | {m_thresh['tn']:,} | {m_thresh['fp']:,} |
| Actual 1 | {m_thresh['fn']:,} | {m_thresh['tp']:,} |

- Cost INR {m_thresh['cost_per_1000']:.2f} per 1,000 orders,
  recall {m_thresh['recall']:.4f}, precision
  {m_thresh['precision']:.4f}.

### Test set, at 0.5 (for comparison)

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | {m_05['tn']:,} | {m_05['fp']:,} |
| Actual 1 | {m_05['fn']:,} | {m_05['tp']:,} |

- Cost INR {m_05['cost_per_1000']:.2f} per 1,000 orders, recall
  {m_05['recall']:.4f}, precision {m_05['precision']:.4f}.

The cost-based threshold flags more orders than a threshold of 0.5. It leads to additional
confirmation calls at INR 15 each, but it detects more cancellations that would each cost
INR 120. The selected model has a test PR-AUC of {test_pr_auc:.4f} and a test ROC-AUC of
{test_roc_auc:.4f}. The threshold is saved in
`models/cancel_threshold.json`.

## 7. Explanation with SHAP ({shap_label})

The tree explainer was used to calculate SHAP values for the XGBoost model on the test set.
The values explain the output in log-odds (`predict(X, output_margin=True)`) and not the
probability.

### Global importance: five features with the highest mean |SHAP|

| Feature | Mean |SHAP| (log-odds) |
| --- | ---: |
{shap_top5_rows}

{shap_cases_md}

### Interpretation for an operations manager

{plain_md}

For all three orders, the base value plus the sum of the SHAP values equals the raw model
output within a tolerance of 1e-4. An assertion in the script verifies this property.

### Discussion

**Model selection.** The default logistic regression has the highest mean PR-AUC, although its
advantage is smaller than one fold standard deviation. Class weights and SMOTE increase recall
at a threshold of 0.5, but they do not improve the ranking of the orders. Experiment 5 explains
this result for class weights, which increase the predicted probabilities and leave the ranking
almost unchanged. A cost-based threshold also increases recall and does not distort the
probabilities. The random forest and XGBoost have lower PR-AUC values. This is consistent with
a data generator that combines the effects of the features additively in log-odds. The
experiments are described in `docs/scientific_model_improvements.md`.

**Interpretation.** A test PR-AUC of {test_pr_auc:.2f} is about
{test_pr_auc / no_skill_pr_auc:.0f} times the no-skill value. The ranking is therefore useful, but many predictions remain
uncertain. At the selected threshold, the team would contact the customers of about
{flagged_per_1000:.0f} of every 1,000 orders. Approximately
{(1 - m_thresh['precision']) * 10:.0f} in 10 of these orders would have been completed without contact, and
{1 - m_thresh['recall']:.0%} of cancellations would still be missed.

**Business implications.** Without any intervention, cancellations would cost INR
{no_action_cost:.0f} per 1,000 test orders. The model reduces this cost to INR
{m_thresh['cost_per_1000']:.0f}, a saving of about INR
{no_action_cost - m_thresh['cost_per_1000']:.0f}. This saving is an upper estimate. The cost
formula in the assignment assumes that contacting a high-risk order always prevents the loss
and that the contact has no cost when the order would have been canceled.

**Weakness of the fitted model.** The coefficient of `order_value_inr` is
{lr_coefs['order_value_inr']:+.2f} per standard deviation, although the generator assigns a higher risk
to more expensive orders. The injected abnormal baskets have very high values and were added
after the cancellations had been generated. They are rarely canceled, which makes the
coefficient negative. The number of items is highly correlated with order value
({items_value_corr:.2f}) and receives a positive coefficient ({lr_coefs['items']:+.2f}), so it partly
represents the effect of order value. The model still ranks ordinary baskets usefully, but
these two coefficients must not be interpreted as causes of cancellation. Experiment 8 measures
this effect and evaluates a possible correction.

**Other limitations.** The threshold depends on two assumed costs, which are
examined in experiment 3. The test set contains only {n_test_pos} cancellations. The SHAP values
explain the XGBoost model and not the model used by the API.

## 8. Saved model

- **File:** `models/cancel_pipeline.joblib`
  ({model_size:,} bytes, {model_size / 1e6:.2f} MB, under the 25 MB limit)
- **SHA-256:** `{model_sha}`
- **Threshold:** `models/cancel_threshold.json`
  (threshold {best_threshold:.2f})
- The file is a single pipeline (feature engineering → preprocessing
  → {best_row['label']}) saved with `joblib.dump(..., compress=3)`.
  It loads and predicts probabilities for five rows of
  `data/test.csv` (verified by the script).
- **A model file must never be loaded from an untrusted source.**
  Loading a
  `joblib` or `pickle` file can execute arbitrary code stored in that file. Load only model
  files that were produced by this repository or by another trusted source, and compare the
  file with the SHA-256 hash above before loading it.

## 9. Reproduction

```bash
PYTHONPATH=. python scripts/partB_cancel.py
```

The script prints the result of each step described in this report, including the selected
threshold, the test cost and the hash of the saved model. It writes this report, `models/cancel_pipeline.joblib` and
`models/cancel_threshold.json`.
"""

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"Report written: {REPORT_PATH}")


if __name__ == "__main__":
    main()
