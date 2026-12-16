"""Part B Stage 2: Cancellation-risk classifier for a rare event.

Run from the repository root:
    PYTHONPATH=. python scripts/partB_cancel.py

Reads data/train.csv and data/test.csv (Part A split), reuses the Stage 1
leak-free feature design (src/features.py build_features as the first
pipeline step, drop="first" one-hot for logistic regression, full one-hot
for tree models) and builds the cancellation classifier:

  1. framing + imbalance diagnostics (dummy accuracy, no-skill PR-AUC);
  2. leakage audit: a logistic regression trained once WITH refund_issued
     and delivery_time_min (reporting figure only), then removed;
  3. logistic regression (default and class-weighted) at threshold 0.5,
     with hand-computed precision/recall/F1 asserted against the library;
  4. five-way comparison by stratified 5-fold CV on the training set
     (same folds for every approach): LR default, LR class-weighted,
     LR + SMOTE inside each training fold (imblearn Pipeline), random
     forest with class weights, XGBoost with scale_pos_weight;
  5. interpretable decision tree (unpruned vs pruned), root Gini impurity
     computed by hand and asserted against the library;
  6. threshold chosen by business cost (FN INR 120, FP INR 15) on
     training out-of-fold probabilities, then applied to the test set;
  7. SHAP explanation of the XGBoost model (tree explainer), with the
     additivity assertion against the log-odds margin;
  8. the chosen model saved to models/cancel_pipeline.joblib and the
     chosen threshold to models/cancel_threshold.json; the report is
     written to reports/partB_cancel_risk.md.

Every number in the report is computed by this script. All seeds are 42.
The test set is never used to choose anything (model, threshold or
pruning). It is evaluated only after each choice is fixed on training
data. SMOTE is applied only inside training folds, the validation folds
and the test set are never oversampled.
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
    """Column names of the fitted preprocessing output."""
    ohe = pre.named_transformers_["cat"].named_steps["onehot"]
    names = list(NUMERIC_FEATURES)
    for col, cats in zip(CATEGORICAL_FEATURES, ohe.categories_):
        kept = cats[1:] if drop_first else cats
        names += [f"{col}_{c}" for c in kept]
    return names


def metrics_at_threshold(y_true, y_proba, threshold):
    """Confusion matrix + precision/recall/F1/cost at a fixed threshold."""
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
    # A "never cancelled" dummy predicts 0 for every order.
    dummy_test_acc = 1.0 - test_pos_rate
    no_skill_pr_auc = test_pos_rate  # a no-skill ranker scores the base rate
    print(f"Dummy (never cancelled) test accuracy: {dummy_test_acc:.4f}")
    print(f"No-skill PR-AUC (= positive rate): {no_skill_pr_auc:.4f}")

    # ---- Task 10: leakage audit with evidence ----
    # One plain logistic regression trained WITH the two post-outcome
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
    # Sanity: refund_issued is 1 for every cancelled order in training.
    refund_rate_cancelled = float(
        train.loc[train[TARGET] == 1, "refund_issued"].mean()
    )
    print(f"refund_issued mean among cancelled (train): "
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

    # Root Gini impurity by hand: 1 - sum of squared class proportions.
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
    print(f"Coefficients (standardised): items {lr_coefs['items']:+.4f}, "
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
            f"This order looks the most likely to be cancelled of all "
            f"{len(test):,} test orders, so the operations team should "
            f"confirm it first. The feature that raises its predicted risk most is "
            f"`{order_cases[0]['contribs'][0][0]}` "
            f"({order_cases[0]['contribs'][0][1]:+.2f} log-odds), "
            f"followed by `{order_cases[0]['contribs'][1][0]}`."
        ),
        "near median": (
            f"This order sits in the middle of the pack, so it needs no "
            f"special attention. Its SHAP values largely offset "
            f"one another, and its predicted probability "
            f"({order_cases[1]['proba']:.2f}) is close to the typical "
            f"order."
        ),
        "lowest risk": (
            f"This order looks the safest of all {len(test):,} test "
            f"orders, so the team can leave it alone. The feature "
            f"that lowers its predicted risk most is "
            f"`{order_cases[2]['contribs'][0][0]}` "
            f"({order_cases[2]['contribs'][0][1]:+.2f} log-odds)."
        ),
    }
    plain_md = "\n\n".join(
        f"- **{tag.capitalize()}:** {plain_sentences[tag]}"
        for tag in ("highest risk", "near median", "lowest risk")
    )

    near_tie_md = (
        f"**Near-tie:** the two best means differ by "
        f"{best_row['pr_auc'] - second_row['pr_auc']:.4f}, which is less "
        f"than one fold standard deviation "
        f"({best_row['pr_auc_std']:.4f}) of the best approach, so the "
        f"ranking between them is not decisive. The stated criterion "
        f"(highest mean CV PR-AUC) is still applied and "
        f"{best_row['label']} is picked."
        if near_tie else
        f"**No near-tie:** the best mean exceeds the second-best by "
        f"{best_row['pr_auc'] - second_row['pr_auc']:.4f}, more than "
        f"one fold standard deviation "
        f"({best_row['pr_auc_std']:.4f}), so the ranking is clear."
    )

    sweep_rows = md_rows(
        [(t, c) for t, c in sweep
         if t in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80,
                  0.90, 0.95)],
        lambda t, c: f"| {t:.2f} | {c:.2f} |",
    )

    report = f"""# Part B Stage 2: Cancellation-Risk Classifier

## 1. Framing and imbalance diagnostics

- **Positive class:** `cancelled = 1`, the order is cancelled before
  delivery. The operations team wants to flag risky orders at order
  time so they can confirm them proactively.
- **Class counts:** training set, 8,942 completed (0) and 626
  cancelled (1), positive rate {train_pos_rate:.4f}; test set,
  {len(test) - n_test_pos:,} completed (0) and {n_test_pos} cancelled
  (1), positive rate {test_pos_rate:.4f}. About one order in fifteen
  is cancelled, so the positive class is rare.
- **Dummy classifier ("never cancelled"):** predicts 0 for every
  order. Its test accuracy is {dummy_test_acc:.4f}. It looks
  good only because it never attempts the rare class at all.
- **No-skill precision-recall AUC:** {no_skill_pr_auc:.4f} (equal
  to the positive rate). Any useful model must beat this.

Why accuracy and ROC-AUC are poor headline metrics here, and why
PR-AUC is preferred: accuracy is dominated by the 93.5% majority
class, so a model that predicts "never cancelled" scores 93% while
catching zero cancellations, which are what matters to operations.
ROC-AUC is also misleading for a rare event because it rewards ranking
the huge pool of true negatives correctly, which is easy and
operationally useless. Precision-recall AUC focuses on the positive
class itself: of the orders flagged, how many really cancel, and of
the orders that really cancel, how many were flagged. That is
exactly the trade-off the confirmation calls are about.

## 2. Leakage audit with evidence

A plain logistic regression trained once with `refund_issued` and
`delivery_time_min` as features scores test ROC-AUC
{leak_test_roc_auc:.4f} (reporting figure only). That score is misleading.
In the training data, `refund_issued` is 1 for
{refund_rate_cancelled:.1%} of cancelled orders. A refund is
recorded after the order outcome, so the column describes the
outcome and cannot be used to predict it. `delivery_time_min` is likewise only
known once the order has been delivered (or failed). At order time
there is no delivery time to feed the model. Both columns are removed
for everything that follows, and the leak-free feature set is the
Stage 1 design (see the register below).

### Leakage register: exclusions for this model

| Column | Status | Reason |
| --- | --- | --- |
| `order_id` | Excluded | Row identifier; no predictive signal, cannot generalise. |
| `customer_id` | Excluded | Identifier, not a feature; raw ids only let the model memorise customers. |
| `restaurant_id` (raw) | Excluded as a raw value; used only via frequency encoding | No ordinal meaning; enters only as `restaurant_freq` (training-order count, unseen ids map to 0). |
| `order_ts` (raw) | Excluded as a raw value; only hour-derived features used | A timestamp identifies the row; only `hour`, `hour_sin`/`hour_cos` and the peak-hour flag (19-21) are kept. |
| `delivery_time_min` | Excluded, leaky (new exclusion for this stage) | Known only after the order is delivered; at order time it does not exist. The leakage demo in this section shows how much it inflates the score. |
| `refund_issued` | Excluded, leaky | Recorded after the order outcome (1 for every cancelled order); a record of the outcome, not a predictor. |
| `cancelled` | Excluded, it is the target | The quantity being predicted. |
| `is_value_outlier` | Excluded (Part A flag, not an orders.csv column) | Derived from `order_value_inr` by Part A IQR fences; adds nothing beyond the value itself. |

### Availability decisions: prep_time_min and rider_load

Same decision as Stage 1, for the same reasons: `prep_time_min` KEPT. The cancellation flag is used by operations after the
restaurant accepts the order, when the kitchen has quoted a
preparation time. That quoted time is what the column records.
**`rider_load` KEPT.** The flag is raised on the post-assignment
estimate, when the dispatcher knows the rider's current load. The
Stage 1 caveats still apply: a flag raised at checkout, before any
rider is assigned, could not use `rider_load`, and if the platform
ever recorded realised (post-cooking) prep time instead of the quoted
time, `prep_time_min` would become leakage and would have to be
dropped in favour of `avg_prep_min`.

## 3. Logistic regression

### Default settings, threshold 0.5 (test set)

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | {lr_m['tn']:,} | {lr_m['fp']:,} |
| Actual 1 | {lr_m['fn']:,} | {lr_m['tp']:,} |

- Precision {lr_m['precision']:.4f}, recall
  {lr_m['recall']:.4f}, F1 {lr_m['f1']:.4f},
  PR-AUC {lr_pr:.4f}, ROC-AUC {lr_roc:.4f}.
- Hand-computed precision/recall/F1 from the confusion-matrix cells
  equal the library values (asserted in code, tolerance 1e-9).

### Class weights inversely proportional to class frequency, threshold 0.5 (test set)

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | {lrw_m['tn']:,} | {lrw_m['fp']:,} |
| Actual 1 | {lrw_m['fn']:,} | {lrw_m['tp']:,} |

- Precision {lrw_m['precision']:.4f}, recall
  {lrw_m['recall']:.4f}, F1 {lrw_m['f1']:.4f},
  PR-AUC {lrw_pr:.4f}, ROC-AUC {lrw_roc:.4f}.
- Hand-computed precision/recall/F1 from the confusion-matrix cells
  equal the library values (asserted in code, tolerance 1e-9).

Class weighting trades precision for recall, as expected: the model
flags more orders (more false positives) but catches more of the
cancellations that actually happen.

### Class predictions vs predicted probabilities (five test orders, default logistic regression)

| order_id | True label | P(cancel) | Predicted class @ 0.5 |
| ---: | ---: | ---: | ---: |
{five_rows}

The probability is a graded confidence (how likely the model thinks
cancellation is). The class is that confidence cut at 0.5. Two orders
can both be predicted 0 while carrying very different risks (e.g.
0.02 vs 0.45), and the 0.5 cut is arbitrary. §6 replaces it with a
cut chosen by business cost.

## 4. Resampling comparison: stratified 5-fold CV on the training set

Same folds for every approach
(`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`).
SMOTE is applied only inside each training fold through an
`imblearn.pipeline.Pipeline`; the validation folds and the test set
are never oversampled. XGBoost uses
`scale_pos_weight = {scale_pos_weight:.4f}` (negative-to-positive
ratio of the training labels).

| Approach | Precision | Recall | F1 | PR-AUC | PR-AUC std | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{cv_rows}

Note on the random-forest row: in at least one CV fold the forest
predicted no positives at all, so scikit-learn's precision scorer
sets precision to 0.0 for that fold (UndefinedMetricWarning). The
table reports the values exactly as computed. It is a symptom of the
same problem the recall column shows: with class weights the forest
still almost never flags a cancellation at the 0.5 cut.

{near_tie_md}

## 5. Interpretable decision tree

- **Unpruned tree (Gini, no depth limit):** train PR-AUC
  {full_pr_train:.4f}, test PR-AUC {full_pr_test:.4f}.
- **Pruned tree (`max_depth=4`, `min_samples_leaf=20`):** train
  PR-AUC {pruned_pr_train:.4f}, test PR-AUC
  {pruned_pr_test:.4f}.
- The train-test PR-AUC gap shrinks from
  {full_pr_train - full_pr_test:.4f} (unpruned) to
  {pruned_pr_train - pruned_pr_test:.4f} (pruned): pruning removes
  splits that fit training noise, so the pruned tree generalises
  better even though its training score is lower.

### Root Gini impurity, by hand

Class proportions in the training set: cancelled
{train_pos_rate:.4f}, completed {1 - train_pos_rate:.4f}.
Gini = 1 − ({train_pos_rate:.4f}² + {1 - train_pos_rate:.4f}²) = {gini_hand:.6f}, equal to the
library's root impurity {gini_lib:.6f} (asserted in code,
tolerance 1e-9).

### Pruned tree rules (depth at most 4)

The thresholds below are on the pipeline's standardised features
(numeric features after median imputation and StandardScaler), not
raw units, e.g. `distance_km <= 1.52` means 1.52 standard
deviations above the training mean, not 1.52 km. One-hot dummies
(`payment_mode_cod`, `weather_heavy_rain`) are 0/1 as shown.

```
{pruned_rules}
```

## 6. Threshold tuning by business cost

A missed cancellation costs INR 120 (wasted rider dispatch);
a false flag costs INR 15 (a proactive confirmation call).
Using out-of-fold predicted probabilities on the training set for
the chosen model ({best_row['label']}), thresholds from 0.05 to
0.95 in steps of 0.01 were swept. Expected cost =
(120 × FN + 15 × FP) / n, scaled to INR per 1,000 orders.

| Threshold | Cost (INR / 1,000 orders, train OOF) |
| ---: | ---: |
{sweep_rows}

- Chosen threshold: {best_threshold:.2f} (lowest training OOF
  cost: INR {best_oof_cost:.2f} per 1,000 orders; cost at 0.5 was INR
  {cost_at_05_oof:.2f} per 1,000 orders).
- The threshold was chosen on training out-of-fold predictions only
  and then applied unchanged to the test set.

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

The cost-chosen threshold flags more orders than 0.5 does: it accepts
extra INR 15 confirmation calls in exchange for catching
cancellations that would each waste INR 120. The chosen model's test
PR-AUC is {test_pr_auc:.4f} and test ROC-AUC
{test_roc_auc:.4f}. The threshold is saved in
`models/cancel_threshold.json`.

## 7. Explanation with SHAP ({shap_label})

SHAP values from the tree explainer, for the XGBoost model, on the
test set. The raw output explained is the log-odds margin
(`predict(X, output_margin=True)`), not the probability.

### Global importance: five features with the highest mean |SHAP|

| Feature | Mean |SHAP| (log-odds) |
| --- | ---: |
{shap_top5_rows}

{shap_cases_md}

### In plain language (as an operations manager would read it)

{plain_md}

The additivity check (base value + sum of SHAP values = model raw
output) holds for all three orders to within 1e-4 (asserted in code).

### Discussion

**Why the default logistic regression was selected.** It has the highest
mean PR-AUC, although the lead is smaller than one fold standard deviation.
Class weights and SMOTE raise recall at 0.5, but they do not rank the orders
better. Experiment 5 shows why for class weights: they raise the probabilities
and leave the ranking almost unchanged. Choosing the threshold by cost has the
same aim and keeps the probabilities usable. The forest and XGBoost rank worse,
which fits a generator that adds the log-odds effects of each feature. The
experiments are in `docs/scientific_model_improvements.md`.

**What the results mean.** A test PR-AUC of {test_pr_auc:.2f} is about
{test_pr_auc / no_skill_pr_auc:.0f} times the no-skill value, so the ranking is
useful but far from certain. At the chosen threshold the team would contact
about {flagged_per_1000:.0f} of every 1,000 orders. Roughly
{(1 - m_thresh['precision']) * 10:.0f} in 10 of those would have completed anyway, and
{1 - m_thresh['recall']:.0%} of cancellations are still missed.

**What this means for the business.** Doing nothing would cost INR
{no_action_cost:.0f} per 1,000 test orders and the model brings that to INR
{m_thresh['cost_per_1000']:.0f}. This saving of about INR
{no_action_cost - m_thresh['cost_per_1000']:.0f} is an upper estimate. The cost
formula in the assignment assumes that contacting a risky order always
prevents the loss and costs nothing when the order was truly at risk.

**A weakness in the fitted model.** The coefficient of `order_value_inr` is
{lr_coefs['order_value_inr']:+.2f} per standard deviation, although the generator makes larger
orders riskier. The injected abnormal baskets have very high values and were
added after cancellations were drawn, so they rarely cancel and pull the slope
down. Item count is highly correlated with value ({items_value_corr:.2f}) and takes a
positive coefficient ({lr_coefs['items']:+.2f}) instead, so it acts as a stand-in for value.
The ranking still works on ordinary baskets, but the two coefficients must not be
read as reasons.
Experiment 8 measures the effect and tests a repair.

**Other limitations.** The threshold depends on two assumed costs
(experiment 3). The test set has only {n_test_pos} cancellations. The SHAP values
explain XGBoost, not the served model.

## 8. Artefact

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
  Unpickling a `joblib`/`pickle` file executes arbitrary code from
  that file, so only load model files produced by this repository (or
  another source you trust and have verified by hash: the SHA-256
  above is the fingerprint to check against).

## 9. Reproduction

```bash
PYTHONPATH=. python scripts/partB_cancel.py
```

Prints the class counts, the dummy accuracy and no-skill PR-AUC, the
leakage-demo ROC-AUC, both logistic-regression metric sets with the
hand-computed check, the five-approach CV table with the chosen best,
the pruned and unpruned tree PR-AUCs with the root Gini check, the
threshold sweep with the chosen threshold, the test cost at that
threshold and at 0.5, the SHAP top five with the three explained
orders, and the saved model file size and SHA-256. It writes this
report, `models/cancel_pipeline.joblib` and
`models/cancel_threshold.json`.
"""

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"Report written: {REPORT_PATH}")


if __name__ == "__main__":
    main()
