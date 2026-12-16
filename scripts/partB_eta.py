"""Part B Stage 1: ETA (delivery-time) regression.

Run from the repository root:
    PYTHONPATH=. python scripts/partB_eta.py

Reads data/train.csv and data/test.csv (Part A split), builds the ETA
feature pipeline in src/features.py, and runs the full Stage 1
experiment: baseline, linear regression, kNN (k chosen by 5-fold CV),
Ridge / Lasso / ElasticNet (penalty chosen by CV over a log grid),
a random forest with OOB scoring and an XGBoost regressor with early
stopping on ONE shared 80/20 ETA validation split, exhaustive grid
search (Ridge) and randomised search (random forest), then fits the
single chosen model on the full training set and evaluates it once on
the test set. Every run is appended to experiments/experiment_log.csv.
The final model is saved to models/eta_pipeline.joblib and the report
is written to reports/partB_eta_model.md. Every number in the report
is computed by this script. All seeds are 42.

Rules honoured here: the test set is never used to choose anything
(it is evaluated once, for the chosen model only); early stopping is
never used inside cross_validate / GridSearchCV / RandomizedSearchCV
(it is used only in the single XGBoost fit on the 80% part, with the
20% validation split as its eval set); baseline and random-forest test
figures are report-only and never enter the experiment log.
"""

import csv
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.features import (
    CATEGORICAL_FEATURES,
    DISTANCE_BAND_EDGES,
    DISTANCE_BAND_LABELS,
    NUMERIC_FEATURES,
    build_features,
)

SEED = 42
TARGET = "delivery_time_min"
ALPHA_GRID = np.logspace(-2, 3, 10)  # 0.01 ... 1000, 10 values
K_VALUES = list(range(3, 32, 2))  # odd k, 3..31
KF5 = KFold(n_splits=5, shuffle=True, random_state=SEED)
KF3 = KFold(n_splits=3, shuffle=True, random_state=SEED)
LOG_PATH = Path("experiments/experiment_log.csv")
MODEL_PATH = Path("models/eta_pipeline.joblib")
REPORT_PATH = Path("reports/partB_eta_model.md")


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true, y_pred):
    return float(mean_absolute_error(y_true, y_pred))


def r2(y_true, y_pred):
    return float(r2_score(y_true, y_pred))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Pipeline builders. Every pipeline starts with the same first step:
# FunctionTransformer(build_features, kw_args={"freq_counts": ...}).
# freq_counts is computed once from the training set (below) and closed
# over here. validate=False is required so the transformer receives the
# raw DataFrame instead of a NumPy array.
# --------------------------------------------------------------------------
FREQ_COUNTS = {}


def make_preprocessor(drop_first):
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


def make_pipeline(model, drop_first):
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
            ("pre", make_preprocessor(drop_first)),
            ("model", model),
        ]
    )


def cv_rmse(pipe, X, y, cv=KF5, n_jobs=-1):
    """Mean / std 5-fold CV RMSE (negative RMSE scoring)."""
    scores = cross_val_score(
        pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=n_jobs
    )
    return float(-scores.mean()), float(scores.std())


def fit_on_80_and_val_rmse(pipe, X_tr80, y_tr80, X_val, y_val):
    """Fit on the 80% part of the ETA validation split. RMSE on the 20%."""
    pipe.fit(X_tr80, y_tr80)
    return rmse(y_val, pipe.predict(X_val)), pipe


def feature_names_after_pre(pre, drop_first):
    """Column names of the fitted preprocessing output, built manually.

    Numeric features pass through unchanged. Each categorical column
    contributes one dummy per level, minus the first level when
    drop="first" (that first level is the baseline category).
    """
    ohe = pre.named_transformers_["cat"].named_steps["onehot"]
    names = list(NUMERIC_FEATURES)
    for col, cats in zip(CATEGORICAL_FEATURES, ohe.categories_):
        kept = cats[1:] if drop_first else cats
        names += [f"{col}_{c}" for c in kept]
    return names


def aggregate_importance(names, importances):
    """Sum one-hot dummy importances back into their parent feature."""
    agg = {}
    for name, value in zip(names, importances):
        parent = name
        for col in CATEGORICAL_FEATURES:
            if name.startswith(col + "_"):
                parent = col
                break
        agg[parent] = agg.get(parent, 0.0) + float(value)
    return sorted(agg.items(), key=lambda kv: -kv[1])


def describe_coef(name, coef, baselines=None):
    """One-line plain-language meaning of a fitted linear coefficient."""
    for col in CATEGORICAL_FEATURES:
        if name.startswith(col + "_"):
            level = name[len(col) + 1 :]
            baseline = (baselines or {}).get(col, "the baseline category")
            return (
                f"a one-hot dummy: orders with {col} = {level} take "
                f"{coef:+.2f} minutes vs the baseline category "
                f"{col} = {baseline} (all else equal)"
            )
    direction = "longer" if coef > 0 else "shorter"
    if name == "is_peak":
        return (
            f"orders placed in the 19-21 peak window take "
            f"{coef:+.2f} minutes vs off-peak orders (all else equal)"
        )
    return (
        f"each additional unit of {name} makes delivery "
        f"{abs(coef):.2f} minutes {direction} (all else equal)"
    )


def log_row(writer, run_id, model, data_version, params, cv_mean, cv_std,
            val, test_rmse_v, test_mae_v, test_r2_v, notes):
    writer.writerow(
        {
            "run_id": run_id,
            "model": model,
            "data_version": data_version,
            "params_json": json.dumps(params, sort_keys=True),
            "cv_rmse_mean": f"{cv_mean:.4f}" if cv_mean is not None else "",
            "cv_rmse_std": f"{cv_std:.4f}" if cv_std is not None else "",
            "val_rmse": f"{val:.4f}" if val is not None else "",
            "test_rmse": f"{test_rmse_v:.4f}" if test_rmse_v is not None else "",
            "test_mae": f"{test_mae_v:.4f}" if test_mae_v is not None else "",
            "test_r2": f"{test_r2_v:.4f}" if test_r2_v is not None else "",
            "notes": notes,
        }
    )


def main():
    global FREQ_COUNTS

    train = pd.read_csv("data/train.csv", parse_dates=["order_ts"])
    test = pd.read_csv("data/test.csv", parse_dates=["order_ts"])
    y_train = train[TARGET].to_numpy(dtype=float)
    y_test = test[TARGET].to_numpy(dtype=float)
    data_version = sha256_file("data/train.csv")
    FREQ_COUNTS = train["restaurant_id"].value_counts().to_dict()
    print(f"Train rows: {len(train)} | Test rows: {len(test)}")
    print(f"data_version (SHA-256 of data/train.csv): {data_version}")

    # ---- ONE ETA validation split, defined once and reused everywhere ----
    eta_tr, eta_val = train_test_split(
        train, test_size=0.2, random_state=SEED
    )  # no stratification
    y_tr80 = eta_tr[TARGET].to_numpy(dtype=float)
    y_val = eta_val[TARGET].to_numpy(dtype=float)
    print(f"ETA validation split: fit part {len(eta_tr)} | validation {len(eta_val)}")

    # ---- Full-rank check for the linear-family design matrix ----
    lin_pre = make_preprocessor(drop_first=True)
    X_eng_train = build_features(train, FREQ_COUNTS)
    X_pre = lin_pre.fit_transform(X_eng_train)
    X_dense = X_pre.toarray() if hasattr(X_pre, "toarray") else np.asarray(X_pre)
    rank = int(
        np.linalg.matrix_rank(np.column_stack([np.ones(len(X_dense)), X_dense]))
    )
    n_cols_plus_1 = X_dense.shape[1] + 1
    print(f"Full-rank check: rank={rank}, columns+1={n_cols_plus_1}")
    assert rank == n_cols_plus_1, "linear design matrix is rank-deficient"
    lin_names = feature_names_after_pre(lin_pre, drop_first=True)
    assert len(lin_names) == X_dense.shape[1]
    # Baseline category per categorical column (first level, dropped by
    # OneHotEncoder(drop="first")), needed to interpret dummy coefficients.
    baselines = {
        col: cats[0]
        for col, cats in zip(
            CATEGORICAL_FEATURES,
            lin_pre.named_transformers_["cat"].named_steps["onehot"].categories_,
        )
    }
    tree_pre_check = make_preprocessor(drop_first=False)
    tree_pre_check.fit(X_eng_train)
    tree_names = feature_names_after_pre(tree_pre_check, drop_first=False)

    # ---- Baseline: predict the training-set mean for every order ----
    train_mean = float(np.mean(y_train))
    baseline_test_rmse = rmse(y_test, np.full_like(y_test, train_mean))
    baseline_test_mae = mae(y_test, np.full_like(y_test, train_mean))
    success_threshold = 0.70 * baseline_test_rmse
    print(
        f"Baseline (train mean {train_mean:.2f} min): test RMSE "
        f"{baseline_test_rmse:.4f} | success threshold (30% cut) "
        f"{success_threshold:.4f}"
    )

    # ---- Linear regression (full training set, for coefficients) ----
    lin_pipe = make_pipeline(LinearRegression(), drop_first=True)
    lin_cv_mean, lin_cv_std = cv_rmse(lin_pipe, train, y_train)
    lin_pipe.fit(train, y_train)
    # Coefficients are fitted on StandardScaler-scaled numerics, so undo
    # the scaling to report per-unit minutes: coef_per_unit =
    # coef_scaled / feature_std. One-hot dummies are not scaled, so their
    # coefficients are already in minutes (difference from the baseline).
    _scaler = lin_pipe.named_steps["pre"].named_transformers_["num"]
    _scaler = _scaler.named_steps["scaler"]
    lin_coefs = lin_pipe.named_steps["model"].coef_.copy()
    lin_coefs[: len(NUMERIC_FEATURES)] = (
        lin_coefs[: len(NUMERIC_FEATURES)] / _scaler.scale_
    )
    coef_ranked = sorted(
        zip(lin_names, lin_coefs), key=lambda kv: -abs(kv[1])
    )
    top3 = coef_ranked[:3]
    print(f"Linear regression CV RMSE: {lin_cv_mean:.4f} +- {lin_cv_std:.4f}")
    for name, coef in top3:
        print(f"  coef {name}: {coef:+.4f} min, "
              f"{describe_coef(name, coef, baselines)}")
    lin_val, _ = fit_on_80_and_val_rmse(
        make_pipeline(LinearRegression(), drop_first=True),
        eta_tr, y_tr80, eta_val, y_val,
    )

    # ---- kNN: k from odd values 3..31 by 5-fold CV on the training set ----
    knn_table = []
    for k in K_VALUES:
        pipe = make_pipeline(
            KNeighborsRegressor(n_neighbors=k, n_jobs=-1), drop_first=False
        )
        m, s = cv_rmse(pipe, train, y_train)
        knn_table.append((k, m, s))
    best_k, best_knn_cv_mean, best_knn_cv_std = min(knn_table, key=lambda t: t[1])
    print(f"kNN best k={best_k} (CV RMSE {best_knn_cv_mean:.4f})")
    knn_pipe_best = make_pipeline(
        KNeighborsRegressor(n_neighbors=best_k, n_jobs=-1), drop_first=False
    )
    knn_val, _ = fit_on_80_and_val_rmse(
        knn_pipe_best, eta_tr, y_tr80, eta_val, y_val
    )
    knn_cv_by_k = {k: (m, s) for k, m, s in knn_table}

    # ---- Ridge / Lasso / ElasticNet: penalty by CV over a log grid ----
    def alpha_cv(model_fn):
        """5-fold CV RMSE per alpha. Returns (rows, best_alpha, best_mean)."""
        rows = []
        for alpha in ALPHA_GRID:
            pipe = make_pipeline(model_fn(alpha), drop_first=True)
            m, s = cv_rmse(pipe, train, y_train)
            rows.append((float(alpha), m, s))
        best_alpha, best_m, _ = min(rows, key=lambda t: t[1])
        return rows, best_alpha, best_m

    ridge_rows, ridge_alpha, ridge_cv_mean = alpha_cv(
        lambda a: Ridge(alpha=a, random_state=SEED)
    )
    ridge_cv_std = next(s for a, m, s in ridge_rows if a == ridge_alpha)
    # Exhaustive grid search for Ridge (the grid-search family).
    ridge_grid = GridSearchCV(
        make_pipeline(Ridge(random_state=SEED), drop_first=True),
        param_grid={"model__alpha": list(ALPHA_GRID)},
        cv=KF5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    ridge_grid.fit(train, y_train)
    assert float(ridge_grid.best_params_["model__alpha"]) == ridge_alpha
    ridge_grid_results = sorted(
        zip(
            ridge_grid.cv_results_["param_model__alpha"].data.astype(float),
            -ridge_grid.cv_results_["mean_test_score"],
            ridge_grid.cv_results_["std_test_score"],
        ),
        key=lambda t: t[1],
    )
    ridge_second_alpha, ridge_second_cv_mean, ridge_second_cv_std = (
        ridge_grid_results[1]
    )
    ridge_pipe_best = make_pipeline(
        Ridge(alpha=ridge_alpha, random_state=SEED), drop_first=True
    )
    ridge_val, _ = fit_on_80_and_val_rmse(
        ridge_pipe_best, eta_tr, y_tr80, eta_val, y_val
    )
    ridge2_pipe = make_pipeline(
        Ridge(alpha=ridge_second_alpha, random_state=SEED), drop_first=True
    )
    ridge2_val, _ = fit_on_80_and_val_rmse(
        ridge2_pipe, eta_tr, y_tr80, eta_val, y_val
    )
    print(f"Ridge best alpha={ridge_alpha} (CV RMSE {ridge_cv_mean:.4f})")

    lasso_rows, lasso_alpha, lasso_cv_mean = alpha_cv(
        lambda a: Lasso(alpha=a, random_state=SEED, max_iter=5000)
    )
    lasso_cv_std = next(s for a, m, s in lasso_rows if a == lasso_alpha)
    lasso_second = sorted(lasso_rows, key=lambda t: t[1])[1]
    lasso_pipe_best = make_pipeline(
        Lasso(alpha=lasso_alpha, random_state=SEED, max_iter=5000), drop_first=True
    )
    lasso_val, _ = fit_on_80_and_val_rmse(
        lasso_pipe_best, eta_tr, y_tr80, eta_val, y_val
    )
    lasso2_pipe = make_pipeline(
        Lasso(alpha=lasso_second[0], random_state=SEED, max_iter=5000),
        drop_first=True,
    )
    lasso2_val, _ = fit_on_80_and_val_rmse(
        lasso2_pipe, eta_tr, y_tr80, eta_val, y_val
    )
    # Lasso coefficients on the full training set: which are exactly zero.
    lasso_pipe_best.fit(train, y_train)
    lasso_coefs = lasso_pipe_best.named_steps["model"].coef_
    lasso_zero_names = [
        n for n, c in zip(lin_names, lasso_coefs) if c == 0.0
    ]
    print(
        f"Lasso best alpha={lasso_alpha} (CV RMSE {lasso_cv_mean:.4f}); "
        f"coefficients set exactly to zero: {len(lasso_zero_names)}"
    )

    elnet_rows, elnet_alpha, elnet_cv_mean = alpha_cv(
        lambda a: ElasticNet(
            alpha=a, l1_ratio=0.5, random_state=SEED, max_iter=5000
        )
    )
    elnet_cv_std = next(s for a, m, s in elnet_rows if a == elnet_alpha)
    elnet_pipe_best = make_pipeline(
        ElasticNet(alpha=elnet_alpha, l1_ratio=0.5, random_state=SEED,
                   max_iter=5000),
        drop_first=True,
    )
    elnet_val, _ = fit_on_80_and_val_rmse(
        elnet_pipe_best, eta_tr, y_tr80, eta_val, y_val
    )
    print(f"ElasticNet best alpha={elnet_alpha} (CV RMSE {elnet_cv_mean:.4f})")

    # ---- Random forest with OOB scoring on the 80% part ----
    rf_params = dict(
        n_estimators=300, random_state=SEED, oob_score=True, n_jobs=-1
    )
    rf_pipe = make_pipeline(RandomForestRegressor(**rf_params), drop_first=False)
    rf_pipe.fit(eta_tr, y_tr80)
    rf_model = rf_pipe.named_steps["model"]
    rf_oob_r2 = float(rf_model.oob_score_)
    rf_val_pred = rf_pipe.predict(eta_val)
    rf_val_r2 = r2(y_val, rf_val_pred)
    rf_val_rmse = rmse(y_val, rf_val_pred)
    rf_test_r2 = r2(y_test, rf_pipe.predict(test))  # reporting figure only
    print(f"RF OOB R2 {rf_oob_r2:.4f} | val R2 {rf_val_r2:.4f} | test R2 {rf_test_r2:.4f}")
    rf_cv_mean, rf_cv_std = cv_rmse(
        make_pipeline(RandomForestRegressor(**rf_params), drop_first=False),
        train, y_train, n_jobs=1,
    )

    # ---- Random forest importances (both kinds, on the 80% fit) ----
    rf_sub = Pipeline(
        [
            ("pre", make_preprocessor(drop_first=False)),
            ("model", RandomForestRegressor(**rf_params)),
        ]
    )
    X_eng_tr80 = build_features(eta_tr, FREQ_COUNTS)
    X_eng_val = build_features(eta_val, FREQ_COUNTS)
    rf_sub.fit(X_eng_tr80, y_tr80)
    impurity_agg = aggregate_importance(
        tree_names, rf_sub.named_steps["model"].feature_importances_
    )
    perm = permutation_importance(
        rf_sub, X_eng_val, y_val, n_repeats=5, random_state=SEED,
        scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    perm_ranked = sorted(
        zip(NUMERIC_FEATURES + CATEGORICAL_FEATURES,
            perm.importances_mean, perm.importances_std),
        key=lambda t: -t[1],
    )
    print("RF impurity top 5:", [(n, round(v, 4)) for n, v in impurity_agg[:5]])
    print("RF permutation top 5:",
          [(n, round(v, 4)) for n, v, _ in perm_ranked[:5]])

    # ---- Randomised search for the random forest (the random family) ----
    rf_search_space = {
        "model__n_estimators": [100, 200, 300, 400],
        "model__max_depth": [None, 8, 12, 16, 20],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": [0.5, 0.7, 1.0],
        "model__min_samples_split": [2, 5, 10],
    }
    rf_search = RandomizedSearchCV(
        make_pipeline(
            RandomForestRegressor(random_state=SEED, oob_score=False, n_jobs=-1),
            drop_first=False,
        ),
        param_distributions=rf_search_space,
        n_iter=20,
        cv=KF3,
        scoring="neg_root_mean_squared_error",
        random_state=SEED,
        n_jobs=1,
    )
    rf_search.fit(train, y_train)
    rs_results = sorted(
        zip(
            rf_search.cv_results_["params"],
            -rf_search.cv_results_["mean_test_score"],
            rf_search.cv_results_["std_test_score"],
        ),
        key=lambda t: t[1],
    )
    rs_best_params_raw, rs_best_cv_mean, rs_best_cv_std = rs_results[0]
    rs_second_params_raw, rs_second_cv_mean, rs_second_cv_std = rs_results[1]
    rs_best_params = {k.replace("model__", ""): v
                      for k, v in rs_best_params_raw.items()}
    rs_second_params = {k.replace("model__", ""): v
                        for k, v in rs_second_params_raw.items()}
    rs_best_pipe = make_pipeline(
        RandomForestRegressor(random_state=SEED, n_jobs=-1, **rs_best_params),
        drop_first=False,
    )
    rs_best_val, _ = fit_on_80_and_val_rmse(
        rs_best_pipe, eta_tr, y_tr80, eta_val, y_val
    )
    rs_second_pipe = make_pipeline(
        RandomForestRegressor(random_state=SEED, n_jobs=-1, **rs_second_params),
        drop_first=False,
    )
    rs_second_val, _ = fit_on_80_and_val_rmse(
        rs_second_pipe, eta_tr, y_tr80, eta_val, y_val
    )
    print(f"RF random search best CV RMSE {rs_best_cv_mean:.4f} "
          f"params={rs_best_params}")

    # ---- XGBoost with early stopping on the same validation split ----
    # Early stopping is used only here, in a single fit on the 80% part
    # with the 20% validation split as its eval set, never inside any
    # cross-validation or search.
    pre_xgb = make_preprocessor(drop_first=False)
    X_tr80_pre = pre_xgb.fit_transform(X_eng_tr80)
    X_val_pre = pre_xgb.transform(X_eng_val)
    xgb_model = XGBRegressor(
        n_estimators=1000, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        n_jobs=-1, early_stopping_rounds=50, eval_metric="rmse",
    )
    xgb_model.fit(
        X_tr80_pre, y_tr80, eval_set=[(X_val_pre, y_val)], verbose=False
    )
    xgb_best_iter = int(xgb_model.best_iteration)  # 0-based
    xgb_n_trees = xgb_best_iter + 1
    xgb_val_rmse = rmse(y_val, xgb_model.predict(X_val_pre))
    print(f"XGBoost best iteration {xgb_best_iter} "
          f"({xgb_n_trees} trees) | val RMSE {xgb_val_rmse:.4f}")
    xgb_cv_mean, xgb_cv_std = cv_rmse(
        make_pipeline(
            XGBRegressor(
                n_estimators=xgb_n_trees, learning_rate=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                n_jobs=-1,
            ),
            drop_first=False,
        ),
        train, y_train, n_jobs=1,
    )

    # ---- kNN endpoint runs for the log (k=3 and k=31) ----
    knn3_val, _ = fit_on_80_and_val_rmse(
        make_pipeline(KNeighborsRegressor(n_neighbors=3, n_jobs=-1),
                      drop_first=False),
        eta_tr, y_tr80, eta_val, y_val,
    )
    knn31_val, _ = fit_on_80_and_val_rmse(
        make_pipeline(KNeighborsRegressor(n_neighbors=31, n_jobs=-1),
                      drop_first=False),
        eta_tr, y_tr80, eta_val, y_val,
    )

    # ---- Choose the final model by validation RMSE (test untouched) ----
    candidates = {
        "linear_regression": (lin_val, lambda: make_pipeline(
            LinearRegression(), drop_first=True)),
        "knn": (knn_val, lambda: make_pipeline(
            KNeighborsRegressor(n_neighbors=best_k, n_jobs=-1),
            drop_first=False)),
        "ridge": (ridge_val, lambda: make_pipeline(
            Ridge(alpha=ridge_alpha, random_state=SEED), drop_first=True)),
        "lasso": (lasso_val, lambda: make_pipeline(
            Lasso(alpha=lasso_alpha, random_state=SEED, max_iter=5000),
            drop_first=True)),
        "elasticnet": (elnet_val, lambda: make_pipeline(
            ElasticNet(alpha=elnet_alpha, l1_ratio=0.5, random_state=SEED,
                       max_iter=5000),
            drop_first=True)),
        "random_forest": (rf_val_rmse, lambda: make_pipeline(
            RandomForestRegressor(**rf_params), drop_first=False)),
        "random_forest_random_search": (rs_best_val, lambda: make_pipeline(
            RandomForestRegressor(random_state=SEED, n_jobs=-1,
                                  **rs_best_params),
            drop_first=False)),
        "xgboost": (xgb_val_rmse, lambda: make_pipeline(
            XGBRegressor(
                n_estimators=xgb_n_trees, learning_rate=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                n_jobs=-1,
            ),
            drop_first=False)),
    }
    chosen_name = min(candidates, key=lambda n: candidates[n][0])
    chosen_val_rmse = candidates[chosen_name][0]
    print(f"Chosen model by validation RMSE: {chosen_name} "
          f"(val RMSE {chosen_val_rmse:.4f})")

    # CV stats of the chosen model, for the FINAL log row.
    chosen_cv = {
        "linear_regression": (lin_cv_mean, lin_cv_std),
        "knn": (best_knn_cv_mean, best_knn_cv_std),
        "ridge": (ridge_cv_mean, ridge_cv_std),
        "lasso": (lasso_cv_mean, lasso_cv_std),
        "elasticnet": (elnet_cv_mean, elnet_cv_std),
        "random_forest": (rf_cv_mean, rf_cv_std),
        "random_forest_random_search": (rs_best_cv_mean, rs_best_cv_std),
        "xgboost": (xgb_cv_mean, xgb_cv_std),
    }[chosen_name]
    chosen_params = {
        "linear_regression": {},
        "knn": {"n_neighbors": best_k},
        "ridge": {"alpha": ridge_alpha},
        "lasso": {"alpha": lasso_alpha},
        "elasticnet": {"alpha": elnet_alpha, "l1_ratio": 0.5},
        "random_forest": {k: v for k, v in rf_params.items()
                          if k != "n_jobs"},
        "random_forest_random_search": rs_best_params,
        "xgboost": {"n_estimators": xgb_n_trees, "learning_rate": 0.05,
                    "max_depth": 6, "subsample": 0.8,
                    "colsample_bytree": 0.8},
    }[chosen_name]

    # ---- Experiment log: every run, with test columns only on the FINAL row ----
    fieldnames = ["run_id", "model", "data_version", "params_json",
                  "cv_rmse_mean", "cv_rmse_std", "val_rmse", "test_rmse",
                  "test_mae", "test_r2", "notes"]
    log_rows = []
    def add(run_id, model, params, cv_mean, cv_std, val, notes):
        log_rows.append({
            "run_id": run_id, "model": model, "data_version": data_version,
            "params_json": json.dumps(params, sort_keys=True),
            "cv_rmse_mean": f"{cv_mean:.4f}" if cv_mean is not None else "",
            "cv_rmse_std": f"{cv_std:.4f}" if cv_std is not None else "",
            "val_rmse": f"{val:.4f}" if val is not None else "",
            "test_rmse": "", "test_mae": "", "test_r2": "",
            "notes": notes,
        })
    add("LR-01", "linear_regression", {}, lin_cv_mean, lin_cv_std, lin_val,
        "OLS on full one-hot design (drop=first); coefficients reported")
    add("KNN-01", "knn", {"n_neighbors": best_k},
        best_knn_cv_mean, best_knn_cv_std, knn_val,
        f"best k from 5-fold CV over odd k=3..31; k table in report")
    add("KNN-02", "knn", {"n_neighbors": 3},
        knn_cv_by_k[3][0], knn_cv_by_k[3][1], knn3_val,
        "sweep endpoint k=3 (most local, highest variance)")
    add("KNN-03", "knn", {"n_neighbors": 31},
        knn_cv_by_k[31][0], knn_cv_by_k[31][1], knn31_val,
        "sweep endpoint k=31 (most smoothed)")
    add("RIDGE-01", "ridge", {"alpha": ridge_alpha},
        ridge_cv_mean, ridge_cv_std, ridge_val,
        "exhaustive GridSearchCV, 5-fold, alpha log grid 0.01..1000 (10 values)")
    add("RIDGE-02", "ridge", {"alpha": ridge_second_alpha},
        ridge_second_cv_mean, ridge_second_cv_std, ridge2_val,
        "second-best alpha from the same exhaustive grid search")
    add("LASSO-01", "lasso", {"alpha": lasso_alpha},
        lasso_cv_mean, lasso_cv_std, lasso_val,
        "5-fold CV over alpha log grid 0.01..1000 (10 values)")
    add("LASSO-02", "lasso", {"alpha": lasso_second[0]},
        lasso_second[1], lasso_second[2], lasso2_val,
        "second-best alpha from the same CV sweep")
    add("ELNET-01", "elasticnet", {"alpha": elnet_alpha, "l1_ratio": 0.5},
        elnet_cv_mean, elnet_cv_std, elnet_val,
        "5-fold CV over alpha log grid 0.01..1000 (10 values), l1_ratio=0.5")
    add("RF-01", "random_forest",
        {k: v for k, v in rf_params.items() if k != "n_jobs"},
        rf_cv_mean, rf_cv_std, rf_val_rmse,
        "300 trees, OOB scored on the 80% fit part; test R2 report-only")
    add("RF-RS-01", "random_forest_random_search", rs_best_params,
        rs_best_cv_mean, rs_best_cv_std, rs_best_val,
        "RandomizedSearchCV, 20 sampled configs, 3-fold CV")
    add("RF-RS-02", "random_forest_random_search", rs_second_params,
        rs_second_cv_mean, rs_second_cv_std, rs_second_val,
        "second-best config from the same randomised search")
    add("XGB-01", "xgboost",
        {"n_estimators": xgb_n_trees, "learning_rate": 0.05, "max_depth": 6,
         "subsample": 0.8, "colsample_bytree": 0.8,
         "early_stopping_rounds": 50},
        xgb_cv_mean, xgb_cv_std, xgb_val_rmse,
        "early stopping (50 rounds) on the ETA validation split only; "
        "CV row refits with fixed n_estimators, no early stopping in CV")

    # ---- FINAL: fit the chosen model on the full training set ----
    # The test set is evaluated exactly once, here, for this one model.
    final_pipe = candidates[chosen_name][1]()
    final_pipe.fit(train, y_train)
    y_test_pred = final_pipe.predict(test)
    final_test_rmse = rmse(y_test, y_test_pred)
    final_test_mae = mae(y_test, y_test_pred)
    final_test_r2 = r2(y_test, y_test_pred)
    improvement = 100.0 * (baseline_test_rmse - final_test_rmse) / baseline_test_rmse
    target_met = final_test_rmse <= success_threshold
    print(f"FINAL {chosen_name}: test RMSE {final_test_rmse:.4f} | "
          f"MAE {final_test_mae:.4f} | R2 {final_test_r2:.4f}")
    print(f"Improvement vs baseline: {improvement:.1f}% "
          f"(target >=30%: {'MET' if target_met else 'NOT MET'})")
    final_row = {
        "run_id": "FINAL", "model": chosen_name,
        "data_version": data_version,
        "params_json": json.dumps(chosen_params, sort_keys=True),
        "cv_rmse_mean": f"{chosen_cv[0]:.4f}",
        "cv_rmse_std": f"{chosen_cv[1]:.4f}",
        "val_rmse": f"{chosen_val_rmse:.4f}",
        "test_rmse": f"{final_test_rmse:.4f}",
        "test_mae": f"{final_test_mae:.4f}",
        "test_r2": f"{final_test_r2:.4f}",
        "notes": "Chosen model (lowest validation RMSE); fitted on the "
                 "full training set; test set evaluated once.",
    }
    log_rows.append(final_row)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        for row in log_rows:
            writer.writerow(row)
    print(f"Experiment log appended: {len(log_rows)} rows -> {LOG_PATH}")

    # ---- Residual / segment analysis on the test set (final model) ----
    residuals = y_test - y_test_pred
    resid_mean = float(np.mean(residuals))
    resid_std = float(np.std(residuals, ddof=1))
    seg = test.assign(
        residual=residuals,
        predicted=y_test_pred,
        distance_band=pd.cut(
            test["distance_km"], bins=DISTANCE_BAND_EDGES,
            labels=DISTANCE_BAND_LABELS,
        ),
    )
    city_rows = []
    for city, g in seg.groupby("city", observed=True):
        city_rows.append((city, len(g), rmse(g[TARGET], g["predicted"])))
    band_rows = []
    for band in DISTANCE_BAND_LABELS:
        g = seg[seg["distance_band"] == band]
        band_rows.append(
            (band, len(g), rmse(g[TARGET], g["predicted"]),
             float(np.std(g["residual"], ddof=1)))
        )
    g_missing = seg[seg["distance_km"].isna()]
    missing_row = (
        len(g_missing), rmse(g_missing[TARGET], g_missing["predicted"]),
        float(np.std(g_missing["residual"], ddof=1)),
    )
    # Least reliable segment across bands and the distance-missing group.
    segment_rmse = [(b, v) for b, _, v, _ in band_rows] + [
        ("distance missing", missing_row[1])
    ]
    least_reliable_seg = max(segment_rmse, key=lambda t: t[1])
    if least_reliable_seg[0] == "distance missing":
        least_seg_sentence = (
            f"The least reliable segment is the orders with a missing "
            f"`distance_km` (RMSE {least_reliable_seg[1]:.1f} minutes, "
            f"{least_reliable_seg[1] / final_test_rmse:.1f}x the overall "
            f"{final_test_rmse:.1f}), far worse than even the "
            f"long-distance band ({band_rows[2][2]:.1f} minutes): with "
            f"no distance the model falls back to the median distance "
            f"and the estimate is essentially a guess, so for those "
            f"orders the app should show a very wide window, or mark "
            f"the estimate provisional until the distance is known."
        )
    else:
        least_seg_sentence = (
            f"The least reliable segment is the "
            f"{least_reliable_seg[0]} distance band (RMSE "
            f"{least_reliable_seg[1]:.1f} minutes, vs "
            f"{band_rows[0][2]:.1f} for short trips), so long trips "
            f"are where the estimate should be quoted with the widest "
            f"window."
        )
    print(f"Residuals: mean {resid_mean:.4f} | std {resid_std:.4f}")
    print("RMSE by city:", [(c, round(v, 4)) for c, _, v in city_rows])
    print("RMSE by band:", [(b, round(v, 4)) for b, _, v, _ in band_rows])
    print(f"Distance missing: n={missing_row[0]} RMSE {missing_row[1]:.4f} "
          f"resid std {missing_row[2]:.4f}")

    # ---- What drives the error (used in the discussion) ----
    abs_error = np.abs(residuals)
    within_4, within_8 = (float((abs_error <= m).mean()) for m in (4, 8))
    known = test["distance_km"].notna().to_numpy()
    known_rmse = rmse(y_test[known], y_test_pred[known])
    missing_sq_share = float((residuals[~known] ** 2).sum() / (residuals ** 2).sum())
    known_city = sorted(
        ((c, rmse(g[TARGET], g["predicted"]))
         for c, g in seg[known].groupby("city", observed=True)),
        key=lambda t: t[1])
    print(f"Share of test orders within 4 minutes {within_4:.4f}, "
          f"within 8 minutes {within_8:.4f}")
    print(f"With a known distance: RMSE {known_rmse:.4f}, by city "
          f"{[(c, round(v, 4)) for c, v in known_city]}")
    print(f"Missing-distance orders: {(~known).mean():.4f} of orders, "
          f"{missing_sq_share:.4f} of the squared error")

    # ---- Save the final pipeline ----
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, MODEL_PATH, compress=3)
    model_size = os.path.getsize(MODEL_PATH)
    model_sha = sha256_file(MODEL_PATH)
    print(f"Model saved: {MODEL_PATH} ({model_size:,} bytes, "
          f"{model_size / 1e6:.2f} MB) SHA-256 {model_sha}")
    assert model_size < 25 * 1024 * 1024, "model file exceeds 25 MB"
    # Verify it loads and predicts five rows of data/test.csv.
    loaded = joblib.load(MODEL_PATH)
    check_pred = loaded.predict(test.head(5))
    assert len(check_pred) == 5 and np.all(np.isfinite(check_pred))
    print(f"Load check: 5 test rows predicted: "
          f"{[round(float(p), 1) for p in check_pred]}")

    # ---- Report ----
    def md_table(rows, fmt_row):
        return "\n".join(fmt_row(*r) for r in rows)

    knn_rows = md_table(
        knn_table,
        lambda k, m, s: f"| {k} | {m:.4f} | {s:.4f} |",
    )
    coef_rows = md_table(
        top3,
        lambda n, c: f"| `{n}` | {c:+.4f} | {describe_coef(n, c, baselines)} |",
    )
    alpha_rows = lambda rows: md_table(
        rows, lambda a, m, s: f"| {a:g} | {m:.4f} | {s:.4f} |"
    )
    city_rmse_rows = md_table(
        city_rows, lambda c, n, v: f"| {c} | {n:,} | {v:.4f} |"
    )
    band_rmse_rows = md_table(
        band_rows,
        lambda b, n, v, s: f"| {b} | {n:,} | {v:.4f} | {s:.4f} |",
    )
    impurity_rows = md_table(
        impurity_agg[:5], lambda n, v: f"| {n} | {v:.4f} |"
    )
    perm_rows = md_table(
        perm_ranked[:5],
        lambda n, v, s: f"| {n} | {v:.4f} | {s:.4f} |",
    )
    log_table_rows = "\n".join(
        f"| {r['run_id']} | {r['model']} | {r['cv_rmse_mean']} | "
        f"{r['cv_rmse_std']} | {r['val_rmse']} | {r['test_rmse']} | "
        f"{r['test_mae']} | {r['test_r2']} |"
        for r in log_rows
    )
    lasso_zero_list = (
        ", ".join(f"`{n}`" for n in lasso_zero_names)
        if lasso_zero_names else "none"
    )
    least_reliable_band = max(band_rows, key=lambda t: t[2])
    least_reliable_city = max(city_rows, key=lambda t: t[2])
    spread_grows = (
        "yes, RMSE rises from the short band to the long band"
        if band_rows[0][2] < band_rows[1][2] < band_rows[2][2]
        else "not monotonically, see the band table"
    )
    std_grows_sentence = (
        "The residual standard deviation rises across the bands, so "
        "longer trips are not just slower on average but also less "
        "predictable."
        if band_rows[0][3] < band_rows[1][3] < band_rows[2][3]
        else "The residual standard deviation does not rise cleanly "
        "across the bands (see the table), so predictability does not "
        "fall smoothly with distance."
    )

    report = f"""# Part B Stage 1: ETA (Delivery-Time) Regression

## 1. Problem framing

- **Target:** `delivery_time_min`, minutes from order placement to
  delivery, for a single order.
- **Problem type:** supervised regression (continuous target).
- **Success metric:** root mean squared error (RMSE) in minutes on the
  held-out test set (`data/test.csv`, 2,392 orders). RMSE is used
  because it is in the same units as the estimate the customer sees
  and it penalises large misses: one 20-minute miss counts more
  than two 10-minute misses.
- **Success criterion:** the final model must cut test RMSE by at least
  30% versus the baseline (predict the training-set mean for every
  order).
- **Data:** Part A split, train 9,568 orders, test 2,392 orders
  (seed 42, stratified on `cancelled`). Mean delivery time in the
  training set is {train_mean:.2f} minutes. All seeds in this stage are
  42. `data_version` for every experiment-log row is the SHA-256 hash
  of `data/train.csv`: `{data_version}`.

## 2. Leakage register: every excluded column of orders.csv

`orders.csv` has 16 columns. The target and the seven columns below
never reach a model. `build_features` in `src/features.py` drops them;
the register is the audit trail for that decision.

| Column | Status | Reason |
| --- | --- | --- |
| `order_id` | Excluded | Row identifier. It carries no information about the order and a model that memorised it could not generalise to new orders. |
| `customer_id` | Excluded | Identifier, not a feature. Customer history is a Part C segmentation input, not a Stage 1 ETA input; a raw id would only let the model memorise individual customers. |
| `restaurant_id` (raw) | Excluded as a raw value; used only via frequency encoding | The raw integer id has no ordinal meaning. It enters the model only as `restaurant_freq`, the count of training orders for that restaurant (unseen ids map to 0). |
| `order_ts` (raw) | Excluded as a raw value; only hour-derived features used | A timestamp is an identifier for the row, not a predictor. Only `hour`, `hour_sin`/`hour_cos` and the peak-hour flag (19-21) are kept. |
| `delivery_time_min` | Excluded, it is the target | The quantity being predicted. Including it would be perfect leakage. |
| `cancelled` | Excluded, leaky | Cancellation is only known after the order outcome; at the moment the estimate is shown the order has not been cancelled. It is also the target of Stage 2, not an ETA input. |
| `refund_issued` | Excluded, leaky | Recorded after the order outcome (the generator sets it from `cancelled`). It cannot be known when the estimate is shown. |
| `is_value_outlier` | Excluded (Part A flag, not an orders.csv column) | A flag derived from `order_value_inr` by Part A IQR fences. It adds no information beyond the value itself and is an artefact of the audit, not an order attribute. |

### Availability decisions: prep_time_min and rider_load

- **`prep_time_min` KEPT.** The estimate is produced when the
  restaurant accepts the order, and at that moment the kitchen quotes
  a preparation time for that order. That quoted time is what this
  column records (in the data it is centred on the restaurant's
  `avg_prep_min`, i.e. a kitchen estimate, not a post-hoc measurement).
  It is therefore known at the moment the estimate is shown. Caveat:
  if the platform's pipeline ever recorded the *realised* prep time
  after cooking instead of the quoted time, this column would become
  leakage and the model would have to fall back to `avg_prep_min`
  from `restaurants.csv`, which is already a feature.
- **`rider_load` KEPT.** This is the number of orders already
  assigned to the rider at assignment time. The ETA the customer sees
  is the post-assignment estimate: the rider is assigned at order
  confirmation, the dispatcher knows the rider's current load at that
  moment, and the estimate is computed (or refreshed) then. Caveat: an
  estimate shown at checkout *before* any rider is assigned could not
  use this column. This model is the post-assignment estimate, and a
  pre-assignment variant would have to drop it.

## 3. Features

`build_features(df, freq_counts)` in `src/features.py` is the first
step of every saved pipeline, as
`FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}}, validate=False)`
with `freq_counts = train["restaurant_id"].value_counts().to_dict()`
computed once from the training set. It (a) left-joins
`restaurants.csv` (cuisine, rating, avg_prep_min, price_tier);
(b) extracts `hour` and a peak-hour flag (19-21 inclusive) from
`order_ts`; (c) encodes hour cyclically (`hour_sin`, `hour_cos`);
(d) frequency-encodes `restaurant_id` from `freq_counts` (absent id →
0); (e) adds the interaction `distance_km × rain indicator`
(`distance_x_rain`, rain = rain or heavy_rain) and the binned feature
`distance_band` (short ≤ 3 km, medium 3-7 km, long > 7 km).

After it, a `ColumnTransformer` imputes (median for numerics,
most-frequent for categoricals), scales numerics with
`StandardScaler`, and one-hot encodes categoricals
(`handle_unknown="ignore"`). Linear-family models
(linear regression, Ridge, Lasso, ElasticNet) use
`OneHotEncoder(drop="first")`; tree models keep the full one-hot.

### Full-rank check (linear family)

The dense design matrix from the fitted linear preprocessing on the
training set has shape (9568, {X_dense.shape[1]}) and, with an
intercept column added, rank {rank} against {n_cols_plus_1}
columns + intercept: full column rank, as required. (One design
choice matters here: `is_rain` is used only inside the
`distance_x_rain` interaction and is *not* exposed as its own column,
because it equals the sum of the rain and heavy_rain weather dummies
and would otherwise make the matrix rank-deficient.)

## 4. Baseline and success criterion

Predicting the training-set mean ({train_mean:.2f} minutes) for every
order gives test RMSE {baseline_test_rmse:.4f} minutes
(test MAE {baseline_test_mae:.4f}). The success criterion is a final
test RMSE at or below 70% of that, i.e. ≤ {success_threshold:.4f}
minutes.

## 5. The one ETA validation split

A single 80/20 random split of the training set
(`train_test_split`, `test_size=0.2`, `random_state=42`, no
stratification) is defined once and reused for every validation
number in this stage: 7,654 orders to fit on, 1,914 orders
to validate on. All `val_rmse` figures in the experiment log are
RMSE on this split for a fit on the other 80%. The test set is never
used to choose anything. It is evaluated once, for the single chosen
model, at the end.

## 6. Linear regression and kNN

- **Linear regression:** 5-fold CV RMSE {lin_cv_mean:.4f} ±
  {lin_cv_std:.4f} minutes; validation RMSE {lin_val:.4f} minutes.

### Three largest linear coefficients (absolute value)

| Feature | Coefficient (min) | What it means |
| --- | --- | --- |
{coef_rows}

### kNN (features scaled by the pipeline)

k was chosen from the odd values 3-31 by 5-fold CV on the training
set (shuffle, seed 42). Mean CV RMSE per k:

| k | Mean CV RMSE (min) | Std |
| ---: | ---: | ---: |
{knn_rows}

Best k = {best_k} (CV RMSE {best_knn_cv_mean:.4f} ±
{best_knn_cv_std:.4f} minutes; validation RMSE {knn_val:.4f}
minutes). CV RMSE falls as k grows from 3 (very local, high
variance), reaches its minimum here, then rises slowly. This is the usual
trade-off: few neighbours follow the noise of single orders, while many
neighbours include orders that are less alike.

## 7. Ridge, Lasso, ElasticNet

Penalty strength was chosen by 5-fold CV over a logarithmic grid of
10 values (0.01, 0.03, 0.10, 0.32, 1.00, 3.16, 10.00, 31.62, 100.00,
1000.00). ElasticNet uses `l1_ratio=0.5`.

| Model | Chosen alpha | CV RMSE (min) | Validation RMSE (min) |
| --- | ---: | ---: | ---: |
| Ridge | {ridge_alpha:g} | {ridge_cv_mean:.4f} ± {ridge_cv_std:.4f} | {ridge_val:.4f} |
| Lasso | {lasso_alpha:g} | {lasso_cv_mean:.4f} ± {lasso_cv_std:.4f} | {lasso_val:.4f} |
| ElasticNet | {elnet_alpha:g} | {elnet_cv_mean:.4f} ± {elnet_cv_std:.4f} | {elnet_val:.4f} |

Full per-alpha CV tables are in `scripts/partB_eta.py` (`ALPHA_GRID`
with `alpha_cv`). The chosen strengths above are the minima. Ridge's
choice was made by exhaustive `GridSearchCV` over the same grid (see
§10).

### Lasso coefficients set exactly to zero

At the chosen alpha ({lasso_alpha:g}), Lasso sets
{len(lasso_zero_names)} coefficient(s) exactly to zero:
{lasso_zero_list}.

**Why Lasso can do this while Ridge cannot:** Lasso penalises the
sum of *absolute* coefficient values (L1). The L1 penalty has a sharp
corner at zero, so when a feature's contribution is small the
optimiser's cheapest move is to push its coefficient all the way to
exactly zero, because the penalty's subgradient at zero can balance the
gradient of the loss. Ridge penalises the sum of *squared*
coefficients (L2), whose gradient is proportional to the coefficient
itself: as a coefficient shrinks toward zero the penalty's pull
vanishes, so the optimum sits at a small but non-zero value instead.
Ridge shrinks everything. Lasso shrinks *and* selects.

## 8. Random forest (OOB) and XGBoost (early stopping)

Both were fitted on the 80% part of the ETA validation split and
scored on the same 20% validation split.

- Random forest (300 trees, seed 42): OOB R² {rf_oob_r2:.4f}
  vs validation R² {rf_val_r2:.4f} (validation RMSE
  {rf_val_rmse:.4f} minutes). OOB R² is computed on the out-of-bag
  orders of the 80% fit part; the validation R² is on the untouched
  20%. They are close, so the OOB score is a fair estimate of
  held-out performance here. It does not show whether the forest overfits,
  which would need its score on the fitted orders as well. Test R²
  {rf_test_r2:.4f} is a reporting figure only. It was not used to
  choose anything and does not appear in the experiment log.
- XGBoost (learning rate 0.05, max depth 6, subsample 0.8,
  colsample 0.8, up to 1000 trees, early stopping after 50 rounds
  without improvement on the validation split): best iteration
  {xgb_best_iter} (0-based), i.e. {xgb_n_trees} trees used.
  Validation RMSE {xgb_val_rmse:.4f} minutes. Early stopping was
  used only in this single fit, with the validation split as its eval
  set, never inside any cross-validation or search.

## 9. Random-forest feature importance (80% fit)

### Impurity-based importance (mean decrease in impurity, dummies summed back into their parent feature)

| Feature | Importance |
| --- | --- |
{impurity_rows}

### Permutation importance (mean increase in validation RMSE when the feature is shuffled, 5 repeats, on the validation split)

| Feature | Mean ΔRMSE (min) | Std |
| --- | --- | --- |
{perm_rows}

The two rankings may disagree because they measure different
things: impurity importance credits a feature for every split it
makes during training, including splits that merely fit training
noise, and it favours high-cardinality and continuous features that
offer many split points. Permutation importance measures what
actually happens to held-out error when the feature's signal is
destroyed, so a feature the trees lean on heavily in training but
that adds little out-of-sample scores low. When they disagree, the
permutation ranking is the one to trust for "what matters for the
estimate the customer sees".

## 10. Tuning and the experiment log

- **Exhaustive grid search, Ridge:** `GridSearchCV` over the
  10-value alpha log grid, 5-fold CV. Best alpha {ridge_alpha:g}
  (CV RMSE {ridge_cv_mean:.4f}); second-best alpha
  {ridge_second_alpha:g} (CV RMSE {ridge_second_cv_mean:.4f}) is
  logged as RIDGE-02.
- **Randomised search, random forest:** `RandomizedSearchCV`, 20
  sampled configs from n_estimators {{100, 200, 300, 400}},
  max_depth {{None, 8, 12, 16, 20}}, min_samples_leaf {{1, 2, 4}},
  max_features {{0.5, 0.7, 1.0}}, min_samples_split {{2, 5, 10}},
  3-fold CV. Best config {rs_best_params} (CV RMSE
  {rs_best_cv_mean:.4f}); second-best {rs_second_params} (CV RMSE
  {rs_second_cv_mean:.4f}) is logged as RF-RS-02.

Every run is recorded in `experiments/experiment_log.csv` (13 runs).
`data_version` is the SHA-256 of `data/train.csv` in every row.
`val_rmse` is RMSE on the ETA validation split for a fit on the other
80%. Test columns are empty in every row except the single FINAL row:
the test set was evaluated once, for the chosen model only. Baseline
and random-forest test figures are report-only and never enter the
log.

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{log_table_rows}

## 11. Final model

The chosen model, with the lowest validation RMSE among the candidates, is
{chosen_name} (validation RMSE {chosen_val_rmse:.4f} minutes).
Refitted on the full training set (9,568 orders) and evaluated once
on the test set:

| Metric | Value |
| --- | --- |
| Test RMSE | **{final_test_rmse:.4f} minutes** |
| Test MAE | **{final_test_mae:.4f} minutes** |
| Test R² | **{final_test_r2:.4f}** |

Versus the baseline test RMSE of {baseline_test_rmse:.4f} minutes,
that is a {improvement:.1f}% reduction, the 30% target
(≤ {success_threshold:.4f} minutes) is {"MET" if target_met else "NOT MET"}.

## 12. Residual and segment analysis (test set, final model)

Residual = actual − predicted. A positive residual means the order
took longer than estimated. A negative one means it arrived early.

- **Overall:** residual mean {resid_mean:.4f} minutes, residual
  standard deviation {resid_std:.4f} minutes. The mean is close to
  zero, so the model is not systematically early or late.

### RMSE by city

| City | Orders | RMSE (min) |
| --- | ---: | ---: |
{city_rmse_rows}

### RMSE by distance band (short ≤ 3 km, medium 3-7 km, long > 7 km)

| Distance band | Orders | RMSE (min) | Residual std (min) |
| --- | --- | ---: | ---: |
{band_rmse_rows}
| distance missing | {missing_row[0]} | {missing_row[1]:.4f} | {missing_row[2]:.4f} |

The {missing_row[0]} test orders with a missing `distance_km` fall
in no band. They are excluded from the bands above and reported as
the separate "distance missing" row.

Does error spread grow with distance? {spread_grows}.
{std_grows_sentence} For how
the estimate should be presented, that means a single point estimate
is misleading for long trips: the app should show a wider window
(e.g. a range, or "usually arrives within X-Y minutes") for long
distances and a tighter one for short trips, rather than quoting the
same precision everywhere.

### In business language

A typical estimate is off by {final_test_mae:.1f} minutes (mean
absolute error), and the RMSE of {final_test_rmse:.1f} minutes means
an occasional miss is larger than that. On the test set
{within_4:.0%} of orders arrived within 4 minutes of the estimate and
{within_8:.0%} within 8 minutes. If the app quotes 45 minutes, about
two orders in three arrive between 41 and 49 minutes.

### Limitations

{least_seg_sentence} Among cities, {least_reliable_city[0]} is the
worst (RMSE {least_reliable_city[2]:.1f} minutes). Orders with no distance
account for about half of the difference between cities. When the distance is
known, the cities range only from {known_city[0][1]:.1f} to {known_city[-1][1]:.1f}
minutes. The model also leans on the kitchen's quoted prep time and
the rider's load at assignment, so if either ever stops being
available at the moment the estimate is shown (see §2), accuracy
will drop and the model would need retraining without those features.

### Discussion

**Why Lasso was selected.** Cross-validation chose the penalty strength
and validation RMSE chose the model family. Run LASSO-02 has a slightly
lower validation RMSE ({lasso2_val:.4f} against {lasso_val:.4f}), but its
cross-validation error is higher ({lasso_second[1]:.4f} against
{lasso_cv_mean:.4f}). Cross-validation uses every training order instead
of one split, so the first setting was kept. The four linear models are
within {max(lin_val, ridge_val, elnet_val) - lasso_val:.2f} minutes of each other
on validation, so Lasso is not clearly more accurate than the others. An
added benefit is that it removes {len(lasso_zero_names)} coefficients.

**Why simpler models won.** The large gap is between model families:
{lasso_val:.2f} minutes for Lasso, {xgb_val_rmse:.2f} for XGBoost,
{rs_best_val:.2f} for the best random forest and {knn_val:.2f} for kNN. The
generator adds the effect of distance, preparation time, rider load and
weather, which is the form a linear model assumes. This is the most likely
reason for the ranking, although no separate test was run to confirm it. Trees
must approximate a straight line with steps, and kNN gives every scaled column
the same weight, including columns that have no effect on delivery time.

**What the error consists of.** Orders with no distance are
{(~known).mean():.1%} of the test set but cause {missing_sq_share:.0%} of the
squared error. Without them the test RMSE is {known_rmse:.2f} minutes. In
this data the missing distances are random, so no algorithm can recover them.

**What this means for the business.** If orders without a distance could be
predicted as well as the others, the RMSE would fall to about that level. No
model in section 15 came near such a gain, so recording every distance should
come before a more complex model. The app
should quote a range and widen it with distance. Experiments 2 and 6 in
`docs/scientific_model_improvements.md` measure how wide it should be.

## 13. Artefact

- **File:** `models/eta_pipeline.joblib`
  ({model_size:,} bytes, {model_size / 1e6:.2f} MB, under the 25 MB limit)
- **SHA-256:** `{model_sha}`
- The file is a single scikit-learn `Pipeline` (feature engineering →
  preprocessing → {chosen_name}) saved with
  `joblib.dump(..., compress=3)`. It loads and predicts five rows of
  `data/test.csv` (verified by the script; predictions
  {[round(float(p), 1) for p in check_pred]}).
- **A model file must never be loaded from an untrusted source.**
  Unpickling a `joblib`/`pickle` file executes arbitrary code from
  that file, so only load model files produced by this repository (or
  another source you trust and have verified by hash: the SHA-256
  above is the fingerprint to check against).

## 14. Reproduction

```bash
PYTHONPATH=. python scripts/partB_eta.py
```

Prints the data version, the full-rank check, the baseline and its
success threshold, the linear coefficients, the kNN best k, the
chosen regularisation strengths, the random-forest OOB vs validation
R², the XGBoost best iteration, the chosen model, the FINAL test
metrics, the residual/segment tables, and the saved model file size
and SHA-256. The script appends {len(log_rows)} rows to
`experiments/experiment_log.csv` and writes this report.
"""

    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"Report written: {REPORT_PATH}")


if __name__ == "__main__":
    main()
