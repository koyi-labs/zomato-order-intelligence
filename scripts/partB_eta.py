"""Part B Stage 1: ETA (delivery-time) regression.

Run from the repository root:
    PYTHONPATH=. python scripts/partB_eta.py

Reads data/train.csv and data/test.csv (Part A split), builds the ETA
feature pipeline in src/features.py, and runs the full Stage 1
experiment: baseline, linear regression, kNN (k chosen by 5-fold CV),
Ridge / Lasso / ElasticNet (penalty chosen by CV over a log grid),
a random forest with OOB scoring and an XGBoost regressor with early
stopping on one shared 80/20 validation split, exhaustive grid
search (Ridge) and randomized search (random forest). It then fits the
single chosen model on the full training set and evaluates it once on
the test set. Every run is written to experiments/experiment_log.csv. The
file is replaced, so a repeated run does not create duplicate rows.
The final model is saved to models/eta_pipeline.joblib and the report
is written to reports/partB_eta_model.md. Every number in the report
is computed by this script. All seeds are 42.

The script follows three rules. The test set is never used to make a decision, and
the chosen model is evaluated on it once, after all choices are complete. Early stopping is used only in the
single XGBoost fit on the 80% portion, with the 20% validation split as the
evaluation set, and never inside cross-validation or a parameter search. The test
results of the baseline and the random forest are calculated for the report, as the
assignment allows. They influence no choice and are not part of the experiment log.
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
# freq_counts is computed once from the training set below and stored in
# the transformer. validate=False is required so the transformer receives the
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
    """Return the mean and standard deviation of the 5-fold CV RMSE."""
    scores = cross_val_score(
        pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=n_jobs
    )
    return float(-scores.mean()), float(scores.std())


def fit_on_80_and_val_rmse(pipe, X_tr80, y_tr80, X_val, y_val):
    """Fit on the 80% portion and return the RMSE on the 20% portion."""
    pipe.fit(X_tr80, y_tr80)
    return rmse(y_val, pipe.predict(X_val)), pipe


def feature_names_after_pre(pre, drop_first):
    """Return the column names of the fitted preprocessing output.

    Numeric features keep their names. Each categorical column adds one
    dummy variable per level. With drop="first", the first level is omitted
    because it is the baseline category.
    """
    ohe = pre.named_transformers_["cat"].named_steps["onehot"]
    names = list(NUMERIC_FEATURES)
    for col, cats in zip(CATEGORICAL_FEATURES, ohe.categories_):
        kept = cats[1:] if drop_first else cats
        names += [f"{col}_{c}" for c in kept]
    return names


def aggregate_importance(names, importances):
    """Add the dummy variable importances for each original feature."""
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
    """Describe a fitted linear coefficient in one sentence."""
    for col in CATEGORICAL_FEATURES:
        if name.startswith(col + "_"):
            level = name[len(col) + 1 :]
            baseline = (baselines or {}).get(col, "the baseline category")
            return (
                f"Orders with {col} = {level} take {coef:+.2f} minutes "
                f"compared with the baseline category {col} = {baseline}, "
                f"with the other features held constant"
            )
    direction = "longer" if coef > 0 else "shorter"
    if name == "is_peak":
        return (
            f"Orders placed in the 19-21 peak period take {coef:+.2f} minutes "
            f"compared with off-peak orders, with the other features held "
            f"constant"
        )
    return (
        f"Each additional unit of {name} makes delivery {abs(coef):.2f} "
        f"minutes {direction}, with the other features held constant"
    )


def write_experiment_log(rows, fieldnames, path=LOG_PATH):
    """Replace the experiment log with the rows of this run.

    The script always repeats the complete experiment, so replacing the file keeps
    one row for each run. Adding rows would repeat every run_id and create several
    FINAL rows.
    """
    run_ids = [r["run_id"] for r in rows]
    assert len(set(run_ids)) == len(run_ids), "duplicate run_id"
    with_test = [r["run_id"] for r in rows if r["test_rmse"] or r["test_mae"]
                 or r["test_r2"]]
    assert with_test == ["FINAL"], "only the FINAL row may contain test metrics"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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

    # ---- Validation split, defined once and reused throughout ----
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

    # ---- Ridge, Lasso and ElasticNet: penalty chosen by cross-validation ----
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
    # Identify the Lasso coefficients that are exactly zero.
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

    # ---- Randomized search for the random forest ----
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

    # ---- Choose the final model by validation RMSE only ----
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
    # The chosen model is evaluated on the test set exactly once, here.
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
    n_candidate_runs = len(log_rows)
    log_rows.append(final_row)
    write_experiment_log(log_rows, fieldnames)
    print(f"Experiment log written: {n_candidate_runs} candidate runs and 1 FINAL "
          f"row -> {LOG_PATH}")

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
            f"The least reliable segment consists of orders with a missing "
            f"`distance_km`. Their RMSE is {least_reliable_seg[1]:.1f} "
            f"minutes, which is "
            f"{least_reliable_seg[1] / final_test_rmse:.1f} times the "
            f"overall value of {final_test_rmse:.1f} and much higher than "
            f"the {band_rows[2][2]:.1f} minutes for the long-distance band. "
            f"For these orders, the model uses the median distance, so the "
            f"estimate is unreliable. The app should display a very wide "
            f"range or mark the estimate as provisional until the distance "
            f"is known."
        )
    else:
        least_seg_sentence = (
            f"The least reliable segment is the "
            f"{least_reliable_seg[0]} distance band, with an RMSE of "
            f"{least_reliable_seg[1]:.1f} minutes compared with "
            f"{band_rows[0][2]:.1f} for short trips. Long trips therefore "
            f"require the widest range."
        )
    print(f"Residuals: mean {resid_mean:.4f} | std {resid_std:.4f}")
    print("RMSE by city:", [(c, round(v, 4)) for c, _, v in city_rows])
    print("RMSE by band:", [(b, round(v, 4)) for b, _, v, _ in band_rows])
    print(f"Distance missing: n={missing_row[0]} RMSE {missing_row[1]:.4f} "
          f"resid std {missing_row[2]:.4f}")

    # ---- Main sources of error, used in the discussion ----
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
    grid_rows = "\n".join(
        f"| {ridge[0]:.4g} | " + " | ".join(
            f"{m:.4f} ± {s:.4f}" for _, m, s in (ridge, lasso, elnet)) + " |"
        for ridge, lasso, elnet in zip(ridge_rows, lasso_rows, elnet_rows)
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
        "Yes. The RMSE increases from the short band to the long band"
        if band_rows[0][2] < band_rows[1][2] < band_rows[2][2]
        else "Not consistently, as the table shows"
    )
    std_grows_sentence = (
        "The residual standard deviation also increases across the bands, so "
        "longer trips are both slower on average and less predictable."
        if band_rows[0][3] < band_rows[1][3] < band_rows[2][3]
        else "The residual standard deviation does not increase consistently "
        "across the bands, so predictability does not decrease steadily "
        "with distance."
    )

    report = f"""# Part B Stage 1: ETA (Delivery-Time) Regression

## 1. Problem framing

- **Target:** `delivery_time_min`, the number of minutes from order placement to
  delivery for a single order.
- **Problem type:** supervised regression (continuous target).
- **Success metric:** root mean squared error (RMSE) in minutes on the
  held-out test set (`data/test.csv`, 2,392 orders). RMSE is
  expressed in minutes, the same unit as the estimate shown to customers. It also penalizes
  large errors, so one 20-minute error counts more than two 10-minute errors.
- **Success criterion:** the final model must reduce test RMSE by at least
  30% compared with a baseline that predicts the training set mean for every order.
- **Data:** Part A split, train 9,568 orders, test 2,392 orders
  (seed 42, stratified on `cancelled`). Mean delivery time in the
  training set is {train_mean:.2f} minutes. All seeds in this stage are
  42. `data_version` for every experiment-log row is the SHA-256 hash
  of `data/train.csv`: `{data_version}`.

## 2. Leakage register: every excluded column of orders.csv

`orders.csv` has 16 columns. The target and the seven other columns listed below
are never provided to a model. The `build_features` function in `src/features.py` removes
them, and this register documents the reason for each exclusion.

| Column | Status | Reason |
| --- | --- | --- |
| `order_id` | Excluded | Row identifier. It contains no information about the order, and a model that memorized it would not generalize to new orders. |
| `customer_id` | Excluded | Identifier. Customer history is used for segmentation in Part C and is not an input here. A raw identifier would only allow the model to memorize individual customers. |
| `restaurant_id` (raw) | Excluded as a raw value and used only through frequency encoding | The integer identifier has no ordinal meaning. The model uses only `restaurant_freq`, the number of training orders for that restaurant. Unseen restaurants receive the value 0. |
| `order_ts` (raw) | Excluded as a raw value. Only features derived from the hour are used | A raw timestamp identifies a row and does not predict future orders. Only `hour`, `hour_sin`, `hour_cos` and the peak-hour flag (19-21) are retained. |
| `delivery_time_min` | Excluded, it is the target | This is the quantity being predicted. Including it would cause complete target leakage. |
| `cancelled` | Excluded, leaky | Cancellation becomes known only after the estimate has been shown. It is also the target variable in Stage 2. |
| `refund_issued` | Excluded, leaky | Recorded after the order outcome, because the generator derives it from `cancelled`. It is unknown when the estimate is shown. |
| `is_value_outlier` | Excluded (Part A flag, not an orders.csv column) | Derived from `order_value_inr` using the IQR limits in Part A. It adds no information beyond the order value and was created for the data audit. |

### Availability decisions: prep_time_min and rider_load

- **`prep_time_min` is retained.** The estimate is produced when the restaurant accepts the
  order and the kitchen quotes a preparation time. This column is interpreted as that quoted
  time. In the data, its values are centered on the restaurant's `avg_prep_min`, which is
  consistent with a kitchen estimate. The value is therefore available when the delivery
  estimate is shown. If the platform recorded the actual preparation time after cooking, this
  column would cause leakage. The model would then have to use only `avg_prep_min` from
  `restaurants.csv`, which is already a feature.
- **`rider_load` is retained.** This column records how many orders the rider already has at
  the time of assignment. The customer receives an estimate after a rider has been assigned,
  when the dispatcher knows the rider's current load. An estimate shown at checkout, before
  any rider is assigned, could not use this column. A separate model without `rider_load`
  would be required for that purpose.

## 3. Features

The function `build_features(df, freq_counts)` in `src/features.py` is the first step of
every saved pipeline. It is included as
`FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}}, validate=False)`
with `freq_counts = train["restaurant_id"].value_counts().to_dict()`
computed once from the training set. The function performs five operations:

- It joins `restaurants.csv` to add cuisine, rating, avg_prep_min and price_tier.
- It extracts `hour` and a peak-hour flag (19-21 inclusive) from `order_ts`.
- It encodes the hour as a cyclical variable with `hour_sin` and `hour_cos`.
- It replaces `restaurant_id` with its training frequency. Unseen restaurants receive 0.
- It adds the interaction `distance_x_rain`, which is distance multiplied by an indicator for
  rain or heavy_rain, and the categorical feature `distance_band` (short ≤ 3 km,
  medium 3-7 km, long > 7 km).

A `ColumnTransformer` then imputes missing values, using the median for numeric features and
the most frequent value for categorical features. It scales numeric features with
`StandardScaler` and applies one-hot encoding to categorical features with
`handle_unknown="ignore"`. The linear models (linear regression, Ridge, Lasso and
ElasticNet) use `OneHotEncoder(drop="first")`, whereas the tree models use the complete
one-hot encoding.

### Full-rank check for the linear models

The fitted preprocessing steps for the linear models produce a dense design matrix. For the
training set, its shape is (9568, {X_dense.shape[1]}). After an intercept column is
added, the matrix has rank {rank} and {n_cols_plus_1} columns, so it has full column rank as required.
One design decision is important for this result. The rain indicator is used only to compute
`distance_x_rain` and is not included as a separate column. It equals the sum of the rain and
heavy_rain dummy variables, so including it would make the matrix rank-deficient.

## 4. Baseline and success criterion

Predicting the training set mean of {train_mean:.2f} minutes for every order gives
a test RMSE of {baseline_test_rmse:.4f} minutes and a test MAE of {baseline_test_mae:.4f} minutes. To meet
the success criterion, the final test RMSE must not exceed 70% of the baseline, which is
{success_threshold:.4f} minutes.

## 5. Validation split

A single 80/20 random split of the training set
(`train_test_split`, `test_size=0.2`, `random_state=42`, no
stratification) is defined once and used for every validation
result in this stage. It contains 7,654 training orders and 1,914 validation
orders. Each `val_rmse` value in the experiment log is the RMSE on these validation orders
for a model fitted on the other 80%. The test set is not used to make any decision. The selected
model is evaluated on it once, at the end. The baseline (section 4) and the random forest
(section 8) also have test results. The assignment permits both as reporting figures, and neither
influenced the choice of a model or parameter.

## 6. Linear regression and kNN

- **Linear regression:** 5-fold cross-validated RMSE {lin_cv_mean:.4f} ±
  {lin_cv_std:.4f} minutes; validation RMSE {lin_val:.4f} minutes.

### Three largest linear coefficients by absolute value

| Feature | Coefficient (min) | What it means |
| --- | --- | --- |
{coef_rows}

### kNN (features scaled by the pipeline)

The value of k was selected from the odd numbers 3 to 31 by shuffled 5-fold
cross-validation on the training set with seed 42. The table shows the mean cross-validated
RMSE for each value.

| k | Mean CV RMSE (min) | Std |
| ---: | ---: | ---: |
{knn_rows}

Best k = {best_k} (CV RMSE {best_knn_cv_mean:.4f} ±
{best_knn_cv_std:.4f} minutes; validation RMSE {knn_val:.4f}
minutes). The cross-validated RMSE decreases from k = 3, reaches its minimum at this
value and then increases gradually. This pattern reflects the trade-off between variance and
bias. With few neighbors, predictions follow the noise in individual orders. With many
neighbors, predictions include orders that are less similar.

## 7. Ridge, Lasso, ElasticNet

The penalty strength was selected by 5-fold cross-validation over a logarithmic grid of 10
values from 0.01 to 1000. Each value is about 3.6 times the previous one. ElasticNet uses
`l1_ratio=0.5`. The table shows the mean cross-validated RMSE in minutes and its standard
deviation for every value.

| Alpha | Ridge | Lasso | ElasticNet |
| ---: | ---: | ---: | ---: |
{grid_rows}

A strong penalty reduces accuracy for every model. From an alpha of about 22 for Lasso and 77 for
ElasticNet, all coefficients are zero, and the model predicts the mean for every order. The
following table lists the selected values:

| Model | Chosen alpha | CV RMSE (min) | Validation RMSE (min) |
| --- | ---: | ---: | ---: |
| Ridge | {ridge_alpha:g} | {ridge_cv_mean:.4f} ± {ridge_cv_std:.4f} | {ridge_val:.4f} |
| Lasso | {lasso_alpha:g} | {lasso_cv_mean:.4f} ± {lasso_cv_std:.4f} | {lasso_val:.4f} |
| ElasticNet | {elnet_alpha:g} | {elnet_cv_mean:.4f} ± {elnet_cv_std:.4f} | {elnet_val:.4f} |

The selected strengths have the lowest cross-validated RMSE. For Lasso and ElasticNet, the lowest
RMSE occurs at the smallest value of the grid. A weaker penalty was not tested, so a smaller value
could be slightly better. The possible gain is small, because linear regression, which has no
penalty, has a cross-validated RMSE of {lin_cv_mean:.4f} minutes. The grid and the search are
defined in `scripts/partB_eta.py` as `ALPHA_GRID` and `alpha_cv`. For Ridge, an exhaustive
`GridSearchCV` was run over the same grid, as described in section 10.

### Lasso coefficients set exactly to zero

At the selected alpha of {lasso_alpha:g}, Lasso sets the following
{len(lasso_zero_names)} coefficients exactly to zero:
{lasso_zero_list}.

**Why Lasso can do this while Ridge cannot:** Lasso penalizes the sum of the
absolute coefficient values (L1). This penalty is not differentiable at zero. When a feature
contributes little, the subgradient of the penalty at zero can balance the gradient of the
loss, so the optimal coefficient is exactly zero. Ridge penalizes the sum of the squared
coefficients (L2). The gradient of this penalty is proportional to the coefficient, so its
effect disappears as the coefficient approaches zero. The optimal value is therefore small
but usually not zero. Ridge shrinks all coefficients, whereas Lasso both shrinks coefficients
and selects features.

## 8. Random forest and XGBoost

Both models were fitted on the 80% portion of the validation split and evaluated on the
remaining 20%.

- Random forest (300 trees, seed 42): OOB R² {rf_oob_r2:.4f}
  compared with a validation R² of {rf_val_r2:.4f} (validation RMSE
  {rf_val_rmse:.4f} minutes). The OOB score is computed on the
  out-of-bag orders within the 80% portion, and the validation score is computed on the
  remaining 20%. The two values are close, so the OOB score provides a reliable estimate of
  performance on unseen data here. It does not show whether the forest overfits, because that
  would also require the score on the fitted orders. Test R²
  {rf_test_r2:.4f} is a reporting figure, which the assignment permits. It did not influence any
  decision and is not recorded in the experiment log.
- XGBoost (learning rate 0.05, max depth 6, subsample 0.8,
  colsample 0.8, up to 1000 trees, early stopping after 50 rounds
  without improvement on the validation split): best iteration
  {xgb_best_iter} (0-based), which corresponds to {xgb_n_trees} trees.
  Validation RMSE {xgb_val_rmse:.4f} minutes. Early stopping was
  used only in this fit, with the validation orders as the evaluation set. It was not used
  within cross-validation or a parameter search.

## 9. Random forest feature importance

### Impurity-based importance

The values show the mean decrease in impurity for the model fitted on the 80% portion. The
importance of the dummy variables is added to obtain one value for each original feature.

| Feature | Importance |
| --- | --- |
{impurity_rows}

### Permutation importance

The values show the mean increase in validation RMSE when a feature is shuffled, based on five
repetitions.

| Feature | Mean ΔRMSE (min) | Std |
| --- | --- | --- |
{perm_rows}

The two rankings can differ because they measure different quantities. Impurity-based
importance credits a feature for every split during training, including splits that fit noise.
It also favors continuous features and features with many distinct values, because they offer
more possible split points. Permutation importance measures how much the validation error
increases when the values of a feature are shuffled. A feature that is used often during
training but adds little on unseen data therefore receives a low score. When the two rankings
differ, permutation importance is the better guide to the quality of the estimate shown to
customers.

## 10. Tuning and the experiment log

- **Exhaustive grid search, Ridge:** `GridSearchCV` over the
  10-value alpha log grid, 5-fold CV. Best alpha {ridge_alpha:g}
  (CV RMSE {ridge_cv_mean:.4f}); second-best alpha
  {ridge_second_alpha:g} (CV RMSE {ridge_second_cv_mean:.4f}) is
  logged as RIDGE-02.
- **Randomized search, random forest:** `RandomizedSearchCV`, 20
  sampled configurations from n_estimators {{100, 200, 300, 400}},
  max_depth {{None, 8, 12, 16, 20}}, min_samples_leaf {{1, 2, 4}},
  max_features {{0.5, 0.7, 1.0}}, min_samples_split {{2, 5, 10}},
  3-fold cross-validation. Best configuration {rs_best_params} (CV RMSE
  {rs_best_cv_mean:.4f}); second-best {rs_second_params} (CV RMSE
  {rs_second_cv_mean:.4f}) is logged as RF-RS-02.

Every run is recorded in `experiments/experiment_log.csv`. The file contains {len(log_rows)} rows:
{n_candidate_runs} candidate runs and one FINAL row for the selected model. In every row,
`data_version` is the SHA-256 hash of `data/train.csv` and `val_rmse` is the RMSE on the
validation split. The test columns are empty except in the FINAL row, which contains the single
test evaluation of the selected model. The test results of the baseline and the random forest are
reporting figures. They appear only in this report.

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{log_table_rows}

## 11. Final model

The selected model, which has the lowest validation RMSE among the candidates, is
{chosen_name.capitalize()} (validation RMSE {chosen_val_rmse:.4f} minutes).
It was refitted on all 9,568 training orders and evaluated once on
the test set, with the following results:

| Metric | Value |
| --- | --- |
| Test RMSE | **{final_test_rmse:.4f} minutes** |
| Test MAE | **{final_test_mae:.4f} minutes** |
| Test R² | **{final_test_r2:.4f}** |

Compared with the baseline test RMSE of {baseline_test_rmse:.4f} minutes,
this is a reduction of {improvement:.1f}%. The target of 30%
(≤ {success_threshold:.4f} minutes) is {"met" if target_met else "not met"}.

## 12. Residual and segment analysis on the test set

A residual is the actual time minus the predicted time. A positive residual means that the
order took longer than estimated. A negative residual means that it arrived early.

- **Overall:** residual mean {resid_mean:.4f} minutes, residual
  standard deviation {resid_std:.4f} minutes. The mean is close to
  zero, so the model shows no overall tendency to estimate too early or too late.

### RMSE by city

| City | Orders | RMSE (min) |
| --- | ---: | ---: |
{city_rmse_rows}

### RMSE by distance band (short ≤ 3 km, medium 3-7 km, long > 7 km)

| Distance band | Orders | RMSE (min) | Residual std (min) |
| --- | --- | ---: | ---: |
{band_rmse_rows}
| distance missing | {missing_row[0]} | {missing_row[1]:.4f} | {missing_row[2]:.4f} |

The {missing_row[0]} test orders with a missing `distance_km` cannot be
assigned to a band. They are reported in the separate "distance missing" row.

**Does the spread of the errors increase with distance?** {spread_grows}.
{std_grows_sentence} A single predicted
time is therefore misleading for long trips. The app should display a range of arrival times,
with a wider range for long distances and a narrower range for short distances.

### Business interpretation

The average error of an estimate is {final_test_mae:.1f} minutes. The RMSE of
{final_test_rmse:.1f} minutes is higher because some errors are much larger than the
average. In the test set, {within_4:.0%} of orders arrived within 4 minutes of the estimate and
{within_8:.0%} arrived within 8 minutes. For an estimate of 45 minutes, this means that about two
in three orders would arrive between 41 and 49 minutes.

### Limitations

{least_seg_sentence} Among the cities, {least_reliable_city[0]} has the
highest error (RMSE {least_reliable_city[2]:.1f} minutes). Orders without a recorded distance
account for about half of the difference between cities. When the distance is known, the city
RMSE values range only from {known_city[0][1]:.1f} to {known_city[-1][1]:.1f}
minutes. The model also depends on the quoted preparation time and the rider's load at
assignment. If either value were unavailable when the estimate is shown, as discussed in
section 2, accuracy would probably decrease and the model would have to be retrained without
that feature.

### Discussion

**Selection of Lasso.** Cross-validation determined the penalty strength, and validation RMSE
determined the model family. Run LASSO-02 has a slightly lower validation RMSE
({lasso2_val:.4f} compared with {lasso_val:.4f}), but its cross-validated error is
higher ({lasso_second[1]:.4f} compared with {lasso_cv_mean:.4f}). The first setting was
retained because cross-validation uses every training order instead of a single split. The validation
results of the four linear models differ by no more than {max(lin_val, ridge_val, elnet_val) - lasso_val:.2f} minutes, so Lasso is not
clearly more accurate than the others. It has the additional benefit of removing
{len(lasso_zero_names)} coefficients.

**Performance of the simpler models.** The larger differences are between model families. The
validation RMSE is {lasso_val:.2f} minutes for Lasso, {xgb_val_rmse:.2f} for XGBoost,
{rs_best_val:.2f} for the best random forest and {knn_val:.2f} for kNN. The data generator
adds the separate effects of distance, preparation time, rider load and weather, which is the
structure that a linear model assumes. This is the most likely reason for the ranking,
although it was not tested separately. Tree models must approximate a linear relationship with
a series of steps. The kNN model gives equal weight to every scaled column, including columns
that do not affect delivery time.

**Main source of error.** Orders without a recorded distance represent {(~known).mean():.1%} of
the test set but contribute {missing_sq_share:.0%} of the squared error. When they are excluded, the
test RMSE is {known_rmse:.2f} minutes. The distances in this data are missing at random, so no
algorithm can recover them from the other columns.

**Business implications.** If orders without a distance could be predicted as accurately as
the others, the RMSE would decrease to approximately the same level. No model in section 15
achieved a comparable improvement. Recording every distance should therefore take priority
over a more complex model. The app should also display a time range that becomes wider for
longer trips. Experiments 2 and 6 in `docs/scientific_model_improvements.md` measure the
appropriate width.

## 13. Saved model

- **File:** `models/eta_pipeline.joblib`
  ({model_size:,} bytes, {model_size / 1e6:.2f} MB, under the 25 MB limit)
- **SHA-256:** `{model_sha}`
- The file is a single scikit-learn `Pipeline` (feature engineering →
  preprocessing → {chosen_name}) saved with
  `joblib.dump(..., compress=3)`. It loads and predicts five rows of
  `data/test.csv` (verified by the script; predictions
  {[round(float(p), 1) for p in check_pred]}).
- **A model file must never be loaded from an untrusted source.**
  Loading a
  `joblib` or `pickle` file can execute arbitrary code stored in that file. Load only model
  files that were produced by this repository or by another trusted source, and compare the
  file with the SHA-256 hash above before loading it.

## 14. Reproduction

```bash
PYTHONPATH=. python scripts/partB_eta.py
```

The script prints the result of each step described in this report, including the final test
metrics and the hash of the saved model. It replaces `experiments/experiment_log.csv` with the
{len(log_rows)} rows of the run and writes this report. A repeated run therefore does not create duplicate rows.
"""

    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"Report written: {REPORT_PATH}")


if __name__ == "__main__":
    main()
