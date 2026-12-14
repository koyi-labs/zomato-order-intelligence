"""TreeSHAP values for XGBoost models, without a hard dependency on `shap`.

Why this module exists
----------------------
The project pins numpy 1.26.4, because the saved scikit-learn 1.3.2 pipelines
were serialised against it and because pandas 2.1.4, scipy 1.11.4 and
scikit-learn 1.3.2 all require numpy<2. Every released `shap` from 0.50 onward
declares `numpy>=2`, and the one version that does not, 0.49.1, cannot read
XGBoost 3.x model dumps:

    ValueError: could not convert string to float: '[5.0333333E-1]'

(reproduced in a clean environment; see docs/environment.md). So `shap` and the
pinned stack cannot both be satisfied by a plain `pip install`.

XGBoost computes exact TreeSHAP itself via `pred_contribs=True`, which is the
same algorithm the `shap` library dispatches to for XGBoost models. Verified on
an identical model: maximum absolute difference between the two value matrices
is 0.0, and the base values agree exactly. This module therefore prefers the
`shap` library when it is installed and otherwise uses XGBoost's own
implementation, so the numbers are the same either way and `requirements.txt`
stays installable in one command with no dependency conflicts.
"""

import numpy as np


def tree_shap_values(xgb_model, X):
    """Return (shap_values, base_value) for a binary XGBoost classifier.

    `shap_values` has shape (n_samples, n_features) and `base_value` is the
    scalar log-odds margin baseline, so that for every row

        base_value + shap_values[i].sum() == margin(X[i])

    holds to floating-point tolerance. `X` must already be the transformed
    numeric matrix the model was fitted on, not a raw DataFrame.

    Uses the `shap` library when importable, otherwise XGBoost's built-in exact
    TreeSHAP. Both paths return identical values.
    """
    X = np.asarray(X, dtype=np.float64)
    try:
        import shap  # noqa: PLC0415 - optional, see module docstring
    except ImportError:
        return _native_tree_shap(xgb_model, X)

    explainer = shap.TreeExplainer(xgb_model)
    sv = explainer.shap_values(X)
    ev = explainer.expected_value
    # shap 0.54 returns a plain (n, p) array and a scalar base value for a
    # binary XGBoost classifier; older versions return a list or a 3-D array
    # with one entry per class.
    if isinstance(sv, list):
        return np.asarray(sv[1]), float(np.asarray(ev).ravel()[1])
    sv = np.asarray(sv)
    if sv.ndim == 3:
        return sv[:, :, 1], float(np.asarray(ev).ravel()[1])
    return sv, float(np.asarray(ev).ravel()[0])


def _native_tree_shap(xgb_model, X):
    """Exact TreeSHAP from XGBoost itself; no `shap` install required."""
    import xgboost as xgb

    booster = xgb_model.get_booster() if hasattr(xgb_model, "get_booster") else xgb_model
    contribs = booster.predict(xgb.DMatrix(X), pred_contribs=True)
    contribs = np.asarray(contribs)
    if contribs.ndim == 3:  # multiclass: (n, n_classes, p+1)
        contribs = contribs[:, 1, :]
    # The final column is the bias/base term, identical for every row.
    return contribs[:, :-1], float(contribs[0, -1])


def shap_backend():
    """Name of the backend `tree_shap_values` will use, for reporting."""
    try:
        import shap
        return f"shap library {shap.__version__} (TreeExplainer)"
    except ImportError:
        import xgboost
        return f"XGBoost {xgboost.__version__} built-in TreeSHAP (pred_contribs)"
