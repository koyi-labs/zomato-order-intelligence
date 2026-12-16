"""TreeSHAP values for XGBoost models without a required `shap` dependency.

The project uses numpy 1.26.4, because the saved scikit-learn 1.3.2 pipelines
were created with it and pandas 2.1.4, scipy 1.11.4 and scikit-learn 1.3.2
require numpy<2. Every `shap` release from 0.50 onward requires `numpy>=2`.
Version 0.49.1 does not have this requirement, but it cannot read XGBoost 3.x
models:

    ValueError: could not convert string to float: '[5.0333333E-1]'

The required packages and `shap` can therefore not be installed together with a
standard `pip install` (see docs/environment.md).

XGBoost can calculate exact TreeSHAP values with `pred_contribs=True`, which is
the algorithm that the `shap` library uses for XGBoost models. In a test with an
identical model, the maximum absolute difference between both results was 0.0 and
the base values were equal. This module uses the `shap` library if it is
installed and the XGBoost implementation otherwise.
"""

import numpy as np


def tree_shap_values(xgb_model, X):
    """Return (shap_values, base_value) for a binary XGBoost classifier.

    `shap_values` has shape (n_samples, n_features) and `base_value` is the
    scalar log-odds margin baseline, so that for every row

        base_value + shap_values[i].sum() == margin(X[i])

    holds within floating-point tolerance. `X` must be the transformed numeric
    matrix in the format used to fit the model and not a raw DataFrame.

    Uses the `shap` library if it is installed and the exact TreeSHAP method of
    XGBoost otherwise. Both methods return identical values.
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
    # binary XGBoost classifier. Older versions return a list or a 3-D array
    # with one entry per class.
    if isinstance(sv, list):
        return np.asarray(sv[1]), float(np.asarray(ev).ravel()[1])
    sv = np.asarray(sv)
    if sv.ndim == 3:
        return sv[:, :, 1], float(np.asarray(ev).ravel()[1])
    return sv, float(np.asarray(ev).ravel()[0])


def _native_tree_shap(xgb_model, X):
    """Calculate exact TreeSHAP values with XGBoost, without the `shap` library."""
    import xgboost as xgb

    booster = xgb_model.get_booster() if hasattr(xgb_model, "get_booster") else xgb_model
    contribs = booster.predict(xgb.DMatrix(X), pred_contribs=True)
    contribs = np.asarray(contribs)
    if contribs.ndim == 3:  # multiclass: (n, n_classes, p+1)
        contribs = contribs[:, 1, :]
    # The final column is the bias/base term, identical for every row.
    return contribs[:, :-1], float(contribs[0, -1])


def shap_backend():
    """Return the name of the backend that `tree_shap_values` uses."""
    try:
        import shap
        return f"shap library {shap.__version__} (TreeExplainer)"
    except ImportError:
        import xgboost
        return f"XGBoost {xgboost.__version__} built-in TreeSHAP (pred_contribs)"
