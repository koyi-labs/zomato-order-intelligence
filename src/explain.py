"""SHAP values for XGBoost models, calculated with `shap.TreeExplainer`.

The saved scikit-learn 1.3.2 pipelines require numpy<2. The newest `shap` release
that supports numpy<2 is 0.49.1, which is the pinned version. It cannot read models
from XGBoost 3.x without help, because the two packages store one number
differently. XGBoost 3.x writes the parameter `base_score` as a list in text form,
such as "[4.99E-1]", and `shap` 0.49.1 expects the plain number "4.99E-1":

    ValueError: could not convert string to float: '[4.9992394E-1]'

`tree_explainer` removes the brackets while `shap` reads the model. It changes
neither the trees nor the value of the parameter.

For XGBoost models, `shap` calls the TreeSHAP algorithm of XGBoost internally. The
values are therefore the same as those of `predict(..., pred_contribs=True)`, which an
earlier version of this module used directly.
"""

from unittest import mock

import numpy as np
import shap
from shap.explainers import _tree


def _read_model(fd, _original=_tree.decode_ubjson_buffer):
    """Decode a saved XGBoost model and write `base_score` as a plain number."""
    model = _original(fd)
    params = model["learner"]["learner_model_param"]
    values = str(params["base_score"]).strip("[]").split(",")
    assert len(values) == 1, "only models with one output are supported"
    params["base_score"] = values[0]
    return model


def tree_explainer(xgb_model):
    """Return a `shap.TreeExplainer` for a binary XGBoost 3.x classifier."""
    with mock.patch.object(_tree, "decode_ubjson_buffer", _read_model):
        return shap.TreeExplainer(xgb_model)


def tree_shap_values(xgb_model, X):
    """Return (shap_values, base_value) from `shap.TreeExplainer`.

    `shap_values` has shape (n_samples, n_features), and `base_value` is the expected
    log-odds output. For every row, base_value + shap_values[i].sum() equals the raw
    output of the model within floating-point tolerance. `X` is the preprocessed
    matrix that was used to fit the model.
    """
    explainer = tree_explainer(xgb_model)
    values = np.asarray(explainer.shap_values(np.asarray(X, dtype=np.float64)))
    return values, float(np.ravel(explainer.expected_value)[0])


def shap_backend():
    """Return the name and version of the library that calculates the values."""
    return f"shap {shap.__version__} TreeExplainer"
