# Environment and Dependencies

This document was created on 13 December 2026. All commands below were executed, and the output was
recorded from these runs.

## Interpreter

The project requires Python 3.12 (`requirements.txt` line 1). The computer had only CPython 3.13.0. Four
required libraries do not provide a package for this version, so the project could not be run. This was
verified with a test that did not install anything:

| Package | cp313 wheel |
| --- | --- |
| `numpy==1.26.4` | none |
| `pandas==2.1.4` | none |
| `scipy==1.11.4` | none |
| `scikit-learn==1.3.2` | none |
| `xgboost`, `torch`, `shap`, `imbalanced-learn`, `joblib` | available |

**Decision: Install Python 3.12 and keep the library versions.** An upgrade to numpy 2.x could make the
saved scikit-learn 1.3.2 models unusable and change the reported results.

CPython 3.12.16 was installed in the user profile with the environment manager `uv`. Administrator access
was not required, and the existing installation of Python 3.13 was not changed:

```
uv python install 3.12
-> Installed Python 3.12.16
<user profile>\uv\python\cpython-3.12.16-windows-x86_64-none\python.exe
```

The virtual environment of the project is `.venv/` in the repository root, which is excluded from Git:

```
<uv 3.12.16>\python.exe -m venv .venv
.venv\Scripts\python.exe -V  ->  Python 3.12.16
```

## Version conflict between SHAP and NumPy

The original `requirements.txt` stated that a new installation "prints a dependency conflict warning for
shap but installs the pinned versions as listed". With pip 26.3.1, the installation stops with the error
`ResolutionImpossible`. The reason is that `shap 0.54.1` requires `numpy>=2`, whereas `pandas 2.1.4`,
`scipy 1.11.4` and `scikit-learn 1.3.2` require `numpy<2`.

**Solution.** This solution replaces an earlier installation with `--no-deps`. Tests showed that no `shap`
release supports both numpy 1.26.4 and XGBoost 3.4.1. Every release from 0.50 onward requires `numpy>=2`,
and version 0.49.1 cannot read XGBoost 3.x models. XGBoost can calculate the same exact TreeSHAP values
with `pred_contribs=True`, and the results of both methods were identical (maximum difference 0.0).
`shap` is therefore no longer listed in `requirements.txt`. The module `src/explain.py` uses the library
if it is installed and the XGBoost implementation otherwise.

All packages can now be installed with one command and without conflicts:

```
pip install -r requirements.txt   ->  exit 0
pip check                         ->  No broken requirements found.
```

The project verifies that the SHAP values and the base value add up to the log-odds prediction of XGBoost
within a tolerance of 1e-4 (`scripts/partB_cancel.py`). The same check was applied to a synthetic XGBoost
model with numpy 1.26.4:

```
row 0: diff 1.97e-07
row 1: diff 2.79e-07
row 2: diff 1.60e-07
worst 2.79e-07  vs tolerance 1e-4  ->  PASS
```

## Installed versions

The following versions were recorded with `pip freeze` on 13 December, before `shap` was removed from the
requirements. All nine libraries have the required versions, and torch is the CPU version.

| Library | Installed |
| --- | --- |
| numpy | 1.26.4 |
| pandas | 2.1.4 |
| scipy | 1.11.4 |
| scikit-learn | 1.3.2 |
| xgboost | 3.4.1 |
| joblib | 1.6.0 |
| imbalanced-learn | 0.13.0 |
| shap | 0.54.1 |
| torch | 2.15.0+cpu (CUDA: None, 8 CPU threads) |

The libraries for Parts D and E were installed later and are listed with their versions in
`requirements.txt`.

## Verification of the saved models

All three model files can be loaded in this environment. New predictions reproduce the reported results:

| Model file | Check | Result |
| --- | --- | --- |
| `models/eta_pipeline.joblib` | predict on `data/test.csv` (2,392 rows) | RMSE **4.9176**, MAE **3.5317**, R2 **0.8888**, identical to the report |
| `models/cancel_pipeline.joblib` | `predict_proba`, threshold 0.10 from `cancel_threshold.json` | TP 94, FP 338, FN 63, TN 1897; cost **INR 5280.10** per 1,000, identical to the report |
| `models/cancel_mlp.pt` | `torch.load` state dict | can be loaded. The 4,867 values consist of 4,673 trainable parameters and 194 BatchNorm buffers, which matches the report |
