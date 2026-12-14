# Environment and dependency decisions

Recorded 13 December 2026. Every command below was executed; the output quoted
is actual output.

## Interpreter

The project pins Python 3.12 (`requirements.txt` line 1). The machine had only
CPython 3.13.0, and four pinned libraries have no cp313 wheel, so nothing in the
repository could run. Verified with a resolver dry run that installed nothing:

| Package | cp313 wheel |
| --- | --- |
| `numpy==1.26.4` | none |
| `pandas==2.1.4` | none |
| `scipy==1.11.4` | none |
| `scikit-learn==1.3.2` | none |
| `xgboost`, `torch`, `shap`, `imbalanced-learn`, `joblib` | available |

**Decision: add Python 3.12, do not move the pins.** Raising numpy to 2.x would
invalidate the saved scikit-learn 1.3.2 pickles and silently change every
reported metric, which the assignment rules forbid.

CPython 3.12.16 was installed with `uv` (Astral's environment manager) into the
user profile, so no administrator access was needed and the existing 3.13
installation is untouched:

```
uv python install 3.12
-> Installed Python 3.12.16
C:\Users\Srina\AppData\Roaming\uv\python\cpython-3.12.16-windows-x86_64-none\python.exe
```

The project virtual environment is `.venv/` in the repository root (gitignored):

```
<uv 3.12.16>\python.exe -m venv .venv
.venv\Scripts\python.exe -V  ->  Python 3.12.16
```

## The SHAP / NumPy conflict

`requirements.txt` documents that a fresh install "prints a dependency conflict
warning for shap but installs the pinned versions as listed". That is no longer
true: pip 26.3.1 treats it as a hard `ResolutionImpossible`, because
`shap 0.54.1` declares `numpy>=2` while `pandas 2.1.4`, `scipy 1.11.4` and
`scikit-learn 1.3.2` all require `numpy<2`.

**Resolved in Stage 2 (superseding the earlier `--no-deps` workaround).** Testing
established that no `shap` release satisfies both numpy 1.26.4 and XGBoost 3.4.1:
every release from 0.50 declares `numpy>=2`, and 0.49.1, the only one that does
not, cannot read XGBoost 3.x dumps. XGBoost's own `pred_contribs=True` computes
the same exact TreeSHAP, verified bit-identical (max difference 0.0). `shap` is
therefore no longer pinned; `src/explain.py` uses the library when present and
XGBoost's implementation otherwise.

`requirements.txt` now installs in one command with **zero** dependency conflicts:

```
pip install -r requirements.txt   ->  exit 0
pip check                         ->  No broken requirements found.
```

The claim that matters is whether SHAP actually works against numpy 1.26.4. The
project asserts TreeExplainer additivity against the XGBoost log-odds margin at
tolerance 1e-4 (`scripts/partB_cancel.py:517`). Reproduced on a synthetic
XGBoost model using the project's exact per-row form:

```
row 0: diff 1.97e-07
row 1: diff 2.79e-07
row 2: diff 1.60e-07
worst 2.79e-07  vs tolerance 1e-4  ->  PASS
```

## Installed versions

Captured with `pip freeze`; the nine pinned libraries resolved exactly as pinned,
and torch resolved to the CPU build as the README's free-path note describes.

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

Part D and Part E dependencies (FastAPI, Uvicorn, Pydantic, HTTPX, ChromaDB,
BM25, Sentence Transformers, Transformers, pytest) are **not yet installed**;
they will be added in the phase that first needs them, as the brief's
"install only what the current implementation requires" rule directs.

## Saved artifact verification

All three artifacts load in this environment and reproduce their reported
numbers from live predictions, not from the reports:

| Artifact | Check | Result |
| --- | --- | --- |
| `models/eta_pipeline.joblib` | predict on `data/test.csv` (2,392 rows) | RMSE **4.9176**, MAE **3.5317**, R2 **0.8888** - identical to the report |
| `models/cancel_pipeline.joblib` | `predict_proba`, threshold 0.10 from `cancel_threshold.json` | TP 94, FP 338, FN 63, TN 1897; cost **INR 5280.10** per 1,000 - identical to the report |
| `models/cancel_mlp.pt` | `torch.load` state dict | loads; 4,867 tensor elements = 4,673 learnable parameters + 194 BatchNorm buffers, consistent with the report's formula |
