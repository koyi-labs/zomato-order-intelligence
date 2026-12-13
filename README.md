# Zomato Order Intelligence Platform Capstone Project

A food-delivery platform handles thousands of orders every hour, and each
order triggers decisions in well under a second: how long the food will take
to reach the customer, whether the order is likely to fall apart before it
is delivered, which restaurants to show, and how a worried customer gets an
answer when something goes wrong. This repository builds one reproducible,
production-minded system for those decisions: a cleaned and audited order
dataset; a delivery-time (ETA) regression model; a cancellation-risk
classifier for a rare positive class, plus a neural-network challenger; a
customer segmentation, anomaly detection and restaurant recommender; an
LLM-powered support assistant with retrieval and guardrails; and a served,
containerised, monitored, fairness-checked API around all of it.

The scenario is a fictional exercise. All data is synthetic, produced by
`data/generate_data.py`; no real Zomato data, policy or system is involved.

## Status

- **Part A Data foundation and statistical audit: DONE** (see
  `reports/partA_data_audit.md`).
- **Part B Stage 1 ETA (delivery-time) regression: DONE** (see
  `reports/partB_eta_model.md`; final model Lasso, test RMSE 4.92 min,
  66.7% below baseline).
- **Part B Stage 2 Cancellation-risk classifier: DONE** (see
  `reports/partB_cancel_risk.md`; final model logistic regression,
  threshold 0.10 by business cost, test cost INR 5,280 per 1,000
  orders vs INR 7,268 at 0.5).
- **Part B Stage 3: Neural challenger: DONE** (see
  `reports/partB_neural_challenger.md`; PyTorch MLP 36→64→32→1, best
  epoch 13, validation PR-AUC 0.3071; on test at threshold 0.10 it
  loses to logistic regression on PR-AUC and cost, so Stage 2 stays
  the production model).
- **Part C: Customer intelligence: DONE** (see
  `reports/partC_customer_intelligence.md`; K-Means K=3 by WCSS elbow
  and Dunn peak, isolation forest F1 0.975 at contamination 0.01,
  item-based recommender test RMSE 1.0055 vs global-mean 1.1751).
- **Part D: Support assistant: DONE** (see
  `reports/partD_support_assistant.md`; triage done: zero-shot
  accuracy 0.8900, few-shot 0.5600 on 100 sampled tickets with the
  deterministic stub model; retrieval done: hybrid Hit Rate@3
  0.7500, MRR 0.7177 on 16 golden questions; RAG, guardrails and
  judge done: answered 15 of 16, correct citation 10 of 15, judge
  mean 4.1875 of 5, adversarial inputs blocked 4 of 5 with the
  allowed one a normal control question).
- Part E: not yet built.

## Repository layout

| Path | Contents |
| --- | --- |
| `README.md` | This file |
| `requirements.txt` | Pinned dependencies |
| `Dockerfile`, `.dockerignore`, `.gitignore` | Packaging (Dockerfile in Part E) |
| `data/` | `generate_data.py` and every generated file; `train.csv`, `test.csv`, `train_imputed.csv`, `test_imputed.csv` (Part A) |
| `src/` | `cleaning.py`, `features.py` and other importable modules |
| `scripts/` | One runnable script per Part (`partA_*.py`, `partB_*.py`, ...) |
| `reports/` | One Markdown report per Part/stage |
| `experiments/` | `experiment_log.csv` |
| `models/` | Saved models and thresholds (each under 25 MB) |
| `prompts/` | Triage, RAG answer and judge prompt templates |
| `app/` | FastAPI application (`main.py`) |
| `guardrails/` | `input_guard.py`, `output_guard.py` |
| `mlops/` | `pipeline_gates.py`, `monitoring.py`, `drift.py` |
| `tests/` | `api_checks.py` |
| `docs/` | `verification_log.md`, model cards, `decisions.md` |
| `logs/` | `predictions.jsonl` (written when the API runs; gitignored) |
| `chroma_store/` | Persisted Chroma collection (gitignored; rebuilt by `scripts/partD_build_index.py`) |

## Data dictionary

### orders.csv (raw, deliberately dirty)

| Column | Meaning |
| --- | --- |
| order_id | Order identifier |
| customer_id | Joins to customers.csv |
| restaurant_id | Joins to restaurants.csv |
| order_ts | Order time, stored as text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | City, with inconsistent case, stray spaces and the spelling "Bangalore" |
| items | Number of items |
| order_value_inr | Basket value in Indian Rupees; some rows stored as text such as "INR 1,240" |
| distance_km | Restaurant-to-customer distance in km |
| prep_time_min | Kitchen preparation time in minutes |
| rider_load | Orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text "NA" (missing) |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | Target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaky, never a feature) |

### Other files

- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1-3).
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden behavioural segments; used in Part C).
- `interactions.csv`: user_id, restaurant_id, rating (1-5). A separate rating panel  user_id is NOT the customer_id of customers.csv.
- `tickets.csv`: ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account).
- `help_center.json` / `golden_set.json`: 18 policy documents (doc_id, text) and 16 questions with the expected_doc_id that answers each.
- `anomaly_truth.csv`: order_id of the 120 orders into which an abnormal basket (25-39 items, INR 14,000-40,000) was injected. Used only to score anomaly detectors in Part C.
- `train.csv` / `test.csv`: Part A 80/20 split (seed 42, stratified on cancelled), including the `is_value_outlier` flag; missing values kept.
- `train_imputed.csv` / `test_imputed.csv`: same split with training only median/mode imputation applied; zero missing values.

## Reproduction (run from the repository root)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partB_neural.py
PYTHONPATH=. python scripts/partC_customer_intelligence.py
PYTHONPATH=. python scripts/partD_triage.py
PYTHONPATH=. python scripts/partD_retrieval.py
PYTHONPATH=. python scripts/partD_rag.py
```

Expected output, one line per command:

- `python data/generate_data.py` prints:
  `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400`
  `cancel rate (clean): 0.0653 | restaurants 240 | customers 1800`
  `interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16`
- `PYTHONPATH=. python scripts/partA_clean_and_audit.py` prints the cleaning
  log (`Raw: rows=12400, missing_cells=1245` ... `Cleaned rows: 11960`),
  split sizes (`Train rows: 9568 | Test rows: 2392`), outlier flags
  (`train: 124, test: 30`), merge checks (`left_only, restaurant: 0,
  customer: 0`), the NumPy/pandas agreement
  (`max abs difference: 1.07e-13`) and the four hypothesis-test results,
  then `Report written: reports/partA_data_audit.md`.
- `PYTHONPATH=. python scripts/partB_eta.py` prints the data version
  (`data_version (SHA-256 of data/train.csv):
  00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`),
  the full-rank check (`Full-rank check: rank=32, columns+1=32`), the
  baseline (`Baseline (train mean 53.92 min): test RMSE 14.7496 |
  success threshold (30% cut) 10.3247`), the linear coefficients, the
  kNN best k (`kNN best k=15 (CV RMSE 6.9267)`), the chosen
  regularisation strengths, the random-forest OOB vs validation R²
  (`RF OOB R2 0.8680 | val R2 0.8647 | test R2 0.8654`), the XGBoost
  best iteration (`XGBoost best iteration 159 (160 trees) | val RMSE
  4.9706`), the chosen model (`Chosen model by validation RMSE: lasso
  (val RMSE 4.7789)`), the FINAL test metrics (`FINAL lasso: test RMSE
  4.9176 | MAE 3.5317 | R2 0.8888`), the residual/segment tables, the
  saved model (`Model saved: models/eta_pipeline.joblib (3,468 bytes,
  0.00 MB) SHA-256
  587c9e11fe522d71ff79a51902271ddac3d8efc2930442f3a54476eeb6eff6f7`),
  and `Report written: reports/partB_eta_model.md`. It appends 14 rows
  to `experiments/experiment_log.csv`.
- `PYTHONPATH=. python scripts/partB_cancel.py` prints the class counts
  (`Train positives (cancelled=1): 626 (0.0654) | Test positives: 157
  (0.0656)`), the dummy accuracy (`0.9344`) and no-skill PR-AUC
  (`0.0656`), the leakage-demo ROC-AUC (`0.9979`), both
  logistic-regression metric sets with the hand-computed check, the
  five-approach CV table (`Best by mean CV PR-AUC: Logistic regression
  (default) (0.2626)`; near-tie YES), the pruned and unpruned tree
  PR-AUCs with the root Gini check (`Root Gini by hand: 0.122292 |
  library: 0.122292`), the threshold sweep (`best threshold 0.10 cost
  INR 5676.73 per 1,000 orders`), the test cost at that threshold
  (`INR 5280.10 / 1,000`) and at 0.5 (`INR 7267.98 / 1,000`), the SHAP
  top five with the three explained orders, and the saved model
  (`Model saved: models/cancel_pipeline.joblib (3,574 bytes, 0.00 MB)
  SHA-256 4c01d8dbd123017e7ae65b16928506c603c51282ba4bf27a1b16ddd27fe39386`),
  then `Report written: reports/partB_cancel_risk.md`.
- `PYTHONPATH=. python scripts/partB_neural.py` prints the split sizes
  (`Subtrain: 7654 rows, 501 cancelled (0.0655)`, `Validation: 1914
  rows, 125 cancelled (0.0653)`), the input dimension
  (`Preprocessed input dimension: 36 (15 numeric + 21 one-hot)`), the
  parameter count check (`Parameters by formula: 4673; by
  sum(p.numel()): 4673`), `pos_weight = 7153/501 = 14.2774`, one line
  per epoch (train loss, validation PR-AUC, learning rate) ending with
  early stopping (`Best epoch 13: val PR-AUC 0.3071 (epochs run:
  21)`), the saved model (`Saved models/cancel_mlp.pt (24.6 KB)`), the
  reload check (`max |logit difference| on validation = 0.000e+00`),
  the test comparison at threshold 0.10 (`MLP: PR-AUC 0.2677,
  precision 0.0725, recall 0.9745, cost INR 12466.56/1000` vs `LR:
  PR-AUC 0.3387, precision 0.2176, recall 0.5987, cost INR
  5280.10/1000`), then `Report written:
  reports/partB_neural_challenger.md`.
- `PYTHONPATH=. python scripts/partC_customer_intelligence.py` prints
  the K table (`K=3: WCSS 900.6, Dunn 0.3342, sizes [338, 842, 620]`),
  the K choice (`WCSS elbow at K=3 (74.9% drop from K=2); Dunn peak at
  K=3`), the three segment profiles, PCA variance (`components for
  95%: 3`), the anomaly scores (z-score flagged 120, precision/recall
  1.0; IQR flagged 156, F1 0.8696; isolation forest at contamination
  0.01 flagged 120, F1 0.975, with 0.005/0.02 sensitivity), the
  recommender results (`sparsity 0.9178`, `global-mean RMSE 1.1751,
  item-based RMSE 1.0055`, top-5 lists for users 1-3), then `Report
  written: reports/partC_customer_intelligence.md`.

- `PYTHONPATH=. python scripts/partD_triage.py` prints the evaluation
  size (`eval tickets: 100 (seed 42)`), the example check (`few-shot
  examples: 12, text-disjoint from eval: True`), both accuracies
  (`zero-shot accuracy: 0.8900, invalid: 0`; `few-shot accuracy:
  0.5600, invalid: 0`), then `wrote
  reports/partD_support_assistant.md`.

- `PYTHONPATH=. python scripts/partD_retrieval.py` prints
  `docs 18 | golden questions 16`, then Hit Rate@3 and MRR for
  dense, BM25, hybrid and reranked retrieval (hybrid and reranked
  Hit Rate@3 0.7500, MRR 0.7177), then the rank 1 misses.

Every script reads and writes paths relative to the repository root, fixes
every random seed it uses to 42 (the data generator keeps its own seed
2026), and prints the key numbers that the matching report quotes.

## Free-path choices

- Part A needs only NumPy, pandas, SciPy and scikit-learn all free and
  open source, no account needed. Python 3.12, CPU only.
- Part B Stage 1 adds XGBoost and joblib, both free and open source.
- Part B Stage 2 adds imbalanced-learn (SMOTE) and SHAP, both free and
  open source. SHAP 0.54.1 is pinned: its package metadata declares
  numpy>=2, but it runs correctly with the pinned numpy 1.26.4
  (verified in this stack); shap 0.49.1 cannot read XGBoost 3.x model
  dumps, which is why the newer pin is required.
- Part B Stage 3 adds PyTorch, free and open source, CPU only. The
  pinned `torch==2.15.0` installs from PyPI; the much smaller CPU wheel
  installs with
  `pip install --index-url https://download.pytorch.org/whl/cpu torch`
  (that is how this project's environment was built: torch 2.15.0+cpu).
- Later Parts will use the free local paths from the brief: a small
  open-source instruction-tuned model (or the deterministic stub if the
  machine cannot run it), a free sentence-embedding model (or TF-IDF if the
  download is blocked), ChromaDB in-process, and Docker Engine / Docker
  Desktop (free for personal use and education). No paid API is required
  anywhere in this project.

## How a new engineer runs the API

Part E. Until then, the only runnable pieces are the data generator, the
Part A audit script, the Part B Stage 1 ETA, Stage 2 cancellation and
Stage 3 neural-challenger scripts, and the Part C customer-intelligence
script above.
