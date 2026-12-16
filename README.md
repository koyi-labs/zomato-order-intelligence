# Zomato Order Intelligence

This project builds one system for three decisions a food delivery platform makes
on every order: when the food will arrive, whether the order is likely to be
cancelled, and how to answer a customer who needs help. It covers data cleaning,
modelling, customer analysis, a support assistant, and an API with monitoring and
fairness checks.

This is an academic exercise. All data is synthetic and comes from
`data/generate_data.py`. No real Zomato data, policy or system is involved.

## Results

All figures are on held-out data unless stated otherwise.

| Part | Result | Report |
| --- | --- | --- |
| A. Data | 12,400 raw rows cleaned to 11,960; 9,568 train, 2,392 test | `reports/partA_data_audit.md` |
| B. Delivery time | Lasso, RMSE 4.92 minutes, 66.7% below baseline | `reports/partB_eta_model.md` |
| B. Cancellation | Logistic regression, PR-AUC 0.339 against 0.066 for no skill; threshold 0.10 chosen by cost | `reports/partB_cancel_risk.md` |
| B. Neural challenger | Costs 9% more per order than logistic regression, so it is not served | `reports/partB_neural_challenger.md` |
| C. Customers | 3 segments; abnormal baskets found with F1 1.000 (z-score) and 0.975 (isolation forest); recommender RMSE 1.0055 against 1.1751 | `reports/partC_customer_intelligence.md` |
| D. Assistant | 13 of 16 golden questions cite the right policy; ticket triage accuracy 0.74 | `reports/partD_support_assistant.md` |
| E. Service | API matches offline predictions; release gates pass; fairness check flagged | `reports/partE_serving_and_responsible_ai.md` |

Beyond the assignment, `docs/scientific_model_improvements.md` describes eight further
experiments, and `docs/real_world_operational_scenarios.md` tests twelve simulated
situations, such as heavy rain, broken requests and a failed release check.

## Known problems

- The cancellation model uses `city`, and its selection ratio across cities is
  0.696, below the 0.80 guideline. Removing `city` raises it to 0.921. The served
  model still includes it.
- A small number of abnormal baskets in the training data give order value the wrong
  direction in the cancellation model. For the same number of items, a more expensive
  order receives a lower risk, when it should be higher.
- Three of 16 golden questions receive a real policy that does not answer them.
- The assistant refuses only 1 of 4 test questions that sound like food delivery but
  are not covered by any policy.
- Delivery estimates for orders with no recorded distance are poor (RMSE 13.8
  minutes). The API requires a distance.
- The simulated data is simpler than real orders, so none of these results would
  carry over without new validation.

## Layout

| Path | Contents |
| --- | --- |
| `data/` | Generator, generated files and the train/test split |
| `src/` | Cleaning, features, retrieval, assistant pipeline and judge |
| `scripts/` | Runnable scripts, named by Part |
| `app/` | FastAPI service |
| `guardrails/` | Input and output checks for the assistant |
| `mlops/` | Release gates, monitoring and drift |
| `models/` | Saved models, threshold and ETA confidence bands |
| `prompts/` | Triage, answer, judge and security prompts |
| `experiments/` | Experiment logs |
| `tests/` | API checks |
| `reports/` | One report per Part or stage |
| `reports/metrics/` | Printed output of each evaluation script |
| `docs/` | Source of each reported number (`metric_traceability.md`), verification log, model cards, decisions, rubric matrix, further experiments and scenarios |

`logs/` and `chroma_store/` are created locally and are not committed.

## Setup

Python 3.12, CPU only. No account, API key or paid service is needed.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip
```

Activate the environment, then run everything from the repository root. The first
Part D command downloads two small models. Ticket triage downloads a third.

## Run the API

```bash
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`GET /health` returns `{"status": "ok"}`, and `/docs` lists every endpoint with a
form to try it. Example request body for `/predict/eta` and `/predict/cancel-risk`:

```json
{"restaurant_id": 42, "city": "Pune", "items": 3, "order_value_inr": 450,
 "distance_km": 4.2, "prep_time_min": 18, "rider_load": 2, "weather": "clear",
 "payment_mode": "upi", "promo_used": 0, "order_ts": "2026-02-14 19:30"}
```

With Docker:

```bash
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 zomato-order-intelligence
```

The image does not contain the policy index, so `/support/ask` refuses there and
the prediction endpoints work normally.

## Reproduce the results

The trained models are committed, so Parts C, D and E can be run without
retraining. The Part B scripts overwrite files in `models/`, and `partB_eta.py`
also appends to the experiment log, so run them in a separate copy.

| Command, prefixed with `PYTHONPATH=. python` | Key line printed |
| --- | --- |
| `data/generate_data.py` | `orders.csv rows: 12400` |
| `scripts/partA_clean_and_audit.py` | `Cleaned rows: 11960` |
| `scripts/partB_eta.py` | `FINAL lasso: test RMSE 4.9176` |
| `scripts/partB_eta_improve.py` | `Outcome: STAY, Lasso kept.` |
| `scripts/partB_cancel.py` | `best threshold 0.10 cost INR 5676.73` |
| `scripts/partB_neural.py` | `Best epoch 13` |
| `scripts/partC_customer_intelligence.py` | `item-based RMSE 1.0055` |
| `scripts/partD_build_index.py` | `collection 'help_center' count 18` |
| `scripts/partD_triage.py` | `accuracy 0.7300` then `accuracy 0.7400` (30 to 50 minutes on CPU) |
| `scripts/partD_retrieval_eval.py` | `hybrid`, 0.9375, 0.8411 |
| `scripts/partD_tune_relevance.py` | `Selected answerability threshold: -6` |
| `scripts/partD_oos.py` | `Selected threshold: 0.30` |
| `scripts/partD_rag_eval.py` | `hybrid 16 0 13` |
| `scripts/partD_guardrails.py --model` | `correct action: 8 of 8` |
| `scripts/partD_judge.py` | `accuracy`, 4.3750 |
| `scripts/partD_human_agreement.py` | `original ratings: mean absolute difference 1.8750` |
| `scripts/partE_eta_confidence.py` | `wrote models/eta_confidence.json` |
| `tests/api_checks.py` | `All 29 checks passed.` |
| `mlops/pipeline_gates.py` | `ALL GATES PASSED` |
| `scripts/partE_monitoring_sim.py` | `total errors : 0` |
| `mlops/drift.py` | `distance_km PSI: normal 0.0031 (no drift) -> shifted 4.8945` |
| `scripts/partE_fairness.py` | `selection ratio below 0.80: YES - FLAGGED` |
| `scripts/partE_privacy.py` | `38 fields in 8 files` |
| `scripts/partE_oversight.py` | `upper edge 0.26` |
| `scripts/research_experiments.py` | `Rule met: yes` for experiments 1, 2 and 6 |
| `scripts/research_generation.py` | `Rule met: no` (about 10 minutes on CPU) |
| `scripts/operational_scenarios.py` | `10 of 12 scenarios handled` |

Seeds are fixed at 42, except in the generator, which uses its own seed, 2026. On
Windows the generator writes different line endings. The values are the same.
Two sets of figures can still differ between machines. Neural network figures may change
in the fourth decimal place. In the delivery-time report, the XGBoost challenger (run
`XGB-01`) uses all CPU threads, and its validation RMSE was 4.971 in the recorded run and
4.966 in the fresh-clone run. The tuned XGBoost row in section 15 of that report varies
for the same reason. None of this changes which model is chosen.

## Choices on the free path

- **Ticket triage:** a local Qwen 2.5 0.5B Instruct model.
- **Assistant answers and judge scores:** deterministic stubs. Answers are policy
  text copied word for word.
- **Embeddings:** all-MiniLM-L6-v2, stored in ChromaDB.
- **Re-ranking:** the local cross-encoder ms-marco-MiniLM-L-6-v2.
- **SHAP values:** XGBoost's built-in TreeSHAP, because no `shap` release supports
  both pinned NumPy and XGBoost versions (`docs/environment.md`).
- **Docker:** the image has not been built. Docker is not installed on Windows here,
  and the only Docker Engine on the computer is reserved for other work. The API
  was checked with Uvicorn instead.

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
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden behavioural segments, used in Part C).
- `interactions.csv`: user_id, restaurant_id, rating (1-5). A separate rating panel. Here user_id is not the customer_id of customers.csv.
- `tickets.csv`: ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account).
- `help_center.json` / `golden_set.json`: 18 policy documents (doc_id, text) and 16 questions with the expected_doc_id that answers each.
- `anomaly_truth.csv`: order_id of the 120 orders into which an abnormal basket (25-39 items, INR 14,000-40,000) was injected. Used only to score anomaly detectors in Part C.
- `train.csv` / `test.csv`: Part A 80/20 split (seed 42, stratified on cancelled), including the `is_value_outlier` flag. Missing values are kept.
- `train_imputed.csv` / `test_imputed.csv`: same split with training only median/mode imputation applied. No values are missing.

## AI Assistance

AI coding assistants were used to support implementation, debugging, testing, experimental analysis and documentation.

## Author

Srinath Koyi. Submitted as an individual AI/ML capstone project, December 2026.
