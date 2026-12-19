# Zomato Order Intelligence

This project develops one system that supports three decisions on a food delivery platform. It
predicts when an order will arrive, estimates the risk that it will be canceled, and answers
questions from customers who need help. The project covers data cleaning, modeling, customer
analysis, a support assistant, and an API with monitoring and fairness checks.

This is an academic project. All data is synthetic and was created by [`data/generate_data.py`](data/generate_data.py). The
project does not use any real Zomato data, policies or systems.

## Results

All results were measured on held-out data unless stated otherwise.

| Part | Result | Report |
| --- | --- | --- |
| A. Data foundation | 12,400 raw rows reduced to 11,960 after cleaning, with 9,568 training and 2,392 test orders | [`reports/partA_data_audit.md`](reports/partA_data_audit.md) |
| B. Delivery time | Lasso with an RMSE of 4.92 minutes, 66.7% below the baseline | [`reports/partB_eta_model.md`](reports/partB_eta_model.md) |
| B. Cancellation risk | Logistic regression with a PR-AUC of 0.339, compared with a no-skill value of 0.066. The threshold of 0.10 was selected by business cost | [`reports/partB_cancel_risk.md`](reports/partB_cancel_risk.md) |
| B. Neural network | 9% higher cost than logistic regression, so it is not deployed | [`reports/partB_neural_challenger.md`](reports/partB_neural_challenger.md) |
| C. Customer intelligence | 3 customer segments. Abnormal baskets detected with an F1 of 1.000 (z-score) and 0.975 (isolation forest). Recommender RMSE of 1.0055, compared with 1.1751 for the global mean | [`reports/partC_customer_intelligence.md`](reports/partC_customer_intelligence.md) |
| D. Support assistant | Expected policy cited for 13 of 16 golden questions. Ticket triage accuracy of 0.74 | [`reports/partD_support_assistant.md`](reports/partD_support_assistant.md) |
| E. Serving | API predictions equal to offline predictions within 1e-9. All release gates pass. The fairness guideline is not met | [`reports/partE_serving_and_responsible_ai.md`](reports/partE_serving_and_responsible_ai.md) |

In addition to the assignment, [`docs/scientific_model_improvements.md`](docs/scientific_model_improvements.md) describes eight further
experiments. The document [`docs/real_world_operational_scenarios.md`](docs/real_world_operational_scenarios.md) tests twelve simulated
situations, such as heavy rain, invalid requests and a failed release check.

## Known limitations

- The cancellation model uses `city` as an input. Its selection ratio across cities is 0.696, which
  is below the guideline of 0.80. Removing `city` increases the ratio to 0.921, but this change has
  not been applied to the deployed model.
- A small number of abnormal baskets in the training data reverse the effect of order value in the
  cancellation model. For the same number of items, a more expensive order receives a lower predicted
  risk, although its actual risk is higher.
- For three of the 16 golden questions, the assistant quotes an existing policy that is not the
  expected one.
- The input guard detected only 4 of 12 new attack prompts that were written after its rules had been fixed.
  The perfect result on the 20 evaluation prompts is therefore not a reliable estimate.
- The assistant refuses only one of four test questions that are related to food delivery but are not
  covered by any policy.
- Delivery time predictions are unreliable for orders without a recorded distance (RMSE 13.8
  minutes). The API therefore requires a distance.
- The simulated data is simpler than real order data. The results would have to be validated on real
  data before any practical use.

## Repository structure

| Path | Contents |
| --- | --- |
| [`data/`](data/) | Data generator, generated files and the training/test split |
| [`src/`](src/) | Data cleaning, feature engineering, retrieval, assistant pipeline and judge |
| [`scripts/`](scripts/) | Executable scripts, named by Part |
| [`app/`](app/) | FastAPI application |
| [`guardrails/`](guardrails/) | Input and output checks for the assistant |
| [`mlops/`](mlops/) | Release gates, monitoring and drift detection |
| [`models/`](models/) | Saved models, threshold and confidence bands for delivery time |
| [`prompts/`](prompts/) | Prompts for triage, answers, the judge and security |
| [`experiments/`](experiments/) | Experiment logs |
| [`tests/`](tests/) | API checks and component tests |
| [`reports/`](reports/) | One report for each Part or stage |
| [`reports/metrics/`](reports/metrics/) | Saved output of each evaluation script |
| [`docs/`](docs/) | Origin of each reported number ([`metric_traceability.md`](docs/metric_traceability.md)), verification log, model cards, decision records, rubric compliance, additional experiments and scenarios |

The directories `logs/` and `chroma_store/` are created locally and are not committed.

## Setup

The project requires Python 3.12 and runs on a CPU. No account, API key or paid service is necessary.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip
```

Activate the environment and run all commands from the repository root. The first Part D command
downloads two small models, and ticket triage downloads a third.

## Run the API

```bash
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The endpoint `GET /health` returns `{"status": "ok"}`. The page `/docs` lists every endpoint and
provides a form to test it. The following example is a valid request body for `/predict/eta` and
`/predict/cancel-risk`:

```json
{"restaurant_id": 42, "city": "Pune", "items": 3, "order_value_inr": 450,
 "distance_km": 4.2, "prep_time_min": 18, "rider_load": 2, "weather": "clear",
 "payment_mode": "upi", "promo_used": 0, "order_ts": "2026-02-14 19:30"}
```

To run the API with Docker:

```bash
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 zomato-order-intelligence
```

The image does not contain the policy index. In the container, `/support/ask` therefore returns a
refusal, and the prediction endpoints are not affected.

## Reproduce the results

The trained models are committed, so Parts C, D and E can be run without retraining. The Part B
scripts overwrite files in [`models/`](models/), and [`partB_eta.py`](scripts/partB_eta.py) also replaces the experiment log. These scripts should therefore be run in a separate copy of the repository.

| Command, prefixed with `PYTHONPATH=. python` | Expected output |
| --- | --- |
| [`data/generate_data.py`](data/generate_data.py) | `orders.csv rows: 12400` |
| [`scripts/partA_clean_and_audit.py`](scripts/partA_clean_and_audit.py) | `Cleaned rows: 11960` |
| [`scripts/partB_eta.py`](scripts/partB_eta.py) | `FINAL lasso: test RMSE 4.9176` |
| [`scripts/partB_eta_improve.py`](scripts/partB_eta_improve.py) | `Outcome: STAY, Lasso kept.` |
| [`scripts/partB_cancel.py`](scripts/partB_cancel.py) | `best threshold 0.10 cost INR 5676.73` |
| [`scripts/partB_neural.py`](scripts/partB_neural.py) | `Best epoch 13` |
| [`scripts/partC_customer_intelligence.py`](scripts/partC_customer_intelligence.py) | `item-based RMSE 1.0055` |
| [`scripts/partD_build_index.py`](scripts/partD_build_index.py) | `collection 'help_center' count 18` |
| [`scripts/partD_triage.py`](scripts/partD_triage.py) | `accuracy 0.7300` then `accuracy 0.7400` (30 to 50 minutes on CPU) |
| [`scripts/partD_triage.py --stub`](scripts/partD_triage.py) | `accuracy 0.8900` twice |
| [`scripts/partD_retrieval_eval.py`](scripts/partD_retrieval_eval.py) | `dense`, 0.8125, 0.8104 |
| [`scripts/partD_tune_relevance.py`](scripts/partD_tune_relevance.py) | `Selected answerability threshold: -6` |
| [`scripts/partD_oos.py`](scripts/partD_oos.py) | `Selected threshold: 0.30` |
| [`scripts/partD_rag_eval.py`](scripts/partD_rag_eval.py) | `dense 16 0 13` |
| [`scripts/partD_guardrails.py --model`](scripts/partD_guardrails.py) | `correct action: 9 of 9` |
| [`scripts/partD_judge.py`](scripts/partD_judge.py) | `accuracy`, 4.3750 |
| [`scripts/partD_human_agreement.py`](scripts/partD_human_agreement.py) | `All eight rated answers: mean absolute difference 1.8750` |
| [`scripts/partE_eta_confidence.py`](scripts/partE_eta_confidence.py) | `wrote models/eta_confidence.json` |
| [`tests/api_checks.py`](tests/api_checks.py) | `All 38 checks passed.` |
| [`-m pytest tests`](tests/) | `62 passed` |
| [`mlops/pipeline_gates.py`](mlops/pipeline_gates.py) | `ALL GATES PASSED` |
| [`scripts/partE_monitoring_sim.py`](scripts/partE_monitoring_sim.py) | `total errors : 0` |
| [`mlops/drift.py`](mlops/drift.py) | `distance_km PSI: normal 0.0031 (no drift) -> shifted 4.8945` |
| [`scripts/partE_fairness.py`](scripts/partE_fairness.py) | `selection ratio below 0.80: YES - FLAGGED` |
| [`scripts/partE_privacy.py`](scripts/partE_privacy.py) | `38 fields in 8 files` |
| [`scripts/partE_oversight.py`](scripts/partE_oversight.py) | `upper edge 0.26` |
| [`scripts/research_experiments.py`](scripts/research_experiments.py) | `Rule met: yes` for experiments 1, 2 and 6 |
| [`scripts/research_generation.py`](scripts/research_generation.py) | `Rule met: no` (about 10 minutes on CPU) |
| [`scripts/operational_scenarios.py`](scripts/operational_scenarios.py) | `10 of 12 scenarios handled` |

All random seeds are 42, except in the data generator, which uses its own seed of 2026. On Windows, the
generator writes different line endings, but the values are identical.

Two groups of results can differ between computers. The neural network results may change in the fourth
decimal place. In the delivery time report, the XGBoost model (run `XGB-01`) uses all CPU threads. Its
validation RMSE was 4.971 in the recorded run and 4.966 in the fresh-clone run. The result of the tuned
XGBoost model in section 15 of that report varies for the same reason. These differences do not change
the selected models.

## Free tools and models used

- **Ticket triage:** a local Qwen 2.5 0.5B Instruct model.
- **Assistant answers and judge scores:** deterministic stubs. Each answer is the exact text of a
  policy.
- **Embeddings:** all-MiniLM-L6-v2, stored in ChromaDB.
- **Reranking:** the local cross-encoder ms-marco-MiniLM-L-6-v2, used in the retrieval comparison and by the
  judge.
- **SHAP values:** `shap.TreeExplainer` from version 0.49.1 of the `shap` package. The version and a small
  adapter for XGBoost are explained in [`docs/environment.md`](docs/environment.md).
- **Docker:** the image has not been built. Docker is not installed on the Windows system used for this
  project, and the only Docker Engine on the computer is reserved for other work. The API was tested with
  Uvicorn instead.

## Data dictionary

### orders.csv (raw data with intentional errors)

| Column | Meaning |
| --- | --- |
| order_id | Order identifier |
| customer_id | Joins to [customers.csv](data/customers.csv) |
| restaurant_id | Joins to [restaurants.csv](data/restaurants.csv) |
| order_ts | Order time, stored as text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | City, with inconsistent capitalization, extra spaces and the spelling "Bangalore" |
| items | Number of items |
| order_value_inr | Order value in Indian rupees. Some rows are stored as text, such as "INR 1,240" |
| distance_km | Restaurant-to-customer distance in km |
| prep_time_min | Kitchen preparation time in minutes |
| rider_load | Number of orders already assigned to the rider |
| weather | clear, rain, heavy_rain or the text "NA" (missing) |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | Delivery time in minutes, the target of Part B Stage 1 |
| cancelled | 0/1, the target of Part B Stage 2 |
| refund_issued | 0/1, recorded after the order outcome and therefore never used as a feature |

### Other files

- [`restaurants.csv`](data/restaurants.csv): restaurant_id, cuisine, rating, avg_prep_min, price_tier (1-3).
- [`customers.csv`](data/customers.csv): customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share. The data contains three hidden behavioral segments, which are used in Part C.
- [`interactions.csv`](data/interactions.csv): user_id, restaurant_id, rating (1-5). The ratings come from a separate group of users, so user_id does not correspond to customer_id in [customers.csv](data/customers.csv).
- [`tickets.csv`](data/tickets.csv): ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account).
- [`help_center.json`](data/help_center.json) and [`golden_set.json`](data/golden_set.json): 18 policy documents (doc_id, text) and 16 questions with the expected_doc_id of the policy that answers each question.
- [`anomaly_truth.csv`](data/anomaly_truth.csv): order_id of the 120 orders that contain an injected abnormal basket (25-39 items, INR 14,000-40,000). It is used only to evaluate the anomaly detectors in Part C.
- [`train.csv`](data/train.csv) and [`test.csv`](data/test.csv): the 80/20 split from Part A (seed 42, stratified on cancelled), including the `is_value_outlier` flag. Missing values are retained.
- [`train_imputed.csv`](data/train_imputed.csv) and [`test_imputed.csv`](data/test_imputed.csv): the same split after imputation with the training median or mode. They contain no missing values.

## Author

Srinath Koyi. This repository is an individual AI/ML capstone project, December 2026. AI coding assistants,
including Claude, supported development, debugging, testing, analysis and documentation.
