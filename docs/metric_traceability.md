# Metric Traceability

This document links each group of reported numbers to the script that produces it. Each command must be
run from the repository root with the prefix `PYTHONPATH=. python`. The saved output of each script is
stored in `reports/metrics/` under the file name listed below.

## Types of numbers

| Type | Meaning | Examples |
| --- | --- | --- |
| Measured | Calculated by a script from the data or a saved model | RMSE 4.9176, PR-AUC 0.3387 |
| Theoretical | Follows from a formula or from the known data generator | Noise floor of about 4.10 minutes, no-skill PR-AUC, manually calculated Gini impurity |
| Target | Set by the assignment or a common guideline | 30% improvement over the baseline, PSI 0.2, selection ratio 0.80 |
| Assumption | A cost or rule that was selected and not measured | INR 120, INR 15, INR 45 for a support call |
| Illustration | An example that explains a concept | Example request in `README.md` |

Only measured numbers are results. Estimated savings in rupees combine measured counts with assumed
costs.

## Data

| Name used below | Size | Description |
| --- | --- | --- |
| train | 9,568 | `data/train.csv`, SHA-256 starts with `00e17bb4d253` |
| test | 2,392 | `data/test.csv`, used for final evaluation only |
| 80/20 | 7,654 and 1,914 | Split of the training data with seed 42, used for model comparison |
| golden | 16 questions | `data/golden_set.json` |
| out-of-scope | 8 questions | `data/oos_questions.json` |
| development | 16 questions | `data/dev_questions.json`, used to select settings |
| tickets | 100 of 600 | `sample(100, random_state=42)` |

## Part A

| Numbers | Script | Data | Method | Saved output |
| --- | --- | --- | --- | --- |
| Row counts, missing cells, cleaning log | `scripts/partA_clean_and_audit.py` | `data/orders.csv` | Counts after each cleaning step | `partA.txt` |
| City, weather and payment averages | same | train, imputed | Group means, checked with NumPy | report tables, `partA.txt` |
| Statistics and p-values of the tests | same | train, imputed | Shapiro-Wilk on 500 rows, Mann-Whitney U, Kruskal-Wallis, chi-square | `partA.txt` |

## Part B

| Numbers | Script | Data | Model configuration | Method | Saved output |
| --- | --- | --- | --- | --- | --- |
| Baseline RMSE 14.7496 | `scripts/partB_eta.py` | train, test | Mean of train | Test | `partB_eta.txt` |
| Comparison of ETA models | same | train, 80/20 | Listed per run in `experiments/experiment_log.csv` | 5-fold CV, then validation RMSE | `partB_eta.txt`, log |
| RMSE 4.9176, MAE 3.5317, R2 0.8888 | same | test | Lasso, alpha 0.01, fitted on train | One test evaluation | `partB_eta.txt`, `FINAL` row |
| Error by city, distance and missing distance | same | test | Same model | RMSE per group | `partB_eta.txt`, report section 12 |
| Seven ETA challengers | `scripts/partB_eta_improve.py` | train, 80/20 | Report section 15 | Validation gain of at least 0.10 and better CV mean | `partB_eta_improve.txt` |
| ROC-AUC 0.9979 | `scripts/partB_cancel.py` | train, test | Logistic regression with two leaky columns | Demonstration only | `partB_cancel.txt` |
| Five cancellation approaches | same | train | Defaults, class weights, SMOTE, forest, XGBoost | Stratified 5-fold CV, resampling inside folds | `partB_cancel.txt` |
| Threshold 0.10, cost 5676.73 | same | train | Default logistic regression | 91 thresholds on out-of-fold probabilities | `partB_cancel.txt`, `models/cancel_threshold.json` |
| PR-AUC 0.3387, cost 5280.10 | same | test | Same model at 0.10 | One test evaluation | `partB_cancel.txt` |
| SHAP values | same | test | XGBoost fitted for this task | `shap.TreeExplainer` (`shap` 0.49.1) | `partB_cancel.txt` |
| PR-AUC 0.2677, cost 5756.69 | `scripts/partB_neural.py` | 80/20, test | 64 and 32 units, 4,673 parameters, threshold 0.58 | Early stopping on validation, then test | `partB_neural.txt` |

## Part C

| Numbers | Script | Data | Configuration | Method | Saved output |
| --- | --- | --- | --- | --- | --- |
| K = 3, Dunn 0.3342 | `scripts/partC_customer_intelligence.py` | `customers.csv` | K-Means, K from 2 to 7, scaled | WCSS and Dunn index | `partC.txt` |
| F1 1.000, 0.975 and 0.870 | same | cleaned orders | z-score 3, isolation forest 0.01, IQR 1.5 | Compared with `anomaly_truth.csv` | `partC.txt` |
| RMSE 1.0055 and 1.1751 | same | `interactions.csv`, 80/20 | Item-based, 10 neighbors | Held-out ratings | `partC.txt` |

## Part D

| Numbers | Script | Data | Configuration | Method | Saved output |
| --- | --- | --- | --- | --- | --- |
| Accuracy 0.73 and 0.74 | `scripts/partD_triage.py` | tickets | Qwen 2.5 0.5B, greedy | Exact label match | `partD_triage.txt` |
| Accuracy 0.89 (stub) | `scripts/partD_triage.py --stub` | tickets | Keyword rules, both prompts | Exact label match | `partD_triage_stub.txt` |
| Hit Rate and MRR | `scripts/partD_retrieval_eval.py` | golden | Dense (served), BM25, hybrid, reranked | Rank of expected policy, top 10. A miss counts as 0 | `partD_retrieval.txt` |
| Threshold 0.30, rate 0.8750 | `scripts/partD_oos.py` | golden, out-of-scope | Best cosine similarity | Sweep defined in the assignment | `partD_oos.txt` |
| 13 of 16 | `scripts/partD_rag_eval.py` | golden | Deployed pipeline, dense retrieval | Cited policy equals expected policy | `partD_rag_eval.txt` |
| Guard precision and recall | `scripts/partD_guardrails.py --model` | 20 prompts, 36 development prompts, 24 check prompts, 9 messages, 8 answers | Keywords and rules (served), Qwen for comparison | Counts against labels in the script and in `data/guardrail_*_prompts.json` | `partD_guardrails.txt` |
| Judge means | `scripts/partD_judge.py` | golden | Rule-based judge | Five fixed rules | `partD_judge.txt` |
| 1.8750, 3 of 8 | `scripts/partD_human_agreement.py` | 8 stored answers | One human rater | Mean absolute difference | `partD_human_agreement.txt` |
| 1.3750, 5 of 8 | `scripts/partD_human_agreement.py` | 8 current answers, 3 rated again | One human rater | Mean absolute difference | `partD_human_agreement.txt` |
| Setting -6 | `scripts/partD_tune_relevance.py` | development | Cross-encoder | Sweep | `partD_tune_relevance.txt` |

As the assignment requires, the threshold of 0.30 was selected on the golden and out-of-scope questions.
The combined rate of 0.8750 is therefore not an independent estimate.

## Part E

| Numbers | Script | Data | Configuration | Method | Saved output |
| --- | --- | --- | --- | --- | --- |
| 38 API checks, difference 7.1e-15 | `tests/api_checks.py` | 5 test orders | Deployed models | API against the saved models, loaded separately | `api_checks.txt` |
| Gates | `mlops/pipeline_gates.py` | train | Deployed models | Fixed limits | `release_gates.txt` |
| Latency, log counters | `scripts/partE_monitoring_sim.py` | test, 200 requests | API in one process | Nearest-rank percentiles | `partE_monitoring.txt` |
| KS and PSI | `mlops/drift.py` | train, test | Bins from train | Normal and shifted test set | `partE_drift.txt` |
| Selection ratio 0.696 | `scripts/partE_fairness.py` | test | Deployed model at 0.10 | Rates per city and payment mode | `partE_fairness.txt` |
| Risk bands | `scripts/partE_oversight.py` | train for the limits, test for the band sizes | Deployed model | Out-of-fold precision | `partE_oversight.txt` |
| 38 fields | `scripts/partE_privacy.py` | all data files | None | Classification of each column | `partE_privacy.txt` |
| Confidence bands | `scripts/partE_eta_confidence.py` | train | Lasso | Out-of-fold share within 5 minutes | `partE_eta_confidence.txt`, `models/eta_confidence.json` |

## Further experiments

| Numbers | Script | Saved output |
| --- | --- | --- |
| Experiments 1 to 6 and 8 | `scripts/research_experiments.py` | `research_experiments.txt`, `experiments/betterment_experiments.csv` |
| Experiment 7 | `scripts/research_generation.py` | `research_generation.txt` |
| 10 of 12 scenarios | `scripts/operational_scenarios.py` | `operational_scenarios.txt` |

The data, decision rule and result of each experiment are described in
`docs/scientific_model_improvements.md`.

## Consistency check (15 December 2026)

| Check | Result |
| --- | --- |
| Saved delivery time model evaluated again on the test set | RMSE 4.9176, MAE 3.5317, R2 0.8888, equal to the report and the `FINAL` row |
| Saved cancellation model evaluated again on the test set | 94 true positives, 338 false positives, 63 false negatives, cost 5280.10, equal to the report and `models/cancel_threshold.json` |
| Saved neural network weights evaluated again | Validation 0.3071, test 0.2677, cost 5756.69, equal to the report |
| Model hashes | Both pipeline hashes match the reports |
| Experiment log | 14 rows with one data hash, equal to the hash of `data/train.csv` |
| Decimals in `README.md`, reports, model cards and other documents | Compared automatically with the saved outputs, CSV files and JSON files, allowing for rounding. Numbers without a match are explained below |

The following numbers do not appear in a saved output file:

- Some tables are written directly into a report, such as the city averages in Part A and the kNN table in
  Part B. The reports for Parts A, B and C were generated again in a separate copy. The tables were
  identical except for the differences listed below.
- Some values were calculated manually, such as the Gini impurity and the percentage reductions.
- Version numbers are not measured results. The Part E report also cites latency values from an earlier run
  and identifies them as such.

## Results that can vary between runs

- **Neural network.** The fourth decimal place can change in a new run. The file `partB_neural.txt` comes from
  a later run and shows 0.3070 and 0.2676. The report describes the saved weights.
- **XGBoost for delivery time.** The result depends on the number of CPU threads. The report contains the
  results of the first run (4.971 and, after tuning, 4.909). The saved outputs
  `partB_eta.txt` and `partB_eta_improve.txt` show a later run (4.966 and 4.913).
- **Latency.** The values depend on the computer and its current load.
