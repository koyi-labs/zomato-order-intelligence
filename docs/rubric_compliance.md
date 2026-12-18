# Rubric Compliance

The project was compared with the official assignment on 15 December 2026 and again on 16 December 2026, after the
corrections described in the last section of the verification log. PASS means that the result was produced by
running code and was compared with the requirement. Marks are shown where the assignment specifies them for each task. This
document does not predict a grade.

The evidence is in the report for each Part and in `docs/verification_log.md` (VL).

## Part A: Data foundation (10 marks)

| Task | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| A1 | Unchanged generator, committed outputs, data dictionary | The generator matches the assignment. All 8 outputs were regenerated and are identical except for line endings. The data dictionary is in `README.md` | PASS |
| A2 | Four cleaning steps in order, with a log table | `src/cleaning.py`; counts match the reference run | PASS |
| A3 | Assertions after cleaning; 11,960 rows | Script exits 0 | PASS |
| A4 | Stratified split, outlier limits and imputation from training data only | Four split files reproduced identically | PASS |
| A5 | Two named merge indicators, no unmatched rows | Report section 4 | PASS |
| A6 | NumPy equals pandas within 1e-6 | Largest difference 1.07e-13 | PASS |
| A7 | Skewness, correlations, data-quality table | Report section 6. Affected rows, missing cells and overlapping defects are reported separately | PASS |
| A8 | Four hypothesis tests with all fields | Report section 7 | PASS |

## Part B: Predictive modeling (42 marks)

### Stage 1, delivery time (18 marks)

| Task | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| B1 | Baseline and 30 percent target | 14.7496 reduced to 4.9176, a decrease of 66.7 percent | PASS |
| B2 | `build_features`, leakage register, full column rank | Rank 32 of 32; report sections 2 and 3 | PASS |
| B3 | Linear model and kNN over odd k from 3 to 31 | Report section 6 | PASS |
| B4 | Ridge, Lasso, ElasticNet over at least 8 strengths | 10 values; 8 zero coefficients named | PASS |
| B5 | Random forest out-of-bag, XGBoost early stopping, two importances | Report sections 8 and 9 | PASS |
| B6 | Two searches; at least 12 logged runs; one `FINAL` row | 13 candidate runs and one `FINAL` row, one data hash, test values only in `FINAL`. Two consecutive runs of the script produced the same 14 rows | PASS |
| B7 | Residuals by city, distance band and missing distance | Report section 12 | PASS |
| B8 | Model file under 25 MB with hash | 3,468 bytes, and the hash matches the report | PASS |

### Stage 2, cancellation (16 marks)

| Task | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| B9 | Class counts, dummy accuracy, no-skill PR-AUC | Report section 1 | PASS |
| B10 | Leakage demonstration and register | ROC-AUC 0.9979 with leaky columns | PASS |
| B11 | Logistic regression, default and weighted, verified manually | Report section 3 | PASS |
| B12 | Five approaches, resampling inside folds | Report section 4, including the near tie | PASS |
| B13 | Full and pruned tree, manual root Gini calculation, rules | Report section 5 | PASS |
| B14 | Cost-based threshold from training predictions, applied unchanged to the test set | Threshold 0.10, confirmed by a second run on 15 December | PASS |
| B15 | SHAP global ranking and three orders | `shap.TreeExplainer` from `shap` 0.49.1, with an adapter for the XGBoost 3 file format (`docs/environment.md`). The values add up to the model output within 3.5e-06 | PASS |
| B16 | Saved pipeline and threshold | Hash matches the report | PASS |

### Stage 3, neural challenger (8 marks)

| Task | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| B17 | Architecture, He initialization, two matching parameter counts | 4,673 with both methods | PASS |
| B18 | Weighted BCE and Adam | `scripts/partB_neural.py` | PASS |
| B19 | Five-step loop, stratified validation set | `scripts/partB_neural.py` | PASS |
| B20 | Scheduler, early stopping, reload check | Best epoch 13 of 21; difference 0 | PASS |
| B21 | Comparison using the cost-based threshold rule | Corrected on 15 December, with a threshold of 0.58 for the MLP | PASS |

## Part C: Customer intelligence (12 marks)

| Task | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| C1 | K from 2 to 7, WCSS and Dunn | K = 3 for both criteria | PASS |
| C2 | Segment profiles and PCA | Report sections 1 and 2 | PASS |
| C3 | Three detectors scored | Report section 3 | PASS |
| C4 | Contamination table and a recommendation supported by it | Corrected on 15 December to recommend the z-score rule | PASS |
| C5 | Item-based recommender | RMSE 1.0055 against 1.1751; top-5 lists match the reference | PASS |

## Part D: Support assistant (20 marks)

| Task | Marks | Requirement | Evidence | Status |
| --- | ---: | --- | --- | --- |
| D1 | 4 | Two prompts, real model, 100 tickets, both matrices | 0.73 and 0.74; examples verified by comparing their text. `classify_ticket(text, prompt)` has the required signature | PASS |
| D2 | 3 | Cosine index, assertions, filtered query | 18 vectors of size 384 with length 1 within 1e-6, a recursive splitter with a maximum of 300 characters, and a filter that returns only documents of the category | PASS |
| D3 | 5 | Four retrievers, 16-row table, two failure analyses | Report section 3. BM25 uses the specified tokenizer, and missing policies are counted as misses | PASS |
| D4 | 2.5 | Prompted answers, threshold sweep, exact refusal | Dense retrieval, which has the highest MRR, is used in the evaluation and by the API. Threshold 0.30, and the report states that the generator is a stub | PASS |
| D5 | 3 | Two-level input guard, harmful policy, output guard | 20 prompts, 9 messages, 8 responses. Both the local model and the rules were evaluated for level 2 | PASS |
| D6 | 2.5 | Five-dimension judge, failure table, human ratings | The judge and the failure table are complete. All 8 original human ratings were compared with the judge and confirmed by the rater. The mean absolute difference is 1.8750, and 3 of 8 ratings are within one point. The ratings refer to the stored answers of the previous pipeline version. Three of these answers have changed. The rater rated the three new answers on 17 December (4, 5, 5). For all eight current answers, the mean absolute difference is 1.3750, and 5 of 8 are within one point | PASS with this note |

**Note on D6.** The comparison is complete, but the agreement is weak. Section 6 of the Part D report lists every
rating and explains the limitations of the comparison.

## Part E: Serving and responsible AI (16 marks)

| Task | Marks | Requirement | Evidence | Status |
| --- | ---: | --- | --- | --- |
| E1 | 3.5 | Six endpoints, parity within 1e-9, 422, refused injection | 38 checks, largest difference 7.1e-15. Invalid timestamps return 422, and the offline predictions do not use the API code | PASS |
| E2 | 1.5 | Pinned requirements, ignore files, Dockerfile, build and run | All files are available. The image was not built, and the run with Uvicorn is documented in VL | PASS with the permitted alternative |
| E3 | 2.5 | Three gates, one passing and one failing run | Exit codes 0 and 1, and the reason for the failure is reported | PASS |
| E4 | 2 | JSON logs, three metric types, 200 requests | 0 errors. The percentiles and 20 log lines are in VL | PASS |
| E5 | 2 | KS and PSI, shifted set, retraining rule | Reference counts reproduced | PASS |
| E6 | 3 | Fairness, privacy, model cards, decisions, oversight | Part E report section 6 | PASS |
| E7 | 1.5 | 12 commits on 8 days on `main`, README | More than 50 commits on 8 days (7, 8 and 13 to 18 December, author time) are on `main`. The README was checked on 18 December | PASS |

**Note on E2.** The assignment permits a run with Uvicorn when Docker is not available. Docker is not installed on
the Windows system used for this project, and the Linux environment is reserved for other work. The `Dockerfile` was
reviewed, but the image was not built.

**Note on E7.** The branch was merged into `main` on 18 December with a fast-forward, so `main` contains the complete
history.

## Documentation and analysis review

| Requirement | What was checked on 15 December | Status |
| --- | --- | --- |
| Analysis in every report | The purpose, methods, model selection, interpretation, limitations and business implications were reviewed in all seven reports. A discussion was added where necessary | PASS. The author must still review the drafts |
| Every number traceable | The results were verified against the saved models, and the decimal values were compared with the saved outputs (`docs/metric_traceability.md`) | PASS |
| Reports agree with scripts | The reports for Parts A, B and C were generated again in a separate copy. The only differences are file hashes, the fourth decimal place of the neural network results and the XGBoost results | PASS |
| Callable assistant functions under `app/` | `answer` and `classify_ticket` are imported from `app/assistant.py`. All 38 API checks and 62 tests pass | PASS |
| No secrets | A pattern search of all tracked files and the complete Git history found no credentials | PASS |
| Private notes and logs not tracked | The `.gitignore` rules were tested. An early `CLAUDE.md` without credentials remains in the branch history, because the history is not rewritten | PASS with this note |
| Claims supported by evidence | The statements in all reports were compared with the saved outputs. Causes that were not tested are described as probable explanations (VL, claim review) | PASS |
| Disclosure of AI assistance | Recorded in the commit messages and in the verification log | PASS |

## Submission rules

| Rule | Status |
| --- | --- |
| Public repository | PASS |
| Text files only, without images, PDFs, slides or notebooks | PASS |
| No external links submitted as deliverables | PASS |
| All work on `main` | PASS. Merged on 18 December with the author's approval |
| Fresh-clone reproduction | PASS. On 15 December, every script listed in the README completed successfully after two corrections. Docker was not tested. The differences are listed in VL. On 18 December, the corrected version was run in a clean clone. All commands except the ticket triage with the language model were completed |
