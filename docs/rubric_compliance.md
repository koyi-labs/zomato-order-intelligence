# Rubric compliance

Checked on 15 December 2026 against the official assignment. PASS means the result
was produced by running code, on that day or in an earlier run recorded in the
verification log, and compared with the requirement. Marks are shown
where the assignment gives them per task. This is not a predicted grade.

Evidence is in the named report and in `docs/verification_log.md` (VL).

## Part A: data foundation (10 marks)

| Task | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| A1 | Unchanged generator, committed outputs, data dictionary | Generator text matches the brief; all 8 outputs regenerated identically apart from line endings; `README.md` | PASS |
| A2 | Four cleaning steps in order, with a log table | `src/cleaning.py`; counts match the reference run | PASS |
| A3 | Assertions after cleaning; 11,960 rows | Script exits 0 | PASS |
| A4 | Stratified split, training-only fences and imputation | Four split files reproduced identically | PASS |
| A5 | Two named merge indicators, no unmatched rows | Report section 4 | PASS |
| A6 | NumPy equals pandas within 1e-6 | Largest difference 1.07e-13 | PASS |
| A7 | Skewness, correlations, data-quality table | Report section 6 | PASS |
| A8 | Four hypothesis tests with all fields | Report section 7 | PASS |

## Part B: predictive modelling (42 marks)

### Stage 1, delivery time (18 marks)

| Task | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| B1 | Baseline and 30 percent target | 14.7496 to 4.9176, a 66.7 percent cut | PASS |
| B2 | `build_features`, leakage register, full column rank | Rank 32 of 32; report sections 2 and 3 | PASS |
| B3 | Linear model and kNN over odd k from 3 to 31 | Report section 6 | PASS |
| B4 | Ridge, Lasso, ElasticNet over at least 8 strengths | 10 values; 8 zero coefficients named | PASS |
| B5 | Random forest out-of-bag, XGBoost early stopping, two importances | Report sections 8 and 9 | PASS |
| B6 | Two searches; at least 12 logged runs; one `FINAL` row | 14 rows, one data hash, test values only in `FINAL` | PASS |
| B7 | Residuals by city, distance band and missing distance | Report section 12 | PASS |
| B8 | Artefact under 25 MB with hash | 3,468 bytes; hash matches the report | PASS |

### Stage 2, cancellation (16 marks)

| Task | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| B9 | Class counts, dummy accuracy, no-skill PR-AUC | Report section 1 | PASS |
| B10 | Leakage demonstration and register | ROC-AUC 0.9979 with leaky columns | PASS |
| B11 | Logistic regression, default and weighted, checked by hand | Report section 3 | PASS |
| B12 | Five approaches, resampling inside folds | Report section 4, near-tie stated | PASS |
| B13 | Full and pruned tree, root Gini by hand, rules | Report section 5 | PASS |
| B14 | Cost sweep on training predictions, fixed on test | Threshold 0.10; sweep repeated on 15 December | PASS |
| B15 | SHAP global ranking and three orders | Exact TreeSHAP through XGBoost; the `shap` library cannot be installed with the other pins (`docs/environment.md`) | PASS, with stated substitution |
| B16 | Saved pipeline and threshold | Hash matches the report | PASS |

### Stage 3, neural challenger (8 marks)

| Task | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| B17 | Architecture, He initialisation, two equal counts | 4,673 both ways | PASS |
| B18 | Weighted BCE and Adam | `scripts/partB_neural.py` | PASS |
| B19 | Five-step loop, stratified validation set | `scripts/partB_neural.py` | PASS |
| B20 | Scheduler, early stopping, reload check | Best epoch 13 of 21; difference 0 | PASS |
| B21 | Comparison under the cost threshold rule | Corrected on 15 December: MLP at 0.58 | PASS |

## Part C: customer intelligence (12 marks)

| Task | Requirement | Evidence | Status |
| --- | --- | --- | --- |
| C1 | K from 2 to 7, WCSS and Dunn | K = 3 on both | PASS |
| C2 | Segment profiles and PCA | Report sections 1 and 2 | PASS |
| C3 | Three detectors scored | Report section 3 | PASS |
| C4 | Contamination table; choice supported by the table | Corrected on 15 December: z-score rule | PASS |
| C5 | Item-based recommender | RMSE 1.0055 against 1.1751; top-5 lists match the reference | PASS |

## Part D: support assistant (20 marks)

| Task | Marks | Requirement | Evidence | Status |
| --- | ---: | --- | --- | --- |
| D1 | 4 | Two prompts, real model, 100 tickets, both matrices | 0.73 and 0.74; examples checked by text | PASS |
| D2 | 3 | Cosine index, assertions, filtered query | 18 unit vectors of size 384 | PASS |
| D3 | 5 | Four retrievers, 16-row table, two failure analyses | Report section 3 | PASS |
| D4 | 2.5 | Prompted answers, threshold sweep, exact refusal | Threshold 0.30; stub generator stated | PASS |
| D5 | 3 | Two-level input guard, harmful policy, output guard | 20 prompts, 8 messages, 8 responses | PASS |
| D6 | 2.5 | Five-dimension judge, failure table, human ratings | Judge and table done; 8 of 8 original human ratings compared and confirmed by the rater: mean absolute difference 1.8750, 3 of 8 within one point | PASS |

**Note on D6.** The comparison is complete, but agreement is weak. Section 6 of the Part D
report shows every rating and what it does and does not prove.

## Part E: serving and responsible AI (16 marks)

| Task | Marks | Requirement | Evidence | Status |
| --- | ---: | --- | --- | --- |
| E1 | 3.5 | Six endpoints, parity within 1e-9, 422, refused injection | 29 checks, difference 0 | PASS |
| E2 | 1.5 | Pinned requirements, ignore files, Dockerfile, build and run | Files written; image not built, so the Uvicorn alternative is recorded in VL | PASS by the stated alternative |
| E3 | 2.5 | Three gates, one passing and one failing run | Exit codes 0 and 1, named reasons | PASS |
| E4 | 2 | JSON logs, three metric types, 200 requests | 0 errors; percentiles and 20 lines in VL | PASS |
| E5 | 2 | KS and PSI, shifted set, retraining rule | Reference counts reproduced | PASS |
| E6 | 3 | Fairness, privacy, model cards, decisions, oversight | Part E report section 6 | PASS |
| E7 | 1.5 | 12 commits on 8 days on `main`, README | 5 days so far; not merged | PARTIAL |

**Note on E2.** The assignment allows a Uvicorn run when Docker cannot be used. Docker is
not installed on Windows here and the Linux environment is reserved for other work. The
`Dockerfile` has therefore been read but never built.

**Gap in E7.** Commits are needed on three more days between 16 and 20 December,
followed by the merge to `main`.

## Documentation and analysis review

| Requirement | What was checked on 15 December | Status |
| --- | --- | --- |
| Analysis in every report | Purpose, method, choice of model, meaning, limits and business effect read in all seven reports. A discussion was added where one was missing | PASS, drafts await the author's review |
| Every number traceable | Saved models scored again and decimals matched with saved outputs (`docs/metric_traceability.md`) | PASS |
| Reports agree with scripts | Parts A, B and C generated again in a separate copy. Differences are limited to file hashes, the neural network's fourth decimal and XGBoost figures | PASS |
| Callable assistant functions under `app/` | `answer` and `classify_ticket` imported from `app/assistant.py`; 29 API checks and 23 tests pass afterwards | PASS |
| No secrets | Pattern search of all tracked files and the full Git history: no match | PASS |
| Private notes and logs not tracked | `.gitignore` rules tested. An early `CLAUDE.md` without credentials remains in the branch history, because history is not rewritten | PASS, with this note |
| Claims supported by evidence | Statements in all reports compared with the saved outputs. Untested causes are now described as likely explanations (VL, claim review) | PASS |
| Disclosure of AI assistance | Stated in `README.md` and recorded in the commit messages | PASS |

## Submission rules

| Rule | Status |
| --- | --- |
| Public repository | PASS |
| Text only: no images, PDFs, slides or notebooks tracked | PASS |
| No outside links offered as deliverables | PASS |
| All work on `main` | NOT YET, waiting for the owner's approval |
| Fresh-clone reproduction | PASS on 15 December: every script listed in the README exits 0, after two corrections. Docker was not run. Differences are listed in VL |
