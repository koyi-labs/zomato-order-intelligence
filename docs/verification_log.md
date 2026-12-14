# Verification log

Actual commands and actual output. Nothing in this file is transcribed from a
report; every figure was produced by the run described next to it.

Environment for all runs: `.venv` (CPython 3.12.16), repository root as the
working directory, `PYTHONPATH=.`.

## Phase 2 - Part A reproduction (13 December 2026)

### Method

Part A writes `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`,
`data/test_imputed.csv` and `reports/partA_data_audit.md` to paths relative to
the working directory. Re-running it in the repository would overwrite the
canonical split that every Part B and Part C result depends on. It was therefore
run in an isolated workspace containing only the three raw inputs it consumes
(`orders.csv`, `restaurants.csv`, `customers.csv`) plus `src/` and the script,
so the train/test files had to be regenerated rather than read:

```
scratchpad/repro_partA/
  data/{orders,restaurants,customers}.csv
  src/*.py
  scripts/partA_clean_and_audit.py
cd scratchpad/repro_partA && PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

### Defects found and corrected

**Defect A-1: the Part A report could not be written on Windows.** The first run
aborted at the final step:

```
File "scripts/partA_clean_and_audit.py", line 480, in main
    f.write(report)
UnicodeEncodeError: 'charmap' codec can't encode character '→'
    in position 747: character maps to <undefined>
```

Cause: `open(path, "w")` uses the platform default encoding, which is cp1252 on
this machine, and the report contains `->` arrows written as U+2192. The project
was developed on Linux (`requirements.txt` line 1), where the default is UTF-8,
so the defect never surfaced there. All data files had already been written, so
only the report was lost. Fix: every text write now passes `encoding="utf-8"`.

**Defect A-2: regenerated data did not match the recorded `data_version`.** After
A-1 was fixed, the four CSVs were content-identical to the canonical files but
not byte-identical:

```
train.csv  regenerated 6562cc15...  canonical 00e17bb4...
content identical once CRLF is normalised: yes (all four files)
regenerated CR count 9569, canonical CR count 0
```

Cause: `to_csv` writes through Python text mode, which translates `\n` to `\r\n`
on Windows. The regenerated hash `6562cc15...` is exactly the hash the clone
produced before the Phase 0 line-ending fix, which independently confirms the
cause. This matters because `scripts/partB_eta.py` records
`sha256(data/train.csv)` as the `data_version` in every experiment-log row; a
Windows re-run would log `6562cc15...` against 14 existing rows that record
`00e17bb4...`, silently breaking experiment tracking. Fix: `to_csv` calls pass
`lineterminator="\n"` and text writes pass `newline="\n"`, so output is
byte-identical on every platform.

Neither fix changes a single computed value. 24 call sites were corrected across
`data/generate_data.py` and five scripts.

### Result after the fixes

```
exit 0 - no crash

data/train.csv                     IDENTICAL
data/test.csv                      IDENTICAL
data/train_imputed.csv             IDENTICAL
data/test_imputed.csv              IDENTICAL
reports/partA_data_audit.md        IDENTICAL

==> PART A REPRODUCES BIT-FOR-BIT ON WINDOWS

data_version regenerated: 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d
data_version logged     : 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d
```

Audit figures from this run, matching the committed report exactly:

```
Raw rows: 12400
Cleaned rows: 11960
  Raw: rows=12400, missing_cells=1245
  1. Remove exact duplicates: rows=12000, missing_cells=1200
  2. Standardise strings: rows=12000, missing_cells=1440
  3. Correct types: rows=12000, missing_cells=1440
  4. Remove impossible values: rows=11960, missing_cells=1437
Train rows: 9568 | Test rows: 2392
Train cancel rate: 0.0654 | Test cancel rate: 0.0656
Outliers flagged, train: 124, test: 30
Missing cells after imputation, train: 0, test: 0
Merge left_only, restaurant: 0, customer: 0
NumPy vs pandas max abs difference: 1.07e-13
Test 1 Mann-Whitney U stat=91352.0000 p=1.73e-13
Test 2 Kruskal-Wallis stat=2.9936 p=0.5589
Test 3 chi-square stat=182.2249 dof=3 p=2.917e-39
Test 4 mean ETA 53.9166, 95% CI (53.6249, 54.2083)
```

### Required cleaning operations, verified in code and by execution

| Operation | Implementation | Verified |
| --- | --- | --- |
| Duplicate removal | `cleaning.py:71` `drop_duplicates(keep="first")` | 12,400 -> 12,000 |
| String normalisation | `cleaning.py:75-78` strip, title case | `assert_cleaned` city set |
| Bangalore -> Bengaluru | `cleaning.py:76` explicit replace | city set == 5 expected |
| Literal `NA` weather | `cleaning.py:79` text `NA` -> `np.nan` | missing cells 1200 -> 1440 |
| Date parsing, two formats | `cleaning.py:32` `_parse_order_ts`, explicit format per layout | all `order_ts` parsed, range asserted |
| Currency conversion | `cleaning.py:82-89` strips `INR` and thousands commas, casts float | dtype asserted numeric |
| Impossible values | `cleaning.py:94` `items != 0`, `distance_km >= 0` | 12,000 -> 11,960 |
| Data-type validation | `cleaning.py:100` `assert_cleaned`, 8 assertions | run passes |
| Merge validation | `partA:89-95` indicator counts | `left_only` 0 and 0 |
| Train-only outlier fences | `cleaning.py:122` IQR from train only | train 124, test 30 |
| Train-only imputation | `cleaning.py:146` medians and mode from train only | 0 missing after |
| Reproducible split | `partA:70` stratified on `cancelled`, seed 42 | 9,568 / 2,392 |
| NumPy vs pandas check | `partA` manual moments against pandas | 1.07e-13 |
| Missing-value audit per stage | `cleaning.py:59` `record()` per step | 5-row audit table |

**No preprocessing leakage:** outlier fences and imputation statistics are
computed inside `flag_outliers(train, test)` and `impute_train_test(train, test)`
from the training frame only, and applied to both. Confirmed by reading the
implementation and by the run's `Missing cells after imputation` line.

**Outstanding for Part A:** whether the four hypothesis tests chosen are the
tests the brief requires is BLOCKED pending the assignment document.

## Phase 3 - Part B verification (13 December 2026)

### B1: serving contract and training-derived statistics

Executed against the saved pipelines, not read from the report:

```
eta   : FunctionTransformer func=build_features, kw_args keys=['freq_counts']
        freq_counts entries=240 | sum=9568 | train rows=9568
        identical to train['restaurant_id'].value_counts(): True
cancel: same, identical: True

batch  : [49.69799733 57.11190312 58.94955297 35.29059143 58.5069763 ]
single : [49.69799733 57.11190312 58.94955297 35.29059143 58.5069763 ]
max |batch - single| = 7.11e-15

unseen restaurant_id 999999 -> 49.8428 min (no exception)
```

Three things this establishes, all of which Part E depends on:

1. The restaurant frequency encoding is training-derived and frozen into the
   saved artifact as `kw_args={"freq_counts": ...}`. It has 240 entries summing
   to 9,568, exactly `train["restaurant_id"].value_counts()`. Inference cannot
   recompute counts from request data.
2. Predicting one row at a time gives the same answer as predicting the batch to
   7.11e-15, which is float-ordering noise. No feature depends on the composition
   of the request batch, so a single-request API cannot drift from offline
   scoring. The Part E parity requirement is 1e-9; this is four orders tighter.
3. An unseen `restaurant_id` maps to frequency 0 and predicts normally rather
   than raising, so the serving path degrades safely.

### B2: the section 15 narrative defect, corrected with a real run

The defect: `scripts/partB_eta_improve.py` emitted a hard-coded sentence in its
losing branch claiming the challenger "does not beat Lasso's 4.7917 either, so it
fails both conditions". The decision rule at line 442 is
`win = (best_val <= lasso_val - WIN_MARGIN) and (best_cv < LASSO_CV_RMSE)`,
which is False when either test fails, so the narrative could not be derived from
`win` alone. In the actual run the CV test passed (4.7803 < 4.7917) and only the
0.10-minute validation bar failed.

Fixed by computing `cond_val` and `cond_cv` separately and composing the sentence
from each result, including a tally that says "fails one of the two conditions
and the rule requires both" when only one fails.

The fixed script was then executed in an isolated workspace (canonical log, model,
report and README all protected by copies). It reproduced Stage 1 exactly:

```
REFERENCE Lasso (alpha=0.01): val RMSE 4.7789 (Stage 1 reported 4.7789)
C3 Lasso + mean imputation for distance_km: val RMSE 4.7705 | CV 4.7803 +- 0.1394
Best challenger: Lasso + mean imputation for distance_km
  (val 4.7705, improvement over Lasso +0.0084 min; CV 4.7803 vs Lasso CV 4.7917)
Decision rule: win requires val improvement >= 0.10 min AND CV better -> STAY
Outcome: STAY, Lasso kept. No model, log or test numbers changed.
```

The run also proved the script's own non-destructive claim: in the isolated
workspace `experiments/experiment_log.csv` and `models/eta_pipeline.joblib` were
byte-identical before and after. The corrected paragraph produced by the fixed
script was applied to `reports/partB_eta_model.md`. The model-selection decision
(Lasso stays) is unchanged and remains correct.

One honest discrepancy: this run's tuned-XGBoost challenger scored validation RMSE
4.9125 where the committed report records 4.9094. Both lose to Lasso by a wide
margin so the conclusion is unaffected; the cause is XGBoost's nondeterministic
reduction order across platforms. The committed figure is the author's genuine
Linux run and has not been overwritten.

### B4: neural challenger reproduced

Executed in an isolated workspace with the Stage 2 artifacts available:

```
Preprocessed input dimension: 36 (15 numeric + 21 one-hot)
Parameters by formula: 4673; by sum(p.numel()): 4673
pos_weight = 7153/501 = 14.2774
Epoch 13: train loss 0.8846, val PR-AUC 0.3070
Early stopping at epoch 21 (no val PR-AUC improvement for 8 epochs)
Best epoch 13: val PR-AUC 0.3070 (epochs run: 21)
Reload check: max |logit difference| on validation = 0.000e+00 (asserted < 1e-6)
Test comparison at threshold 0.10 (no-skill PR-AUC 0.0656):
  MLP: PR-AUC 0.2676, precision 0.0725, recall 0.9745, cost INR 12466.56/1000
  LR : PR-AUC 0.3387, precision 0.2176, recall 0.5987, cost INR 5280.10/1000
```

Verified: architecture 36 -> 64 -> 32 -> 1; parameter count agrees between the
closed-form formula and `sum(p.numel())` at 4,673; `pos_weight` 14.2774 from the
subtrain class balance; best epoch 13; early stopping at 21 epochs with patience
8; checkpoint reload reproduces validation logits to exactly 0.0; and the final
decision is a genuine negative result, the MLP losing on PR-AUC
(0.2676 against 0.3387) and costing 2.4 times more (INR 12,466.56 against
5,280.10 per 1,000), so logistic regression correctly stays in production.

Reproducibility note: per-epoch training losses match the committed report to all
four printed decimals (1.2973, 1.1452, 1.0891, 1.0535, 0.9984, 0.8846 and the
rest), confirming deterministic seeding, batching and optimisation. Validation
PR-AUC differs in the fourth decimal (0.3070 here, 0.3071 committed) and the saved
checkpoints differ in their last bits. Cause: the committed run was Linux CPU, this
run is Windows with 8 threads, and BLAS reduction order differs. The committed
0.3071 has not been altered; it is the author's genuine run, and this verification
confirms it to within 1e-4 with an identical conclusion.

### B2: experiment log completeness, factual position

```
14 rows (13 model runs + 1 FINAL), exactly one FINAL row
LR-01, KNN-01..03, RIDGE-01..02, LASSO-01..02, ELNET-01,
RF-01, RF-RS-01..02, XGB-01, FINAL
```

The searches evaluated more configurations than the log records: kNN swept 15 odd
values of k (3 to 31) and logs 3 rows (best plus both endpoints); the Ridge and
Lasso alpha grids each had 10 values and log 2 rows (best plus second best); the
random forest randomised search sampled 20 configurations and logs 2. The full
sweeps are tabulated in the report, sections 6 and 7, so the evidence exists even
where it is not a log row.

Whether the brief requires every sampled configuration as a log row is BLOCKED
pending the assignment document. If it does, the fix is additive: extend
`log_row` coverage and re-run, which adds rows without changing any model, metric
or the FINAL decision. No experiment result would be invented.

## Phase 4 - Part C verification (13 December 2026)

Executed in an isolated workspace. `reports/partC_customer_intelligence.md`
regenerated **byte-identical** to the committed version, so every figure in that
report is reproducible from the committed data on this machine.

```
K=2: WCSS 3587.0, Dunn 0.1740      K=3: WCSS 900.6, Dunn 0.3342
WCSS elbow at K=3 (74.9% drop from K=2); Dunn peak at K=3
Segment 0 Late-night premium diners  n=338  orders 5.08  INR 647  promo .150  late .402
Segment 1 Occasional budget orderers n=842  orders 3.06  INR 281  promo .101  late .054
Segment 2 Frequent promo regulars    n=620  orders 9.01  INR 421  promo .451  late .097
PCA explained variance [0.5341 0.4046 0.0337 0.0276]; components for 95%: 3

z-score |z|>3           flagged 120  tp 120  precision 1.000  recall 1.000  F1 1.000
IQR rule                flagged 156  tp 120  precision 0.769  recall 1.000  F1 0.870
Isolation forest 0.005  flagged  60  tp  60  precision 1.000  recall 0.500  F1 0.667
Isolation forest 0.01   flagged 120  tp 117  precision 0.975  recall 0.975  F1 0.975
Isolation forest 0.02   flagged 240  tp 120  precision 0.500  recall 1.000  F1 0.667

Interactions 19694 ratings, 2996 users, 80 restaurants, sparsity 0.9178
Holdout 15755 train / 3939 test; global-mean RMSE 1.1751, item-based RMSE 1.0055
```

Verified against the master prompt's Part C checklist: feature construction and
scaling, K-Means over K=2..7, WCSS elbow, Dunn index computed from its definition,
K selection by both criteria agreeing on K=3, named segment profiles with one
action each, PCA explained variance and centroids, all three anomaly detectors,
the contamination sensitivity sweep at 0.005/0.01/0.02, scoring against the 120
injected truth ids, the 20 percent rating holdout, global-mean baseline,
item-item cosine similarity on user-mean-centred columns, and top-5 lists.

Cold-start handling: the recommender falls back to the user mean and then the
global mean when no positive-similarity neighbour exists. The committed report
already discloses this rather than hiding it - it states that user 3's list "is
the fallback made visible: every candidate predicts at the same value, so the
tie-break by smaller restaurant ID decides", and names "no cold-start handling
beyond fallbacks" in its limitations. No correction needed.

README claims cross-checked and all accurate: K=3 by WCSS elbow, isolation forest
F1 0.975 at contamination 0.01, recommender RMSE 1.0055 against global-mean
1.1751.
