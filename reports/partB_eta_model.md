# Part B Stage 1: ETA (Delivery-Time) Regression

## 1. Problem framing

- **Target:** `delivery_time_min`, minutes from order placement to
  delivery, for a single order.
- **Problem type:** supervised regression (continuous target).
- **Success metric:** root mean squared error (RMSE) in minutes on the
  held-out test set (`data/test.csv`, 2,392 orders). RMSE is used
  because it is in the same units as the estimate the customer sees
  and it penalises large misses: one 20-minute miss counts more
  than two 10-minute misses.
- **Success criterion:** the final model must cut test RMSE by at least
  30% versus the baseline (predict the training-set mean for every
  order).
- **Data:** Part A split, train 9,568 orders, test 2,392 orders
  (seed 42, stratified on `cancelled`). Mean delivery time in the
  training set is 53.92 minutes. All seeds in this stage are
  42. `data_version` for every experiment-log row is the SHA-256 hash
  of `data/train.csv`: `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`.

## 2. Leakage register: every excluded column of orders.csv

`orders.csv` has 16 columns. The target and the seven columns below
never reach a model. `build_features` in `src/features.py` drops them;
the register is the audit trail for that decision.

| Column | Status | Reason |
| --- | --- | --- |
| `order_id` | Excluded | Row identifier. It carries no information about the order and a model that memorised it could not generalise to new orders. |
| `customer_id` | Excluded | Identifier, not a feature. Customer history is a Part C segmentation input, not a Stage 1 ETA input; a raw id would only let the model memorise individual customers. |
| `restaurant_id` (raw) | Excluded as a raw value; used only via frequency encoding | The raw integer id has no ordinal meaning. It enters the model only as `restaurant_freq`, the count of training orders for that restaurant (unseen ids map to 0). |
| `order_ts` (raw) | Excluded as a raw value; only hour-derived features used | A timestamp is an identifier for the row, not a predictor. Only `hour`, `hour_sin`/`hour_cos` and the peak-hour flag (19-21) are kept. |
| `delivery_time_min` | Excluded, it is the target | The quantity being predicted. Including it would be perfect leakage. |
| `cancelled` | Excluded, leaky | Cancellation is only known after the order outcome; at the moment the estimate is shown the order has not been cancelled. It is also the target of Stage 2, not an ETA input. |
| `refund_issued` | Excluded, leaky | Recorded after the order outcome (the generator sets it from `cancelled`). It cannot be known when the estimate is shown. |
| `is_value_outlier` | Excluded (Part A flag, not an orders.csv column) | A flag derived from `order_value_inr` by Part A IQR fences. It adds no information beyond the value itself and is an artefact of the audit, not an order attribute. |

### Availability decisions: prep_time_min and rider_load

- **`prep_time_min` KEPT.** The estimate is produced when the
  restaurant accepts the order, and at that moment the kitchen quotes
  a preparation time for that order. That quoted time is what this
  column records (in the data it is centred on the restaurant's
  `avg_prep_min`, i.e. a kitchen estimate, not a post-hoc measurement).
  It is therefore known at the moment the estimate is shown. Caveat:
  if the platform's pipeline ever recorded the *realised* prep time
  after cooking instead of the quoted time, this column would become
  leakage and the model would have to fall back to `avg_prep_min`
  from `restaurants.csv`, which is already a feature.
- **`rider_load` KEPT.** This is the number of orders already
  assigned to the rider at assignment time. The ETA the customer sees
  is the post-assignment estimate: the rider is assigned at order
  confirmation, the dispatcher knows the rider's current load at that
  moment, and the estimate is computed (or refreshed) then. Caveat: an
  estimate shown at checkout *before* any rider is assigned could not
  use this column. This model is the post-assignment estimate, and a
  pre-assignment variant would have to drop it.

## 3. Features

`build_features(df, freq_counts)` in `src/features.py` is the first
step of every saved pipeline, as
`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)`
with `freq_counts = train["restaurant_id"].value_counts().to_dict()`
computed once from the training set. It (a) left-joins
`restaurants.csv` (cuisine, rating, avg_prep_min, price_tier);
(b) extracts `hour` and a peak-hour flag (19-21 inclusive) from
`order_ts`; (c) encodes hour cyclically (`hour_sin`, `hour_cos`);
(d) frequency-encodes `restaurant_id` from `freq_counts` (absent id →
0); (e) adds the interaction `distance_km × rain indicator`
(`distance_x_rain`, rain = rain or heavy_rain) and the binned feature
`distance_band` (short ≤ 3 km, medium 3-7 km, long > 7 km).

After it, a `ColumnTransformer` imputes (median for numerics,
most-frequent for categoricals), scales numerics with
`StandardScaler`, and one-hot encodes categoricals
(`handle_unknown="ignore"`). Linear-family models
(linear regression, Ridge, Lasso, ElasticNet) use
`OneHotEncoder(drop="first")`; tree models keep the full one-hot.

### Full-rank check (linear family)

The dense design matrix from the fitted linear preprocessing on the
training set has shape (9568, 31) and, with an
intercept column added, rank 32 against 32
columns + intercept: full column rank, as required. (One design
choice matters here: `is_rain` is used only inside the
`distance_x_rain` interaction and is *not* exposed as its own column,
because it equals the sum of the rain and heavy_rain weather dummies
and would otherwise make the matrix rank-deficient.)

## 4. Baseline and success criterion

Predicting the training-set mean (53.92 minutes) for every
order gives test RMSE 14.7496 minutes
(test MAE 11.3617). The success criterion is a final
test RMSE at or below 70% of that, i.e. ≤ 10.3247
minutes.

## 5. The one ETA validation split

A single 80/20 random split of the training set
(`train_test_split`, `test_size=0.2`, `random_state=42`, no
stratification) is defined once and reused for every validation
number in this stage: 7,654 orders to fit on, 1,914 orders
to validate on. All `val_rmse` figures in the experiment log are
RMSE on this split for a fit on the other 80%. The test set is never
used to choose anything. It is evaluated once, for the single chosen
model, at the end.

## 6. Linear regression and kNN

- **Linear regression:** 5-fold CV RMSE 4.7934 ±
  0.1468 minutes; validation RMSE 4.7872 minutes.

### Three largest linear coefficients (absolute value)

| Feature | Coefficient (min) | What it means |
| --- | --- | --- |
| `weather_heavy_rain` | +14.0817 | a one-hot dummy: orders with weather = heavy_rain take +14.08 minutes vs the baseline category weather = clear (all else equal) |
| `weather_rain` | +6.0134 | a one-hot dummy: orders with weather = rain take +6.01 minutes vs the baseline category weather = clear (all else equal) |
| `is_peak` | +5.0800 | orders placed in the 19-21 peak window take +5.08 minutes vs off-peak orders (all else equal) |

### kNN (features scaled by the pipeline)

k was chosen from the odd values 3-31 by 5-fold CV on the training
set (shuffle, seed 42). Mean CV RMSE per k:

| k | Mean CV RMSE (min) | Std |
| ---: | ---: | ---: |
| 3 | 7.7003 | 0.1435 |
| 5 | 7.2508 | 0.2046 |
| 7 | 7.0758 | 0.2262 |
| 9 | 6.9745 | 0.2128 |
| 11 | 6.9566 | 0.2302 |
| 13 | 6.9383 | 0.2178 |
| 15 | 6.9267 | 0.2173 |
| 17 | 6.9350 | 0.2201 |
| 19 | 6.9443 | 0.2232 |
| 21 | 6.9569 | 0.2354 |
| 23 | 6.9660 | 0.2317 |
| 25 | 6.9846 | 0.2345 |
| 27 | 7.0089 | 0.2303 |
| 29 | 7.0230 | 0.2222 |
| 31 | 7.0465 | 0.2207 |

Best k = 15 (CV RMSE 6.9267 ±
0.2173 minutes; validation RMSE 6.8724
minutes). CV RMSE falls as k grows from 3 (very local, high
variance), reaches its minimum here, then rises slowly. This is the usual
trade-off: few neighbours follow the noise of single orders, while many
neighbours include orders that are less alike.

## 7. Ridge, Lasso, ElasticNet

Penalty strength was chosen by 5-fold CV over a logarithmic grid of
10 values (0.01, 0.03, 0.10, 0.32, 1.00, 3.16, 10.00, 31.62, 100.00,
1000.00). ElasticNet uses `l1_ratio=0.5`.

| Model | Chosen alpha | CV RMSE (min) | Validation RMSE (min) |
| --- | ---: | ---: | ---: |
| Ridge | 1.6681 | 4.7934 ± 0.1471 | 4.7865 |
| Lasso | 0.01 | 4.7917 ± 0.1481 | 4.7789 |
| ElasticNet | 0.01 | 4.8094 ± 0.1530 | 4.7878 |

Full per-alpha CV tables are in `scripts/partB_eta.py` (`ALPHA_GRID`
with `alpha_cv`). The chosen strengths above are the minima. Ridge's
choice was made by exhaustive `GridSearchCV` over the same grid (see
§10).

### Lasso coefficients set exactly to zero

At the chosen alpha (0.01), Lasso sets
8 coefficient(s) exactly to zero:
`items`, `price_tier`, `hour_sin`, `hour_cos`, `city_Mumbai`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_Pizza`.

**Why Lasso can do this while Ridge cannot:** Lasso penalises the
sum of *absolute* coefficient values (L1). The L1 penalty has a sharp
corner at zero, so when a feature's contribution is small the
optimiser's cheapest move is to push its coefficient all the way to
exactly zero, because the penalty's subgradient at zero can balance the
gradient of the loss. Ridge penalises the sum of *squared*
coefficients (L2), whose gradient is proportional to the coefficient
itself: as a coefficient shrinks toward zero the penalty's pull
vanishes, so the optimum sits at a small but non-zero value instead.
Ridge shrinks everything. Lasso shrinks *and* selects.

## 8. Random forest (OOB) and XGBoost (early stopping)

Both were fitted on the 80% part of the ETA validation split and
scored on the same 20% validation split.

- Random forest (300 trees, seed 42): OOB R² 0.8680
  vs validation R² 0.8647 (validation RMSE
  5.2637 minutes). OOB R² is computed on the out-of-bag
  orders of the 80% fit part; the validation R² is on the untouched
  20%. They are close, so the OOB score is a fair estimate of
  held-out performance here. It does not show whether the forest overfits,
  which would need its score on the fitted orders as well. Test R²
  0.8654 is a reporting figure only. It was not used to
  choose anything and does not appear in the experiment log.
- XGBoost (learning rate 0.05, max depth 6, subsample 0.8,
  colsample 0.8, up to 1000 trees, early stopping after 50 rounds
  without improvement on the validation split): best iteration
  159 (0-based), i.e. 160 trees used.
  Validation RMSE 4.9706 minutes. Early stopping was
  used only in this single fit, with the validation split as its eval
  set, never inside any cross-validation or search.

## 9. Random-forest feature importance (80% fit)

### Impurity-based importance (mean decrease in impurity, dummies summed back into their parent feature)

| Feature | Importance |
| --- | --- |
| distance_km | 0.6225 |
| prep_time_min | 0.1463 |
| distance_x_rain | 0.0568 |
| weather | 0.0339 |
| rider_load | 0.0285 |

### Permutation importance (mean increase in validation RMSE when the feature is shuffled, 5 repeats, on the validation split)

| Feature | Mean ΔRMSE (min) | Std |
| --- | --- | --- |
| distance_km | 10.2289 | 0.0925 |
| prep_time_min | 3.2732 | 0.0961 |
| distance_x_rain | 1.5289 | 0.0634 |
| weather | 0.9613 | 0.0315 |
| rider_load | 0.7692 | 0.0567 |

The two rankings may disagree because they measure different
things: impurity importance credits a feature for every split it
makes during training, including splits that merely fit training
noise, and it favours high-cardinality and continuous features that
offer many split points. Permutation importance measures what
actually happens to held-out error when the feature's signal is
destroyed, so a feature the trees lean on heavily in training but
that adds little out-of-sample scores low. When they disagree, the
permutation ranking is the one to trust for "what matters for the
estimate the customer sees".

## 10. Tuning and the experiment log

- **Exhaustive grid search, Ridge:** `GridSearchCV` over the
  10-value alpha log grid, 5-fold CV. Best alpha 1.6681
  (CV RMSE 4.7934); second-best alpha
  0.464159 (CV RMSE 4.7934) is
  logged as RIDGE-02.
- **Randomised search, random forest:** `RandomizedSearchCV`, 20
  sampled configs from n_estimators {100, 200, 300, 400},
  max_depth {None, 8, 12, 16, 20}, min_samples_leaf {1, 2, 4},
  max_features {0.5, 0.7, 1.0}, min_samples_split {2, 5, 10},
  3-fold CV. Best config {'n_estimators': 400, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_features': 0.7, 'max_depth': None} (CV RMSE
  5.2773); second-best {'n_estimators': 400, 'min_samples_split': 10, 'min_samples_leaf': 2, 'max_features': 0.7, 'max_depth': 16} (CV RMSE
  5.2775) is logged as RF-RS-02.

Every run is recorded in `experiments/experiment_log.csv` (13 runs).
`data_version` is the SHA-256 of `data/train.csv` in every row.
`val_rmse` is RMSE on the ETA validation split for a fit on the other
80%. Test columns are empty in every row except the single FINAL row:
the test set was evaluated once, for the chosen model only. Baseline
and random-forest test figures are report-only and never enter the
log.

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LR-01 | linear_regression | 4.7934 | 0.1468 | 4.7872 |  |  |  |
| KNN-01 | knn | 6.9267 | 0.2173 | 6.8724 |  |  |  |
| KNN-02 | knn | 7.7003 | 0.1435 | 7.7238 |  |  |  |
| KNN-03 | knn | 7.0465 | 0.2207 | 6.9227 |  |  |  |
| RIDGE-01 | ridge | 4.7934 | 0.1471 | 4.7865 |  |  |  |
| RIDGE-02 | ridge | 4.7934 | 0.1469 | 4.7870 |  |  |  |
| LASSO-01 | lasso | 4.7917 | 0.1481 | 4.7789 |  |  |  |
| LASSO-02 | lasso | 4.7963 | 0.1511 | 4.7758 |  |  |  |
| ELNET-01 | elasticnet | 4.8094 | 0.1530 | 4.7878 |  |  |  |
| RF-01 | random_forest | 5.2921 | 0.1331 | 5.2637 |  |  |  |
| RF-RS-01 | random_forest_random_search | 5.2773 | 0.0604 | 5.2131 |  |  |  |
| RF-RS-02 | random_forest_random_search | 5.2775 | 0.0617 | 5.2154 |  |  |  |
| XGB-01 | xgboost | 4.9873 | 0.1241 | 4.9706 |  |  |  |
| FINAL | lasso | 4.7917 | 0.1481 | 4.7789 | 4.9176 | 3.5317 | 0.8888 |

## 11. Final model

The chosen model, with the lowest validation RMSE among the candidates, is
lasso (validation RMSE 4.7789 minutes).
Refitted on the full training set (9,568 orders) and evaluated once
on the test set:

| Metric | Value |
| --- | --- |
| Test RMSE | **4.9176 minutes** |
| Test MAE | **3.5317 minutes** |
| Test R² | **0.8888** |

Versus the baseline test RMSE of 14.7496 minutes,
that is a 66.7% reduction, the 30% target
(≤ 10.3247 minutes) is MET.

## 12. Residual and segment analysis (test set, final model)

Residual = actual − predicted. A positive residual means the order
took longer than estimated. A negative one means it arrived early.

- **Overall:** residual mean -0.0450 minutes, residual
  standard deviation 4.9184 minutes. The mean is close to
  zero, so the model is not systematically early or late.

### RMSE by city

| City | Orders | RMSE (min) |
| --- | ---: | ---: |
| Bengaluru | 518 | 4.6189 |
| Delhi | 450 | 4.7394 |
| Hyderabad | 426 | 4.9281 |
| Mumbai | 525 | 4.8216 |
| Pune | 473 | 5.4666 |

### RMSE by distance band (short ≤ 3 km, medium 3-7 km, long > 7 km)

| Distance band | Orders | RMSE (min) | Residual std (min) |
| --- | --- | ---: | ---: |
| short | 950 | 3.5894 | 3.5913 |
| medium | 1,021 | 4.1990 | 4.1931 |
| long | 330 | 5.5861 | 5.5879 |
| distance missing | 91 | 13.7904 | 13.8380 |

The 91 test orders with a missing `distance_km` fall
in no band. They are excluded from the bands above and reported as
the separate "distance missing" row.

Does error spread grow with distance? yes, RMSE rises from the short band to the long band.
The residual standard deviation rises across the bands, so longer trips are not just slower on average but also less predictable. For how
the estimate should be presented, that means a single point estimate
is misleading for long trips: the app should show a wider window
(e.g. a range, or "usually arrives within X-Y minutes") for long
distances and a tighter one for short trips, rather than quoting the
same precision everywhere.

### In business language

A typical estimate is off by 3.5 minutes (mean
absolute error), and the RMSE of 4.9 minutes means
an occasional miss is larger than that. On the test set
66% of orders arrived within 4 minutes of the estimate and
93% within 8 minutes. If the app quotes 45 minutes, about
two orders in three arrive between 41 and 49 minutes.

### Limitations

The least reliable segment is the orders with a missing `distance_km` (RMSE 13.8 minutes, 2.8x the overall 4.9), far worse than even the long-distance band (5.6 minutes): with no distance the model falls back to the median distance and the estimate is essentially a guess, so for those orders the app should show a very wide window, or mark the estimate provisional until the distance is known. Among cities, Pune is the
worst (RMSE 5.5 minutes). Orders with no distance
account for about half of the difference between cities. When the distance is
known, the cities range only from 4.0 to 4.4
minutes. The model also leans on the kitchen's quoted prep time and
the rider's load at assignment, so if either ever stops being
available at the moment the estimate is shown (see §2), accuracy
will drop and the model would need retraining without those features.

### Discussion

**Why Lasso was selected.** Cross-validation chose the penalty strength
and validation RMSE chose the model family. Run LASSO-02 has a slightly
lower validation RMSE (4.7758 against 4.7789), but its
cross-validation error is higher (4.7963 against
4.7917). Cross-validation uses every training order instead
of one split, so the first setting was kept. The four linear models are
within 0.01 minutes of each other
on validation, so Lasso is not clearly more accurate than the others. An
added benefit is that it removes 8 coefficients.

**Why simpler models won.** The large gap is between model families:
4.78 minutes for Lasso, 4.97 for XGBoost,
5.21 for the best random forest and 6.87 for kNN. The
generator adds the effect of distance, preparation time, rider load and
weather, which is the form a linear model assumes. This is the most likely
reason for the ranking, although no separate test was run to confirm it. Trees
must approximate a straight line with steps, and kNN gives every scaled column
the same weight, including columns that have no effect on delivery time.

**What the error consists of.** Orders with no distance are
3.8% of the test set but cause 30% of the
squared error. Without them the test RMSE is 4.20 minutes. In
this data the missing distances are random, so no algorithm can recover them.

**What this means for the business.** If orders without a distance could be
predicted as well as the others, the RMSE would fall to about that level. No
model in section 15 came near such a gain, so recording every distance should
come before a more complex model. The app
should quote a range and widen it with distance. Experiments 2 and 6 in
`docs/scientific_model_improvements.md` measure how wide it should be.

## 13. Artefact

- **File:** `models/eta_pipeline.joblib`
  (3,468 bytes, 0.00 MB, under the 25 MB limit)
- **SHA-256:** `587c9e11fe522d71ff79a51902271ddac3d8efc2930442f3a54476eeb6eff6f7`
- The file is a single scikit-learn `Pipeline` (feature engineering →
  preprocessing → lasso) saved with
  `joblib.dump(..., compress=3)`. It loads and predicts five rows of
  `data/test.csv` (verified by the script; predictions
  [49.7, 57.1, 58.9, 35.3, 58.5]).
- **A model file must never be loaded from an untrusted source.**
  Unpickling a `joblib`/`pickle` file executes arbitrary code from
  that file, so only load model files produced by this repository (or
  another source you trust and have verified by hash: the SHA-256
  above is the fingerprint to check against).

## 14. Reproduction

```bash
PYTHONPATH=. python scripts/partB_eta.py
```

Prints the data version, the full-rank check, the baseline and its
success threshold, the linear coefficients, the kNN best k, the
chosen regularisation strengths, the random-forest OOB vs validation
R², the XGBoost best iteration, the chosen model, the FINAL test
metrics, the residual/segment tables, and the saved model file size
and SHA-256. The script appends 14 rows to
`experiments/experiment_log.csv` and writes this report.

## 15. Improvement attempt (7 December 2026)

Stage 1 chose Lasso (validation RMSE 4.7789 minutes, test
RMSE 4.9176 minutes). The generator's noise term is N(0, 1) ×
(3 + 0.25 × distance_km), so the irreducible error floor is about
4.10 minutes (square root of the mean of (3 + 0.25d)² over
the training distances). Lasso sits about 0.8 minutes above it, and
most of that gap is the missing-distance segment (see below). This
attempt tried to close it. Every challenger was chosen on
validation only (the ETA validation split and 5-fold CV on the
training set). The test set was not used to choose anything.
Rule fixed in advance: replace Lasso only with a validation improvement
of at least 0.10 minutes AND a better 5-fold CV mean.

| Challenger | Validation RMSE (min) | Validation missing-distance RMSE (min) | 5-fold CV RMSE (min) |
| --- | ---: | ---: | ---: |
| Lasso + mean imputation for distance_km | 4.7705 | 12.9256 | 4.7803 |
| Lasso + model-based distance imputation | 4.7744 | 12.9645 | 4.7785 |
| Lasso + extra interactions | 4.7788 | 13.0651 | 4.7925 |
| Lasso + missing-distance indicator | 4.7793 | 13.0638 | 4.7918 |
| Ridge (wider alpha grid) | 4.7867 | 13.0724 | 4.7934 |
| XGBoost (tuned, 30 configs) | 4.9094 | 12.9822 | 4.9445 |
| Random forest (tuned, 20 configs) | 5.2040 | 13.1584 | 5.2525 |
| REFERENCE Lasso (Stage 1) | 4.7789 | 13.0626 | 4.7917 |

- (a) Harder-tuned XGBoost (30 configs) and random forest (20
  configs): wider grids and more configs than Stage 1. Neither
  beat Lasso on validation. This fits a generator that adds its effects
  in straight lines, which leaves little for a tree ensemble to add.
- **(b) Missing-distance handling:** the indicator, the model-based
  imputation and mean imputation all leave the missing-distance
  validation RMSE around 13.1 minutes, barely
  different from Lasso's. The reason is structural: in the generator
  the distance is drawn independently of every other column, so no
  other feature carries any information about a missing distance.
  The best any model can do for those orders is assume a typical
  distance, so their error comes mainly from not knowing the real
  one. The missing-distance
  segment is therefore largely irreducible, not a modelling failure.
- **(c) Extra interactions and a wider Ridge grid:** no material
  gain. The true function has no distance² or distance × prep term,
  so no gain was expected from the interactions. Ridge's wider grid
  gives almost the same result as the first grid.

**Outcome: Lasso stays.** The best challenger was
Lasso + mean imputation for distance_km (validation RMSE 4.7705 minutes), an
improvement of +0.0084 minutes over Lasso, which
is below the 0.10-minute validation bar. Its 5-fold CV of 4.7803 minutes does beat Lasso's 4.7917, so it fails one of the two conditions and the rule requires both. No model file, log row or
number in this report was changed by this attempt. The attempt is
recorded here and in `scripts/partB_eta_improve.py` so the work is
auditable.
