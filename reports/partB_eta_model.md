# Part B Stage 1: ETA (Delivery-Time) Regression

## 1. Problem framing

- **Target:** `delivery_time_min`, the number of minutes from order placement to
  delivery for a single order.
- **Problem type:** supervised regression (continuous target).
- **Success metric:** root mean squared error (RMSE) in minutes on the
  held-out test set (`data/test.csv`, 2,392 orders). RMSE is
  expressed in minutes, the same unit as the estimate shown to customers. It also penalizes
  large errors, so one 20-minute error counts more than two 10-minute errors.
- **Success criterion:** the final model must reduce test RMSE by at least
  30% compared with a baseline that predicts the training set mean for every order.
- **Data:** Part A split, train 9,568 orders, test 2,392 orders
  (seed 42, stratified on `cancelled`). Mean delivery time in the
  training set is 53.92 minutes. All seeds in this stage are
  42. `data_version` for every experiment-log row is the SHA-256 hash
  of `data/train.csv`: `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`.

## 2. Leakage register: every excluded column of orders.csv

`orders.csv` has 16 columns. The target and the seven other columns listed below
are never provided to a model. The `build_features` function in `src/features.py` removes
them, and this register documents the reason for each exclusion.

| Column | Status | Reason |
| --- | --- | --- |
| `order_id` | Excluded | Row identifier. It contains no information about the order, and a model that memorized it would not generalize to new orders. |
| `customer_id` | Excluded | Identifier. Customer history is used for segmentation in Part C and is not an input here. A raw identifier would only allow the model to memorize individual customers. |
| `restaurant_id` (raw) | Excluded as a raw value and used only through frequency encoding | The integer identifier has no ordinal meaning. The model uses only `restaurant_freq`, the number of training orders for that restaurant. Unseen restaurants receive the value 0. |
| `order_ts` (raw) | Excluded as a raw value. Only features derived from the hour are used | A raw timestamp identifies a row and does not predict future orders. Only `hour`, `hour_sin`, `hour_cos` and the peak-hour flag (19-21) are retained. |
| `delivery_time_min` | Excluded, it is the target | This is the quantity being predicted. Including it would cause complete target leakage. |
| `cancelled` | Excluded, leaky | Cancellation becomes known only after the estimate has been shown. It is also the target variable in Stage 2. |
| `refund_issued` | Excluded, leaky | Recorded after the order outcome, because the generator derives it from `cancelled`. It is unknown when the estimate is shown. |
| `is_value_outlier` | Excluded (Part A flag, not an orders.csv column) | Derived from `order_value_inr` using the IQR limits in Part A. It adds no information beyond the order value and was created for the data audit. |

### Availability decisions: prep_time_min and rider_load

- **`prep_time_min` is retained.** The estimate is produced when the restaurant accepts the
  order and the kitchen quotes a preparation time. This column is interpreted as that quoted
  time. In the data, its values are centered on the restaurant's `avg_prep_min`, which is
  consistent with a kitchen estimate. The value is therefore available when the delivery
  estimate is shown. If the platform recorded the actual preparation time after cooking, this
  column would cause leakage. The model would then have to use only `avg_prep_min` from
  `restaurants.csv`, which is already a feature.
- **`rider_load` is retained.** This column records how many orders the rider already has at
  the time of assignment. The customer receives an estimate after a rider has been assigned,
  when the dispatcher knows the rider's current load. An estimate shown at checkout, before
  any rider is assigned, could not use this column. A separate model without `rider_load`
  would be required for that purpose.

## 3. Features

The function `build_features(df, freq_counts)` in `src/features.py` is the first step of
every saved pipeline. It is included as
`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)`
with `freq_counts = train["restaurant_id"].value_counts().to_dict()`
computed once from the training set. The function performs five operations:

- It joins `restaurants.csv` to add cuisine, rating, avg_prep_min and price_tier.
- It extracts `hour` and a peak-hour flag (19-21 inclusive) from `order_ts`.
- It encodes the hour as a cyclical variable with `hour_sin` and `hour_cos`.
- It replaces `restaurant_id` with its training frequency. Unseen restaurants receive 0.
- It adds the interaction `distance_x_rain`, which is distance multiplied by an indicator for
  rain or heavy_rain, and the categorical feature `distance_band` (short ≤ 3 km,
  medium 3-7 km, long > 7 km).

A `ColumnTransformer` then imputes missing values, using the median for numeric features and
the most frequent value for categorical features. It scales numeric features with
`StandardScaler` and applies one-hot encoding to categorical features with
`handle_unknown="ignore"`. The linear models (linear regression, Ridge, Lasso and
ElasticNet) use `OneHotEncoder(drop="first")`, whereas the tree models use the complete
one-hot encoding.

### Full-rank check for the linear models

The fitted preprocessing steps for the linear models produce a dense design matrix. For the
training set, its shape is (9568, 31). After an intercept column is
added, the matrix has rank 32 and 32 columns, so it has full column rank as required.
One design decision is important for this result. The rain indicator is used only to compute
`distance_x_rain` and is not included as a separate column. It equals the sum of the rain and
heavy_rain dummy variables, so including it would make the matrix rank-deficient.

## 4. Baseline and success criterion

Predicting the training set mean of 53.92 minutes for every order gives
a test RMSE of 14.7496 minutes and a test MAE of 11.3617 minutes. To meet
the success criterion, the final test RMSE must not exceed 70% of the baseline, which is
10.3247 minutes.

## 5. Validation split

A single 80/20 random split of the training set
(`train_test_split`, `test_size=0.2`, `random_state=42`, no
stratification) is defined once and used for every validation
result in this stage. It contains 7,654 training orders and 1,914 validation
orders. Each `val_rmse` value in the experiment log is the RMSE on these validation orders
for a model fitted on the other 80%. The test set is not used to make any decision. The selected
model is evaluated on it once, at the end. The baseline (section 4) and the random forest
(section 8) also have test results. The assignment permits both as reporting figures, and neither
influenced the choice of a model or parameter.

## 6. Linear regression and kNN

- **Linear regression:** 5-fold cross-validated RMSE 4.7934 ±
  0.1468 minutes; validation RMSE 4.7872 minutes.

### Three largest linear coefficients by absolute value

| Feature | Coefficient (min) | What it means |
| --- | --- | --- |
| `weather_heavy_rain` | +14.0817 | Orders with weather = heavy_rain take +14.08 minutes compared with the baseline category weather = clear, with the other features held constant |
| `weather_rain` | +6.0134 | Orders with weather = rain take +6.01 minutes compared with the baseline category weather = clear, with the other features held constant |
| `is_peak` | +5.0800 | Orders placed in the 19-21 peak period take +5.08 minutes compared with off-peak orders, with the other features held constant |

### kNN (features scaled by the pipeline)

The value of k was selected from the odd numbers 3 to 31 by shuffled 5-fold
cross-validation on the training set with seed 42. The table shows the mean cross-validated
RMSE for each value.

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
minutes). The cross-validated RMSE decreases from k = 3, reaches its minimum at this
value and then increases gradually. This pattern reflects the trade-off between variance and
bias. With few neighbors, predictions follow the noise in individual orders. With many
neighbors, predictions include orders that are less similar.

## 7. Ridge, Lasso, ElasticNet

The penalty strength was selected by 5-fold cross-validation over a logarithmic grid of 10
values from 0.01 to 1000. Each value is about 3.6 times the previous one. ElasticNet uses
`l1_ratio=0.5`. The table shows the mean cross-validated RMSE in minutes and its standard
deviation for every value.

| Alpha | Ridge | Lasso | ElasticNet |
| ---: | ---: | ---: | ---: |
| 0.01 | 4.7934 ± 0.1468 | 4.7917 ± 0.1481 | 4.8094 ± 0.1530 |
| 0.03594 | 4.7934 ± 0.1468 | 4.7963 ± 0.1511 | 4.9170 ± 0.1635 |
| 0.1292 | 4.7934 ± 0.1468 | 4.8800 ± 0.1632 | 5.2578 ± 0.1717 |
| 0.4642 | 4.7934 ± 0.1469 | 5.4033 ± 0.1714 | 6.0051 ± 0.1730 |
| 1.668 | 4.7934 ± 0.1471 | 6.6237 ± 0.1630 | 8.3371 ± 0.2054 |
| 5.995 | 4.7937 ± 0.1477 | 10.8749 ± 0.2272 | 12.3624 ± 0.2601 |
| 21.54 | 4.7985 ± 0.1499 | 14.5551 ± 0.2913 | 14.5147 ± 0.2948 |
| 77.43 | 4.8421 ± 0.1564 | 14.5551 ± 0.2913 | 14.5551 ± 0.2913 |
| 278.3 | 5.0368 ± 0.1662 | 14.5551 ± 0.2913 | 14.5551 ± 0.2913 |
| 1000 | 5.4675 ± 0.1695 | 14.5551 ± 0.2913 | 14.5551 ± 0.2913 |

A strong penalty reduces accuracy for every model. From an alpha of about 22 for Lasso and 77 for
ElasticNet, all coefficients are zero, and the model predicts the mean for every order. The
following table lists the selected values:

| Model | Chosen alpha | CV RMSE (min) | Validation RMSE (min) |
| --- | ---: | ---: | ---: |
| Ridge | 1.6681 | 4.7934 ± 0.1471 | 4.7865 |
| Lasso | 0.01 | 4.7917 ± 0.1481 | 4.7789 |
| ElasticNet | 0.01 | 4.8094 ± 0.1530 | 4.7878 |

The selected strengths have the lowest cross-validated RMSE. For Lasso and ElasticNet, the lowest
RMSE occurs at the smallest value of the grid. A weaker penalty was not tested, so a smaller value
could be slightly better. The possible gain is small, because linear regression, which has no
penalty, has a cross-validated RMSE of 4.7934 minutes. The grid and the search are
defined in `scripts/partB_eta.py` as `ALPHA_GRID` and `alpha_cv`. For Ridge, an exhaustive
`GridSearchCV` was run over the same grid, as described in section 10.

### Lasso coefficients set exactly to zero

At the selected alpha of 0.01, Lasso sets the following
8 coefficients exactly to zero:
`items`, `price_tier`, `hour_sin`, `hour_cos`, `city_Mumbai`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_Pizza`.

**Why Lasso can do this while Ridge cannot:** Lasso penalizes the sum of the
absolute coefficient values (L1). This penalty is not differentiable at zero. When a feature
contributes little, the subgradient of the penalty at zero can balance the gradient of the
loss, so the optimal coefficient is exactly zero. Ridge penalizes the sum of the squared
coefficients (L2). The gradient of this penalty is proportional to the coefficient, so its
effect disappears as the coefficient approaches zero. The optimal value is therefore small
but usually not zero. Ridge shrinks all coefficients, whereas Lasso both shrinks coefficients
and selects features.

## 8. Random forest and XGBoost

Both models were fitted on the 80% portion of the validation split and evaluated on the
remaining 20%.

- Random forest (300 trees, seed 42): OOB R² 0.8680
  compared with a validation R² of 0.8647 (validation RMSE
  5.2637 minutes). The OOB score is computed on the
  out-of-bag orders within the 80% portion, and the validation score is computed on the
  remaining 20%. The two values are close, so the OOB score provides a reliable estimate of
  performance on unseen data here. It does not show whether the forest overfits, because that
  would also require the score on the fitted orders. Test R²
  0.8654 is a reporting figure, which the assignment permits. It did not influence any
  decision and is not recorded in the experiment log.
- XGBoost (learning rate 0.05, max depth 6, subsample 0.8,
  colsample 0.8, up to 1000 trees, early stopping after 50 rounds
  without improvement on the validation split): best iteration
  159 (0-based), which corresponds to 160 trees.
  Validation RMSE 4.9706 minutes. Early stopping was
  used only in this fit, with the validation orders as the evaluation set. It was not used
  within cross-validation or a parameter search.

## 9. Random forest feature importance

### Impurity-based importance

The values show the mean decrease in impurity for the model fitted on the 80% portion. The
importance of the dummy variables is added to obtain one value for each original feature.

| Feature | Importance |
| --- | --- |
| distance_km | 0.6225 |
| prep_time_min | 0.1463 |
| distance_x_rain | 0.0568 |
| weather | 0.0339 |
| rider_load | 0.0285 |

### Permutation importance

The values show the mean increase in validation RMSE when a feature is shuffled, based on five
repetitions.

| Feature | Mean ΔRMSE (min) | Std |
| --- | --- | --- |
| distance_km | 10.2289 | 0.0925 |
| prep_time_min | 3.2732 | 0.0961 |
| distance_x_rain | 1.5289 | 0.0634 |
| weather | 0.9613 | 0.0315 |
| rider_load | 0.7692 | 0.0567 |

The two rankings can differ because they measure different quantities. Impurity-based
importance credits a feature for every split during training, including splits that fit noise.
It also favors continuous features and features with many distinct values, because they offer
more possible split points. Permutation importance measures how much the validation error
increases when the values of a feature are shuffled. A feature that is used often during
training but adds little on unseen data therefore receives a low score. When the two rankings
differ, permutation importance is the better guide to the quality of the estimate shown to
customers.

## 10. Tuning and the experiment log

- **Exhaustive grid search, Ridge:** `GridSearchCV` over the
  10-value alpha log grid, 5-fold CV. Best alpha 1.6681
  (CV RMSE 4.7934); second-best alpha
  0.464159 (CV RMSE 4.7934) is
  logged as RIDGE-02.
- **Randomized search, random forest:** `RandomizedSearchCV`, 20
  sampled configurations from n_estimators {100, 200, 300, 400},
  max_depth {None, 8, 12, 16, 20}, min_samples_leaf {1, 2, 4},
  max_features {0.5, 0.7, 1.0}, min_samples_split {2, 5, 10},
  3-fold cross-validation. Best configuration {'n_estimators': 400, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_features': 0.7, 'max_depth': None} (CV RMSE
  5.2773); second-best {'n_estimators': 400, 'min_samples_split': 10, 'min_samples_leaf': 2, 'max_features': 0.7, 'max_depth': 16} (CV RMSE
  5.2775) is logged as RF-RS-02.

Every run is recorded in `experiments/experiment_log.csv`. The file contains 14 rows:
13 candidate runs and one FINAL row for the selected model. In every row,
`data_version` is the SHA-256 hash of `data/train.csv` and `val_rmse` is the RMSE on the
validation split. The test columns are empty except in the FINAL row, which contains the single
test evaluation of the selected model. The test results of the baseline and the random forest are
reporting figures. They appear only in this report.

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

The selected model, which has the lowest validation RMSE among the candidates, is
Lasso (validation RMSE 4.7789 minutes).
It was refitted on all 9,568 training orders and evaluated once on
the test set, with the following results:

| Metric | Value |
| --- | --- |
| Test RMSE | **4.9176 minutes** |
| Test MAE | **3.5317 minutes** |
| Test R² | **0.8888** |

Compared with the baseline test RMSE of 14.7496 minutes,
this is a reduction of 66.7%. The target of 30%
(≤ 10.3247 minutes) is met.

## 12. Residual and segment analysis on the test set

A residual is the actual time minus the predicted time. A positive residual means that the
order took longer than estimated. A negative residual means that it arrived early.

- **Overall:** residual mean -0.0450 minutes, residual
  standard deviation 4.9184 minutes. The mean is close to
  zero, so the model shows no overall tendency to estimate too early or too late.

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

The 91 test orders with a missing `distance_km` cannot be
assigned to a band. They are reported in the separate "distance missing" row.

**Does the spread of the errors increase with distance?** Yes. The RMSE increases from the short band to the long band.
The residual standard deviation also increases across the bands, so longer trips are both slower on average and less predictable. A single predicted
time is therefore misleading for long trips. The app should display a range of arrival times,
with a wider range for long distances and a narrower range for short distances.

### Business interpretation

The average error of an estimate is 3.5 minutes. The RMSE of
4.9 minutes is higher because some errors are much larger than the
average. In the test set, 66% of orders arrived within 4 minutes of the estimate and
93% arrived within 8 minutes. For an estimate of 45 minutes, this means that about two
in three orders would arrive between 41 and 49 minutes.

### Limitations

The least reliable segment consists of orders with a missing `distance_km`. Their RMSE is 13.8 minutes, which is 2.8 times the overall value of 4.9 and much higher than the 5.6 minutes for the long-distance band. For these orders, the model uses the median distance, so the estimate is unreliable. The app should display a very wide range or mark the estimate as provisional until the distance is known. Among the cities, Pune has the
highest error (RMSE 5.5 minutes). Orders without a recorded distance
account for about half of the difference between cities. When the distance is known, the city
RMSE values range only from 4.0 to 4.4
minutes. The model also depends on the quoted preparation time and the rider's load at
assignment. If either value were unavailable when the estimate is shown, as discussed in
section 2, accuracy would probably decrease and the model would have to be retrained without
that feature.

### Discussion

**Selection of Lasso.** Cross-validation determined the penalty strength, and validation RMSE
determined the model family. Run LASSO-02 has a slightly lower validation RMSE
(4.7758 compared with 4.7789), but its cross-validated error is
higher (4.7963 compared with 4.7917). The first setting was
retained because cross-validation uses every training order instead of a single split. The validation
results of the four linear models differ by no more than 0.01 minutes, so Lasso is not
clearly more accurate than the others. It has the additional benefit of removing
8 coefficients.

**Performance of the simpler models.** The larger differences are between model families. The
validation RMSE is 4.78 minutes for Lasso, 4.97 for XGBoost,
5.21 for the best random forest and 6.87 for kNN. The data generator
adds the separate effects of distance, preparation time, rider load and weather, which is the
structure that a linear model assumes. This is the most likely reason for the ranking,
although it was not tested separately. Tree models must approximate a linear relationship with
a series of steps. The kNN model gives equal weight to every scaled column, including columns
that do not affect delivery time.

**Main source of error.** Orders without a recorded distance represent 3.8% of
the test set but contribute 30% of the squared error. When they are excluded, the
test RMSE is 4.20 minutes. The distances in this data are missing at random, so no
algorithm can recover them from the other columns.

**Business implications.** If orders without a distance could be predicted as accurately as
the others, the RMSE would decrease to approximately the same level. No model in section 15
achieved a comparable improvement. Recording every distance should therefore take priority
over a more complex model. The app should also display a time range that becomes wider for
longer trips. Experiments 2 and 6 in `docs/scientific_model_improvements.md` measure the
appropriate width.

## 13. Saved model

- **File:** `models/eta_pipeline.joblib`
  (3,468 bytes, 0.00 MB, under the 25 MB limit)
- **SHA-256:** `587c9e11fe522d71ff79a51902271ddac3d8efc2930442f3a54476eeb6eff6f7`
- The file is a single scikit-learn `Pipeline` (feature engineering →
  preprocessing → lasso) saved with
  `joblib.dump(..., compress=3)`. It loads and predicts five rows of
  `data/test.csv` (verified by the script; predictions
  [49.7, 57.1, 58.9, 35.3, 58.5]).
- **A model file must never be loaded from an untrusted source.**
  Loading a
  `joblib` or `pickle` file can execute arbitrary code stored in that file. Load only model
  files that were produced by this repository or by another trusted source, and compare the
  file with the SHA-256 hash above before loading it.

## 14. Reproduction

```bash
PYTHONPATH=. python scripts/partB_eta.py
```

The script prints the result of each step described in this report, including the final test
metrics and the hash of the saved model. It replaces `experiments/experiment_log.csv` with the
14 rows of the run and writes this report. A repeated run therefore does not create duplicate rows.

## 15. Improvement attempt (7 December 2026)

Stage 1 chose Lasso (validation RMSE 4.7789 minutes, test
RMSE 4.9176 minutes). The noise term in the data generator is
N(0, 1) × (3 + 0.25 × distance_km). The irreducible error is therefore about
4.10 minutes, which is the square root of the mean of (3 + 0.25d)² over the training
distances. The test RMSE of Lasso is about 0.8 minutes higher, and most of this difference
comes from orders with a missing distance. This experiment attempted to reduce the
difference. Every challenger was evaluated on the validation split and by 5-fold
cross-validation on the training set. The test set was not used for any decision.

The acceptance criteria were fixed in advance. A challenger replaces Lasso only if it
improves validation RMSE by at least 0.10 minutes and also has a lower mean 5-fold
cross-validated RMSE.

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

- **(a) XGBoost and random forest with more extensive tuning.** The searches tested 30
  XGBoost configurations and 20 random forest configurations over wider grids than in
  Stage 1. Neither model achieved a lower validation RMSE than Lasso. This result is
  consistent with a data generator whose effects are mainly linear and additive.
- **(b) Handling of missing distances.** The missing-distance indicator, model-based
  imputation and mean imputation all produced a validation RMSE of about
  13.1 minutes for these orders, which is almost the same as for Lasso. The
  generator draws the distance independently of every other column, so the other features
  contain no information about a missing distance. A model can only assume a typical value for
  these orders. Most of this error is therefore irreducible and does not indicate a modeling
  failure.
- **(c) Additional interactions and a wider Ridge grid.** Neither change produced a meaningful
  improvement. The generator does not use a distance² term or a distance × preparation time
  term, so no benefit was expected from the interactions. The wider grid for Ridge gave almost
  the same result as the original grid.

**Outcome: Lasso remains the preferred model.** The best challenger was
Lasso + mean imputation for distance_km (validation RMSE 4.7705 minutes), an
improvement of +0.0084 minutes over Lasso, which
is below the required improvement of 0.10 minutes. Its 5-fold cross-validated RMSE of 4.7803 minutes is lower than Lasso's 4.7917. The challenger therefore met only one of the two acceptance criteria. No model file, log row or
number in this report was changed. The complete experiment is documented here and can be
reproduced with `scripts/partB_eta_improve.py`.
