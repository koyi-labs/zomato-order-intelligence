# Part B Stage 2: Cancellation-Risk Classifier

## 1. Framing and imbalance diagnostics

- **Positive class:** `cancelled = 1`, the order is canceled before
  delivery. The operations team needs to identify high-risk orders early enough to
  contact the customers and confirm the orders.
- **Class counts:** The training set contains 8,942 completed orders (0) and 626
  canceled orders (1), a positive rate of 0.0654. The test set contains
  2,235 completed orders and 157 canceled
  orders, a positive rate of 0.0656. About one order in fifteen is canceled, so
  the positive class is rare.
- **Dummy classifier ("never canceled"):** This classifier predicts 0 for every order
  and achieves a test accuracy of 0.9344. The high accuracy is misleading
  because the classifier does not identify any cancellation.
- **No-skill precision-recall AUC:** 0.0656 (equal
  to the positive rate). A useful model must exceed this value.

Accuracy and ROC-AUC are not suitable as the main metrics for this problem. Accuracy is
dominated by the majority class, which represents 93.5% of the orders. A model that always
predicts "never canceled" therefore achieves an accuracy of about 93% without detecting a
single cancellation. ROC-AUC can also give an optimistic impression for a rare event, because
the false positive rate is calculated relative to the large number of completed orders. A high
number of false alarms then appears small. Precision-recall AUC focuses on the positive class.
Precision is the proportion of flagged orders that are canceled, and recall is the proportion
of canceled orders that are flagged. These two measures describe the trade-off that the
operations team faces when it decides which customers to contact.

## 2. Leakage audit with evidence

As a demonstration, one logistic regression model was trained with `refund_issued` and
`delivery_time_min` as additional features. It achieved a test ROC-AUC of
0.9979, but this score is misleading. In the training data,
`refund_issued` is 1 for 100.0% of canceled orders. A refund is
recorded after the order outcome, so the column describes the
outcome and cannot be used to predict it. Similarly,
`delivery_time_min` is known only after the order has been completed. Neither value is
available when the prediction is needed. Both columns were therefore removed from all
subsequent models, which use the same leak-free features as Stage 1. The register below lists
each exclusion.

### Leakage register: exclusions for this model

| Column | Status | Reason |
| --- | --- | --- |
| `order_id` | Excluded | Row identifier. It has no predictive meaning and would not generalize to new orders. |
| `customer_id` | Excluded | Identifier. A raw value would only allow the model to memorize customers. |
| `restaurant_id` (raw) | Excluded as a raw value and used only through frequency encoding | The identifier has no ordinal meaning. The model uses only `restaurant_freq`, the number of training orders. Unseen restaurants receive the value 0. |
| `order_ts` (raw) | Excluded as a raw value. Only features derived from the hour are used | A raw timestamp identifies a row. Only `hour`, `hour_sin`, `hour_cos` and the peak-hour flag (19-21) are retained. |
| `delivery_time_min` | Excluded, leaky (new exclusion for this stage) | Known only after delivery. The demonstration in this section, which also includes `refund_issued`, shows how leakage increases the score. |
| `refund_issued` | Excluded, leaky | Recorded after the order outcome. It is 1 for every canceled order, so it describes the outcome. |
| `cancelled` | Excluded, it is the target | This is the quantity being predicted. |
| `is_value_outlier` | Excluded (Part A flag, not an orders.csv column) | Derived from `order_value_inr` using the IQR limits in Part A. It adds no information beyond the order value. |

### Availability decisions: prep_time_min and rider_load

Both columns are retained for the same reasons as in Stage 1.

- **`prep_time_min`:** The operations team uses the prediction after the restaurant has
  accepted the order, when the quoted preparation time is available.
- **`rider_load`:** The prediction is made after a rider has been assigned, when the
  dispatcher knows the rider's current load.

The limitations described in Stage 1 also apply. A prediction made at checkout, before a rider
is assigned, could not use `rider_load`. If the platform recorded the actual preparation time
instead of the quoted time, `prep_time_min` would cause leakage and would have to be replaced
by `avg_prep_min`.

## 3. Logistic regression

### Default settings, threshold 0.5 (test set)

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 2,228 | 7 |
| Actual 1 | 144 | 13 |

- Precision 0.6500, recall
  0.0828, F1 0.1469,
  PR-AUC 0.3387, ROC-AUC 0.8060.
- Precision, recall and F1 were also calculated manually from the confusion matrix. They
  equal the library values within a tolerance of 1e-9.

### Class weights inversely proportional to class frequency, threshold 0.5 (test set)

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 1,654 | 581 |
| Actual 1 | 41 | 116 |

- Precision 0.1664, recall
  0.7389, F1 0.2717,
  PR-AUC 0.3393, ROC-AUC 0.8088.
- Precision, recall and F1 were also calculated manually from the confusion matrix. They
  equal the library values within a tolerance of 1e-9.

Class weighting increases recall and reduces precision, as expected. The model flags more
orders, which produces more false positives, but it also detects more of the actual
cancellations.

### Class predictions and predicted probabilities

The table shows five test orders scored by the default logistic regression model.

| order_id | True label | P(cancel) | Predicted class @ 0.5 |
| ---: | ---: | ---: | ---: |
| 100376 | 0 | 0.0190 | 0 |
| 105045 | 0 | 0.2006 | 0 |
| 105272 | 0 | 0.0114 | 0 |
| 104708 | 0 | 0.0074 | 0 |
| 101619 | 1 | 0.5313 | 1 |

The predicted probability expresses the estimated risk of cancellation on a continuous scale.
The predicted class only indicates whether that probability is at least 0.5. Two orders with
probabilities of 0.02 and 0.45 would both be assigned to class 0, although their risks are
very different. The value 0.5 is also arbitrary. Section 6 replaces it with a threshold based
on business cost.

## 4. Resampling comparison: stratified 5-fold CV on the training set

Every approach was evaluated on the same folds
(`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`).
SMOTE is applied only inside each training fold through an
`imblearn.pipeline.Pipeline`. The validation folds and the test set
are never oversampled. XGBoost uses
`scale_pos_weight = 14.2843` (negative-to-positive
ratio of the training labels).

| Approach | Precision | Recall | F1 | PR-AUC | PR-AUC std | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression (default) | 0.4962 | 0.0495 | 0.0895 | 0.2626 | 0.0346 | 0.7798 |
| Logistic regression + SMOTE (inside training folds only) | 0.1559 | 0.6934 | 0.2545 | 0.2510 | 0.0294 | 0.7754 |
| Logistic regression (class weights) | 0.1527 | 0.6822 | 0.2494 | 0.2496 | 0.0293 | 0.7773 |
| Random forest (class weights) | 0.1000 | 0.0016 | 0.0031 | 0.2200 | 0.0223 | 0.7532 |
| XGBoost (scale_pos_weight) | 0.2048 | 0.4074 | 0.2721 | 0.2122 | 0.0256 | 0.7400 |

In at least one fold, the random forest did not predict any positive cases. In this
situation, scikit-learn sets precision to 0.0 and issues an UndefinedMetricWarning. The table
reports the values exactly as they were computed. The low recall shows the same problem. Even
with class weights, the forest rarely predicts a cancellation at a threshold of 0.5.

**Near tie:** The two best mean values differ by 0.0116. This is less than one fold standard deviation (0.0346) of the best approach, so the difference is not conclusive. The stated criterion, the highest mean cross-validated PR-AUC, was still applied. The selected approach is Logistic regression (default).

## 5. Interpretable decision tree

- **Unpruned tree (Gini, no depth limit):** train PR-AUC
  1.0000, test PR-AUC 0.0782.
- **Pruned tree (`max_depth=4`, `min_samples_leaf=20`):** train
  PR-AUC 0.2157, test PR-AUC
  0.2228.
- The difference between training and test PR-AUC decreases from
  0.9218 (unpruned) to
  -0.0071 (pruned). Pruning removes splits
  that fit noise in the training data. The pruned tree therefore generalizes better, although
  its training score is lower.

### Manual calculation of the root Gini impurity

In the training set, the proportion of canceled orders is 0.0654
and the proportion of completed orders is 0.9346.
Gini = 1 − (0.0654² + 0.9346²) = 0.122292, which equals the
library value of 0.122292 within a tolerance of 1e-9.

### Pruned tree rules (depth at most 4)

The thresholds for numeric features are expressed in standardized units because the rules are
applied after imputation and scaling. For example, `distance_km <= 1.52` refers to a value
1.52 standard deviations above the training mean, not to a distance of 1.52 km. The dummy
variables `payment_mode_cod` and `weather_heavy_rain` take the values 0 and 1.

```
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- weather_heavy_rain <= 0.50
|   |   |   |--- order_value_inr <= -0.27
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.27
|   |   |   |   |--- class: 0
|   |   |--- weather_heavy_rain >  0.50
|   |   |   |--- class: 1

```

## 6. Threshold tuning by business cost

A missed cancellation costs INR 120 because a rider is dispatched unnecessarily.
A false alarm costs INR 15 for an
unnecessary confirmation call. Using out-of-fold predicted probabilities on the training set for
the chosen model (Logistic regression (default)), thresholds from 0.05 to
0.95 in steps of 0.01 were evaluated. The expected cost is
(120 × FN + 15 × FP) / n, scaled to INR per 1,000 orders.

| Threshold | Cost (INR / 1,000 orders, train OOF) |
| ---: | ---: |
| 0.05 | 6865.07 |
| 0.10 | 5676.73 |
| 0.20 | 6200.36 |
| 0.30 | 6692.62 |
| 0.40 | 7191.16 |
| 0.50 | 7517.24 |
| 0.60 | 7670.88 |
| 0.70 | 7796.30 |
| 0.80 | 7815.11 |
| 0.90 | 7838.63 |
| 0.95 | 7851.17 |

- Chosen threshold: 0.10 (lowest training OOF
  cost: INR 5676.73 per 1,000 orders; cost at 0.5 was INR
  7517.24 per 1,000 orders).
- The threshold was selected using only out-of-fold predictions for the training set. It was
  then applied to the test set without modification.

### Test set, at the chosen threshold 0.10

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 1,897 | 338 |
| Actual 1 | 63 | 94 |

- Cost INR 5280.10 per 1,000 orders,
  recall 0.5987, precision
  0.2176.

### Test set, at 0.5 (for comparison)

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 2,228 | 7 |
| Actual 1 | 144 | 13 |

- Cost INR 7267.98 per 1,000 orders, recall
  0.0828, precision 0.6500.

The cost-based threshold flags more orders than a threshold of 0.5. It leads to additional
confirmation calls at INR 15 each, but it detects more cancellations that would each cost
INR 120. The selected model has a test PR-AUC of 0.3387 and a test ROC-AUC of
0.8060. The threshold is saved in
`models/cancel_threshold.json`.

## 7. Explanation with SHAP (XGBoost (fitted for this task, not the chosen model))

`shap.TreeExplainer` was used to calculate SHAP values for the XGBoost model on the test set.
The module `src/explain.py` contains the code.
The values explain the output in log-odds (`predict(X, output_margin=True)`) and not the
probability.

### Global importance: five features with the highest mean |SHAP|

| Feature | Mean |SHAP| (log-odds) |
| --- | ---: |
| `order_value_inr` | 0.6116 |
| `distance_km` | 0.6031 |
| `rider_load` | 0.5759 |
| `payment_mode_cod` | 0.4348 |
| `promo_used` | 0.2876 |

### Highest risk: order 104817 (P(cancel) = 0.9627)

- Base value (expected log-odds): 0.4029
- Model raw output (log-odds margin): 3.2511
- Base value + sum of SHAP values: 3.2511 (difference 8.05e-07, within the 1e-4 tolerance)

| Feature | SHAP contribution (log-odds) |
| --- | ---: |
| `rider_load` | +1.2757 |
| `payment_mode_cod` | +0.9837 |
| `order_value_inr` | +0.3751 |

### Near median: order 104118 (P(cancel) = 0.1295)

- Base value (expected log-odds): 0.4029
- Model raw output (log-odds margin): -1.9057
- Base value + sum of SHAP values: -1.9057 (difference 8.64e-07, within the 1e-4 tolerance)

| Feature | SHAP contribution (log-odds) |
| --- | ---: |
| `distance_km` | -1.2880 |
| `rider_load` | +0.9317 |
| `prep_time_min` | -0.7318 |

### Lowest risk: order 108900 (P(cancel) = 0.0008)

- Base value (expected log-odds): 0.4029
- Model raw output (log-odds margin): -7.1583
- Base value + sum of SHAP values: -7.1583 (difference 3.49e-06, within the 1e-4 tolerance)

| Feature | SHAP contribution (log-odds) |
| --- | ---: |
| `order_value_inr` | -2.7263 |
| `avg_prep_min` | -1.4447 |
| `distance_km` | -0.8433 |

### Interpretation for an operations manager

- **Highest risk:** This order has the highest predicted cancellation risk of all 2,392 test orders, so the operations team should contact this customer first. The feature that increases the predicted risk most is `rider_load` (+1.28 log-odds), followed by `payment_mode_cod`.

- **Near median:** The predicted risk of this order is close to the median, so it requires no special attention. The positive and negative SHAP values largely offset each other, and the predicted probability is 0.13.

- **Lowest risk:** This order has the lowest predicted risk of all 2,392 test orders, so no contact is necessary. The feature that reduces the predicted risk most is `order_value_inr` (-2.73 log-odds).

For all three orders, the base value plus the sum of the SHAP values equals the raw model
output within a tolerance of 1e-4. An assertion in the script verifies this property.

### Discussion

**Model selection.** The default logistic regression has the highest mean PR-AUC, although its
advantage is smaller than one fold standard deviation. Class weights and SMOTE increase recall
at a threshold of 0.5, but they do not improve the ranking of the orders. Experiment 5 explains
this result for class weights, which increase the predicted probabilities and leave the ranking
almost unchanged. A cost-based threshold also increases recall and does not distort the
probabilities. The random forest and XGBoost have lower PR-AUC values. This is consistent with
a data generator that combines the effects of the features additively in log-odds. The
experiments are described in `docs/scientific_model_improvements.md`.

**Interpretation.** A test PR-AUC of 0.34 is about
5 times the no-skill value. The ranking is therefore useful, but many predictions remain
uncertain. At the selected threshold, the team would contact the customers of about
181 of every 1,000 orders. Approximately
8 in 10 of these orders would have been completed without contact, and
40% of cancellations would still be missed.

**Business implications.** Without any intervention, cancellations would cost INR
7876 per 1,000 test orders. The model reduces this cost to INR
5280, a saving of about INR
2596. This saving is an upper estimate. The cost
formula in the assignment assumes that contacting a high-risk order always prevents the loss
and that the contact has no cost when the order would have been canceled.

**Weakness of the fitted model.** The coefficient of `order_value_inr` is
-0.75 per standard deviation, although the generator assigns a higher risk
to more expensive orders. The injected abnormal baskets have very high values and were added
after the cancellations had been generated. They are rarely canceled, which makes the
coefficient negative. The number of items is highly correlated with order value
(0.88) and receives a positive coefficient (+0.74), so it partly
represents the effect of order value. The model still ranks ordinary baskets usefully, but
these two coefficients must not be interpreted as causes of cancellation. Experiment 8 measures
this effect and evaluates a possible correction.

**Other limitations.** The threshold depends on two assumed costs, which are
examined in experiment 3. The test set contains only 157 cancellations. The SHAP values
explain the XGBoost model and not the model used by the API.

## 8. Saved model

- **File:** `models/cancel_pipeline.joblib`
  (3,574 bytes, 0.00 MB, under the 25 MB limit)
- **SHA-256:** `4c01d8dbd123017e7ae65b16928506c603c51282ba4bf27a1b16ddd27fe39386`
- **Threshold:** `models/cancel_threshold.json`
  (threshold 0.10)
- The file is a single pipeline (feature engineering → preprocessing
  → Logistic regression (default)) saved with `joblib.dump(..., compress=3)`.
  It loads and predicts probabilities for five rows of
  `data/test.csv` (verified by the script).
- **A model file must never be loaded from an untrusted source.**
  Loading a
  `joblib` or `pickle` file can execute arbitrary code stored in that file. Load only model
  files that were produced by this repository or by another trusted source, and compare the
  file with the SHA-256 hash above before loading it.

## 9. Reproduction

```bash
PYTHONPATH=. python scripts/partB_cancel.py
```

The script prints the result of each step described in this report, including the selected
threshold, the test cost and the hash of the saved model. It writes this report, `models/cancel_pipeline.joblib` and
`models/cancel_threshold.json`.
