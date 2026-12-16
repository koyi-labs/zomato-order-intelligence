# Part B Stage 2: Cancellation-Risk Classifier

## 1. Framing and imbalance diagnostics

- **Positive class:** `cancelled = 1`, the order is cancelled before
  delivery. The operations team wants to flag risky orders at order
  time so they can confirm them proactively.
- **Class counts:** training set, 8,942 completed (0) and 626
  cancelled (1), positive rate 0.0654; test set,
  2,235 completed (0) and 157 cancelled
  (1), positive rate 0.0656. About one order in fifteen
  is cancelled, so the positive class is rare.
- **Dummy classifier ("never cancelled"):** predicts 0 for every
  order. Its test accuracy is 0.9344. It looks
  good only because it never attempts the rare class at all.
- **No-skill precision-recall AUC:** 0.0656 (equal
  to the positive rate). Any useful model must beat this.

Why accuracy and ROC-AUC are poor headline metrics here, and why
PR-AUC is preferred: accuracy is dominated by the 93.5% majority
class, so a model that predicts "never cancelled" scores 93% while
catching zero cancellations, which are what matters to operations.
ROC-AUC is also misleading for a rare event because it rewards ranking
the huge pool of true negatives correctly, which is easy and
operationally useless. Precision-recall AUC focuses on the positive
class itself: of the orders flagged, how many really cancel, and of
the orders that really cancel, how many were flagged. That is
exactly the trade-off the confirmation calls are about.

## 2. Leakage audit with evidence

A plain logistic regression trained once with `refund_issued` and
`delivery_time_min` as features scores test ROC-AUC
0.9979 (reporting figure only). That score is misleading.
In the training data, `refund_issued` is 1 for
100.0% of cancelled orders. A refund is
recorded after the order outcome, so the column describes the
outcome and cannot be used to predict it. `delivery_time_min` is likewise only
known once the order has been delivered (or failed). At order time
there is no delivery time to feed the model. Both columns are removed
for everything that follows, and the leak-free feature set is the
Stage 1 design (see the register below).

### Leakage register: exclusions for this model

| Column | Status | Reason |
| --- | --- | --- |
| `order_id` | Excluded | Row identifier; no predictive signal, cannot generalise. |
| `customer_id` | Excluded | Identifier, not a feature; raw ids only let the model memorise customers. |
| `restaurant_id` (raw) | Excluded as a raw value; used only via frequency encoding | No ordinal meaning; enters only as `restaurant_freq` (training-order count, unseen ids map to 0). |
| `order_ts` (raw) | Excluded as a raw value; only hour-derived features used | A timestamp identifies the row; only `hour`, `hour_sin`/`hour_cos` and the peak-hour flag (19-21) are kept. |
| `delivery_time_min` | Excluded, leaky (new exclusion for this stage) | Known only after the order is delivered; at order time it does not exist. The leakage demo in this section shows how much it inflates the score. |
| `refund_issued` | Excluded, leaky | Recorded after the order outcome (1 for every cancelled order); a record of the outcome, not a predictor. |
| `cancelled` | Excluded, it is the target | The quantity being predicted. |
| `is_value_outlier` | Excluded (Part A flag, not an orders.csv column) | Derived from `order_value_inr` by Part A IQR fences; adds nothing beyond the value itself. |

### Availability decisions: prep_time_min and rider_load

Same decision as Stage 1, for the same reasons: `prep_time_min` KEPT. The cancellation flag is used by operations after the
restaurant accepts the order, when the kitchen has quoted a
preparation time. That quoted time is what the column records.
**`rider_load` KEPT.** The flag is raised on the post-assignment
estimate, when the dispatcher knows the rider's current load. The
Stage 1 caveats still apply: a flag raised at checkout, before any
rider is assigned, could not use `rider_load`, and if the platform
ever recorded realised (post-cooking) prep time instead of the quoted
time, `prep_time_min` would become leakage and would have to be
dropped in favour of `avg_prep_min`.

## 3. Logistic regression

### Default settings, threshold 0.5 (test set)

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 2,228 | 7 |
| Actual 1 | 144 | 13 |

- Precision 0.6500, recall
  0.0828, F1 0.1469,
  PR-AUC 0.3387, ROC-AUC 0.8060.
- Hand-computed precision/recall/F1 from the confusion-matrix cells
  equal the library values (asserted in code, tolerance 1e-9).

### Class weights inversely proportional to class frequency, threshold 0.5 (test set)

| | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 1,654 | 581 |
| Actual 1 | 41 | 116 |

- Precision 0.1664, recall
  0.7389, F1 0.2717,
  PR-AUC 0.3393, ROC-AUC 0.8088.
- Hand-computed precision/recall/F1 from the confusion-matrix cells
  equal the library values (asserted in code, tolerance 1e-9).

Class weighting trades precision for recall, as expected: the model
flags more orders (more false positives) but catches more of the
cancellations that actually happen.

### Class predictions vs predicted probabilities (five test orders, default logistic regression)

| order_id | True label | P(cancel) | Predicted class @ 0.5 |
| ---: | ---: | ---: | ---: |
| 100376 | 0 | 0.0190 | 0 |
| 105045 | 0 | 0.2006 | 0 |
| 105272 | 0 | 0.0114 | 0 |
| 104708 | 0 | 0.0074 | 0 |
| 101619 | 1 | 0.5313 | 1 |

The probability is a graded confidence (how likely the model thinks
cancellation is). The class is that confidence cut at 0.5. Two orders
can both be predicted 0 while carrying very different risks (e.g.
0.02 vs 0.45), and the 0.5 cut is arbitrary. §6 replaces it with a
cut chosen by business cost.

## 4. Resampling comparison: stratified 5-fold CV on the training set

Same folds for every approach
(`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`).
SMOTE is applied only inside each training fold through an
`imblearn.pipeline.Pipeline`; the validation folds and the test set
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

Note on the random-forest row: in at least one CV fold the forest
predicted no positives at all, so scikit-learn's precision scorer
sets precision to 0.0 for that fold (UndefinedMetricWarning). The
table reports the values exactly as computed. It is a symptom of the
same problem the recall column shows: with class weights the forest
still almost never flags a cancellation at the 0.5 cut.

**Near-tie:** the two best means differ by 0.0116, which is less than one fold standard deviation (0.0346) of the best approach, so the ranking between them is not decisive. The stated criterion (highest mean CV PR-AUC) is still applied and Logistic regression (default) is picked.

## 5. Interpretable decision tree

- **Unpruned tree (Gini, no depth limit):** train PR-AUC
  1.0000, test PR-AUC 0.0782.
- **Pruned tree (`max_depth=4`, `min_samples_leaf=20`):** train
  PR-AUC 0.2157, test PR-AUC
  0.2228.
- The train-test PR-AUC gap shrinks from
  0.9218 (unpruned) to
  -0.0071 (pruned): pruning removes
  splits that fit training noise, so the pruned tree generalises
  better even though its training score is lower.

### Root Gini impurity, by hand

Class proportions in the training set: cancelled
0.0654, completed 0.9346.
Gini = 1 − (0.0654² + 0.9346²) = 0.122292, equal to the
library's root impurity 0.122292 (asserted in code,
tolerance 1e-9).

### Pruned tree rules (depth at most 4)

The thresholds below are on the pipeline's standardised features
(numeric features after median imputation and StandardScaler), not
raw units, e.g. `distance_km <= 1.52` means 1.52 standard
deviations above the training mean, not 1.52 km. One-hot dummies
(`payment_mode_cod`, `weather_heavy_rain`) are 0/1 as shown.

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

A missed cancellation costs INR 120 (wasted rider dispatch);
a false flag costs INR 15 (a proactive confirmation call).
Using out-of-fold predicted probabilities on the training set for
the chosen model (Logistic regression (default)), thresholds from 0.05 to
0.95 in steps of 0.01 were swept. Expected cost =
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
- The threshold was chosen on training out-of-fold predictions only
  and then applied unchanged to the test set.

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

The cost-chosen threshold flags more orders than 0.5 does: it accepts
extra INR 15 confirmation calls in exchange for catching
cancellations that would each waste INR 120. The chosen model's test
PR-AUC is 0.3387 and test ROC-AUC
0.8060. The threshold is saved in
`models/cancel_threshold.json`.

## 7. Explanation with SHAP (XGBoost (fitted for this task, not the chosen model))

SHAP values from the tree explainer, for the XGBoost model, on the
test set. The raw output explained is the log-odds margin
(`predict(X, output_margin=True)`), not the probability.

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

### In plain language (as an operations manager would read it)

- **Highest risk:** This order looks the most likely to be cancelled of all 2,392 test orders, so the operations team should confirm it first. The feature that raises its predicted risk most is `rider_load` (+1.28 log-odds), followed by `payment_mode_cod`.

- **Near median:** This order sits in the middle of the pack, so it needs no special attention. Its SHAP values largely offset one another, and its predicted probability (0.13) is close to the typical order.

- **Lowest risk:** This order looks the safest of all 2,392 test orders, so the team can leave it alone. The feature that lowers its predicted risk most is `order_value_inr` (-2.73 log-odds).

The additivity check (base value + sum of SHAP values = model raw
output) holds for all three orders to within 1e-4 (asserted in code).

### Discussion

**Why the default logistic regression was selected.** It has the highest
mean PR-AUC, although the lead is smaller than one fold standard deviation.
Class weights and SMOTE raise recall at 0.5, but they do not rank the orders
better. Experiment 5 shows why for class weights: they raise the probabilities
and leave the ranking almost unchanged. Choosing the threshold by cost has the
same aim and keeps the probabilities usable. The forest and XGBoost rank worse,
which fits a generator that adds the log-odds effects of each feature. The
experiments are in `docs/scientific_model_improvements.md`.

**What the results mean.** A test PR-AUC of 0.34 is about
5 times the no-skill value, so the ranking is
useful but far from certain. At the chosen threshold the team would contact
about 181 of every 1,000 orders. Roughly
8 in 10 of those would have completed anyway, and
40% of cancellations are still missed.

**What this means for the business.** Doing nothing would cost INR
7876 per 1,000 test orders and the model brings that to INR
5280. This saving of about INR
2596 is an upper estimate. The cost
formula in the assignment assumes that contacting a risky order always
prevents the loss and costs nothing when the order was truly at risk.

**A weakness in the fitted model.** The coefficient of `order_value_inr` is
-0.75 per standard deviation, although the generator makes larger
orders riskier. The injected abnormal baskets have very high values and were
added after cancellations were drawn, so they rarely cancel and pull the slope
down. Item count is highly correlated with value (0.88) and takes a
positive coefficient (+0.74) instead, so it acts as a stand-in for value.
The ranking still works on ordinary baskets, but the two coefficients must not be
read as reasons.
Experiment 8 measures the effect and tests a repair.

**Other limitations.** The threshold depends on two assumed costs
(experiment 3). The test set has only 157 cancellations. The SHAP values
explain XGBoost, not the served model.

## 8. Artefact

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
  Unpickling a `joblib`/`pickle` file executes arbitrary code from
  that file, so only load model files produced by this repository (or
  another source you trust and have verified by hash: the SHA-256
  above is the fingerprint to check against).

## 9. Reproduction

```bash
PYTHONPATH=. python scripts/partB_cancel.py
```

Prints the class counts, the dummy accuracy and no-skill PR-AUC, the
leakage-demo ROC-AUC, both logistic-regression metric sets with the
hand-computed check, the five-approach CV table with the chosen best,
the pruned and unpruned tree PR-AUCs with the root Gini check, the
threshold sweep with the chosen threshold, the test cost at that
threshold and at 0.5, the SHAP top five with the three explained
orders, and the saved model file size and SHA-256. It writes this
report, `models/cancel_pipeline.joblib` and
`models/cancel_threshold.json`.
