# Model card: cancellation risk

| Item | Value |
| --- | --- |
| Artefact | `models/cancel_pipeline.joblib`, version `4c01d8dbd123` (first 12 characters of its SHA-256) |
| Algorithm | Logistic regression behind `build_features`, imputation, scaling and one-hot encoding |
| Output | Probability of cancellation, and a flag at the saved threshold 0.10 |
| Served by | `POST /predict/cancel-risk` |
| Evidence | `reports/partB_cancel_risk.md`, `reports/partE_serving_and_responsible_ai.md` |

## Intended use

Choose which orders receive a proactive confirmation message or a support call,
following the oversight bands in the Part E report.

It must not be used to cancel or refuse an order, change a price, restrict
payment methods or score a customer. Every action it triggers should be helpful
to a customer who was never going to cancel.

## Training data

9,568 synthetic orders, 626 of them cancelled (6.54%). The test set has 2,392
orders with 157 cancellations (6.56%). `refund_issued` and `delivery_time_min`
are excluded because they are only known after the outcome.

## Metrics on the test set

| Metric | Value |
| --- | ---: |
| PR-AUC | 0.3387 (no-skill 0.0656) |
| ROC-AUC | 0.8060 |
| Precision at 0.10 | 0.2176 |
| Recall at 0.10 | 0.5987 |
| Cost at 0.10 | INR 5,280.10 per 1,000 orders |
| Cost at 0.50 | INR 7,267.98 per 1,000 orders |

| Segment | Orders | Cancelled | Selection rate | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 33 | 0.1873 | 0.5758 | 0.1959 |
| Delhi | 450 | 25 | 0.1511 | 0.5600 | 0.2059 |
| Hyderabad | 426 | 29 | 0.1784 | 0.6897 | 0.2632 |
| Mumbai | 525 | 29 | 0.2171 | 0.6552 | 0.1667 |
| Pune | 473 | 41 | 0.1628 | 0.5366 | 0.2857 |
| Cash on delivery | 482 | 63 | 0.4627 | 0.7937 | 0.2242 |
| Card | 466 | 23 | 0.1180 | 0.4783 | 0.2000 |
| UPI | 1,227 | 62 | 0.1117 | 0.4839 | 0.2190 |
| Wallet | 217 | 9 | 0.0783 | 0.3333 | 0.1765 |

## Limitations

- About four in five flagged orders would have completed. A flag is a reason to
  check, not evidence that a customer will cancel.
- Two in five cancellations are missed at the chosen threshold.
- The threshold depends on the assumed INR 120 and INR 15 costs.
- Order value has the wrong direction. Abnormal baskets in the training data give it a
  negative coefficient. For the same number of items, a more expensive order receives
  a lower risk when it should be higher (experiment 8 in
  `docs/scientific_model_improvements.md`). The coefficients of `items` and
  `order_value_inr` must not be used to explain a decision.
- Segment recall rests on 9 to 63 cancellations and is uncertain.
- The data is synthetic. None of this describes a real city or customer group.

## Ethical considerations

- The selection ratio across cities is 0.6959, below the 0.80 flag. `city` is a
  direct model input and causes most of the gap. A refit without it raises the
  ratio to 0.9209 with no loss of cross-validated PR-AUC. This is recommended
  for the next model version and has not been applied to the served one.
- Cash-on-delivery customers are flagged about four times as often as card or
  UPI customers. Payment method can reflect access to banking, so a flag must
  never be used to withdraw cash on delivery.
- People make the final decision in the high-risk band.
