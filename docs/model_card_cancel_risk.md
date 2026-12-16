# Model Card: Cancellation Risk

| Item | Value |
| --- | --- |
| Model file | `models/cancel_pipeline.joblib`, version `4c01d8dbd123` (first 12 characters of its SHA-256) |
| Algorithm | Logistic regression with `build_features`, imputation, scaling and one-hot encoding in one pipeline |
| Output | Probability of cancellation, and a flag at the saved threshold 0.10 |
| API endpoint | `POST /predict/cancel-risk` |
| Evidence | `reports/partB_cancel_risk.md`, `reports/partE_serving_and_responsible_ai.md` |

## Intended use

The model helps the operations team decide which customers should receive a confirmation message
or a support call. The actions for each risk level are defined in the human oversight section of
the Part E report.

The model must not be used to cancel or refuse an order, change a price, restrict payment
methods or assign a score to a customer. Most flagged customers do not intend to cancel, so every
action based on the model should be helpful to them.

## Training data

The model was trained on 9,568 synthetic orders, of which 626 were canceled (6.54%). The test set
contains 2,392 orders with 157 cancellations (6.56%). The columns `refund_issued` and
`delivery_time_min` are excluded because they are known only after the outcome.

## Metrics on the test set

| Metric | Value |
| --- | ---: |
| PR-AUC | 0.3387 (no-skill 0.0656) |
| ROC-AUC | 0.8060 |
| Precision at 0.10 | 0.2176 |
| Recall at 0.10 | 0.5987 |
| Cost at 0.10 | INR 5,280.10 per 1,000 orders |
| Cost at 0.50 | INR 7,267.98 per 1,000 orders |

| Segment | Orders | Canceled | Selection rate | Recall | Precision |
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

- About four of every five flagged orders would have been completed. A flag is a reason to
  contact the customer and not evidence that the customer will cancel.
- At the selected threshold, the model does not detect about two of every five cancellations.
- The threshold depends on the assumed costs of INR 120 and INR 15.
- The coefficient for order value has an incorrect sign because of abnormal baskets in the
  training data. For the same number of items, a more expensive order receives a lower predicted
  risk, although its actual risk is higher (experiment 8 in
  `docs/scientific_model_improvements.md`). The coefficients of `items` and `order_value_inr`
  must not be used to explain a decision.
- The recall for each segment is based on only 9 to 63 cancellations and is therefore uncertain.
- The data is synthetic, so the results do not describe any real city or customer group.

## Ethical considerations

- The selection ratio across cities is 0.6959, which is below the guideline of 0.80. The model
  uses `city` as a direct input, and this input accounts for most of the difference. A model
  trained without `city` achieves a ratio of 0.9209 without a loss in cross-validated PR-AUC. This
  change is recommended for a future version and has not been applied to the current model.
- Cash-on-delivery orders are flagged about four times as often as card and UPI orders. The
  payment method may reflect a customer's access to banking services. A flag must therefore never
  be used to withdraw cash on delivery.
- A person makes the final decision for orders in the high-risk band.
