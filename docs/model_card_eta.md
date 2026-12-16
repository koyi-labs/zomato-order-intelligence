# Model Card: Delivery Time Prediction

| Item | Value |
| --- | --- |
| Model file | `models/eta_pipeline.joblib`, version `587c9e11fe52` (first 12 characters of its SHA-256) |
| Algorithm | Lasso regression (alpha 0.01) with `build_features`, imputation, scaling and one-hot encoding in one pipeline |
| Output | Minutes from order placement to delivery |
| API endpoint | `POST /predict/eta` |
| Evidence | `reports/partB_eta_model.md`, `scripts/partB_eta.py` |

## Intended use

The model provides customers with an estimated delivery time after the kitchen has quoted a
preparation time and a rider has been assigned. Both values are required because the model uses
`prep_time_min` and `rider_load`.

The model is not intended for evaluating or paying riders, for assessing restaurants or for
guaranteeing a delivery time. It should not be used at checkout before a rider is assigned.

## Training data

The model was trained on 9,568 synthetic orders from `data/train.csv`. They cover January to
April 2026 in five cities and were produced by `data/generate_data.py`. The test set contains
2,392 orders. The split used seed 42 and was stratified on `cancelled`. Imputation values,
scaling parameters and restaurant frequencies were calculated from the training data only.

## Metrics on the test set

| Metric | Value |
| --- | ---: |
| RMSE | 4.9176 min |
| MAE | 3.5317 min |
| R-squared | 0.8888 |
| Baseline RMSE (training mean) | 14.7496 min |
| Reduction compared with the baseline | 66.7% |

| Segment | Orders | RMSE (min) |
| --- | ---: | ---: |
| Bengaluru | 518 | 4.6189 |
| Delhi | 450 | 4.7394 |
| Hyderabad | 426 | 4.9281 |
| Mumbai | 525 | 4.8216 |
| Pune | 473 | 5.4666 |
| Distance up to 3 km | 950 | 3.5894 |
| Distance 3 to 7 km | 1,021 | 4.1990 |
| Distance above 7 km | 330 | 5.5861 |
| Distance missing | 91 | 13.7904 |

## Limitations

- Predictions for orders without a distance are unreliable (RMSE 13.79). The API rejects such
  requests, so the calling application must handle this case.
- The error increases with distance. A single predicted time can therefore be misleading for
  long trips, and a time range is more appropriate.
- The data is synthetic, and its underlying relationships are mainly linear, which favors
  Lasso. The result does not show that a linear model would perform best on real orders.
- The data covers only four months, so annual seasonal patterns are not represented.
- The logged confidence is the proportion of comparable out-of-fold training predictions that
  were within 5 minutes of the actual time. It describes a group of orders and not an
  individual order.

## Ethical considerations

- Estimates that are too short can put pressure on riders. The estimate must not be used as a
  target for riders, and a wider time range is the safer choice.
- The model uses `city` as an input. The RMSE ranges from 4.62 to 5.47 minutes across cities,
  so customers in Pune receive less reliable estimates. Orders without a recorded distance
  account for about half of this difference. When the distance is known, the range is 4.01 to
  4.43 minutes.
- The model does not use customer identifiers, and the prediction log does not store them.
