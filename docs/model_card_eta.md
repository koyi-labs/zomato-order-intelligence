# Model card: ETA (delivery time)

| Item | Value |
| --- | --- |
| Artefact | `models/eta_pipeline.joblib`, version `587c9e11fe52` (first 12 characters of its SHA-256) |
| Algorithm | Lasso regression (alpha 0.01) behind `build_features`, imputation, scaling and one-hot encoding |
| Output | Minutes from order placement to delivery |
| Served by | `POST /predict/eta` |
| Evidence | `reports/partB_eta_model.md`, `scripts/partB_eta.py` |

## Intended use

Show a customer an estimated delivery time once the kitchen has quoted a
preparation time and a rider has been assigned, because the model uses
`prep_time_min` and `rider_load`.

It is not intended for rating or paying riders, for judging restaurants, or for
promising a guaranteed delivery time. It should not be used at checkout before a
rider is assigned.

## Training data

9,568 synthetic orders from `data/train.csv` (January to April 2026, five
cities), produced by `data/generate_data.py`. The test set is 2,392 orders,
split with seed 42 and stratified on `cancelled`. Imputation values, scaling and
restaurant frequency counts come from training data only.

## Metrics on the test set

| Metric | Value |
| --- | ---: |
| RMSE | 4.9176 min |
| MAE | 3.5317 min |
| R-squared | 0.8888 |
| Baseline RMSE (training mean) | 14.7496 min |
| Reduction against baseline | 66.7% |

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

- Orders without a distance are close to guesses (RMSE 13.79). The API rejects
  them, so a caller must handle that case.
- Errors grow with distance. A single number overstates certainty on long trips,
  so a range is clearer.
- The data is synthetic and its true relationship is linear, which favours
  Lasso. The result does not show that a linear model would win on real orders.
- Four months of data contain no annual seasonality.
- The logged confidence is the share of similar out-of-fold training
  predictions within 5 minutes. It describes a group of orders, not one order.

## Ethical considerations

- Underestimates push pressure onto riders. The estimate must not become a rider
  target, and the safer error is to quote a wider window.
- `city` is an input. Error differs by city (4.62 to 5.47 minutes), so customers
  in Pune receive slightly less reliable estimates. Orders with no distance account for
  about half of the difference. When it is known, the range is 4.01 to 4.43 minutes.
- No customer identifier is a feature, and none is logged.
