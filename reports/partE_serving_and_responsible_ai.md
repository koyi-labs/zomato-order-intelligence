# Part E: Serving, MLOps, monitoring and responsible AI

Full command output is in `docs/verification_log.md`.

## 1. API

`app/main.py` serves both Part B models and the Part D assistant.

| Endpoint | Returns |
| --- | --- |
| `GET /` | welcome message and endpoint list |
| `GET /health` | `{"status": "ok"}` |
| `GET /info` | model names, versions and feature lists |
| `POST /predict/eta` | `eta_minutes`, `model_version` |
| `POST /predict/cancel-risk` | `cancel_probability`, `flag`, `threshold`, `model_version` |
| `POST /support/ask` | `answer`, `refused`, `sources`, guardrail decisions |

Both saved pipelines start with `build_features`, so training and serving use the
same code, and the restaurant counts travel inside the model file.
`tests/api_checks.py` runs 29 assertions and exits 0. They cover valid requests, a
422 for `items` equal to 0, a refused injection, and agreement between API and
offline predictions for five test orders (largest difference 0, limit 1e-9).

## 2. Packaging

`requirements.txt` pins every package the code imports. The `Dockerfile` uses
`python:3.12-slim`, installs requirements before copying code, and starts Uvicorn
on 0.0.0.0:8000. It installs the CPU build of torch to keep the image small. The
Chroma store is not in the build context, so `/support/ask` in a new container
returns the refusal text with `refused` true while the other endpoints work.

The image build was not executed. Docker is not installed on Windows here, and the
only Docker Engine on the computer is in a Linux environment reserved for other
work. The assignment's alternative was used: the same API was run with Uvicorn, and
the verification log has the commands and the `/health` result. The `Dockerfile` is
therefore untested.

## 3. Release gates

`mlops/pipeline_gates.py` checks data quality, model quality and outputs.

| Run | Result | Exit code |
| --- | --- | ---: |
| Committed data and models | all gates passed | 0 |
| Copy of the training data with `distance_km` constant | blocked: `distance_km` and `distance_band` are constant | 1 |

The 5 percent minority-share limit is configurable because cancellations are
naturally rare at about 6.5 percent. A stricter limit would reject healthy data.

## 4. Logging and metrics

Each prediction writes one JSON line with timestamp, request id, endpoint, model
version, prediction, confidence and latency. No input, identifier, question or
answer is stored. Confidence is the predicted probability for cancellation, the
top similarity for support, and for ETA the share of similar training predictions
that landed within 5 minutes.

A run of 200 requests (90 ETA, 90 cancellation, 20 support) gave 200 predictions
and 0 errors. The gauge covers up to the last 100 cancellation predictions. Only
90 were sent, so it reads 17 of 90, or 0.1889.

| endpoint | n | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: |
| /predict/eta | 90 | 19.585 | 32.760 | 46.719 |
| /predict/cancel-risk | 90 | 20.480 | 26.943 | 31.373 |
| /support/ask | 20 | 160.329 | 228.562 | 246.178 |

Over all 200 requests: P50 21.039 ms, P95 160.329 ms, P99 188.958 ms. These are from the
saved run in `reports/metrics/partE_monitoring.txt`. Timings depend on what else the
computer is doing. An earlier run, kept in the verification log, gave P50 13.875 ms and
P99 224.742 ms. P99 matters more than the average because the average hides the slow
requests that some customers experience. Here they are the support questions.

## 5. Drift

Reference: `data/train.csv`. PSI uses 10 bins at reference quantiles, with 1e-4
added to empty bins and duplicate edges dropped. All six numeric inputs are model
features, so none is marked otherwise.

### (a) data/test.csv against data/train.csv
| feature | KS statistic | KS p-value | PSI | bins | band | note |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| items | 0.0080 | 9.996e-01 | 0.0007 | 6 | no drift |  |
| order_value_inr | 0.0133 | 8.861e-01 | 0.0017 | 10 | no drift |  |
| distance_km | 0.0142 | 8.471e-01 | 0.0031 | 10 | no drift |  |
| prep_time_min | 0.0144 | 8.324e-01 | 0.0030 | 10 | no drift |  |
| rider_load | 0.0048 | 1.000e+00 | 0.0009 | 5 | no drift |  |
| promo_used | 0.0080 | 9.996e-01 | 0.0000 | 1 | no drift |  |
| weather (categorical) | - | - | 0.0007 | 4 | no drift | PSI over clear/rain/heavy_rain/missing |

  weather counts, reference: clear 6566, rain 2053, heavy_rain 756, missing 193
  weather counts, actual   : clear 1670, rain 492, heavy_rain 184, missing 46

Shifted set construction: distance_km + 4; heavy_rain 184/2392 -> target 598 (25%), 414 rows relabelled, final 598/2392

### (b) shifted test set against data/train.csv
| feature | KS statistic | KS p-value | PSI | bins | band | note |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| items | 0.0080 | 9.996e-01 | 0.0007 | 6 | no drift |  |
| order_value_inr | 0.0133 | 8.861e-01 | 0.0017 | 10 | no drift |  |
| distance_km | 0.6178 | 3.409e-321 | 4.8945 | 10 | significant drift |  |
| prep_time_min | 0.0144 | 8.324e-01 | 0.0030 | 10 | no drift |  |
| rider_load | 0.0048 | 1.000e+00 | 0.0009 | 5 | no drift |  |
| promo_used | 0.0080 | 9.996e-01 | 0.0000 | 1 | no drift |  |
| weather (categorical) | - | - | 0.2326 | 4 | significant drift | PSI over clear/rain/heavy_rain/missing |

  weather counts, reference: clear 6566, rain 2053, heavy_rain 756, missing 193
  weather counts, actual   : clear 1353, rain 400, heavy_rain 598, missing 41

The unshifted test set shows no drift. The shifted set is flagged on the two
inputs that were changed and on nothing else.

**Retraining rule.** Retrain when an input stays above PSI 0.2 for two daily
checks in a row, or when it exceeds 0.2 and a model gate also fails on fresh
labelled data. A single day above 0.2 starts a data investigation, because a
one-day jump may come from a broken feed.

**What this shows.** The checks react to the change that was made and stay quiet
otherwise. The shift is large and artificial, so this does not show how early a slow,
real change would be noticed.

## 6. Responsible AI

### Fairness

Cancellation model at threshold 0.10 on the test set:

| city | n | positives | selection rate | TPR | FPR | precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 33 | 0.1873 | 0.5758 | 0.1608 | 0.1959 |
| Delhi | 450 | 25 | 0.1511 | 0.5600 | 0.1271 | 0.2059 |
| Hyderabad | 426 | 29 | 0.1784 | 0.6897 | 0.1411 | 0.2632 |
| Mumbai | 525 | 29 | 0.2171 | 0.6552 | 0.1915 | 0.1667 |
| Pune | 473 | 41 | 0.1628 | 0.5366 | 0.1273 | 0.2857 |
| **overall** | 2392 | 157 | 0.1806 | 0.5987 | 0.1512 | 0.2176 |

### Group fairness measures
| measure | value |
| --- | ---: |
| demographic parity difference (max - min selection rate) | 0.0660 |
| equal-opportunity difference (max - min TPR) | 0.1531 |
| selection ratio (min / max selection rate) | 0.6959 |

  lowest selection rate : Delhi 0.1511
  highest selection rate: Mumbai 0.2171
  selection ratio below 0.80: YES - FLAGGED

The selection ratio is below 0.80, so the model is flagged. `city` is a direct
input. Scoring the same test orders with only the city value changed moves the
selection rate from 0.1576 (all Delhi) to 0.2304 (all Mumbai), which shows that
the city coefficients cause most of the gap.

Mumbai is flagged most but did not cancel most: its test cancellation rate is
0.0552 against 0.0867 in Pune. The true-positive rates are much less certain. Each
city has only 25 to 41 cancellations and the 95 percent intervals overlap, so the
equal-opportunity difference of 0.1531 may be sampling noise.

**Mitigation: remove `city` from the cancellation model.**

| model | CV PR-AUC | OOF cost per 1,000 | test PR-AUC | test cost per 1,000 | selection ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| saved (with city) | 0.2626 | 5676.73 | 0.3387 | 5280.10 | 0.6959 |
| without city | 0.2630 | 5599.92 | 0.3439 | 5361.62 | 0.9209 |

Ranking quality is unchanged in cross-validation and the ratio rises above 0.80.
The trade-off is a test cost INR 81.52 higher per 1,000 orders (1.5 percent),
although the out-of-fold training cost is INR 76.82 lower. On real data, where
cities may truly differ, the loss could be larger. The served model has not been
changed. The recommendation is to adopt this in a future version. Repeated
cross-validation and intervals are in `docs/scientific_model_improvements.md`.

City is not the only group that is treated differently. At the same threshold
46.3 percent of cash-on-delivery orders are flagged, against 11.8 percent for card and
11.2 percent for UPI. Cash orders are also cancelled more often, so part of this
difference reflects a higher cancellation rate. It is still a reason to keep every action helpful. The figures are
in `docs/model_card_cancel_risk.md`.

### Privacy

| file | field | class | reason |
| --- | --- | --- | --- |
| `orders.csv` | `order_id` | direct identifier | unique to one order and so to one customer event |
| `orders.csv` | `customer_id` | direct identifier | stable key for one person across all their orders |
| `orders.csv` | `restaurant_id` | quasi-identifier | narrows location; a frequent pairing can single out a customer |
| `orders.csv` | `order_ts` | quasi-identifier | minute-level time singles out an order when joined to other records |
| `orders.csv` | `city` | quasi-identifier | coarse location, identifying in combination |
| `orders.csv` | `items` | non-identifying | basket size shared by many orders |
| `orders.csv` | `order_value_inr` | quasi-identifier | an exact amount can be matched to a payment record |
| `orders.csv` | `distance_km` | quasi-identifier | with the restaurant it draws a ring around a home address |
| `orders.csv` | `prep_time_min` | non-identifying | describes the kitchen |
| `orders.csv` | `rider_load` | non-identifying | describes the rider's queue, with no rider key |
| `orders.csv` | `weather` | non-identifying | shared by everyone nearby |
| `orders.csv` | `payment_mode` | non-identifying | four broad values, no account detail |
| `orders.csv` | `promo_used` | non-identifying | binary flag |
| `orders.csv` | `delivery_time_min` | non-identifying | operational outcome |
| `orders.csv` | `cancelled` | non-identifying | binary outcome; sensitive only once linked to a customer |
| `orders.csv` | `refund_issued` | non-identifying | binary outcome; sensitive only once linked to a customer |
| `customers.csv` | `customer_id` | direct identifier | primary key for one person |
| `customers.csv` | `city` | quasi-identifier | coarse location |
| `customers.csv` | `monthly_orders` | quasi-identifier | behavioural value, distinctive with the others |
| `customers.csv` | `avg_order_value_inr` | quasi-identifier | near-unique spending value per customer |
| `customers.csv` | `promo_share` | quasi-identifier | precise behavioural ratio |
| `customers.csv` | `late_night_share` | quasi-identifier | precise ratio that also reveals a personal routine |
| `restaurants.csv` | `restaurant_id` | non-identifying | identifies a business, not a person, in this file |
| `restaurants.csv` | `cuisine` | non-identifying | business attribute |
| `restaurants.csv` | `rating` | non-identifying | business attribute |
| `restaurants.csv` | `avg_prep_min` | non-identifying | business attribute |
| `restaurants.csv` | `price_tier` | non-identifying | business attribute |
| `interactions.csv` | `user_id` | direct identifier | stable key for one rater; separate from customer_id |
| `interactions.csv` | `restaurant_id` | quasi-identifier | a set of rated restaurants can single out a person |
| `interactions.csv` | `rating` | quasi-identifier | rating patterns can be matched to public reviews |
| `tickets.csv` | `ticket_id` | direct identifier | unique key for one person's complaint |
| `tickets.csv` | `text` | quasi-identifier | free text; real tickets often contain names and numbers |
| `tickets.csv` | `category` | non-identifying | six broad labels |
| `anomaly_truth.csv` | `order_id` | direct identifier | joins directly to one order |
| `help_center.json` | `doc_id` | non-identifying | policy reference |
| `help_center.json` | `text` | non-identifying | published policy text |
| `golden_set.json` | `question` | non-identifying | written for evaluation, not collected from a customer |
| `golden_set.json` | `expected_doc_id` | non-identifying | policy reference |

The four train and test files contain the `orders.csv` columns plus
`is_value_outlier`, which is non-identifying.

Pseudonymisation replaces an identifier with a token that can still be linked
back to the person by whoever holds the key. Anonymisation removes that
possibility for everyone, permanently.

**Decision:** prediction logs store no identifiers, not even pseudonymised ones.
Monitoring needs predictions, confidence and latency, and none of those require
knowing the customer. A pseudonymised id would still be personal data and would
need a protected key. A random request id lets the calling system trace a request
when it has a reason to.

### Human oversight

Band edges come from the Part B Stage 2 cost sweep on training predictions.
Volumes are measured on the test set.

| band | probability | action | orders per 1,000 | cancellations per 1,000 | cancel rate | action cost INR per 1,000 | loss at stake INR per 1,000 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| low | p < 0.10 | no action | 819.4 | 26.3 | 0.0321 | 0 | 3161 |
| medium | 0.10 <= p < 0.26 | proactive confirmation message | 136.3 | 20.9 | 0.1534 | 2044 | 2508 |
| high | p >= 0.26 | human support call | 44.3 | 18.4 | 0.4151 | 1994 | 2207 |

The lower edge is the cheapest threshold in the sweep. The upper edge is the first
threshold where flagged orders carry an expected loss of at least INR 45 each. The
brief gives no price for a support call, so INR 45 (three times the INR 15
contact) is an assumption:

| assumed call cost INR | upper edge | calls per 1,000 test orders |
| ---: | ---: | ---: |
| 30 | 0.15 | 100.8 |
| 45 | 0.26 | 44.3 |
| 60 | 0.44 | 14.2 |

Contacting customers costs about INR 4,038 per 1,000 orders and targets INR 4,716
of expected loss. The plan therefore pays only if contact prevents roughly 86
percent of those losses. That is a demanding figure, so contact success should be
measured in a pilot before the bands are adopted. The bands never cancel an order
automatically.

### Documentation

`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, and
`docs/decisions.md`, which holds six decision records and the risk register.

## 7. Discussion

**Purpose.** A model in a notebook does not help an operations team. This part makes
the models callable, stops a bad release, shows when the input data has changed and
records where the system could harm someone.

**Why it was built this way.** The saved pipelines contain the feature code, so the API
cannot prepare an order differently from training. The gates test data, models and
outputs separately, so a failed release names its cause. Both KS and PSI are reported
because, with thousands of orders, a KS p-value can react to a difference too small to
matter, while PSI measures its size.

**What the results mean.** Predictions take tens of milliseconds and support answers
take about eight times longer. Each question runs two neural models, which is the likely
reason. The API
matches offline predictions exactly. The fairness check found a real problem that the
accuracy figures did not show.

**What this means for the business.** On this computer the predictions return in tens of
milliseconds, but speed under real load has not been measured. The oversight bands only save money if contact succeeds in about
86 percent of cases, so a pilot should come before adoption. Removing `city` from the
cancellation model is the change with the strongest evidence, with a small and uncertain
effect on cost.

**Limitations.**
- Requests were sent one after another from the same computer. The timings do not
  describe real traffic or a network.
- Counters are kept in memory, so they restart with the process.
- The Docker image has not been built.
- Fairness is measured for city and payment mode only, with few cancellations per group.
- The INR 45 cost of a support call is an assumption.
