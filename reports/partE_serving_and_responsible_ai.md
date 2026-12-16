# Part E: Serving, MLOps, Monitoring and Responsible AI

The complete command output is in `docs/verification_log.md`.

## 1. API

The application in `app/main.py` provides access to both Part B models and the Part D assistant.

| Endpoint | Returns |
| --- | --- |
| `GET /` | welcome message and endpoint list |
| `GET /health` | `{"status": "ok"}` |
| `GET /info` | model names, versions and feature lists |
| `POST /predict/eta` | `eta_minutes`, `model_version` |
| `POST /predict/cancel-risk` | `cancel_probability`, `flag`, `threshold`, `model_version` |
| `POST /support/ask` | `answer`, `refused`, `sources`, guardrail decisions |

Both saved pipelines begin with `build_features`, so training and serving use the same code. The
restaurant frequencies are stored in the model file. The script `tests/api_checks.py` performs 38
checks, and all of them pass. They cover valid requests, a 422 response when `items` equals 0, the
refusal of a prompt injection, a support answer that matches the cited policy, and the agreement between
API and offline predictions for five test orders. For the offline predictions, the script loads the saved
model files directly and does not use the code of the API. The largest difference is 7.1e-15 minutes for
delivery time and 1.1e-16 for the cancellation probability, within the permitted limit of 1e-9.

The order timestamp must be a valid date and time, such as `2026-02-14 19:30`. Other values, such as a date
without a time, an impossible date or a number, receive a 422 response. Earlier, some of these values were
accepted or caused a server error.

During testing, the process occasionally ended with a memory access error. The cause was the order in which
the native libraries were loaded, because an earlier step had prevented the embedding model from being loaded
first. The startup function in `src/runtime.py` now loads the components in a fixed order. After this
correction, the complete test suite of 62 tests passed in five consecutive runs.

## 2. Packaging

The file `requirements.txt` specifies an exact version for every package that the code imports. The
`Dockerfile` uses `python:3.12-slim`, installs the requirements before copying the code, and starts
Uvicorn on 0.0.0.0:8000. It installs the CPU version of PyTorch to reduce the size of the image. The
Chroma store is not included in the build context. In a new container, `/support/ask` therefore
returns the refusal text with `refused` set to true, and the other endpoints are not affected.

The Docker image was not built. Docker is not installed on the Windows system used for this project,
and the only Docker Engine on the computer belongs to a Linux environment that is reserved for other
work. The alternative permitted by the assignment was used instead. The API was run with Uvicorn,
and the verification log contains the commands and the response from `/health`. The `Dockerfile` has
therefore not been tested.

## 3. Release gates

The script `mlops/pipeline_gates.py` checks the quality of the data, the models and the outputs.

| Run | Result | Exit code |
| --- | --- | ---: |
| Committed data and models | all gates passed | 0 |
| Copy of the training data with `distance_km` constant | blocked: `distance_km` and `distance_band` are constant | 1 |

The minimum share of 5 percent for the minority class is configurable. Cancellations represent only
about 6.5 percent of the orders, so a stricter limit could reject valid data. The gate uses the smaller of
the two class shares, so it also detects data in which nearly all orders are canceled.

## 4. Logging and metrics

Each prediction is recorded as one JSON line that contains the timestamp, request identifier,
endpoint, model version, prediction, confidence and latency. The log does not contain model inputs,
customer identifiers, questions or answers. The definition of confidence depends on the endpoint. For
cancellation risk, it is the predicted probability. For the support assistant, it is the highest
similarity score. For delivery time, it is the proportion of comparable training predictions that
were within 5 minutes of the actual time.

The simulation sent 200 requests: 90 for delivery time, 90 for cancellation risk and 20 for support.
It recorded 200 predictions and no errors. The gauge reports the proportion of flagged orders among
the last 100 cancellation predictions. Only 90 were sent, so its value is 17 of 90, or 0.1889. The
following latencies are in milliseconds.

| endpoint | n | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: |
| /predict/eta | 90 | 24.654 | 31.610 | 37.659 |
| /predict/cancel-risk | 90 | 26.725 | 46.124 | 63.141 |
| /support/ask | 20 | 55.869 | 130.295 | 145.857 |

Across all 200 requests, the P50 latency was 26.712 ms, the P95 latency was 56.510 ms and the P99
latency was 96.780 ms. These values come from the saved run in
`reports/metrics/partE_monitoring.txt`. Latency also depends on other activity on the computer. An
earlier run, documented in the verification log, had a P50 of 13.875 ms and a P99 of 224.742 ms. At that
time, the assistant also ran the cross-encoder for each question. P99
is more informative than the average because an average can conceal the slow requests that some
customers experience. In this simulation, the slowest requests were support questions.

## 5. Drift

The reference data is `data/train.csv`. PSI is calculated with 10 bins based on the quantiles of the
reference data. Empty bins receive a value of 1e-4, and duplicate bin edges are removed. All six
numeric inputs are model features.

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

Shifted set construction: distance_km + 4; heavy_rain 184/2392 -> target 598 (25%), 414 rows relabeled, final 598/2392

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

The original test set shows no drift. For the shifted set, the check identifies drift only in the two
inputs that were changed.

**Retraining rule.** The model should be retrained when the PSI of an input exceeds 0.2 in two
consecutive daily checks. It should also be retrained when the PSI exceeds 0.2 and a model gate fails
on new labeled data. A single day above 0.2 leads to an investigation of the data, because a sudden
change may be caused by a fault in the data pipeline.

**Interpretation.** The checks detect the simulated change and produce no false alarm for the original
test set. The simulated shift is large and artificial. The result therefore does not show how early
the checks would detect a gradual change in real data.

## 6. Responsible AI

### Fairness

The table shows the results of the cancellation model on the test set at a threshold of 0.10.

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

The selection ratio is below 0.80, so the model does not meet the fairness guideline. The model uses
`city` as a direct input. To measure its effect, the same test orders were scored again with only the
city value changed. The selection rate increased from 0.1576 when every order was assigned to Delhi
to 0.2304 when every order was assigned to Mumbai. The city coefficients therefore account for most
of the difference.

Orders in Mumbai are flagged most often, although Mumbai does not have the highest cancellation rate.
Its rate in the test set is 0.0552, compared with 0.0867 in Pune. The true-positive rates are less
certain. Each city has only 25 to 41 cancellations, and the 95 percent confidence intervals overlap.
The equal-opportunity difference of 0.1531 may therefore result from sampling variation.

**Mitigation: remove `city` from the cancellation model.**

| model | CV PR-AUC | OOF cost per 1,000 | test PR-AUC | test cost per 1,000 | selection ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| saved (with city) | 0.2626 | 5676.73 | 0.3387 | 5280.10 | 0.6959 |
| without city | 0.2630 | 5599.92 | 0.3439 | 5361.62 | 0.9209 |

Without `city`, the cross-validated PR-AUC remains almost the same and the selection ratio exceeds
0.80. The cost on the test set increases by INR 81.52 per 1,000 orders (1.5 percent), whereas the
out-of-fold cost on the training set decreases by INR 76.82. The increase could be larger for real
data, where cancellation behavior may differ between cities. The model used by the API has not been
changed. The recommendation is to remove `city` in a future version. Repeated cross-validation and
confidence intervals are reported in `docs/scientific_model_improvements.md`.

The selection rate also differs by payment mode. At the same threshold, the model flags 46.3 percent
of cash-on-delivery orders, compared with 11.8 percent of card orders and 11.2 percent of UPI orders.
Cash-on-delivery orders are also canceled more often, so part of this difference reflects a higher
cancellation rate. Nevertheless, every action taken on a flagged order should assist the customer and
not restrict the service. The complete figures are in `docs/model_card_cancel_risk.md`.

### Privacy

| file | field | class | reason |
| --- | --- | --- | --- |
| `orders.csv` | `order_id` | direct identifier | unique to one order of one customer |
| `orders.csv` | `customer_id` | direct identifier | permanent key for one person across all orders |
| `orders.csv` | `restaurant_id` | quasi-identifier | limits the location, and a repeated combination can identify a customer |
| `orders.csv` | `order_ts` | quasi-identifier | exact time that can identify an order in combination with other records |
| `orders.csv` | `city` | quasi-identifier | approximate location, identifying in combination |
| `orders.csv` | `items` | non-identifying | basket size shared by many orders |
| `orders.csv` | `order_value_inr` | quasi-identifier | exact amount that can be matched to a payment record |
| `orders.csv` | `distance_km` | quasi-identifier | together with the restaurant, it limits the possible home addresses |
| `orders.csv` | `prep_time_min` | non-identifying | describes the restaurant |
| `orders.csv` | `rider_load` | non-identifying | describes the rider's workload without identifying the rider |
| `orders.csv` | `weather` | non-identifying | the same for all customers in the area |
| `orders.csv` | `payment_mode` | non-identifying | four broad values, no account detail |
| `orders.csv` | `promo_used` | non-identifying | binary flag |
| `orders.csv` | `delivery_time_min` | non-identifying | operational outcome |
| `orders.csv` | `cancelled` | non-identifying | binary outcome, sensitive only if linked to a customer |
| `orders.csv` | `refund_issued` | non-identifying | binary outcome, sensitive only if linked to a customer |
| `customers.csv` | `customer_id` | direct identifier | primary key for one person |
| `customers.csv` | `city` | quasi-identifier | coarse location |
| `customers.csv` | `monthly_orders` | quasi-identifier | behavioral value that is distinctive in combination |
| `customers.csv` | `avg_order_value_inr` | quasi-identifier | near-unique spending value per customer |
| `customers.csv` | `promo_share` | quasi-identifier | precise behavioral ratio |
| `customers.csv` | `late_night_share` | quasi-identifier | precise ratio that also shows a personal habit |
| `restaurants.csv` | `restaurant_id` | non-identifying | identifies a business, not a person, in this file |
| `restaurants.csv` | `cuisine` | non-identifying | business attribute |
| `restaurants.csv` | `rating` | non-identifying | business attribute |
| `restaurants.csv` | `avg_prep_min` | non-identifying | business attribute |
| `restaurants.csv` | `price_tier` | non-identifying | business attribute |
| `interactions.csv` | `user_id` | direct identifier | permanent key for one reviewer, separate from customer_id |
| `interactions.csv` | `restaurant_id` | quasi-identifier | a set of rated restaurants can identify a person |
| `interactions.csv` | `rating` | quasi-identifier | rating patterns can be matched to public reviews |
| `tickets.csv` | `ticket_id` | direct identifier | unique key for one person's complaint |
| `tickets.csv` | `text` | quasi-identifier | free text, and real tickets may contain names and numbers |
| `tickets.csv` | `category` | non-identifying | six broad labels |
| `anomaly_truth.csv` | `order_id` | direct identifier | joins directly to one order |
| `help_center.json` | `doc_id` | non-identifying | policy reference |
| `help_center.json` | `text` | non-identifying | published policy text |
| `golden_set.json` | `question` | non-identifying | written for evaluation, not collected from a customer |
| `golden_set.json` | `expected_doc_id` | non-identifying | policy reference |

The four train and test files contain the `orders.csv` columns plus
`is_value_outlier`, which is non-identifying.

Pseudonymization replaces an identifier with a token. A person who holds the key can still link the
token to the individual. Anonymization permanently removes this possibility for everyone.

**Decision:** The prediction logs do not contain any customer identifiers, including pseudonymized
identifiers. Monitoring requires predictions, confidence and latency, and none of these values depends
on the identity of the customer. A pseudonymized identifier would still be personal data and would
require a protected key. Each log entry has a random request identifier, which allows the calling
system to trace a request when necessary.

### Human oversight

The limits of the bands are based on the threshold analysis in Part B Stage 2, which used predictions
for the training set. The number of orders in each band was measured on the test set.

| band | probability | action | orders per 1,000 | cancellations per 1,000 | cancellation rate | action cost INR per 1,000 | potential loss INR per 1,000 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| low | p < 0.10 | no action | 819.4 | 26.3 | 0.0321 | 0 | 3161 |
| medium | 0.10 <= p < 0.26 | proactive confirmation message | 136.3 | 20.9 | 0.1534 | 2044 | 2508 |
| high | p >= 0.26 | human support call | 44.3 | 18.4 | 0.4151 | 1994 | 2207 |

The lower limit is the threshold with the lowest cost. The upper limit is the first threshold at which
the expected loss per flagged order is at least INR 45. The assignment does not specify the cost of a
support call, so INR 45 is an assumption. It is three times the contact cost of INR 15. The following
table shows how the upper limit changes with this assumption.

| assumed call cost INR | upper limit | calls per 1,000 test orders |
| ---: | ---: | ---: |
| 30 | 0.15 | 100.8 |
| 45 | 0.26 | 44.3 |
| 60 | 0.44 | 14.2 |

The proposed contacts cost about INR 4,038 per 1,000 orders and address a potential loss of INR 4,716.
The plan is therefore cost-effective only if the contacts prevent approximately 86 percent of these
losses. This is a high requirement, so the success rate should be measured in a pilot study before the
bands are adopted. No order is canceled automatically in any band.

### Documentation

The model cards are `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md`. The file
`docs/decisions.md` contains six decision records and the risk register.

## 7. Discussion

**Purpose.** A model has practical value only when other systems can use it reliably. This Part makes
the models available through an API, prevents the release of models that do not meet the quality
criteria, detects changes in the input data and documents possible harm to customers.

**Design decisions.** The saved pipelines contain the feature engineering steps, which ensures that the
API and the training process prepare the data in the same way. The release gates test the data, the
models and the outputs separately, so a failed release identifies the cause. Both KS and PSI are
reported because they provide different information. With thousands of orders, the KS test can produce
a small p-value for a difference that has no practical importance, whereas PSI measures the size of the
change.

**Interpretation.** The median latency is about 25 ms for the prediction endpoints and about twice as high
for the support assistant. The probable reason is that the embedding model processes each support question. The API predictions equal the offline predictions within 1e-9. The fairness analysis
identified a problem that was not visible in the performance metrics.

**Business implications.** The response times are suitable for interactive use on this computer, but
performance under realistic load has not been measured. The oversight bands reduce costs only if the
contacts prevent about 86 percent of the losses, so a pilot study is necessary before adoption. Removing
`city` from the cancellation model is the improvement with the strongest evidence, and its effect on cost
is small and uncertain.

**Limitations.**
- The requests were sent sequentially from the same computer. The measured latencies do not represent
  concurrent users or network delays.
- The monitoring counters are stored in memory and are reset when the process restarts.
- The Docker image has not been built.
- Fairness was measured only for city and payment mode, and each group contains few cancellations.
- The cost of INR 45 for a support call is an assumption.
