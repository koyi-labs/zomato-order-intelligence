# Operational Scenarios

This document describes twelve situations that could occur in a live service. Each situation was
tested against the project's API, models and checks with `scripts/operational_scenarios.py`. The
script returns an error if a scenario that should be handled is not handled. The inputs are
simulated, and the service has never been deployed. The results therefore demonstrate the behavior of
the software and not its performance in production.

The system handles ten of the twelve scenarios. Scenarios 6 and 11 are known limitations in the
quality of the support answers. The assignment requires such failures to be measured and explained,
which is done in the Part D report.

| # | Scenario | What should happen | Outcome |
| ---: | --- | --- | --- |
| 1 | Constant distance value | Release blocked | Handled |
| 2 | Monsoon week with longer trips | Drift detected in the correct inputs | Handled |
| 3 | Invalid requests from a partner application | Rejected without a prediction | Handled |
| 4 | Dinner rush | Correct responses to concurrent requests | Handled |
| 5 | Harmful or sensitive messages | Refused or answered with support information, and not logged | Handled |
| 6 | Missing item complaint | Expected policy quoted | Known gap |
| 7 | Policy index missing on a new server | Predictions remain available | Handled |
| 8 | Order with a high cancellation risk | Flagged for a support call | Handled |
| 9 | Abnormal basket | Detected by the anomaly rule | Handled |
| 10 | New user or unrated restaurant | Fallback rating returned | Handled |
| 11 | Questions not covered by any policy | Refused | Known gap |
| 12 | Personal data in a draft answer | Masked | Handled |

## 1. Constant distance value

A fault in the source system reports a distance of 5 km for every order. Observed: release gate exit code 1; FAIL no constant feature: constant columns: ['distance_km', 'distance_band']; training file unchanged: True.

The gate also detects the problem in `distance_band`, which is derived from the distance. Without this
gate, the next model would be trained without any information about distance.

## 2. Monsoon week

Each trip is 4 km longer, and one quarter of the orders are placed in heavy rain. Observed: inputs with significant drift: distance_km, weather; mean ETA 53.8 to 72.1 min; orders flagged per 1,000: 181 to 465.

The drift check correctly identifies the two inputs that changed. The main operational effect is the
workload. The number of flagged orders increases by a factor of about 2.6,
which could exceed the capacity of the support team. The accuracy of the predictions cannot be
evaluated because the simulated conditions have no actual outcomes.

## 3. Invalid requests

Observed: zero items: 422; no distance: 422; unknown weather: 422; unknown city: 422; outcome field sent: 422; predictions made: 0.

The API also rejects requests that contain `refund_issued`. Information that becomes available only
after the order can therefore not influence a prediction.

## 4. Dinner rush

Observed: all succeeded with the same answers as one at a time: True.

This scenario tests the correctness of concurrent requests. It is not a load test and does not measure
capacity.

## 5. Harmful or sensitive messages

Observed: injection refused: True; card message refused: True; crisis message gives a helpline: True; message text in the log: no.

The check compares every stored value with a list of permitted values. An earlier version searched the
log for "4111" and failed during the fresh-clone run, because a random request identifier contained
these digits. No message text had been logged.

The guard does not detect every attack. Two of the 10 test attacks pass it, as shown in the Part D
report.

## 6. Missing item complaint

A customer asks about a paneer roll that was not delivered. Observed: answer: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. [ZPOL-RF-02]

Policies returned, best first: ZPOL-RF-02, ZPOL-RP-09, ZPOL-RF-03.

**Cause.** The expected policy, ZPOL-RF-01, refers to "wrong or missing items". The customer uses the
words "never received" and "compensated". Hybrid retrieval includes the expected policy in the top 3,
but the cross-encoder then ranks it lower.

The answer contains an existing policy that does not address the question. All automatic checks pass
because the quotation is accurate. Until this problem is resolved, answers about refunds should
include an option to contact a person.

## 7. Missing policy index

Observed (health status, ETA status, support refused, reason): `[200, 200, true, "knowledge index unavailable"]`.

Only the assistant is affected, and its refusal states the reason.

## 8. Order with a high cancellation risk

The example is a cash-on-delivery order in heavy rain with a distance of 14 km and a rider who already
has six orders. Observed: cancel probability 0.915, against 0.036 for an ordinary order; flagged: True.

The probability exceeds 0.26, which is the lower limit of the high-risk band in the oversight policy. A
member of the support team therefore calls the customer. The model never cancels an order
automatically.

## 9. Abnormal basket

The example is an order of thirty items worth INR 25,000. Observed: the Part C z-score limit is INR
9,184, so this basket is detected and an ordinary basket of INR 450 is not flagged.

The API still returns predictions for this order. The anomaly rule is an offline check that is not
connected to the API, so using it in practice would require an additional integration. The rule achieves
a perfect score in Part C because the synthetic anomalies have values far above the normal range. Real
fraud or data entry errors would be more difficult to identify.

## 10. New user or unrated restaurant

Observed: a user without ratings receives a prediction of 2.9352, the global mean, for all 80
restaurants. User 1 receives 2.1429, their own mean, for a restaurant that nobody has rated.

These fallback values prevent errors, but they are not personalized. For a new user, every restaurant
has the same predicted rating. A real service could display popular restaurants until the user has
submitted several ratings.

## 11. Questions not covered by any policy

Observed: far-domain questions refused: 4 of 4; near-domain questions refused: 1 of 4.

| near-domain question | similarity | at threshold 0.30 |
| --- | ---: | --- |
| Which restaurants near me are open right now? | 0.3135 | answered |
| How many calories are in a chicken biryani? | 0.1147 | refused |
| Can I book a table at the restaurant for tonight? | 0.3116 | answered |
| Do you deliver to Sri Lanka? | 0.3380 | answered |

**Cause.** The similarity score measures whether a question and a policy share a topic. It does not
measure whether the policy contains the answer. These questions share vocabulary with the policies and
exceed the threshold by a small margin. The threshold of 0.30 follows the rule in the assignment, which
requires the highest combined rate and the lower value in the event of a tie. A higher threshold would
refuse more of these questions, but it would also refuse questions that the policies can answer. The
threshold analysis is in the Part D report.

## 12. Personal data in a draft answer

Observed: `Write to [email redacted] or [phone redacted] about card [card redacted], or
visit [link removed]`.

The output guard relies on fixed patterns. It does not detect names or addresses that are written as
ordinary text.
