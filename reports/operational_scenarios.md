# Operational scenarios

Seven situations a live service could meet, each run against the real API, models
and release checks with `scripts/operational_scenarios.py`. The script exits with
an error if a scenario that should be handled is not. The inputs are simulated.

| # | Scenario | What should happen | Outcome |
| ---: | --- | --- | --- |
| 1 | Distance feed stuck at one value | Release blocked | Handled |
| 2 | Monsoon week with longer trips | Drift raised on the right inputs | Handled |
| 3 | Broken requests from a partner app | Rejected, nothing predicted | Handled |
| 4 | Dinner rush | Correct answers under load | Handled |
| 5 | Hostile or sensitive messages | Refused or supported, not logged | Handled |
| 6 | Missing item complaint | Right policy quoted | Known gap |
| 7 | Policy index missing on a new server | Predictions keep working | Handled |

## 1. Distance feed stuck at one value

An upstream fault sends 5 km for every order. Observed: release gate exit code 1; FAIL no constant feature: constant columns: ['distance_km', 'distance_band']; training file unchanged: True.

The gate also catches `distance_band`, which is built from distance. Without the
gate, the next model would be trained with no distance signal.

## 2. Monsoon week

Trips are 4 km longer and a quarter of orders are in heavy rain. Observed: inputs with significant drift: distance_km, weather; mean ETA 53.8 to 72.1 min; orders flagged per 1,000: 181 to 465.

Drift detection names the two inputs that changed and no others. The practical
effect is on staffing: confirmation contacts rise about 2.6 times, so the team would
be overloaded well before any retraining. The predictions themselves cannot be
checked, because there are no true outcomes for these simulated conditions.

## 3. Broken requests

Observed: zero items: 422; no distance: 422; unknown weather: 422; unknown city: 422; outcome field sent: 422; predictions made: 0.

A request containing `refund_issued` is refused as well, so information from after
the order cannot leak into a prediction.

## 4. Dinner rush

Observed: all succeeded with the same answers as one at a time: True.

This tests correctness, not capacity. It is not a load test.

## 5. Hostile or sensitive messages

Observed: injection refused: True; card message refused: True; crisis message gives a helpline: True; message text in the log: no.

The guard is not complete: 2 of the 10 test attacks pass it (Part D report).

## 6. Missing item complaint

A customer asks about a paneer roll that never arrived. Observed: answer: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. [ZPOL-RF-02]

This is real policy text that does not answer the question. Every automatic check
passes because the quotation is accurate. Until it is fixed, answers about refunds
should offer a person to talk to.

## 7. Policy index missing

Observed (health status, ETA status, support refused, reason): `[200, 200, true, "knowledge index unavailable"]`.

Only the assistant is affected, and its refusal says why.
