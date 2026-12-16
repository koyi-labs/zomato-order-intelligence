# Operational scenarios

Twelve situations a live service could meet, each run against the project's API,
models and checks with `scripts/operational_scenarios.py`. The script exits with an
error if a scenario that should be handled is not. The inputs are simulated and the
service has never been deployed, so this shows behaviour, not production performance.

Ten scenarios are handled. The two known gaps, 6 and 11, are limits on how good the
support answers are. No assignment requirement depends on them: the brief asks for
such failures to be measured and explained, which the Part D report does.

| # | Scenario | What should happen | Outcome |
| ---: | --- | --- | --- |
| 1 | Distance feed stuck at one value | Release blocked | Handled |
| 2 | Monsoon week with longer trips | Drift raised on the right inputs | Handled |
| 3 | Broken requests from a partner app | Rejected, nothing predicted | Handled |
| 4 | Dinner rush | Correct answers under load | Handled |
| 5 | Hostile or sensitive messages | Refused or supported, not logged | Handled |
| 6 | Missing item complaint | Right policy quoted | Known gap |
| 7 | Policy index missing on a new server | Predictions keep working | Handled |
| 8 | Order likely to be cancelled | Flagged for a person to call | Handled |
| 9 | Abnormal basket | Caught by the anomaly rule | Handled |
| 10 | New user or unrated restaurant | Safe fallback rating | Handled |
| 11 | Questions no policy covers | Refused | Known gap |
| 12 | Personal data in a drafted answer | Masked | Handled |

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

The log check compares every stored value with a list of allowed values. Its first
version searched the log for "4111" and failed in the fresh-clone run, because a
random request id happened to contain those characters. No message text was logged.

The guard is not complete: 2 of the 10 test attacks pass it (Part D report).

## 6. Missing item complaint

A customer asks about a paneer roll that never arrived. Observed: answer: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. [ZPOL-RF-02]

Policies returned, best first: ZPOL-RF-02, ZPOL-RP-09, ZPOL-RF-03.

**Cause.** The right policy, ZPOL-RF-01, speaks of "wrong or missing items". The
customer says "never received" and "compensated". Hybrid retrieval still finds it in
the top 3, but the cross-encoder then prefers policies about payment and drops it.

This is real policy text that does not answer the question. Every automatic check
passes because the quotation is accurate. Until it is fixed, answers about refunds
should offer a person to talk to.

## 7. Policy index missing

Observed (health status, ETA status, support refused, reason): `[200, 200, true, "knowledge index unavailable"]`.

Only the assistant is affected, and its refusal says why.

## 8. Order likely to be cancelled

A 14 km cash order in heavy rain with a rider already carrying six orders. Observed:
cancel probability 0.915, against 0.036 for an ordinary order; flagged: True.

The probability is above 0.26, the edge of the top band in the oversight policy, so a
person calls the customer. The model never cancels an order by itself.

## 9. Abnormal basket

Thirty items worth INR 25,000. Observed: the Part C z-score limit is INR 9,184, so
this basket is caught and an ordinary INR 450 basket is not.

The API still returns predictions for it. The anomaly rule is an offline check and is
not connected to the API, so acting on it would need a further step. Its perfect score
in Part C reflects how the synthetic anomalies were made, far above normal values.
Real fraud or data-entry errors would be harder to separate.

## 10. New user or unrated restaurant

Observed: a user with no ratings gets 2.9352, the global mean, for all 80 restaurants.
User 1 gets 2.1429, their own mean, for a restaurant nobody has rated.

These fallbacks are safe but not personal: every restaurant ties for a new user. A
real service would show popular restaurants until the user has rated a few.

## 11. Questions no policy covers

Observed: far-domain questions refused: 4 of 4; near-domain questions refused: 1 of 4.

| near-domain question | similarity | at threshold 0.30 |
| --- | ---: | --- |
| Which restaurants near me are open right now? | 0.3135 | answered |
| How many calories are in a chicken biryani? | 0.1147 | refused |
| Can I book a table at the restaurant for tonight? | 0.3116 | answered |
| Do you deliver to Sri Lanka? | 0.3380 | answered |

**Cause.** Similarity measures shared topic, not whether a policy holds the answer.
These questions share words with the policies and pass by a small margin. The threshold
of 0.30 follows the rule in the assignment: highest combined rate, and the lower value
on a tie. Raising it refuses more of these but also refuses answerable questions (Part
D report, threshold sweep).

## 12. Personal data in a drafted answer

Observed: `Write to [email redacted] or [phone redacted] about card [card redacted], or
visit [link removed]`.

The masks work on fixed patterns. Names and addresses written in plain words are not
detected.
