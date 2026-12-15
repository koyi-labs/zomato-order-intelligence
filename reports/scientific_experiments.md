# Supplementary experiments

These go beyond the assignment. None of them changes a served model, threshold or
setting. Choices use training or development data; the test set and golden
questions only report. The rules for experiments 2 to 4 were written before their
results were seen. Experiment 1 follows the Part E fairness finding, so its main
result was already known when its rule was written.

Script: `scripts/research_experiments.py`. Values: `experiments/research_log.csv`.

## 1. Removing city from the cancellation model

**Question.** The served model flags Mumbai orders far more often than Delhi
orders. Does the model need `city`?

**Decision rule.** Recommend removing city if the selection ratio on out-of-fold training predictions reaches 0.80 and mean PR-AUC over 25 folds falls by no more than 0.005.

| measure | with city (served) | without city |
| --- | ---: | ---: |
| mean PR-AUC, 25 folds | 0.2608 | 0.2604 |
| training selection ratio | 0.6380 | 0.8889 |
| training cost per 1,000 | 5676.7349 | 5599.9164 |
| test PR-AUC | 0.3387 | 0.3439 |
| test recall | 0.5987 | 0.5987 |
| test precision | 0.2176 | 0.2112 |
| test cost per 1,000 | 5280.1003 | 5361.6221 |
| test selection ratio | 0.6959 | 0.9209 |

95 percent bootstrap intervals on the test set (2,000 resamples)
- selection ratio, with city (served): 0.5192 to 0.8260
- selection ratio, without city: 0.6434 to 0.9227
- cost change per 1,000: -75.4076 to 244.7220
- PR-AUC change over folds: mean -0.0004, better in 9 of 25 folds

Rule met: yes. The served model is unchanged.

**Benefit.** The selection ratio rises from 0.638 to 0.889 on training orders and
from 0.696 to 0.921 on test orders. Recall is the same. Ranking quality is
effectively unchanged: the mean PR-AUC moves by -0.0004.

**Cost.** On the test set, 13 more orders are flagged wrongly, which adds INR 82
per 1,000 orders (1.5 percent). On training orders the cost falls by INR 77. The
interval for the test change includes zero, so the direction is uncertain.

**Limitations.** The generator gives city no effect on cancellation, so removing it
was always likely to be cheap here. Real cities may differ, and the trade-off would
have to be measured again. The test interval for the new ratio still reaches below
0.80. A lowest-to-highest ratio also tends to look worse under resampling, because
random noise spreads the five cities apart.

**Outcome.** Recommended for a future version. The served model keeps `city`.

## 2. Delivery windows instead of single estimates

**Question.** A customer sees one number. How wide a window is needed for it to be
right nine times in ten?

**Decision rule.** Prefer the band-specific interval if its worst band covers closer to 90 percent than the single-width interval does.

| distance | test orders | single window | coverage | own window | coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 950 | +/- 7.3 min | 0.9547 | +/- 6.1 min | 0.9158 |
| medium | 1021 | +/- 7.3 min | 0.9226 | +/- 7.1 min | 0.9089 |
| long | 330 | +/- 7.3 min | 0.8303 | +/- 8.4 min | 0.8697 |
| missing | 91 | +/- 7.3 min | 0.4396 | +/- 17.9 min | 0.9011 |
| all | 2392 | | 0.9043 | | 0.9059 |

Rule met: yes. Largest gap from 90 percent: single 0.4604, own 0.0303.

**Finding.** One window of 7.3 minutes looks right overall but is misleading: it is
too wide for short trips and covers only 44 percent of orders with no recorded
distance. A window per distance band keeps every group between 87 and 92 percent.

**Limitations.** Long trips still fall slightly short of 90 percent. The windows are
the same size early and late, although late deliveries matter more to customers.

## 3. If the business costs are wrong

**Question.** The 0.10 threshold assumes INR 120 for a missed cancellation and INR
15 for a false flag. How much does that matter?

**Decision rule.** Call the 0.10 threshold robust if keeping it costs under 5 percent more than re-tuning, for every cost pair tried.

| missed INR | false flag INR | re-tuned threshold | test cost at 0.10 | test cost re-tuned | extra cost of keeping 0.10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | 10 | 0.13 | 2993 | 2876 | +4.1% |
| 60 | 15 | 0.19 | 3700 | 3073 | +20.4% |
| 60 | 30 | 0.31 | 5819 | 3374 | +72.5% |
| 120 | 10 | 0.09 | 4574 | 4686 | -2.4% |
| 120 | 15 | 0.10 | 5280 | 5280 | +0.0% |
| 120 | 30 | 0.19 | 7400 | 6145 | +20.4% |
| 240 | 10 | 0.05 | 7734 | 6651 | +16.3% |
| 240 | 15 | 0.06 | 8441 | 7719 | +9.3% |
| 240 | 30 | 0.10 | 10560 | 10560 | +0.0% |

Rule met: no. Largest extra cost +72.5%.

**Finding.** The threshold is not robust. If a false flag costs INR 30 instead of
15, keeping 0.10 costs 20 percent more than tuning again, and the gap reaches 73
percent when missed cancellations are also cheaper. The costs should be confirmed
with the operations team before the threshold is trusted.

**Limitations.** One row is negative because the threshold is tuned on training
orders and happens to do slightly worse on this test set.

## 4. Choosing which policy to quote

**Question.** In two of the three wrong answers the right policy was retrieved in
the top 3 but not placed first. Would another ordering help?

**Decision rule.** Recommend the ordering with the most correct first documents on the development questions; keep the current one on a tie.

| ordering | development (10) | golden (16) |
| --- | ---: | ---: |
| cross-encoder order (served) | 9 | 13 |
| hybrid order | 6 | 13 |
| both, fused | 6 | 13 |

Chosen on development questions: cross-encoder order (served).

**Finding.** No. The served order is best on the development questions, and all
three get 13 of 16 golden questions right, though not always the same 13. Blending
the two rankings is not an improvement.

**Limitations.** Ten development questions are few. The remaining errors come from
wording, such as "delivery partner" against "rider", so the next step is better
policy wording or a synonym list tested on new questions.
