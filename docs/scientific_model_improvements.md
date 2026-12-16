# Scientific model improvements

These go beyond the assignment. None of them changes a served model, threshold or
setting. Choices use training or development data. The test set and golden
questions only report. The rules for experiments 2 to 7 were written before their
results were seen. Experiment 1 follows the Part E fairness finding, so its main
result was already known when its rule was written. For experiment 8 the coefficients
were known, but no performance figure was.

Scripts: `scripts/research_experiments.py` for experiments 1 to 6 and 8, and
`scripts/research_generation.py` for experiment 7. Values:
`experiments/betterment_experiments.csv`.

| # | Question | Result |
| ---: | --- | --- |
| 1 | Does the cancellation model need `city`? | No; fairness improves, test cost rises 1.5 percent |
| 2 | How wide should a delivery window be? | It depends on distance; one width hides poor groups |
| 3 | What if the business costs are wrong? | The 0.10 threshold is not robust |
| 4 | Would another ordering pick better policies? | No |
| 5 | Does the cancellation probability need calibrating? | No practical gain |
| 6 | Do the windows hold on a separate calibration set? | Yes, within 1.3 points of nominal |
| 7 | Should a small language model write the answers? | No; it is slower and invents facts |
| 8 | Do abnormal baskets distort the cancellation model? | Yes, but leaving them out is not enough on its own |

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

**Decision rule.** Recommend the ordering with the most correct first documents on the development questions. Keep the current one on a tie.

| ordering | development (10) | golden (16) |
| --- | ---: | ---: |
| cross-encoder order (served) | 9 | 13 |
| hybrid order | 6 | 13 |
| both, fused | 6 | 13 |

Chosen on development questions: cross-encoder order (served).

**Finding.** No. The served order is best on the development questions, and all
three get 13 of 16 golden questions right, though not always the same 13. Blending
the two rankings is not an improvement.

**Limitations.** Ten development questions are few. At least one remaining
error comes from wording, "delivery partner" against "rider", so the next step is better
policy wording or a synonym list tested on new questions.

## 5. Calibrating the cancellation probability

**Question.** The threshold is compared with a probability, so a predicted 10 percent
should mean about 10 percent. Does it, and does calibration help?

**Method.** Sigmoid and isotonic calibration are fitted with inner folds, inside each
outer training fold, so no order is scored by a model that saw it. A class-weighted
model is included as a contrast, because weighting is known to distort probabilities.
The calibration gap is the mean difference between observed and predicted rates over
ten equal-sized groups.

**Decision rule.** Recommend a calibrated variant only if it lowers both Brier score and log loss on out-of-fold training predictions and does not raise out-of-fold cost at its own tuned threshold.

| measure | served | served, sigmoid | served, isotonic | class-weighted | class-weighted, sigmoid |
| --- | ---: | ---: | ---: | ---: | ---: |
| training Brier score | 0.0550 | 0.0549 | 0.0551 | 0.1838 | 0.0553 |
| training log loss | 0.2066 | 0.2064 | 0.2135 | 0.5518 | 0.2077 |
| training calibration gap | 0.0062 | 0.0053 | 0.0056 | 0.3196 | 0.0050 |
| training PR-AUC | 0.2524 | 0.2521 | 0.2477 | 0.2409 | 0.2418 |
| tuned threshold | 0.10 | 0.10 | 0.10 | 0.61 | 0.10 |
| training cost per 1,000 | 5676.73 | 5673.60 | 5664.19 | 5678.30 | 5678.30 |
| test Brier score | 0.0519 | 0.0521 | 0.0521 | 0.1789 | 0.0521 |
| test log loss | 0.1955 | 0.1960 | 0.1965 | 0.5385 | 0.1957 |
| test calibration gap | 0.0115 | 0.0132 | 0.0099 | 0.3189 | 0.0109 |
| test PR-AUC | 0.3387 | 0.3371 | 0.3347 | 0.3393 | 0.3389 |
| test mean prediction | 0.0670 | 0.0668 | 0.0669 | 0.3845 | 0.0664 |
| test cost, tuned threshold | 5280.10 | 5280.10 | 5411.79 | 5342.81 | 5292.64 |
| test cost, threshold 0.10 | 5280.10 | 5280.10 | 5411.79 | 13162.63 | 5292.64 |

Rule met by: served, sigmoid. The 95 percent bootstrap interval for its change in test
Brier score is -0.000074 to +0.000423.

**Finding.** Sigmoid calibration passes the rule, but only in the fourth decimal place.
On the test set it is slightly worse and the interval includes zero. The rule should
have asked for a minimum improvement. The served model is already well calibrated, as
expected from logistic regression without class weights, so calibration is not
recommended.

The contrast is the useful part. Class weights leave PR-AUC almost unchanged but raise
the average prediction from about 7 percent to 38 percent, so a 0.10 threshold would
cost INR 13,163 per 1,000 orders. Any model trained with class weights needs its own
threshold or calibration.

**Limitations.** The test set has only 157 cancellations, so small differences in
calibration cannot be measured reliably.

## 6. Windows from a separate calibration set

**Question.** Experiment 2 took its errors from cross-validation and then used a model
refitted on all training orders. Do the windows hold under strict split conformal
prediction, where the model has never seen the calibration orders?

**Method.** The Lasso pipeline is fitted on 7,176 training orders, including its
restaurant counts. The other 2,392 training orders set the window width, and the 2,392
test orders measure coverage.

**Decision rule.** Call the windows valid if test coverage is within 2 points of nominal at 80, 90 and 95 percent.

| nominal | single window | coverage | band windows, mean | coverage |
| ---: | ---: | ---: | ---: | ---: |
| 80% | +/- 5.54 min | 0.8110 | +/- 5.67 min | 0.8123 |
| 90% | +/- 7.20 min | 0.8997 | +/- 7.28 min | 0.9022 |
| 95% | +/- 8.96 min | 0.9494 | +/- 8.86 min | 0.9482 |

Rule met: yes. Over 20 random splits the 90 percent window covers 0.9027 on average
(0.8930 to 0.9122).

**Finding.** The windows are valid, and the 90 percent width is close to the one in
experiment 2. Windows per distance band cost almost no extra width on
average and, as experiment 2 shows, cover orders with no distance much better.

**Limitations.** The guarantee assumes new orders resemble the calibration orders. It
would fail in the monsoon scenario, where distance and weather both shift. The served
API still returns a single estimate.

## 7. Should a small language model write the answers?

**Question.** The assistant quotes the top policy word for word. Would a local model,
Qwen 2.5 0.5B Instruct, give better answers from the same three retrieved policies?

**Method.** Both systems share the same guards, retrieval and prompt file
(`prompts/rag_answer.txt`). The model uses greedy decoding on CPU. Citation and
correctness are measured separately:

- **Right policy:** the first policy cited is the expected one.
- **Correct answer:** the text states the fact that settles the question, such as
  "Tuesday" or "5 to 7 working days", and does not open with "yes" when the answer is
  no. The facts are listed in the script.

**Decision rule.** Recommend generation only if, on the development questions, it cites the right policy at least as often as quoting, refuses more of the unanswerable questions, and states no number that is absent from its context.

Questions with an answer in the policies:

| measure | development (10), quoted | development, generated | golden (16), quoted | golden, generated |
| --- | ---: | ---: | ---: | ---: |
| right policy | 9 | 4 | 13 | 6 |
| correct answer | 9 | 2 | 13 | 8 |
| both | 9 | 1 | 13 | 2 |
| refused | 0 | 1 | 0 | 3 |
| invented a number | 0 | 0 | 0 | 0 |
| median seconds | 0.19 | 15.08 | 0.21 | 10.48 |

Questions with no answer in the policies:

| measure | development (6), quoted | development, generated | out of scope (8), quoted | out of scope, generated |
| --- | ---: | ---: | ---: | ---: |
| refused | 2 | 2 | 5 | 8 |
| invented a number | 0 | 2 | 0 | 0 |

Rule met: no. Seconds depend on the machine.

**Finding.** Quoting stays. For quoting, citation and correctness always agree, because
the answer is the cited policy. For the model they come apart: only 2 of its 16 golden
answers are correct and cite the right policy.

- **Correct without a citation.** "Tuesday" is right, but a customer or an agent cannot
  check it.
- **Right citation, no answer.** Five golden or development answers are only a policy
  id, such as "[ZPOL-QL-02]".
- **Right citation, wrong answer.** Asked "Can I pay cash for a 4,500 rupee party
  order?", the model replies "Yes" and then cites the policy that says cash is not
  available above INR 3,000.
- **Invented fact.** Asked about the commission charged to restaurants, which no policy
  covers, it replies that the rate is 10%.

Generation does better in two respects. It correctly answered the question about
cancelling after cooking had started, where quoting picks the wrong policy. It also
declined all three out-of-scope questions
that passed the similarity threshold, where quoting returned an unrelated policy. A
larger model, or a small one used only to decide whether to answer, is worth testing
on new questions.

**Limitations.** The correctness check looks for one key fact. It does not catch invented
steps around that fact, which also occur, and it is not a human rating. It was added
after the first run, when reading the answers showed that citations alone were
misleading, so it is reported but is not part of the rule. The first count of invented
numbers included list numbering. Correcting it did not change the decision. One 0.5B model and one prompt
were tested.

## 8. Training without the abnormal baskets

**Question.** The served model gives order value a negative coefficient, so for the same
number of items a more expensive order looks safer. The generator does the opposite. Is this caused by the
abnormal baskets that were injected for Part C, and does leaving them out help?

**Method.** Training orders above the Part C z-score limit (mean plus three standard
deviations) are removed before fitting. The limit is calculated from the fitted rows
only. All orders are still scored. The example is a cash order for three items over
8 km, with only its value changed.

**Decision rule.** Recommend training without the abnormal baskets only if mean PR-AUC over 25 folds rises and out-of-fold cost at its own tuned threshold falls.

| measure | served | without abnormal baskets |
| --- | ---: | ---: |
| mean PR-AUC, 25 folds | 0.2608 | 0.2211 |
| tuned threshold | 0.10 | 0.13 |
| training cost per 1,000 | 5676.73 | 5519.96 |
| log-odds per INR 1,000 of order value | -0.2761 | +1.3242 |
| log-odds per item | +0.2246 | -0.0161 |
| risk, example order at INR 300 | 0.4385 | 0.2560 |
| risk, example order at INR 1,500 | 0.3592 | 0.6277 |
| test PR-AUC | 0.3387 | 0.2437 |
| test recall | 0.5987 | 0.5223 |
| test cost per 1,000 | 5280.10 | 5436.87 |

Rule met: no. PR-AUC is lower in all 25 folds.

**Cause.** The refit supports this explanation. Only 94 of 9,568 training orders are abnormal, but their values are
far above all others and 3.2 percent of them were cancelled, against 6.6 percent of the
rest. They pull the slope down. Without them it is +1.32 per INR 1,000, close to the 1.2
used by the generator, and the item count no longer matters. In the served model the item
count acts as a stand-in for value, because ordinary orders with more items also cost
more. That is why the served ranking still works.

**Why the score still fell.** This table was added after the result was seen and is not
part of the rule.

| measure | served | without abnormal baskets |
| --- | ---: | ---: |
| training PR-AUC, normal orders only | 0.2575 | 0.2815 |
| test PR-AUC, normal orders only | 0.3425 | 0.3593 |
| test cost per 1,000, normal orders only | 5319.10 | 5338.12 |
| mean risk given to abnormal test baskets | 0.0591 | 1.0000 |

On normal orders the new model ranks better. It fails on the abnormal ones: it extends
the slope to INR 14,000 and above and calls every such basket a certain cancellation.
Only one of the 26 in the test set was cancelled, so they fill the top of the ranking
with false flags.

**Outcome.** The served model is unchanged. A better design would send abnormal baskets
to review with the Part C rule and score the rest with a model trained on normal orders.
That combination has not been built or tested as a whole. On normal orders the test cost
is almost the same for both models, so the main gain would be explanations that point in
the right direction.

**Limitations.** The injected baskets were added after cancellations were drawn, which
real large orders would not be. The finding is about how a few extreme values can
reverse a linear coefficient, not about how large orders behave.
