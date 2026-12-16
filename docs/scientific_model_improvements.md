# Scientific Model Improvements

This document describes eight experiments that go beyond the assignment. None of them changes a
deployed model, threshold or setting. All decisions were based on training or development data. The
test set and the golden questions were used only to report results.

The decision rules for experiments 2 to 7 were written before their results were known. Experiment 1
follows the fairness analysis in Part E, so its main result was already known when its rule was
written. For experiment 8, the model coefficients were known but no performance result was.

Experiments 1 to 6 and 8 are implemented in `scripts/research_experiments.py`, and experiment 7 is
implemented in `scripts/research_generation.py`. The measured values are stored in
`experiments/betterment_experiments.csv`. In the tables, "served" refers to the model or setting that
the API uses.

| # | Question | Result |
| ---: | --- | --- |
| 1 | Does the cancellation model need `city`? | No. Fairness improves, and the test cost increases by 1.5 percent |
| 2 | How wide should a delivery window be? | It depends on distance. A single width is unsuitable for some groups |
| 3 | How sensitive is the threshold to the business costs? | The threshold of 0.10 is not robust |
| 4 | Would a different ranking select better policies? | Possibly. The cross-encoder was better on the development questions and equal on the golden questions |
| 5 | Does the cancellation probability require calibration? | No practical benefit |
| 6 | Are the windows valid on a separate calibration set? | Yes, within 1.3 percentage points of the nominal level |
| 7 | Should a small language model generate the answers? | No. It is slower and invents information |
| 8 | Do abnormal baskets distort the cancellation model? | Yes, but excluding them does not resolve the problem |

## 1. Removing city from the cancellation model

**Question.** The current model flags orders from Mumbai more often than orders from Delhi. Does the
model need `city` as an input?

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

The 95 percent bootstrap intervals on the test set, based on 2,000 resamples, are as follows:

- selection ratio, with city (served): 0.5192 to 0.8260
- selection ratio, without city: 0.6434 to 0.9227
- cost change per 1,000: -75.4076 to 244.7220
- PR-AUC change over folds: mean -0.0004, better in 9 of 25 folds

The model without `city` met the decision rule. The deployed model was not changed.

**Benefits.** The selection ratio increases from 0.638 to 0.889 on the training orders and from 0.696
to 0.921 on the test orders. Recall does not change. The mean PR-AUC changes by only -0.0004, so the
quality of the ranking is effectively the same.

**Cost.** On the test set, the model raises 13 more false alarms, which increases the cost by INR 82
per 1,000 orders (1.5 percent). On the training orders, the cost decreases by INR 77. The confidence
interval for the change on the test set includes zero, so the direction of the effect is uncertain.

**Limitations.** In the data generator, city has no effect on cancellation. A small cost was therefore
expected. Real cities may differ, and the trade-off would have to be measured again. The confidence
interval for the new selection ratio includes values below 0.80. In addition, resampling tends to
reduce a ratio between the lowest and highest values, because random variation increases the differences
between the five cities.

**Outcome.** The change is recommended for a future version. The deployed model still uses `city`.

## 2. Delivery windows instead of single estimates

**Question.** The API returns a single delivery time. How wide must a time window be to contain the
actual delivery time for 90 percent of orders?

**Decision rule.** Prefer the band-specific interval if its worst band covers closer to 90 percent than the single-width interval does.

| distance | test orders | single window | coverage | own window | coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 950 | +/- 7.3 min | 0.9547 | +/- 6.1 min | 0.9158 |
| medium | 1021 | +/- 7.3 min | 0.9226 | +/- 7.1 min | 0.9089 |
| long | 330 | +/- 7.3 min | 0.8303 | +/- 8.4 min | 0.8697 |
| missing | 91 | +/- 7.3 min | 0.4396 | +/- 17.9 min | 0.9011 |
| all | 2392 | | 0.9043 | | 0.9059 |

The band-specific windows met the decision rule. The largest deviation from 90 percent is 0.4604 for
the single window and 0.0303 for the band-specific windows.

**Finding.** A single window of 7.3 minutes has the correct coverage overall, but this result is
misleading. The window is wider than necessary for short trips and covers only 44 percent of the orders
without a recorded distance. With a separate window for each distance band, the coverage of every group
is between 87 and 92 percent.

**Limitations.** The coverage for long trips remains slightly below 90 percent. The windows are
symmetric, although late deliveries affect customers more than early deliveries.

## 3. Sensitivity to the business costs

**Question.** The threshold of 0.10 assumes a cost of INR 120 for a missed cancellation and INR 15 for
a false alarm. How strongly does the result depend on these assumptions?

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

The threshold did not meet the criterion for robustness. The largest additional cost is 72.5 percent.

**Finding.** The threshold is not robust. If a false alarm costs INR 30 instead of INR 15, retaining the
threshold of 0.10 costs 20 percent more than selecting a new threshold. The difference reaches 73
percent when a missed cancellation also costs less. The operations team should therefore confirm the
costs before the threshold is used in practice.

**Limitations.** One value in the table is negative. The new threshold was selected on training orders,
and for this cost pair it performs slightly worse on the test set.

## 4. Selecting the policy to quote

**Question.** The assistant quotes only the policy that is ranked first. In some incorrect answers, the
expected policy was retrieved but was not ranked first. Would a different ranking improve the result?

**Decision rule.** Recommend the ordering with the most correct first documents on the development questions. Keep the current one on a tie.

| ordering | development (10) | golden (16) |
| --- | ---: | ---: |
| dense order (served) | 7 | 13 |
| cross-encoder order | 9 | 13 |
| hybrid order | 6 | 12 |
| hybrid and cross-encoder, fused | 6 | 12 |

The cross-encoder ranking achieved the best result on the development questions.

**Finding.** According to the decision rule, the cross-encoder ranking is recommended. It was not adopted. The
assignment requires the method with the best result in the retrieval comparison, and dense retrieval has the
highest MRR on the golden questions. Both methods answer 13 of the 16 golden questions correctly, although not the
same 13. The fused ranking does not provide an improvement.

This experiment was repeated on 16 December 2026 after the BM25 tokenizer had been corrected. In the earlier
version, the assistant used the cross-encoder ranking, and all three rankings answered 13 golden questions
correctly.

**Limitations.** Ten development questions are a small sample, so a difference of two questions is not reliable. At least one of the remaining errors
results from different vocabulary: the question uses "delivery partner" and the policy uses "rider". A
suitable next step would be to improve the wording of the policies or to add a list of synonyms, and to
test the change on new questions.

## 5. Calibration of the cancellation probability

**Question.** The threshold is compared with a predicted probability. If the model predicts 10 percent,
about 10 percent of such orders should be canceled. Does the model have this property, and does
calibration improve it?

**Method.** Sigmoid and isotonic calibration were fitted with inner folds within each outer training
fold. No order was therefore scored by a model that had been fitted on it. A model with class weights was
included for comparison, because class weighting is known to distort probabilities. The calibration gap
is the mean difference between the observed and predicted rates in ten groups of equal size.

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

Only sigmoid calibration of the served model met the decision rule. The 95 percent bootstrap interval for
its change in the test Brier score is -0.000074 to +0.000423.

**Finding.** Sigmoid calibration met the rule, but the improvement appears only in the fourth decimal
place. On the test set, the result is slightly worse, and the confidence interval includes zero. The rule
should have required a minimum improvement. The current model is already well calibrated, which is
expected for logistic regression without class weights. Calibration is therefore not recommended.

The comparison with the weighted model provides a more useful result. Class weights leave PR-AUC almost
unchanged but increase the average predicted probability from about 7 percent to 38 percent. With this
model, a threshold of 0.10 would cost INR 13,163 per 1,000 orders. A model trained with class weights
therefore requires its own threshold or a calibration step.

**Limitations.** The test set contains only 157 cancellations, so small differences in calibration cannot
be measured reliably.

## 6. Validation of the windows on a separate calibration set

**Question.** Experiment 2 calculated the errors by cross-validation and then used a model that was
refitted on all training orders. Are the windows also valid with strict split conformal prediction, in
which the calibration orders are not used to fit the model?

**Method.** The Lasso pipeline, including its restaurant frequencies, was fitted on 7,176 training orders.
The remaining 2,392 training orders determined the width of the windows. Coverage was measured on the
2,392 test orders.

**Decision rule.** Call the windows valid if test coverage is within 2 points of nominal at 80, 90 and 95 percent.

| nominal | single window | coverage | band windows, mean | coverage |
| ---: | ---: | ---: | ---: | ---: |
| 80% | +/- 5.54 min | 0.8110 | +/- 5.67 min | 0.8123 |
| 90% | +/- 7.20 min | 0.8997 | +/- 7.28 min | 0.9022 |
| 95% | +/- 8.96 min | 0.9494 | +/- 8.86 min | 0.9482 |

The windows met the decision rule. Over 20 random splits, the 90 percent window covers a proportion of
0.9027 on average (0.8930 to 0.9122).

**Finding.** The windows are valid, and the width of the 90 percent window is similar to the result of
experiment 2. Separate windows for each distance band have almost the same average width. As experiment 2
shows, they provide much better coverage for orders without a recorded distance.

**Limitations.** The coverage guarantee assumes that new orders are similar to the calibration orders. It
would not apply to the monsoon scenario, in which both distance and weather change. The API still returns a
single estimate.

## 7. Generating answers with a small language model

**Question.** The assistant quotes the exact text of the highest-ranked policy. Would a local language
model, Qwen 2.5 0.5B Instruct, provide better answers from the same three retrieved policies?

**Method.** Both systems use the same guardrails, the same retrieval method and the same prompt file
(`prompts/rag_answer.txt`). The model uses greedy decoding on a CPU. The citation and the correctness of
the answer are measured separately:

- **Right policy:** The first cited policy is the expected policy.
- **Correct answer:** The text states the fact that answers the question, such as "Tuesday" or "5 to 7
  working days", and does not begin with "yes" when the answer is no. The script lists these facts.

**Decision rule.** Recommend generation only if, on the development questions, it cites the right policy at least as often as quoting, refuses more of the unanswerable questions, and states no number that is absent from its context.

Results for questions that the policies can answer:

| measure | development (10), quoted | development, generated | golden (16), quoted | golden, generated |
| --- | ---: | ---: | ---: | ---: |
| right policy | 7 | 2 | 13 | 4 |
| correct answer | 7 | 2 | 13 | 6 |
| both | 7 | 0 | 13 | 1 |
| refused | 0 | 2 | 0 | 4 |
| invented a number | 0 | 0 | 0 | 0 |
| median seconds | 0.07 | 15.79 | 0.04 | 9.62 |

Results for questions that the policies cannot answer:

| measure | development (6), quoted | development, generated | out of scope (8), quoted | out of scope, generated |
| --- | ---: | ---: | ---: | ---: |
| refused | 2 | 2 | 5 | 8 |
| invented a number | 0 | 1 | 0 | 0 |

The generated answers did not meet the decision rule. The measured times depend on the computer. The
experiment was repeated on 16 December 2026 with the corrected retrieval. The earlier results also did not
meet the rule.

**Finding.** Quoting the policy remains the preferred method. When the assistant quotes a policy, the
citation and the answer are always consistent because the answer is the cited policy. For the language
model, this is not the case. Only 1 of its 16 golden answers is correct and also cites the expected policy.

- **Correct answer without a citation.** The answer "Tuesday" is correct, but neither a customer nor a
  support agent can verify it.
- **Correct citation without an answer.** Five answers to golden or development questions consist only of a
  policy identifier, such as "[ZPOL-QL-02]".
- **Incorrect answer.** For the question "I have two coupon codes, can both be applied to one order?", the
  model answers "Yes", although the policy permits only one code.
- **Invented information.** The model states that customer support works from 8 AM to 5 PM, although no policy
  contains this information.

The language model performs better in one respect. It refuses all three out-of-scope questions that passed the
similarity threshold, for which the assistant quotes an unrelated policy. Future work could test a larger model,
or use a small model only to decide whether a question can be answered.

**Limitations.** The check for correctness considers only one key fact. It does not detect invented
information about other details, which also occurs, and it does not replace a human evaluation. The check was
added after the first run, because reading the answers showed that the citation alone was misleading. It is
therefore reported but is not part of the decision rule. The first count of invented numbers incorrectly
included the numbering of lists. Correcting this error did not change the decision. Only one model with
0.5 billion parameters and one prompt were tested.

## 8. Training without the abnormal baskets

**Question.** In the current model, order value has a negative coefficient. For the same number of items, a
more expensive order therefore receives a lower predicted risk. The data generator specifies the opposite
relationship. Do the abnormal baskets that were injected for Part C cause this error, and does the model
improve when they are excluded?

**Method.** Training orders above the z-score limit from Part C (the mean plus three standard deviations) were
removed before fitting. The limit was calculated from the rows used for fitting. All orders were still scored.
The example in the table is a cash-on-delivery order of three items over a distance of 8 km. Only its order
value was changed.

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

The alternative model did not meet the decision rule. Its PR-AUC is lower in all 25 folds.

**Cause.** The results support the assumption that the abnormal baskets cause the negative coefficient. Only 94
of the 9,568 training orders are abnormal, but their values are far above those of all other orders. Only 3.2
percent of them were canceled, compared with 6.6 percent of the remaining orders, which reduces the
coefficient. Without the abnormal baskets, the coefficient is +1.32 per INR 1,000, which is close to the value
of 1.2 in the data generator. The number of items then has almost no effect. In the current model, the number of
items partly represents order value, because ordinary orders with more items also cost more. This explains why
the current model still ranks orders usefully.

**Reason for the lower PR-AUC.** The following table was added after the result was known and is not part of the
decision rule.

| measure | served | without abnormal baskets |
| --- | ---: | ---: |
| training PR-AUC, normal orders only | 0.2575 | 0.2815 |
| test PR-AUC, normal orders only | 0.3425 | 0.3593 |
| test cost per 1,000, normal orders only | 5319.10 | 5338.12 |
| mean risk given to abnormal test baskets | 0.0591 | 1.0000 |

For normal orders, the alternative model achieves a higher PR-AUC. However, it performs poorly on abnormal
orders. It extrapolates the positive coefficient to values of INR 14,000 and above and predicts a cancellation
for every such basket. Only one of the 26 abnormal baskets in the test set was canceled. The highest positions
in the ranking therefore consist mainly of false alarms.

**Outcome.** The deployed model was not changed. A better design would send abnormal baskets to a separate review
by using the rule from Part C, and would score the remaining orders with a model trained on normal orders. This
combination has not been implemented or tested. For normal orders, the test cost of the two models is almost the
same. The main advantage would therefore be coefficients that can be interpreted correctly.

**Limitations.** The abnormal baskets were added after the cancellations had been generated, which would not be
the case for real large orders. The experiment shows how a small number of extreme values can reverse the sign of
a linear coefficient. It does not describe how customers with large orders behave.
