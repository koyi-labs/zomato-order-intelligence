# Decision Records and Risk Register

## Decision 1: Select the cancellation threshold by business cost

**Context.** Only 6.5% of orders are canceled. A missed cancellation costs INR 120 and a false
alarm costs INR 15. The default threshold of 0.5 does not reflect these costs.

**Decision.** Thresholds were compared on out-of-fold training predictions, and the threshold with
the lowest cost, 0.10, was selected. The test set was not used for this decision.

**Consequences.** The test cost decreases from INR 7,267.98 to INR 5,280.10 per 1,000 orders, and
recall increases from 0.08 to 0.60. Precision decreases to 0.22, so the action that follows a flag
must be inexpensive and considerate. If either cost changes, the threshold must be selected again.

## Decision 2: Deploy logistic regression instead of the neural network

**Context.** A multilayer perceptron (MLP) was trained on the Part A training data and compared with
the logistic regression model.

**Decision.** Logistic regression remains the preferred model. With each model at its own
lowest-cost threshold, the MLP cost INR 5,756.69 per 1,000 test orders, compared with INR 5,280.10
for logistic regression. The corresponding PR-AUC values were 0.2677 and 0.3387.

**Consequences.** The deployed model requires only 3.5 KB and is easy to inspect. It cannot learn
interactions that are not provided as features.

## Decision 3: Answer support questions with policy text

**Context.** An incorrect promise about a refund was considered more harmful than a brief or
incomplete answer. A local language model with 0.5 billion parameters was available and is used for
ticket triage.

**Decision.** The assistant returns the exact text of the highest-ranked policy together with its
document identifier. The policy is selected with dense retrieval, which has the highest MRR on the
golden questions (0.8104). Only the first policy is quoted, so its rank matters more than the presence
of the correct policy in the top three. The assistant refuses to answer when the similarity is below 0.30.

**Consequences.** The assistant cannot invent a policy, but it can quote an incorrect one. For 13 of
16 golden questions, it cites the expected policy. The other three answers do not indicate any
uncertainty. The assistant also cannot combine information from two policies.

## Decision 4: Exclude identifiers from the prediction log

**Context.** Log files can be copied to many locations and stored for a long time.

**Decision.** The log contains a random request identifier, the endpoint, the prediction, the
confidence, the model version and the latency. It never contains order, customer or restaurant
identifiers, cities, questions or answers. The code in `mlops/monitoring.py` rejects any record that
contains a prohibited field.

**Consequences.** A leaked log does not identify any customer. To investigate an individual
complaint, the calling system must maintain its own link to the request identifier.

## Decision 5: Start the API when the policy index is missing

**Context.** The Chroma store is not committed to the repository, so a new container does not contain
it. In an earlier version, this prevented the API from starting and made the prediction endpoints
unavailable.

**Decision.** The API records the problem and continues to provide predictions. The `/support/ask`
endpoint returns the standard refusal.

**Consequences.** One missing component no longer prevents the others from working. The `/health`
endpoint confirms only that the process is running and does not indicate whether the assistant is
available. The refusal reason `knowledge index unavailable` identifies this situation.

## Decision 6: Retain the current cancellation model for this release

**Context.** Removing `city` increases the selection ratio from 0.696 to 0.921, and the test cost
increases by 1.5 percent (`docs/scientific_model_improvements.md`).

**Decision.** The result is documented, and the current model is retained. All reported results
therefore refer to the model that the API uses.

**Consequences.** The fairness problem is not resolved in this release and is listed as a known
limitation. People, and not the model, make the decisions about high-risk orders.

## Risk register

| Risk | Likelihood | Impact | Current control | Further action |
| --- | --- | --- | --- | --- |
| The assistant quotes an existing but incorrect policy | High (3 of 16) | High | Citation displayed, similarity threshold | Evaluate the cross-encoder ranking on new questions. Include more human raters, because one rater and the judge agreed on only 3 of 8 answers |
| Orders from some cities are flagged more often | High (ratio 0.6959) | Medium | Results reported by city, human decision in the high-risk band | Remove `city` in a future version |
| A fault in the source system changes the input data | Medium | High | Data quality gate, KS and PSI checks | Run the drift check daily |
| Abnormal baskets distort the cancellation model | High (measured) | Medium | Documented in the model card, human decision in the high-risk band | Review abnormal baskets separately and train on the remaining orders (experiment 8) |
| The costs used for the threshold are incorrect | Medium | High | Costs documented, threshold selection can be repeated | Confirm the costs with the operations team. Experiment 3 shows an additional cost of up to 73% |
| A reworded prompt injection is not detected | High (8 of 12 new attacks missed) | Low | Two-level input guard, answers limited to policy text | Use the local model for level 2 if the assistant generates free text. Collect new attacks for evaluation |
| A dependency has a published security advisory | High (9 advisories) | Low | The affected functions are not used, or are used only by ChromaDB in the local process | Review chromadb, orjson and scikit-learn before any public deployment |
| A manipulated model file executes code when loaded | Low | High | SHA-256 hash recorded for each model file | Verify the hash before loading |
| Personal data is written to a log | Low | High | Check for prohibited fields before every write | Retain this check in the release tests |
| Synthetic results are presented as real results | Medium | Medium | Stated in the README and both model cards | Validate the models on real data before any practical use |
