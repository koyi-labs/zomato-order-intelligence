# Decision records and risk register

## Decision 1: choose the cancellation threshold by business cost

**Context.** Only 6.5% of orders are cancelled. A missed cancellation costs INR
120 and a false flag INR 15, so the default 0.5 cut-off does not reflect what
mistakes cost.

**Decision.** Sweep thresholds on out-of-fold training predictions and use the
cheapest, 0.10. The test set played no part in the choice.

**Consequence.** Test cost falls from INR 7,267.98 to INR 5,280.10 per 1,000
orders and recall rises from 0.08 to 0.60. Precision drops to 0.22, so the
action behind a flag has to be cheap and polite. If either cost changes, the
sweep must be run again.

## Decision 2: serve logistic regression, not the neural network

**Context.** An MLP was trained as a challenger on the same split.

**Decision.** Keep logistic regression. With each model at its own cheapest
threshold, the MLP cost INR 5,756.69 per 1,000 test orders against INR 5,280.10,
with PR-AUC 0.2677 against 0.3387.

**Consequence.** The served model is 3.5 KB, fast and easy to inspect. It cannot
learn interactions that are not supplied as features.

## Decision 3: answer support questions with policy text, not generated text

**Context.** A wrong refund promise is worse than a blunt answer. A local 0.5B
model was available and is used for ticket triage.

**Decision.** The assistant returns the top retrieved policy word for word with
its document id, and refuses when similarity is below 0.30.

**Consequence.** It cannot invent a policy. It can quote the wrong one: 13 of 16
golden questions cite the expected policy, and the other three answers read as
confident. It also cannot combine two policies.

## Decision 4: keep identifiers out of the prediction log

**Context.** Logs are copied widely and kept for a long time.

**Decision.** Log a random request id, the prediction, confidence, model version
and latency. Never log order, customer or restaurant ids, city, questions or
answers. `mlops/monitoring.py` rejects a record containing a forbidden key.

**Consequence.** A leaked log exposes no customer. Investigating one complaint
requires the calling system to keep its own link to the request id.

## Decision 5: start the API even when the support index is missing

**Context.** The Chroma store is not committed, so a new container has none.
Start-up previously failed, which took down the prediction endpoints as well.

**Decision.** Record the failure, keep serving predictions, and have
`/support/ask` return the standard refusal.

**Consequence.** One missing component no longer stops the others. `/health`
reports that the process is alive, not that the assistant is ready. The refusal
reason `knowledge index unavailable` shows that state.

## Decision 6: keep the served cancellation model for this release

**Context.** Removing `city` improves the selection ratio from 0.696 to 0.921 at a
test cost 1.5 percent higher (`docs/scientific_model_improvements.md`).

**Decision.** Record the result and keep the current model, so that every reported
figure refers to the model that is served.

**Consequence.** The fairness flag stays open in this release and is listed as a
known problem. People, not the model, decide on high-risk orders.

## Risk register

| Risk | Likelihood | Impact | Current control | Remaining action |
| --- | --- | --- | --- | --- |
| Assistant quotes a real but wrong policy | High (3 of 16) | High | Citation shown, similarity threshold | Better first-rank selection; more human raters, as one rater and the judge agreed on only 3 of 8 |
| City bias in cancellation flags | High (ratio 0.6959) | Medium | Reported per city, people decide in the top band | Drop `city` in a future version |
| Input data breaks upstream | Medium | High | Data-quality gate, KS and PSI checks | Run the drift check daily |
| Abnormal baskets distort the cancellation model | High (measured) | Medium | Disclosed in the model card, people decide in the top band | Send abnormal baskets to review and train on the rest (experiment 8) |
| Costs behind the threshold are wrong | Medium | High | Costs stated, sweep is repeatable | Confirm costs with operations; experiment 3 shows up to 73% extra cost |
| Prompt injection reworded past the filter | Medium (2 of 10 missed) | Low | Two-level input guard, answers limited to policy text | Extend the test set with new rewordings |
| Tampered model file runs code on load | Low | High | SHA-256 recorded for each artefact | Check the hash before loading |
| Personal data reaches a log | Low | High | Forbidden-key check on every write | Keep the check in the release tests |
| Synthetic results presented as real | Medium | Medium | Stated in the README and both model cards | Validate on real data before any real use |
