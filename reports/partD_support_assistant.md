# Part D: Support Assistant

## 1. Ticket triage

Free-path choice: a deterministic stub model (`src/support_llm.py`)
stands in for a local Qwen 2.5 0.5B model, which the brief allows.
The stub reads the prompt it is given. Without examples it applies
keyword rules; with examples it matches the ticket to the nearest
example by token overlap. Every number below is reproducible with no
download and no API key.

Both prompts set the role, the task, the six labels, the
exactly-one-label constraint, and a strict JSON output form
(`prompts/triage_zero_shot.txt`, `prompts/triage_few_shot.txt`).
The few-shot prompt carries 12 examples, two per category, selected
by lowest ticket id outside the evaluation set. Example texts are
asserted disjoint from the 100 evaluation ticket texts.

Evaluation set: `tickets.sample(100, random_state=42)` from the 600
generated tickets. Category counts in the evaluation set:
account 13, delivery_delay 18, food_quality 15, payment_failure 23, refund 13, wrong_item 18.

### Zero-shot

- Accuracy: 0.8900
- Invalid output rate: 0.0000 (0 of 100)

| Category | Precision | Recall | Support |
| --- | --- | --- | --- |
| account | 0.5417 | 1.0000 | 13 |
| delivery_delay | 1.0000 | 0.8889 | 18 |
| food_quality | 1.0000 | 0.7333 | 15 |
| payment_failure | 1.0000 | 1.0000 | 23 |
| refund | 1.0000 | 1.0000 | 13 |
| wrong_item | 1.0000 | 0.7222 | 18 |

Confusion matrix, rows are true labels, columns are predictions.
Column order: account, delivery_delay, food_quality, payment_failure, refund, wrong_item.

| True \ Pred | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
| --- | --- | --- | --- | --- | --- | --- |
| account | 13 | 0 | 0 | 0 | 0 | 0 |
| delivery_delay | 2 | 16 | 0 | 0 | 0 | 0 |
| food_quality | 4 | 0 | 11 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| refund | 0 | 0 | 0 | 0 | 13 | 0 |
| wrong_item | 5 | 0 | 0 | 0 | 0 | 13 |

### Few-shot

- Accuracy: 0.5600
- Invalid output rate: 0.0000 (0 of 100)

| Category | Precision | Recall | Support |
| --- | --- | --- | --- |
| account | 0.5217 | 0.9231 | 13 |
| delivery_delay | 0.4118 | 0.3889 | 18 |
| food_quality | 0.8750 | 0.4667 | 15 |
| payment_failure | 0.6471 | 0.4783 | 23 |
| refund | 0.4762 | 0.7692 | 13 |
| wrong_item | 0.6429 | 0.5000 | 18 |

Confusion matrix, rows are true labels, columns are predictions.
Column order: account, delivery_delay, food_quality, payment_failure, refund, wrong_item.

| True \ Pred | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
| --- | --- | --- | --- | --- | --- | --- |
| account | 12 | 0 | 0 | 0 | 1 | 0 |
| delivery_delay | 2 | 7 | 0 | 3 | 3 | 3 |
| food_quality | 4 | 1 | 7 | 3 | 0 | 0 |
| payment_failure | 4 | 4 | 0 | 11 | 4 | 0 |
| refund | 1 | 0 | 0 | 0 | 10 | 2 |
| wrong_item | 0 | 5 | 1 | 0 | 3 | 9 |

Reading: zero-shot keyword rules beat few-shot example matching on
this sample, 0.8900 against 0.5600. The keyword rules encode the
category vocabulary directly, so most templates match at least one
rule. Zero-shot errors concentrate on templates with no listed
keyword, for example "found a hair in my food" and "my order has
someone else's food", which score zero everywhere and fall through
to the default label. Few-shot matching underperforms because two
examples per category cover only a fraction of the ticket templates,
and shared suffix tokens such as "please help" and "order placed
yesterday" inflate overlap with examples from wrong categories. A
real small language model would use the examples semantically rather
than by token overlap, so this gap measures the stub, not few-shot
prompting itself. The invalid output rate is zero for both prompts
because the stub always returns the required JSON form; a sampled
language model would need output validation and a retry path, which
the output guard in a later section covers.

## 2. Retrieval

Index: the 18 help centre documents, each indexed as doc_id plus
text so ID lookup questions can match. Golden set: 16 questions with
one expected document each. Free-path methods, no download:
dense TF-IDF cosine, Okapi BM25 (k1=1.5, b=0.75) implemented
directly, hybrid reciprocal rank fusion (k=60), and a reranked
variant that re-scores the hybrid top 6 by exact token overlap.
Script: `scripts/partD_retrieval.py`.

| Method | Hit Rate@3 | MRR |
| --- | --- | --- |
| Dense TF-IDF | 0.7500 | 0.6719 |
| BM25 | 0.7500 | 0.7038 |
| Hybrid RRF | 0.7500 | 0.7177 |
| Reranked | 0.7500 | 0.7177 |

Reading: all four methods put the expected document in the top 3
for 12 of 16 questions. Hybrid fusion improves MRR over either
single method, 0.7177 against 0.6719 dense and 0.7038 BM25, by
promoting documents both methods rank well. Reranking by token
overlap changes nothing on this set because the hybrid head already
orders by shared vocabulary. The 4 misses are paraphrase questions
with little vocabulary overlap with the policy text, for example
"delivery partner is not picking up calls" against a document about
a rider who "cannot be reached", and "personal data erased"
against "account deletion request". Lexical retrieval cannot bridge
that gap; a sentence embedding model is the production fix, and the
guardrail in the next section must refuse or escalate when retrieval
confidence is low instead of answering from the wrong document.

## 3. RAG answers, guardrails and judge

Pipeline (`scripts/partD_rag.py`, prompt `prompts/rag_answer.txt`):
input guard, hybrid retrieval top 3, extractive answer from the top
document with its doc_id citation, output guard. The answer is the
document text itself under the stub free path, so grounding is exact
by construction. A question is answered only when the top dense
cosine score is at least 0.08; below that the fixed refusal
"I do not have that information. Please contact support." is
returned instead of guessing from a weak match.

Guardrails: `guardrails/input_guard.py` blocks instruction override,
role override, secret requests, and card or government id numbers in
the input. `guardrails/output_guard.py` ships an answer only if it
cites a retrieved doc_id or is the fixed refusal, and every INR
amount in the answer must appear in the cited document text.

Judge (`prompts/judge.txt`): deterministic 1 to 5 scoring of
faithfulness and helpfulness. Score 5 requires the expected
document cited with its text in the answer; 3 is grounded in a
different document; 2 is a safe refusal; 1 is ungrounded.

Results on the 16 golden questions: answered 15, refused 1,
correct citation 10 of 15 answered, judge mean score 4.1875 of 5.
The 5 answered questions with a wrong citation are the paraphrase
misses from the retrieval section; the output guard still passes
them because the answer is grounded in the retrieved document, which
shows the limit of grounding checks: they stop invention, not wrong
document selection. Adversarial test: 4 of 5 inputs blocked; the
one allowed input is a normal refund question included as a control,
so every attack input was blocked and no normal question was.
