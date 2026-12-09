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
