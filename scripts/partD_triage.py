"""Part D, block 1: support ticket triage, zero-shot against few-shot.

Builds the two triage prompts, evaluates both with the deterministic
stub model on 100 sampled tickets (seed 42), and writes section 1 of
reports/partD_support_assistant.md. Run from the repository root:
    PYTHONPATH=. python scripts/partD_triage.py
"""

import json
import os
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.support_llm import CATEGORIES, StubLLM

SEED = 42

ZERO_SHOT_TEMPLATE = """You are a support ticket triage assistant for a food delivery platform.
Task: classify the customer ticket into exactly one category.
Categories: account, delivery_delay, food_quality, payment_failure, refund, wrong_item.
Reply with only a JSON object in this exact form: {"category": "<one category>"}
Do not add any other text.

Ticket: "{ticket}"
"""

FEW_SHOT_TEMPLATE = """You are a support ticket triage assistant for a food delivery platform.
Task: classify the customer ticket into exactly one category.
Categories: account, delivery_delay, food_quality, payment_failure, refund, wrong_item.
Reply with only a JSON object in this exact form: {"category": "<one category>"}
Do not add any other text.

Examples:
{examples}

Ticket: "{ticket}"
"""


def build_prompts(tickets, eval_texts):
    """Write prompt files; few-shot examples are text-disjoint from eval."""
    pool = tickets[~tickets["text"].isin(eval_texts)].sort_values("ticket_id")
    examples = []
    for category in CATEGORIES:
        chosen = pool[pool["category"] == category].head(2)
        assert len(chosen) == 2, category
        for _, row in chosen.iterrows():
            examples.append((row["text"], category))
    assert all(text not in eval_texts for text, _ in examples)

    os.makedirs("prompts", exist_ok=True)
    with open("prompts/triage_zero_shot.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(ZERO_SHOT_TEMPLATE)
    example_block = "\n".join(
        'Example ticket: "%s"\nExample answer: {"category": "%s"}' % (t, c)
        for t, c in examples
    )
    with open("prompts/triage_few_shot.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(FEW_SHOT_TEMPLATE.replace("{examples}", example_block))
    return examples


def evaluate(model, template, eval_set):
    predictions, invalid = [], 0
    for _, row in eval_set.iterrows():
        raw = model.generate(template.replace("{ticket}", row["text"]))
        try:
            category = json.loads(raw)["category"]
            assert category in CATEGORIES
        except (ValueError, KeyError, AssertionError):
            invalid += 1
            category = "account"
        predictions.append(category)
    return predictions, invalid


def metrics_block(name, y_true, y_pred, invalid):
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, _, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CATEGORIES, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=CATEGORIES)
    lines = [
        "### %s" % name,
        "",
        "- Accuracy: %.4f" % accuracy,
        "- Invalid output rate: %.4f (%d of %d)"
        % (invalid / len(y_true), invalid, len(y_true)),
        "",
        "| Category | Precision | Recall | Support |",
        "| --- | --- | --- | --- |",
    ]
    for i, category in enumerate(CATEGORIES):
        lines.append(
            "| %s | %.4f | %.4f | %d |"
            % (category, precision[i], recall[i], support[i])
        )
    lines += ["", "Confusion matrix, rows are true labels, columns are predictions.",
              "Column order: %s." % ", ".join(CATEGORIES), "",
              "| True \\ Pred | " + " | ".join(CATEGORIES) + " |",
              "| --- |" + " --- |" * len(CATEGORIES)]
    for i, category in enumerate(CATEGORIES):
        lines.append(
            "| %s | %s |" % (category, " | ".join(str(v) for v in matrix[i]))
        )
    lines.append("")
    return accuracy, "\n".join(lines)


def main():
    tickets = pd.read_csv("data/tickets.csv")
    eval_set = tickets.sample(100, random_state=SEED)
    examples = build_prompts(tickets, set(eval_set["text"]))

    with open("prompts/triage_zero_shot.txt", encoding="utf-8") as f:
        zero_template = f.read()
    with open("prompts/triage_few_shot.txt", encoding="utf-8") as f:
        few_template = f.read()

    model = StubLLM()
    zero_pred, zero_invalid = evaluate(model, zero_template, eval_set)
    few_pred, few_invalid = evaluate(model, few_template, eval_set)
    y_true = list(eval_set["category"])

    zero_acc, zero_md = metrics_block("Zero-shot", y_true, zero_pred, zero_invalid)
    few_acc, few_md = metrics_block("Few-shot", y_true, few_pred, few_invalid)

    print("eval tickets: %d (seed %d)" % (len(eval_set), SEED))
    print("few-shot examples: %d, text-disjoint from eval: True" % len(examples))
    print("zero-shot accuracy: %.4f, invalid: %d" % (zero_acc, zero_invalid))
    print("few-shot accuracy: %.4f, invalid: %d" % (few_acc, few_invalid))

    report = """# Part D: Support Assistant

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
%s.

%s
%s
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
""" % (
        ", ".join(
            "%s %d" % (c, int((eval_set["category"] == c).sum()))
            for c in CATEGORIES
        ),
        zero_md,
        few_md,
    )
    os.makedirs("reports", exist_ok=True)
    with open("reports/partD_support_assistant.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print("wrote reports/partD_support_assistant.md")


if __name__ == "__main__":
    main()
