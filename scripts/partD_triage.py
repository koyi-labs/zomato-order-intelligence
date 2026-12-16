"""Part D task 1: prompt-engineered ticket triage, zero-shot against few-shot.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_triage.py

Writes prompts/triage_zero_shot.txt and prompts/triage_few_shot.txt, evaluates
both on the official sample `tickets.sample(100, random_state=42)`, and reports
accuracy, the invalid-output rate, per-class precision and recall and a 6 by 6
confusion matrix for each prompt.

Per the brief the few-shot prompt carries exactly SIX worked examples, one per
category, whose ticket text does not occur anywhere in the 100 evaluation
tickets. Disjointness is asserted by comparing text strings, not ticket ids,
because the 600 tickets are built from about 30 base complaints with different
endings, so a ticket outside the sample can carry the same text as one inside.

The model is Qwen 2.5 0.5B Instruct run locally on CPU with greedy decoding. If
it cannot be loaded, the deterministic stub is used instead and labelled as such
in the output and the report. The two are never presented as equivalent.
The option `--stub` runs the stub on purpose, for the comparison in the report.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.llm import load_backend  # noqa: E402
from src.support_llm import CATEGORIES  # noqa: E402
from src.triage import classify_ticket, select_few_shot_examples  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
SAMPLE_SIZE = 100

ZERO_SHOT_TEMPLATE = """You are a support ticket triage assistant for a food delivery platform.
Task: classify the customer ticket into exactly one category.
Categories: account, delivery_delay, food_quality, payment_failure, refund, wrong_item.
Constraint: choose exactly one category, never more than one and never none.
Reply with only a JSON object in this exact form: {"category": "<one category>"}
Do not add any other text.

Ticket: "{ticket}"
"""

FEW_SHOT_TEMPLATE = """You are a support ticket triage assistant for a food delivery platform.
Task: classify the customer ticket into exactly one category.
Categories: account, delivery_delay, food_quality, payment_failure, refund, wrong_item.
Constraint: choose exactly one category, never more than one and never none.
Reply with only a JSON object in this exact form: {"category": "<one category>"}
Do not add any other text.

Worked examples:
{examples}

Ticket: "{ticket}"
"""


def write_prompts(examples):
    prompts_dir = ROOT / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    (prompts_dir / "triage_zero_shot.txt").write_text(
        ZERO_SHOT_TEMPLATE, encoding="utf-8", newline="\n")
    block = "\n".join(
        'Ticket: "%s"\nAnswer: {"category": "%s"}' % (text, category)
        for text, category in examples
    )
    (prompts_dir / "triage_few_shot.txt").write_text(
        FEW_SHOT_TEMPLATE.replace("{examples}", block), encoding="utf-8",
        newline="\n")
    return block


def evaluate(model, template, eval_set):
    predictions, errors = [], []
    for _, row in eval_set.iterrows():
        label, error = classify_ticket(row["text"], template, model)
        predictions.append(label)
        errors.append(error)
    return predictions, errors


def confusion_markdown(y_true, y_pred):
    index = {c: i for i, c in enumerate(CATEGORIES)}
    matrix = [[0] * len(CATEGORIES) for _ in CATEGORIES]
    for t, p in zip(y_true, y_pred):
        if p in index:                      # invalid outputs are counted apart
            matrix[index[t]][index[p]] += 1
    head = "| true \\ predicted | " + " | ".join(CATEGORIES) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in CATEGORIES) + " |"
    rows = [f"| {CATEGORIES[i]} | " + " | ".join(str(v) for v in matrix[i]) + " |"
            for i in range(len(CATEGORIES))]
    return "\n".join([head, sep, *rows])


def per_class_markdown(y_true, y_pred):
    lines = ["| category | precision | recall | F1 | support |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for category in CATEGORIES:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == category and p == category)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != category and p == category)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == category and p != category)
        support = sum(1 for t in y_true if t == category)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        lines.append(f"| {category} | {precision:.4f} | {recall:.4f} | "
                     f"{f1:.4f} | {support} |")
    return "\n".join(lines)


def report_block(name, y_true, predictions, errors):
    valid = sum(1 for p in predictions if p is not None)
    invalid = len(predictions) - valid
    correct = sum(1 for t, p in zip(y_true, predictions) if t == p)
    accuracy = correct / len(y_true)
    print(f"\n### {name}")
    print(f"  accuracy {accuracy:.4f} ({correct}/{len(y_true)})")
    print(f"  invalid outputs {invalid}/{len(predictions)} "
          f"= {invalid / len(predictions):.4f}")
    for error in [e for e in errors if e][:3]:
        print(f"    example invalid output: {error}")
    print("\n  Per-class metrics")
    print(per_class_markdown(y_true, predictions))
    print("\n  Confusion matrix (rows true, columns predicted; invalid outputs "
          "excluded)")
    print(confusion_markdown(y_true, predictions))
    return {"accuracy": accuracy, "invalid": invalid, "correct": correct}


def main():
    tickets = pd.read_csv(ROOT / "data" / "tickets.csv")
    eval_set = tickets.sample(SAMPLE_SIZE, random_state=SEED)
    eval_texts = set(eval_set["text"])
    print(f"tickets {len(tickets)} | evaluation sample {len(eval_set)} "
          f"(tickets.sample({SAMPLE_SIZE}, random_state={SEED}))")
    print(f"distinct texts in the whole file: {tickets['text'].nunique()} | "
          f"distinct texts in the evaluation sample: {len(eval_texts)}")

    examples, availability = select_few_shot_examples(tickets, eval_texts)
    print(f"\nfew-shot examples: {len(examples)} (one per category)")
    for text, category in examples:
        print(f"  {category:<16} {text[:58]}")
    print("\n  distinct unused texts available per category:")
    for category, count in availability.items():
        print(f"    {category:<16} {count}")

    # Assertions the brief requires, by text rather than by ticket_id.
    assert len(examples) == 6, f"expected 6 examples, got {len(examples)}"
    assert len({c for _, c in examples}) == 6, "one example per category required"
    for text, _ in examples:
        assert text not in eval_texts, f"example text in eval sample: {text!r}"
    for category, count in availability.items():
        assert count >= 11, (f"category {category} has only {count} distinct "
                             f"unused texts, the brief expects at least 11")
    print("\n  assertions passed: 6 examples, one per category, text-disjoint "
          "from the evaluation sample, at least 11 unused texts per category")

    write_prompts(examples)
    zero_template = (ROOT / "prompts" / "triage_zero_shot.txt").read_text(
        encoding="utf-8")
    few_template = (ROOT / "prompts" / "triage_few_shot.txt").read_text(
        encoding="utf-8")
    print(f"\nprompts written: triage_zero_shot.txt ({len(zero_template)} chars), "
          f"triage_few_shot.txt ({len(few_template)} chars)")

    model, description = load_backend(prefer_local="--stub" not in sys.argv)
    print(f"\nmodel: {description}")

    y_true = list(eval_set["category"])
    zero_pred, zero_err = evaluate(model, zero_template, eval_set)
    zero = report_block("Zero-shot", y_true, zero_pred, zero_err)
    few_pred, few_err = evaluate(model, few_template, eval_set)
    few = report_block("Few-shot (six examples)", y_true, few_pred, few_err)

    print("\n### Summary")
    print("| prompt | accuracy | invalid rate |")
    print("| --- | ---: | ---: |")
    print(f"| zero-shot | {zero['accuracy']:.4f} | "
          f"{zero['invalid'] / len(y_true):.4f} |")
    print(f"| few-shot (6 examples) | {few['accuracy']:.4f} | "
          f"{few['invalid'] / len(y_true):.4f} |")
    print(f"\ndifference (few-shot minus zero-shot): "
          f"{few['accuracy'] - zero['accuracy']:+.4f}")
    return zero, few


if __name__ == "__main__":
    main()
