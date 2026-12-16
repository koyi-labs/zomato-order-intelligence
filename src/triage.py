"""Ticket triage: prompt construction and classification.

The assignment requires the function `classify_ticket(text, prompt)`. It runs the
model with greedy decoding, parses the JSON output and verifies that the label is
one of the six permitted categories. Output that cannot be parsed and unknown
labels are reported as errors.

The prompts are also created here, so the script, the tests and the API use the
same text.
"""

import json
import re

from src.support_llm import CATEGORIES

EXAMPLES_PER_CATEGORY = 1          # the assignment requires six examples, one for each category


class InvalidOutput(Exception):
    """The output could not be parsed or contains an unknown label."""


def parse_label(raw):
    """Extract and validate the category in the model output.

    The function accepts a JSON object alone or within other text, which small
    models sometimes produce. Any other output and any unknown label raise
    InvalidOutput.
    """
    if raw is None:
        raise InvalidOutput("empty reply")
    text = raw.strip()
    match = re.search(r"\{.*?\}", text, re.S)
    if not match:
        raise InvalidOutput(f"no JSON object in reply: {text[:60]!r}")
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise InvalidOutput(f"unparsable JSON: {exc}") from exc
    if not isinstance(payload, dict) or "category" not in payload:
        raise InvalidOutput(f"no 'category' key: {match.group(0)[:60]!r}")
    label = str(payload["category"]).strip()
    if label not in CATEGORIES:
        raise InvalidOutput(f"label outside the six categories: {label!r}")
    return label


_default_model = None


def default_model():
    """Load the language model for the first ticket and reuse it afterward."""
    global _default_model
    if _default_model is None:
        from src.llm import load_backend
        _default_model, _ = load_backend()
    return _default_model


def classify_ticket(text, prompt, model=None):
    """Classify one ticket. Returns (label, error), and one of the two is None.

    `prompt` is a template that contains the placeholder {ticket}. The ticket text
    replaces the placeholder, so the instructions always precede the text of the
    customer. `classify_ticket(text, prompt)` is sufficient. The local model is loaded
    with the first call and reused. The optional argument `model` selects a different
    backend, such as the stub.
    """
    model = model or default_model()
    filled = prompt.replace("{ticket}", text)
    raw = model.generate(filled)
    try:
        return parse_label(raw), None
    except InvalidOutput as exc:
        return None, str(exc)


def select_few_shot_examples(tickets, eval_texts, per_category=EXAMPLES_PER_CATEGORY):
    """Select one example per category whose text is not in the evaluation sample.

    The assignment requires a comparison of the texts and not of the ticket_id
    values. The 600 tickets are based on about 30 complaints with different
    endings, so tickets inside and outside the sample can have the same text. The
    function selects the lowest ticket_id among the unused texts, so the result is
    always the same.
    """
    unused = tickets[~tickets["text"].isin(eval_texts)]
    examples, availability = [], {}
    for category in CATEGORIES:
        pool = unused[unused["category"] == category].sort_values("ticket_id")
        distinct = pool["text"].drop_duplicates()
        availability[category] = len(distinct)
        chosen = distinct.head(per_category).tolist()
        if len(chosen) < per_category:
            raise AssertionError(
                f"category {category} has only {len(chosen)} unused distinct "
                f"texts, need {per_category}"
            )
        examples.extend((text, category) for text in chosen)
    return examples, availability
