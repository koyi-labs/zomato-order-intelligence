"""Reusable ticket triage: prompt construction and classification.

`classify_ticket(text, prompt)` is the function the brief asks for. It runs the
model with deterministic greedy decoding, parses the JSON reply, validates that
the label is one of the six allowed categories, and reports anything unparsable
or out-of-vocabulary as an error rather than silently guessing.

Prompt construction lives here too so that the script, the tests and any future
caller build the same prompts.
"""

import json
import re

from src.support_llm import CATEGORIES

EXAMPLES_PER_CATEGORY = 1          # the brief requires six examples, one each


class InvalidOutput(Exception):
    """The model's reply was unparsable or named a label outside the six."""


def parse_label(raw):
    """Extract and validate the category from a model reply.

    Accepts a bare JSON object, or JSON embedded in surrounding text, which a
    small instruction model sometimes produces. Anything else, or any label
    outside the six, raises InvalidOutput.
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


def classify_ticket(text, prompt, model):
    """Classify one ticket. Returns (label, error) with exactly one non-None.

    `prompt` is a template containing the placeholder {ticket}. The ticket text
    is substituted rather than concatenated so the prompt's instructions always
    precede the untrusted ticket content.
    """
    filled = prompt.replace("{ticket}", text)
    raw = model.generate(filled)
    try:
        return parse_label(raw), None
    except InvalidOutput as exc:
        return None, str(exc)


def select_few_shot_examples(tickets, eval_texts, per_category=EXAMPLES_PER_CATEGORY):
    """Pick one worked example per category whose text is unused by the eval set.

    The brief requires comparison by text, not ticket_id: the 600 tickets are
    built from about 30 base complaints with different endings, so a ticket
    outside the evaluation sample can carry exactly the same text as one inside
    it. Selection is by lowest ticket_id among texts that do not occur in the
    evaluation sample at all, which is deterministic.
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
