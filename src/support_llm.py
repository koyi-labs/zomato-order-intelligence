"""Deterministic stub for a language model in Part D.

The assignment permits a local Qwen 2.5 0.5B model or a deterministic stub. This
project uses the local model for ticket triage (`src/llm.py`). The stub is the
alternative for computers that cannot run the model and serves as a comparison in
the Part D report. It requires no download or API key.

The stub applies keyword rules to the ticket in the prompt, as the assignment
describes. If no rule matches, the result depends on the prompt:
- For a prompt with examples, the category of the example with the most similar words
  is used (few-shot behavior).
- For a prompt without examples, the category is `account` (zero-shot behavior).
The output is always the JSON object that the prompt requests.
"""

import json
import re

CATEGORIES = [
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
]

KEYWORD_RULES = {
    "refund": ["refund", "reimbursement", "money back"],
    "payment_failure": [
        "deducted", "debited", "charged", "declined", "wallet",
        "payment failed", "order failed", "balance",
    ],
    "wrong_item": ["wrong", "missing", "different dish", "item is missing"],
    "delivery_delay": [
        "late", "waiting", "rider", "delay", "arrived after",
        "not reached", "keeps getting delayed",
    ],
    "food_quality": [
        "cold", "stale", "soggy", "undercooked", "tasted", "smelled",
        "oily", "poor quality", "spoiled", "bad",
    ],
    "account": [
        "account", "log in", "otp", "delete my", "phone number",
        "password", "change my",
    ],
}


EXAMPLE_RE = re.compile(
    r'^Ticket: "(.*)"\nAnswer: \{"category": "([a-z_]+)"\}$', re.M)
TICKET_RE = re.compile(r'^Ticket: "(.*)"\s*\Z', re.M | re.S)


def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _keyword_classify(text):
    """Return the category with the most matching keywords, or None."""
    lowered = text.lower()
    scores = {}
    for category, keywords in KEYWORD_RULES.items():
        scores[category] = sum(1 for kw in keywords if kw in lowered)
    best = max(CATEGORIES, key=lambda c: (scores[c], -CATEGORIES.index(c)))
    return best if scores[best] else None


def _example_classify(text, examples):
    target = _tokens(text)
    best_category, best_score = None, -1.0
    for example_text, category in examples:
        example_tokens = _tokens(example_text)
        union = target | example_tokens
        score = len(target & example_tokens) / len(union) if union else 0.0
        if score > best_score:
            best_category, best_score = category, score
    return best_category


class StubLLM:
    """Deterministic replacement for a small local language model."""

    name = "deterministic-stub"

    def generate(self, prompt):
        # The examples in prompts/triage_few_shot.txt and the ticket use the same
        # label "Ticket:". An example is followed by an answer, and the ticket to be
        # classified is the last one.
        examples = EXAMPLE_RE.findall(prompt)
        ticket_match = TICKET_RE.search(EXAMPLE_RE.sub("", prompt))
        if ticket_match is None:
            return json.dumps({"category": None})        # reported as invalid output
        ticket = ticket_match.group(1)
        category = _keyword_classify(ticket)
        if category is None:
            category = _example_classify(ticket, examples) if examples else "account"
        return json.dumps({"category": category})
