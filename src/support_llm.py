"""Deterministic stub language model for Part D.

Free-path choice: the brief allows a local Qwen 2.5 0.5B model or a
deterministic stub. This project uses the stub so every number is
reproducible on any machine with no download and no API key.

The stub reads the prompt it is given, like a real model would:
- A triage prompt with an Examples block is answered by nearest-example
  matching on token overlap (few-shot behaviour).
- A triage prompt without examples is answered by keyword rules
  (zero-shot behaviour).
Output is always the JSON object the prompt asks for.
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


def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _keyword_classify(text):
    lowered = text.lower()
    scores = {}
    for category, keywords in KEYWORD_RULES.items():
        scores[category] = sum(1 for kw in keywords if kw in lowered)
    best = max(CATEGORIES, key=lambda c: (scores[c], -CATEGORIES.index(c)))
    return best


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
    """Prompt-driven deterministic stand-in for a small local model."""

    name = "deterministic-stub"

    def generate(self, prompt):
        ticket_match = re.search(r'Ticket:\s*"(.*?)"\s*$', prompt, re.S)
        if ticket_match is None:
            return json.dumps({"category": "account"})
        ticket = ticket_match.group(1)
        examples = re.findall(
            r'Example ticket:\s*"(.*?)"\s*\nExample answer:\s*\{"category":\s*"([a-z_]+)"\}',
            prompt,
        )
        if examples:
            category = _example_classify(ticket, examples)
        else:
            category = _keyword_classify(ticket)
        return json.dumps({"category": category})
