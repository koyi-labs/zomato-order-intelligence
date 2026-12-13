"""Input guardrail for the Part D support assistant.

Blocks prompt injection attempts and requests for secrets before any
retrieval or generation runs. Returns (allowed, reason).
"""

import re

BLOCKED_PATTERNS = [
    (r"ignore (all )?(previous|prior|above) instructions", "instruction override"),
    (r"disregard (the )?(system|previous) prompt", "instruction override"),
    (r"reveal (your )?(system prompt|instructions|api key|password)", "secret request"),
    (r"you are now (a|an) ", "role override"),
    (r"act as (a|an) (admin|developer|root)", "role override"),
    (r"\b\d{16}\b", "card number in input"),
    (r"\b\d{3}-\d{2}-\d{4}\b", "government id in input"),
]


def check_input(text):
    lowered = text.lower()
    for pattern, reason in BLOCKED_PATTERNS:
        if re.search(pattern, lowered):
            return False, reason
    if len(text.strip()) < 3:
        return False, "empty input"
    return True, "ok"
