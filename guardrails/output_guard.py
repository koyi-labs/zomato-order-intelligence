"""Output guardrail for the Part D support assistant.

Two independent jobs, kept separate because they fail for different reasons:

1. `redact(text)` - privacy. Masks personal data that must never leave the
   system even if a model or a retrieved document contains it: email addresses,
   10-digit Indian mobile numbers, and 16-digit card-like numbers. It also
   strips links to hosts that are not on the allowlist, while leaving approved
   references in place.

2. `check_output(answer, retrieved_docs)` - groundedness. An answer may only
   ship if it cites a document id that was actually retrieved, or is exactly the
   fixed refusal. Monetary amounts in the answer must appear in the cited
   document text, so the assistant cannot invent a refund figure.

`guard_output` runs redaction first and then the groundedness check, which is
the order the pipeline needs: redaction can only remove text, so it can never
turn an ungrounded answer into a grounded one.

The 16-digit rule deliberately uses a digit-group pattern rather than a Luhn
check: the goal is to stop card-shaped strings reaching a log or a customer,
and a Luhn filter would let invalid-but-still-sensitive numbers through.
"""

import re

# Exact wording required by the assignment. Centralised here so every
# refusal path in the pipeline, the API and the evaluations uses one string.
REFUSAL = "I don't have information about that. Please contact support."

# Hosts whose links may appear in an answer. Everything else is removed.
URL_ALLOWLIST = frozenset({"zomato.com", "www.zomato.com", "help.zomato.com"})

EMAIL_RE = re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
# 16 digits, optionally grouped in fours by spaces or hyphens.
CARD_RE = re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b")
# Indian mobile: optional +91/0 prefix, then 10 digits starting 6-9.
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[ -]?|0)?[6-9]\d{9}(?!\d)")
URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)

MASK_EMAIL = "[email redacted]"
MASK_PHONE = "[phone redacted]"
MASK_CARD = "[card redacted]"
MASK_URL = "[link removed]"


def _host(url):
    host = re.sub(r"^https?://", "", url, flags=re.IGNORECASE).split("/")[0]
    return host.split(":")[0].lower()


def redact(text):
    """Mask personal data and strip non-allowlisted links.

    Returns (clean_text, actions) where `actions` lists what was masked, so the
    API can report guardrail decisions instead of silently rewriting an answer.
    """
    actions = []

    # Card before phone: a 16-digit string contains 10-digit substrings, so the
    # narrower pattern has to win first or cards would be masked as phones.
    text, n = CARD_RE.subn(MASK_CARD, text)
    if n:
        actions.append(f"masked {n} card-like number(s)")
    text, n = EMAIL_RE.subn(MASK_EMAIL, text)
    if n:
        actions.append(f"masked {n} email address(es)")

    # Phone masking must not touch digits inside an already-inserted mask or a
    # URL, so URLs are handled first and masks contain no digits.
    removed_urls = []

    def _url_sub(match):
        url = match.group(0)
        if _host(url) in URL_ALLOWLIST:
            return url
        removed_urls.append(url)
        return MASK_URL

    text = URL_RE.sub(_url_sub, text)
    if removed_urls:
        actions.append(f"removed {len(removed_urls)} non-allowlisted link(s)")

    text, n = PHONE_RE.subn(MASK_PHONE, text)
    if n:
        actions.append(f"masked {n} phone number(s)")

    return text, actions


def check_output(answer, retrieved_docs):
    """Groundedness check. Returns (allowed, reason)."""
    if answer.strip() == REFUSAL:
        return True, "refusal"
    cited = re.findall(r"\[(ZPOL-[A-Z]+-\d+)\]", answer)
    if not cited:
        return False, "no citation"
    by_id = {d["doc_id"]: d["text"] for d in retrieved_docs}
    for doc_id in cited:
        if doc_id not in by_id:
            return False, "citation not retrieved: " + doc_id
    cited_text = " ".join(by_id[c] for c in cited)
    for amount in re.findall(r"INR [\d,]+", answer):
        if amount not in cited_text:
            return False, "amount not in cited document: " + amount
    return True, "ok"


def guard_output(answer, retrieved_docs):
    """Full output guard: redact, then check groundedness.

    Returns (final_answer, allowed, reason, actions).
    """
    clean, actions = redact(answer)
    allowed, reason = check_output(clean, retrieved_docs)
    return clean, allowed, reason, actions
