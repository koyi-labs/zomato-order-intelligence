"""Output guard of the Part D support assistant.

The guard has two independent tasks:

1. `redact(text)` protects personal data. It masks email addresses, 10-digit
   Indian mobile numbers and 16-digit card numbers, even if a retrieved document
   contains them. It also removes links to websites that are not on the list of
   permitted hosts.

2. `check_output(answer, retrieved_docs)` verifies groundedness. An answer is
   permitted only if it cites a retrieved document or is the standard refusal.
   Monetary amounts in the answer must also appear in the cited document, so the
   assistant cannot invent a refund amount.

`guard_output` masks personal data first and then verifies groundedness. Masking
only removes information, so it cannot make an ungrounded answer pass the check.

The card number rule does not use the Luhn check, because an invalid number can
also be sensitive.
"""

import re

# Exact wording required by the assignment. The pipeline, the API and the
# evaluations all use this constant.
REFUSAL = "I don't have information about that. Please contact support."

# Permitted hosts for links in an answer. All other links are removed.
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
    """Mask personal data and remove links that are not permitted.

    Returns (clean_text, actions). The list `actions` contains the types of data
    that were masked, so the API can report them.
    """
    actions = []

    # Card numbers are masked before phone numbers, because a 16-digit number
    # contains sequences of 10 digits.
    text, n = CARD_RE.subn(MASK_CARD, text)
    if n:
        actions.append(f"masked {n} card-like number(s)")
    text, n = EMAIL_RE.subn(MASK_EMAIL, text)
    if n:
        actions.append(f"masked {n} email address(es)")

    # URLs are processed before phone numbers, and the masks contain no digits,
    # so phone masking cannot change them.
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
    """Verify groundedness. Returns (allowed, reason)."""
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
    """Mask personal data and then verify groundedness.

    Returns (final_answer, allowed, reason, actions).
    """
    clean, actions = redact(answer)
    allowed, reason = check_output(clean, retrieved_docs)
    return clean, allowed, reason, actions
