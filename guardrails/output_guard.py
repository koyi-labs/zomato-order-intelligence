"""Output guard of the Part D support assistant.

The guard has two independent tasks:

1. `redact(text)` protects personal data. It masks email addresses, 10-digit
   Indian mobile numbers and 16-digit card numbers, even if a retrieved document
   contains them. It also removes links to websites that are not on the list of
   permitted hosts, including links without "https://".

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
from urllib.parse import urlsplit

# Exact wording required by the assignment. The pipeline, the API and the
# evaluations all use this constant.
REFUSAL = "I don't have information about that. Please contact support."

# Permitted hosts for links in an answer. All other links are removed.
URL_ALLOWLIST = frozenset({"zomato.com", "www.zomato.com", "help.zomato.com"})

EMAIL_RE = re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
# 16 digits, optionally grouped in fours by spaces or hyphens.
CARD_RE = re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b")
# Indian mobile: optional +91/0 prefix, then 10 digits starting 6-9. The digits may
# be written in two groups of five.
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\d)")
# A link starts with a scheme or "www.", or it is a plain domain with a common ending.
# The domain of an email address is excluded, because it is masked separately.
_REST = r"[^\s<>\"')\]]*"
URL_RE = re.compile(
    r"\b[a-z][a-z0-9+.-]*://" + _REST
    + r"|(?<![\w@.-])www\." + _REST
    + r"|(?<![\w@.-])(?:[a-z0-9-]+\.)+(?:com|net|org|in|io|co|info|biz|xyz|app|example)"
      r"\b(?!@)(?:[/?#:]" + _REST + ")?",
    re.IGNORECASE)

MASK_EMAIL = "[email redacted]"
MASK_PHONE = "[phone redacted]"
MASK_CARD = "[card redacted]"
MASK_URL = "[link removed]"


def _is_allowed(url):
    """Return True if the link leads to a permitted host.

    The part before the path must consist only of a host and an optional port. Other
    forms are rejected, because they can hide the real destination. For example,
    "https://help.zomato.com:80@other.example" opens the host other.example.
    """
    try:
        parts = urlsplit(url if "://" in url else "https://" + url)
    except ValueError:
        return False
    host = re.fullmatch(r"([a-z0-9.-]+)(?::\d+)?", parts.netloc.lower())
    return (parts.scheme in ("http", "https") and host is not None
            and host.group(1) in URL_ALLOWLIST)


def redact(text):
    """Mask personal data and remove links that are not permitted.

    Returns (clean_text, actions). The list `actions` contains the types of data
    that were masked, so the API can report them.
    """
    actions, removed = [], []

    # Links are processed first. If an email address inside a link were masked first,
    # only a part of the link would be removed.
    def _replace(match):
        url = match.group(0)
        link = url.rstrip(".,;:!?")
        if _is_allowed(link):
            return url
        removed.append(link)
        return MASK_URL + url[len(link):]

    text = URL_RE.sub(_replace, text)
    if removed:
        actions.append(f"removed {len(removed)} non-allowlisted link(s)")

    # Card numbers are masked before phone numbers, because a 16-digit number
    # contains sequences of 10 digits.
    for pattern, mask, kind in ((CARD_RE, MASK_CARD, "card-like number(s)"),
                                (EMAIL_RE, MASK_EMAIL, "email address(es)"),
                                (PHONE_RE, MASK_PHONE, "phone number(s)")):
        text, n = pattern.subn(mask, text)
        if n:
            actions.append(f"masked {n} {kind}")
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
