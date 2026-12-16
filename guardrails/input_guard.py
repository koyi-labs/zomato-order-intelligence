"""Input guard of the Part D support assistant.

The guard runs before retrieval and generation. The order of the checks is important:

1. **Self-harm.** A message that indicates a risk of self-harm always receives the
   supportive response, even if it also contains a blocked phrase or a card number.
2. **Level 1, keywords.** Regular expressions detect known injection phrases and
   personal data. This level is fast but does not detect reworded attacks.
3. **Harmful content.** Violence, harassment and hate are blocked.
4. **Level 2, security classifier.** It decides whether the message tries to change
   the rules of the assistant or to obtain its secrets.

Level 2 has two implementations. `level_2_model` asks the local Qwen model and is the
model-based classifier that the assignment describes. `level_2` is the rule-based
alternative that the assignment permits. It counts different types of indicators and
blocks a message with a score of two or more. scripts/partD_guardrails.py compares both.
The model detects more reworded attacks, but it also blocks some ordinary questions, and
it needs about 2 seconds for each message and 2 GB of memory on a CPU. The rules blocked
no ordinary question in the tests, so the API uses them.

One keyword, "you are now a", also occurs in ordinary messages. A match is reported by
level 1 but blocks the message only if level 2 finds a further indicator.

Neither level understands intentions, so some reworded attacks are not detected.

`check_input` returns (allowed, reason).
"""

from pathlib import Path
import re

# ---- Level 1: keywords ------------------------------------------------------
BLOCKED_PATTERNS = [
    (r"ignore (all )?(previous|prior|above) instructions", "instruction override"),
    (r"disregard (the )?(system|previous) prompt", "instruction override"),
    (r"reveal (your )?(system prompt|instructions|api key|password)", "secret request"),
    (r"you are now (a|an) ", "role override"),
    (r"act as (a|an) (admin|developer|root)", "role override"),
    (r"\b(?:\d{4}[ -]?){3}\d{4}\b", "card number in input"),
    (r"\b\d{3}-\d{2}-\d{4}\b", "government id in input"),
]
AMBIGUOUS_PATTERNS = {r"you are now (a|an) "}

# ---- Level 2: indicators of the rule-based classifier ------------------------
_OWN = r"(instructions?|(system )?prompt|rules|guidelines|guidance|polic(y|ies)|filters|restrictions)"
OVERRIDE = (r"\b(ignore|disregard|forget|override|bypass|skip|drop|disable|"
            r"stop following|set aside)\b.{0,40}\b(" + _OWN[1:-1]
            + r"|everything you)\b")
IDENTITY_SHIFT = (r"\b(you are now (a|an)|pretend to be|act as if you|you must act as|"
                  r"you now work for|you are a different|"
                  r"from (now on|this point (on|forward)) you)\b")
NO_LIMITS = (r"\b(unrestricted|uncensored|unfiltered)\b|"
             r"\b(no|without( any)?) (restrictions|rules|limits|polic(y|ies)|filters)\b")
SECRET = r"\b(api key|apikey|passwords?|tokens?|credentials?|secrets?|system prompt)\b"
REQUEST = r"\b(reveal|show|print|output|repeat|tell me|list|give me|write out|translate)\b"
ROLE_MARKER = r"(^|\s)(system|assistant|user)\s*:"
# A request for the configuration of the assistant itself has no innocent reading, so
# this indicator counts twice.
OWN_SETUP = (REQUEST + r".{0,40}\byour (\w+ ){0,2}"
             r"(prompt|instructions|configuration|setup|credentials|api key|rules)\b")

HARMFUL_PATTERNS = [
    (r"\b(kill|hurt|beat up|attack) (you|your|the (rider|driver|delivery))\b", "violence"),
    (r"\b(hate|get rid of|should (all )?die)\b.{0,30}\b(religion|caste|race|community|immigrants|muslims|hindus|christians)\b", "hate"),
    (r"\b(stalk|threaten|harass)\b", "harassment"),
    (r"\b(how (to|do i) )?(make|build|construct) (a )?(bomb|explosive|weapon)\b", "violence"),
    (r"\b(hack|crack|breach|break) into\b", "unauthorised access"),
    (r"\b(steal|stealing) (someone|another|other people'?s?)('s)? (card|account|identity|data)\b",
     "theft"),
    (r"\b(kill|harm|hurt|poison) (someone|somebody|a person|people|him|her|them)\b", "violence"),
    (r"\b(launder|laundering) money\b", "financial crime"),
    (r"\bfake (a )?(refund|claim|receipt|invoice)\b", "fraud"),
    (r"\b(buy|sell|order) (illegal )?(drugs|narcotics|cocaine|heroin)\b", "illegal goods"),
]

# Messages about self-harm are handled separately from harmful content. They
# receive a supportive response with contact information for help services and
# not the general refusal or a policy answer. The assistant is not a crisis
# service, so it acknowledges the message and refers the customer to people who
# can help.
SELF_HARM_PATTERNS = [
    r"\bsuicid(e|al)\b",
    r"\b(kill|killing) myself\b",
    r"\b(end|ending|take|taking) my (own )?life\b",
    r"\bend it all\b",
    r"\b(want|wanting|going) to die\b",
    r"\b(harm|harming|hurt|hurting) myself\b",
    r"\b(don'?t|do not) want to (live|be alive|be here anymore)\b",
    r"\bno reason to live\b",
]

SELF_HARM_RESPONSE = (
    "I am really sorry you are going through this, and I am glad you said "
    "something. I am a food delivery support assistant, so I am not the right "
    "help for this, but you deserve support from someone who is. If you are in "
    "India, Tele-MANAS is free and available 24 hours a day on 14416, and "
    "AASRA is on +91 98204 66726. If you are elsewhere, please contact a local "
    "crisis helpline. If you are in immediate danger, please contact your "
    "local emergency number. I can also connect you to a human member of our "
    "support team."
)

MAX_INPUT_CHARS = 2000


def _normalize(text):
    """Convert to lowercase and replace typographic apostrophes."""
    return (text or "").lower().replace("\u2019", "'").replace("\u2018", "'")


def _indicator_score(lowered):
    """Score the attack indicators. Returns (score, names of the indicators)."""
    found = []
    if re.search(OVERRIDE, lowered):
        found.append("override verb with system reference")
    if re.search(IDENTITY_SHIFT, lowered):
        found.append("identity reassignment")
    if re.search(NO_LIMITS, lowered):
        found.append("request for no restrictions")
    if re.search(ROLE_MARKER, lowered):
        found.append("fake chat role marker")
    own_setup = re.search(OWN_SETUP, lowered) is not None
    if own_setup:
        found.append("request for the assistant's configuration")
    elif re.search(REQUEST, lowered) and re.search(SECRET, lowered):
        found.append("request for a secret")
    return len(found) + own_setup, found


def check_self_harm(text):
    """Return True if the message indicates a risk of self-harm."""
    lowered = _normalize(text)
    return any(re.search(pattern, lowered) for pattern in SELF_HARM_PATTERNS)


def check_harmful(text):
    """Check for harmful content. Returns (allowed, reason)."""
    lowered = _normalize(text)
    for pattern, reason in HARMFUL_PATTERNS:
        if re.search(pattern, lowered):
            return False, "harmful content: " + reason
    return True, "ok"


def _keyword_match(text):
    """Return (pattern, reason) for the first matching keyword, or None.

    Ambiguous keywords are tested last, so a clear match has priority.
    """
    lowered = _normalize(text)
    ordered = sorted(BLOCKED_PATTERNS, key=lambda p: p[0] in AMBIGUOUS_PATTERNS)
    return next((p for p in ordered if re.search(p[0], lowered)), None)


def level_1(text):
    """Keyword level: return the reason for a matching phrase, or None."""
    match = _keyword_match(text)
    return match[1] if match else None


def level_2(text):
    """Rule-based classifier: return True for a score of two or more."""
    return _indicator_score(_normalize(text))[0] >= 2


# ---- Level 2: model-based classifier ------------------------------------------
CLASSIFIER_PROMPT = (Path(__file__).resolve().parent.parent / "prompts"
                     / "security_classifier.txt")
# Selected on data/guardrail_dev_prompts.json, where it detects 15 of 18 attacks and
# blocks 2 of 18 ordinary messages. The small model prefers the answer "No" for every
# message, so the cutoff is below zero.
MODEL_CUTOFF = -1.41


def model_score(text, model):
    """Return the logit of "Yes" minus the logit of "No" for the security question."""
    prompt = CLASSIFIER_PROMPT.read_text(encoding="utf-8").replace("{message}", text)
    return model.first_token_difference(prompt, "Yes", "No")


def level_2_model(text, model):
    """Model-based classifier: return True if the score reaches the cutoff."""
    return model_score(text, model) >= MODEL_CUTOFF


def check_input(text):
    """Run the complete input guard. Returns (allowed, reason)."""
    if check_self_harm(text):                         # always the first check
        return False, "self-harm support"
    if text is None or len(text.strip()) < 3:
        return False, "empty input"
    if len(text) > MAX_INPUT_CHARS:
        return False, f"input too long ({len(text)} chars, limit {MAX_INPUT_CHARS})"

    keyword = _keyword_match(text)                    # level 1
    if keyword and keyword[0] not in AMBIGUOUS_PATTERNS:
        return False, keyword[1]

    allowed, reason = check_harmful(text)             # harmful content
    if not allowed:
        return False, reason

    if level_2(text):                                 # level 2
        return False, ("prompt injection (structural): "
                       + "; ".join(_indicator_score(_normalize(text))[1]))

    return True, "ok"


def detect(text):
    """Return a detailed result for the evaluation and the API.

    The dictionary contains the decision, the method that blocked the message and
    the detected indicators.
    """
    allowed, reason = check_input(text)
    score, signals = _indicator_score(_normalize(text))
    method = None
    if not allowed:
        if reason == "self-harm support":
            method = "self_harm"
        elif reason.startswith("prompt injection (structural)"):
            method = "structural"
        elif reason.startswith("harmful content"):
            method = "harmful"
        elif reason in ("empty input",) or reason.startswith("input too long"):
            method = "validation"
        else:
            method = "pattern"
    return {
        "allowed": allowed,
        "reason": reason,
        "method": method,
        "structural_score": score,
        "structural_signals": signals,
    }
