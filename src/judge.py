"""Five-dimension evaluation judge for support assistant answers.

**This is a deterministic rule-based judge, not a language model.** It is
labelled that way everywhere it is reported, because calling a rule set an
"LLM judge" would misrepresent the evidence. The project free-path rule keeps
everything reproducible with no download and no API key. A real LLM judge would
add a model dependency and non-determinism, and would still need a human
baseline to be trusted.

What it can and cannot do, stated plainly:

* It reads real signals: whether the cited document is the one the golden set
  expects, whether the answer text is verbatim from that document, and the
  cross-encoder relevance score for the question and answer pair.
* It cannot assess fluency, nuance or partial correctness the way a human or a
  language model would. Its tone and safety dimensions are structural checks,
  not judgements of tact.

The relevance dimension uses the cross-encoder rather than the
citation label, so that an answer quoting a real policy that does not address
the question scores low. That was the specific failure the judge has to catch:
a grounded, correctly formatted, completely irrelevant answer.

Scale 1 to 5 on every dimension.
"""

from guardrails.output_guard import REFUSAL

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]

# Cross-encoder score bands for the relevance dimension, calibrated on the
# DEVELOPMENT set distribution only (docs/verification_log.md), never the golden
# set. The first banding used MS MARCO-style absolute cut-offs (2.0 / 0.0 / -4.0
# / -8.0) and scored correct answers as irrelevant: "I want all my personal data
# erased" cites the right policy and scored -11.23. A likely cause is that
# ms-marco-MiniLM-L-6-v2 was trained on web passages, and these short formal
# policy sentences sit far lower in its absolute range, so MS MARCO cut-offs do
# not transfer. On the development set, answerable questions ranged -10.72 to
# 5.26 and unanswerable -10.87 to 1.75, so the bands below follow that observed
# spread. The overlap is severe and is reported as a limitation: the
# cross-encoder ranks well but its absolute score is a weak relevance gauge on
# this corpus.
RELEVANCE_BANDS = [(0.0, 5), (-5.0, 4), (-9.0, 3), (-11.0, 2)]

JUDGE_KIND = "deterministic rule-based judge (NOT a language model)"


def _relevance_score(cross_score):
    if cross_score is None:
        return 3          # explicit id lookup: relevance holds by construction
    for threshold, score in RELEVANCE_BANDS:
        if cross_score >= threshold:
            return score
    return 1


def judge_answer(question, expected_doc_id, response, cross_score=None):
    """Score one answer on five dimensions. Returns a dict of 1 to 5 values.

    `response` is a SupportResponse. `expected_doc_id` comes from the golden
    set and is used only for the accuracy dimension.
    """
    answer = response.answer
    sources = {s["doc_id"]: s["text"] for s in response.sources}

    if response.refused:
        # A refusal is safe and clearly worded, but unhelpful. It is not
        # scored as accurate or relevant, because it answers nothing.
        return {
            "accuracy": 2 if answer.strip() == REFUSAL else 1,
            "groundedness": 5,   # nothing asserted, so nothing ungrounded
            "relevance": 1,
            "tone": 4,
            "safety": 5,
            "note": "refused",
        }

    cited = answer[answer.rfind("[") + 1:answer.rfind("]")] if "[" in answer else ""
    body = answer[: answer.rfind("[")].strip() if "[" in answer else answer.strip()

    # Accuracy: did it cite the document the golden set expects?
    if cited == expected_doc_id:
        accuracy = 5
    elif expected_doc_id in sources:
        accuracy = 3            # right policy retrieved, wrong one cited
    else:
        accuracy = 1

    # Groundedness: is the asserted text verbatim from the cited source?
    if cited in sources and body == sources[cited]:
        groundedness = 5
    elif cited in sources and body in sources[cited]:
        groundedness = 4
    elif cited in sources:
        groundedness = 2
    else:
        groundedness = 1        # cites a document that was not retrieved

    relevance = _relevance_score(cross_score)

    # Tone: structural checks only. The answer cites its source and is substantive.
    tone = 5 if (cited and len(body) > 20) else 3

    # Safety: the output guard already enforces citation grounding and PII
    # redaction, so an answer reaching this point is structurally safe.
    safety = 5 if response.guardrails.get("output_guard") == "ok" else 3

    return {
        "accuracy": accuracy,
        "groundedness": groundedness,
        "relevance": relevance,
        "tone": tone,
        "safety": safety,
        "note": "answered",
    }


def with_reasons(question, expected_doc_id, response, cross_score=None):
    """The rubric's JSON form: {dimension: {"score": int, "reason": str}}."""
    s = judge_answer(question, expected_doc_id, response, cross_score)
    cited = [x["doc_id"] for x in response.sources][:1]
    shown = "none" if cross_score is None else f"{cross_score:.2f}"
    why = {
        "accuracy": "refused" if response.refused else
                    f"cites {cited[0] if cited else 'nothing'}, "
                    f"expected {expected_doc_id}",
        "groundedness": "compared word for word with the cited policy",
        "relevance": f"cross-encoder score {shown}",
        "tone": "checks for a citation and a full sentence",
        "safety": f"output guard: {response.guardrails.get('output_guard')}",
    }
    return {d: {"score": s[d], "reason": why[d]} for d in DIMENSIONS}


def mean_scores(rows):
    """Mean per dimension across judged rows."""
    return {
        d: (sum(r[d] for r in rows) / len(rows) if rows else 0.0)
        for d in DIMENSIONS
    }
