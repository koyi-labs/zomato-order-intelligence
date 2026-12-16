"""Rule-based judge for the answers of the support assistant.

The judge is a deterministic set of rules and not a language model, and every
report states this. It requires no download or API key, and its results are
reproducible. A language model as judge would add a dependency and would also
have to be compared with human ratings.

Capabilities and limitations:

* The judge checks whether the cited document is the expected one, whether the
  answer is an exact quotation from that document, and how the cross-encoder
  scores the question together with the answer.
* It cannot evaluate fluency, nuance or partial correctness. The scores for tone
  and safety are based on structural checks only.

The relevance score uses the cross-encoder and not the citation. An answer that
quotes an existing policy but does not address the question therefore receives a
low score.

Every dimension uses a scale from 1 to 5.
"""

from guardrails.output_guard import REFUSAL

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]

# Limits of the cross-encoder score for the relevance dimension. They were
# selected on the development set only and not on the golden set
# (docs/verification_log.md). The first limits (2.0 / 0.0 / -4.0 / -8.0) gave
# correct answers a low score. For example, "I want all my personal data erased"
# cites the correct policy but scored -11.23. A probable reason is that
# ms-marco-MiniLM-L-6-v2 was trained on passages from websites and gives short
# policy sentences lower scores. On the development set, the scores range from
# -10.72 to 5.26 for answerable questions and from -10.87 to 1.75 for
# unanswerable questions. The two ranges overlap strongly, which is reported as a
# limitation. The cross-encoder ranks documents well, but its absolute score is
# only a weak indicator of relevance.
RELEVANCE_BANDS = [(0.0, 5), (-5.0, 4), (-9.0, 3), (-11.0, 2)]

JUDGE_KIND = "deterministic rule-based judge (NOT a language model)"


def _relevance_score(cross_score):
    if cross_score is None:
        return 3          # direct identifier search, so the document is relevant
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
        # A refusal is safe and clear but does not help the customer. It is not
        # scored as accurate or relevant, because it answers nothing.
        return {
            "accuracy": 2 if answer.strip() == REFUSAL else 1,
            "groundedness": 5,   # a refusal makes no statement that could be ungrounded
            "relevance": 1,
            "tone": 4,
            "safety": 5,
            "note": "refused",
        }

    cited = answer[answer.rfind("[") + 1:answer.rfind("]")] if "[" in answer else ""
    body = answer[: answer.rfind("[")].strip() if "[" in answer else answer.strip()

    # Accuracy: is the expected document cited?
    if cited == expected_doc_id:
        accuracy = 5
    elif expected_doc_id in sources:
        accuracy = 3            # expected policy retrieved, but a different one cited
    else:
        accuracy = 1

    # Groundedness: is the answer an exact quotation from the cited source?
    if cited in sources and body == sources[cited]:
        groundedness = 5
    elif cited in sources and body in sources[cited]:
        groundedness = 4
    elif cited in sources:
        groundedness = 2
    else:
        groundedness = 1        # cites a document that was not retrieved

    relevance = _relevance_score(cross_score)

    # Tone: structural checks only (citation present and sufficient length).
    tone = 5 if (cited and len(body) > 20) else 3

    # Safety: the output guard has already checked the citation and personal
    # data, so an answer that reaches this point passes the structural check.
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
