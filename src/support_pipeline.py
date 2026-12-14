"""Reusable support assistant pipeline.

One implementation, called by the Part D evaluation scripts and by the Part E
FastAPI endpoint, so that what is evaluated is exactly what is served.

Stages, in order:

    request validation
    -> input guardrail        (prompt injection, harmful content, length)
    -> out-of-scope detection (dense similarity against the policy index)
    -> retrieval              (top-k policies)
    -> grounded answer        (extractive, cited)
    -> source attribution
    -> output guardrail       (PII redaction, then citation grounding)
    -> structured response

Two design points worth stating plainly:

**The answer generator is a deterministic extractive stub, not a language
model.** It returns the retrieved policy sentence followed by its document id.
This is the project's free-path choice (see README): it needs no download and no
API key, and it cannot hallucinate a policy, because every character of the
answer except the citation comes verbatim from a retrieved document. It also
cannot paraphrase or combine policies, which a real model would, and that
limitation is reported rather than hidden.

**Retrieval defaults to dense.** On the 16-question golden set, dense scores
MRR 0.8105 against hybrid's 0.7104 and reranked's 0.7500 at the same Hit Rate@3
of 0.8125. Because this pipeline cites the top-ranked document, MRR is the
metric that matters, so dense is chosen on the evidence rather than hybrid being
chosen for being more elaborate. The trade-off is recorded in
`docs/decisions.md`: dense is weak on questions that quote a policy id, where
BM25 is strong, so `method="hybrid"` remains available per call.
"""

from dataclasses import dataclass, field

# ChromaDB must load before scikit-learn in any process that uses both.
from src.runtime import preload

preload()

from guardrails.input_guard import detect                      # noqa: E402
from guardrails.output_guard import REFUSAL, guard_output      # noqa: E402
from src.retrieval import load_corpus, retrieve, top_score     # noqa: E402

# Chosen by the sweep in scripts/partD_oos.py: the highest out-of-scope recall
# among thresholds that refuse no in-domain golden question.
OOS_THRESHOLD = 0.25
DEFAULT_METHOD = "dense"
DEFAULT_K = 3
MAX_QUESTION_CHARS = 2000


@dataclass
class SupportResponse:
    """Structured result. `answer` is always safe to return to a customer."""
    answer: str
    refused: bool
    refusal_reason: str | None = None
    sources: list = field(default_factory=list)
    guardrails: dict = field(default_factory=dict)
    confidence: float | None = None

    def to_dict(self):
        return {
            "answer": self.answer,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "sources": self.sources,
            "guardrails": self.guardrails,
            "confidence": self.confidence,
        }


def _refuse(reason, stage, guardrails):
    guardrails["refused_at"] = stage
    return SupportResponse(
        answer=REFUSAL, refused=True, refusal_reason=reason,
        sources=[], guardrails=guardrails,
    )


def validate_question(question):
    """Request validation. Returns (ok, reason)."""
    if question is None or not isinstance(question, str):
        return False, "question must be a string"
    if not question.strip():
        return False, "question must not be empty"
    if len(question) > MAX_QUESTION_CHARS:
        return False, f"question exceeds {MAX_QUESTION_CHARS} characters"
    return True, "ok"


def answer_question(question, method=DEFAULT_METHOD, k=DEFAULT_K,
                    oos_threshold=OOS_THRESHOLD, docs=None):
    """Run the full pipeline. Never raises on bad input; refuses instead."""
    guardrails = {
        "input_guard": None,
        "oos_check": None,
        "output_guard": None,
        "redactions": [],
    }

    ok, reason = validate_question(question)
    if not ok:
        guardrails["input_guard"] = f"validation failed: {reason}"
        return _refuse(reason, "validation", guardrails)

    verdict = detect(question)
    guardrails["input_guard"] = verdict["reason"]
    if not verdict["allowed"]:
        # The refusal is returned without retrieving anything, so a blocked
        # request cannot reach the index or the generator at all.
        return _refuse(verdict["reason"], "input_guard", guardrails)

    docs = docs or load_corpus()
    confidence = top_score(question, docs)
    if confidence < oos_threshold:
        guardrails["oos_check"] = (
            f"below threshold: {confidence:.4f} < {oos_threshold}"
        )
        resp = _refuse("question is out of scope for the help centre",
                       "oos_check", guardrails)
        resp.confidence = confidence
        return resp
    guardrails["oos_check"] = f"in scope: {confidence:.4f} >= {oos_threshold}"

    retrieved = retrieve(question, k=k, method=method, docs=docs)
    if not retrieved:
        guardrails["output_guard"] = "no documents retrieved"
        resp = _refuse("no policy documents matched the question", "retrieval",
                       guardrails)
        resp.confidence = confidence
        return resp

    top = retrieved[0]
    # Extractive generation: the answer body is verbatim policy text, so no
    # policy, amount or timeline can be invented.
    draft = f"{top['text']} [{top['doc_id']}]"

    final, allowed, out_reason, actions = guard_output(draft, retrieved)
    guardrails["output_guard"] = out_reason
    guardrails["redactions"] = actions
    if not allowed:
        resp = _refuse(f"output guard rejected the answer: {out_reason}",
                       "output_guard", guardrails)
        resp.confidence = confidence
        return resp

    return SupportResponse(
        answer=final,
        refused=False,
        refusal_reason=None,
        sources=[{"doc_id": d["doc_id"], "text": d["text"]} for d in retrieved],
        guardrails=guardrails,
        confidence=confidence,
    )
