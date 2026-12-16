"""Pipeline of the support assistant.

The Part D evaluation scripts and the Part E API use the same implementation, so
the evaluated system is identical to the deployed system.

Steps, in order:

    request validation
    -> input guard            (prompt injection, harmful content, length)
    -> out-of-scope detection (dense similarity with the policy index)
    -> retrieval              (top-k policies)
    -> answer                 (exact policy text with a citation)
    -> source attribution
    -> output guard           (personal data, then groundedness)
    -> structured response

**Answer generator.** The generator is a deterministic stub and not a language
model. It returns the text of the retrieved policy followed by the document
identifier. It requires no download or API key and cannot invent a policy, because
the complete answer comes from a retrieved document. It also cannot paraphrase or
combine policies, which is reported as a limitation.

**Retrieval.** By default, a cross-encoder reorders the hybrid candidates. The
hybrid method has the highest Hit Rate at 3 and MRR of the four methods on the
golden questions. For the final answers, the dense, hybrid and reranked methods all
cite the expected policy for 13 of 16 questions, because the cross-encoder selects
the first document from ten candidates in each case. The results are in
reports/partD_support_assistant.md.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

# ChromaDB must load before scikit-learn in any process that uses both.
from src.runtime import preload, support_unavailable

preload()

from guardrails.input_guard import SELF_HARM_RESPONSE, detect  # noqa: E402
from guardrails.output_guard import REFUSAL, guard_output      # noqa: E402
from src.relevance import (                                    # noqa: E402
    ANSWERABILITY_THRESHOLD, find_doc_id, rerank, score_pairs,
)
from src.retrieval import load_corpus, retrieve, top_score     # noqa: E402

# Selected by scripts/partD_oos.py with the rule in the assignment: the highest
# combined rate, (golden answered + OOS refused) / 24, and the lower threshold in
# the event of a tie. The values 0.30 and 0.35 both achieve 21/24 = 0.8750, so
# 0.30 is used. At 0.30, all 16 golden questions are answered and 5 of 8
# out-of-scope questions are refused.
OOS_THRESHOLD = 0.30

# The relevance threshold is disabled by default. It was selected on the
# development set (-6.0). On the golden set, it increases the precision among
# answered questions from 0.8125 to 0.9091 but refuses 5 of 16 answerable
# questions. The overall rate of correct citations therefore decreases from 0.8125
# to 0.6250. The option relevance_threshold=ANSWERABILITY_THRESHOLD enables it. The
# development set of 16 questions was probably too small to select the threshold
# reliably. The threshold was not changed to fit the golden set.
GATE_DISABLED = -1e9

# Determines whether the cross-encoder reorders the candidates before the cited
# document is selected. Both options were evaluated on the golden set
# (docs/verification_log.md).
USE_CROSS_ENCODER = True
DEFAULT_METHOD = "hybrid"
DEFAULT_K = 3
# Number of candidates that the cross-encoder receives.
CANDIDATE_POOL = 10
MAX_QUESTION_CHARS = 2000
RAG_PROMPT = (Path(__file__).resolve().parent.parent / "prompts"
              / "rag_answer.txt").read_text(encoding="utf-8")


def build_prompt(question, retrieved):
    """Fill prompts/rag_answer.txt with the retrieved policies, best first."""
    context = "\n".join(f"{d['doc_id']}: {d['text']}" for d in retrieved)
    return RAG_PROMPT.replace("{context}", context).replace("{question}", question)


def generate_extractive(prompt):
    """Return the first policy in the context (deterministic stub).

    The stub reads the same prompt as a language model would. The context comes
    before the question, so text in the question cannot be mistaken for a policy.
    """
    context = prompt.split("Context:\n", 1)[1]
    first = re.match(r"(ZPOL-[A-Z]{2}-\d{2}): (.+)", context)
    return f"{first.group(2)} [{first.group(1)}]" if first else REFUSAL


@dataclass
class SupportResponse:
    """Structured result. The guards have already checked `answer`."""
    answer: str
    refused: bool
    refusal_reason: str | None = None
    sources: list = field(default_factory=list)
    guardrails: dict = field(default_factory=dict)
    confidence: float | None = None
    relevance: float | None = None

    def to_dict(self):
        return {
            "answer": self.answer,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "sources": self.sources,
            "guardrails": self.guardrails,
            "confidence": self.confidence,
            "relevance": self.relevance,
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
                    oos_threshold=OOS_THRESHOLD, docs=None,
                    relevance_threshold=GATE_DISABLED,
                    use_cross_encoder=USE_CROSS_ENCODER):
    """Run the complete pipeline. Invalid input leads to a refusal and not an error."""
    guardrails = {
        "input_guard": None,
        "oos_check": None,
        "relevance": None,
        "output_guard": None,
        "redactions": [],
    }

    ok, reason = validate_question(question)
    if not ok:
        guardrails["input_guard"] = f"validation failed: {reason}"
        return _refuse(reason, "validation", guardrails)

    verdict = detect(question)
    guardrails["input_guard"] = verdict["reason"]
    if verdict["reason"] == "self-harm support":
        # The supportive response is neither a refusal nor a policy answer. It has
        # no citation, so it is returned before the output guard, which requires
        # one.
        guardrails["refused_at"] = "self_harm_support"
        return SupportResponse(
            answer=SELF_HARM_RESPONSE, refused=True,
            refusal_reason="self-harm support response issued",
            sources=[], guardrails=guardrails,
        )
    if not verdict["allowed"]:
        # The refusal is returned before retrieval, so a blocked request does
        # not reach the index or the generator.
        return _refuse(verdict["reason"], "input_guard", guardrails)

    if support_unavailable():
        return _refuse("knowledge index unavailable", "index_unavailable",
                       guardrails)

    docs = docs or load_corpus()
    confidence = top_score(question, docs)
    if confidence < oos_threshold:
        guardrails["oos_check"] = (
            f"below threshold: {confidence:.4f} < {oos_threshold}"
        )
        resp = _refuse("question is out of scope for the help center",
                       "oos_check", guardrails)
        resp.confidence = confidence
        return resp
    guardrails["oos_check"] = f"in scope: {confidence:.4f} >= {oos_threshold}"

    # If the question contains a policy identifier, the policy is looked up
    # directly. This rule depends on the form of the question and does not
    # contain a fixed answer.
    quoted_id = find_doc_id(question)
    lookup_hit = [d for d in docs if d["doc_id"] == quoted_id] if quoted_id else []
    if lookup_hit:
        retrieved = lookup_hit + [
            d for d in retrieve(question, k=k, method=method, docs=docs)
            if d["doc_id"] != quoted_id
        ][: max(k - 1, 0)]
        guardrails["relevance"] = f"explicit document-id lookup: {quoted_id}"
        relevance_score = None
    else:
        candidates = retrieve(question, k=CANDIDATE_POOL, method=method, docs=docs)
        if not candidates:
            guardrails["output_guard"] = "no documents retrieved"
            resp = _refuse("no policy documents matched the question",
                           "retrieval", guardrails)
            resp.confidence = confidence
            return resp
        # Relevance check: a bi-encoder measures whether the topics are similar. A
    # cross-encoder estimates whether the document answers the question.
        if use_cross_encoder:
            ordered, scores = rerank(question, candidates)
            relevance_score = scores[0]
            guardrails["relevance"] = (
                f"cross-encoder best score {relevance_score:.4f}"
            )
        else:
            # Keep the order of the retrieval method. The relevance score is
        # calculated for the report only.
            ordered = candidates
            relevance_score = score_pairs(question, candidates[:1])[0]
            guardrails["relevance"] = (
                f"retriever order kept, relevance {relevance_score:.4f}"
            )
        if relevance_score < relevance_threshold:
            guardrails["relevance"] = (
                f"not answerable: cross-encoder best score "
                f"{relevance_score:.4f} < {relevance_threshold}"
            )
            resp = _refuse(
                "the help center does not contain an answer to this question",
                "relevance", guardrails)
            resp.confidence = confidence
            return resp
        retrieved = ordered[:k]

    if not retrieved:
        guardrails["output_guard"] = "no documents retrieved"
        resp = _refuse("no policy documents matched the question", "retrieval",
                       guardrails)
        resp.confidence = confidence
        return resp

    # The answer is the exact policy text, so no policy, amount or time limit
    # can be invented.
    draft = generate_extractive(build_prompt(question, retrieved))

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
        relevance=relevance_score,
    )


def answer(question):
    """Answer one question with the default settings."""
    return answer_question(question)
