"""Relevance checks for the support assistant.

An answer can be an exact quotation with a valid citation and still not address
the question. For example, the question "I never received the paneer roll I paid
for" once returned the payout policy for restaurant partners. Groundedness shows
only that the text comes from a document and not that the document answers the
question.

Three mechanisms address this problem, in this order:

1. **Direct identifier search.** If the question contains a policy identifier,
   the policy is looked up directly. This rule depends on the form of the question
   and does not contain a fixed answer.

2. **Relevance score from a cross-encoder.** A bi-encoder processes the question
   and the document separately and compares their vectors. A cross-encoder
   processes both together and estimates whether the document answers the
   question. The model `cross-encoder/ms-marco-MiniLM-L-6-v2` is free, has a size
   of about 90 MB and runs on a CPU without an API key.

3. **Relevance threshold.** If the highest cross-encoder score is below a
   threshold, the assistant does not answer. This option is disabled by default.

The threshold was selected on `data/dev_questions.json`. The golden questions and
the out-of-scope questions were not used for this decision.
"""

import re

DOC_ID_RE = re.compile(r"\bZPOL-[A-Z]{2}-\d{2}\b", re.IGNORECASE)
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Selected by scripts/partD_tune_relevance.py on the development set. The
# results are in docs/verification_log.md.
ANSWERABILITY_THRESHOLD = -6.0

_encoder = None


def get_encoder():
    global _encoder
    if _encoder is None:
        from sentence_transformers import CrossEncoder
        _encoder = CrossEncoder(CROSS_ENCODER, device="cpu", max_length=256)
    return _encoder


def find_doc_id(question):
    """Return the policy identifier in the question in uppercase, or None."""
    m = DOC_ID_RE.search(question or "")
    return m.group(0).upper() if m else None


def score_pairs(question, docs):
    """Cross-encoder relevance score per document, same order as `docs`."""
    if not docs:
        return []
    pairs = [(question, d["text"]) for d in docs]
    return [float(s) for s in get_encoder().predict(pairs)]


def rerank(question, docs):
    """Sort the candidates by cross-encoder score, highest first.

    Returns (ordered_docs, ordered_scores).
    """
    scores = score_pairs(question, docs)
    order = sorted(range(len(docs)), key=lambda i: -scores[i])
    return [docs[i] for i in order], [scores[i] for i in order]


def is_answerable(best_score, threshold=ANSWERABILITY_THRESHOLD):
    return best_score >= threshold
