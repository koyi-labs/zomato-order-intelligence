"""Relevance functions of the support assistant.

An answer can be an exact quotation with a valid citation and still not address the
question. Groundedness shows only that the text comes from a document and not that
the document answers the question. This module provides three functions:

1. `find_doc_id` finds a policy identifier in the question, so that the policy can be
   looked up directly.
2. `rerank` sorts documents with a cross-encoder, which processes the question and the
   document together. It is the fourth retrieval method in Part D task 3. The model
   `cross-encoder/ms-marco-MiniLM-L-6-v2` is free, has a size of about 90 MB and runs
   on a CPU without an API key.
3. `score_pairs` returns the scores of the cross-encoder. The optional relevance
   threshold and the judge use them.

The threshold was selected on `data/dev_questions.json`. The golden questions and the
out-of-scope questions were not used for this decision. The API does not use the
threshold.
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
