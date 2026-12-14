"""Answerability and relevance verification for the support assistant.

The problem this solves: the pipeline could return an answer that is verbatim
policy text with a valid citation and still not address the question at all.
"I never received the paneer roll I paid for" returned the restaurant partner
payout policy - perfectly grounded, completely irrelevant. Grounding proves the
text came from a document; it says nothing about whether that document answers
the question.

Three mechanisms, in the order they fire:

1. **Explicit document-id lookup.** If the question quotes a policy id, that is
   a lookup, not a semantic search. A regex on the question resolves it
   directly. This is a rule about the question's form, not a hardcoded answer
   for any particular question.

2. **Cross-encoder relevance scoring.** A bi-encoder embeds question and
   document separately and compares vectors, which rewards topical similarity.
   A cross-encoder reads the pair together and scores whether the document
   actually answers the question. `cross-encoder/ms-marco-MiniLM-L-6-v2` is
   free, ~90 MB, CPU-only and needs no API key, so it fits the project's
   free-path rule.

3. **An answerability gate.** If the best cross-encoder score is below a
   threshold, the pipeline must not answer. Returning a confidently irrelevant
   policy is worse than admitting the corpus does not cover the question.

The threshold is tuned on `data/dev_questions.json` and never on the golden set
or the out-of-scope set, both of which are held out for reporting.
"""

import re

DOC_ID_RE = re.compile(r"\bZPOL-[A-Z]{2}-\d{2}\b", re.IGNORECASE)
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Set by scripts/partD_tune_relevance.py on the development set. See
# docs/verification_log.md for the sweep that produced it.
ANSWERABILITY_THRESHOLD = -6.0

_encoder = None


def get_encoder():
    global _encoder
    if _encoder is None:
        from sentence_transformers import CrossEncoder
        _encoder = CrossEncoder(CROSS_ENCODER, device="cpu", max_length=256)
    return _encoder


def find_doc_id(question):
    """Return the policy id quoted in the question, upper-cased, or None."""
    m = DOC_ID_RE.search(question or "")
    return m.group(0).upper() if m else None


def score_pairs(question, docs):
    """Cross-encoder relevance score per document, same order as `docs`."""
    if not docs:
        return []
    pairs = [(question, d["text"]) for d in docs]
    return [float(s) for s in get_encoder().predict(pairs)]


def rerank(question, docs):
    """Reorder candidates by cross-encoder relevance, best first.

    Returns (ordered_docs, ordered_scores).
    """
    scores = score_pairs(question, docs)
    order = sorted(range(len(docs)), key=lambda i: -scores[i])
    return [docs[i] for i in order], [scores[i] for i in order]


def is_answerable(best_score, threshold=ANSWERABILITY_THRESHOLD):
    return best_score >= threshold
