"""Word-based retrieval functions: tokenization, Okapi BM25 and rank fusion.

All callers share this implementation. The module imports only the standard
library and numpy and intentionally does not import scikit-learn. On Windows, a
ChromaDB query can crash if scikit-learn was imported first, because the two
packages use conflicting OpenMP libraries. Dense retrieval can therefore use
these functions without this conflict and without KMP_DUPLICATE_LIB_OK.
"""

import math
import re
from collections import Counter

import numpy as np

def tokens(text):
    """Split a text at every character that is not a letter or digit.

    This is the rule in the assignment. ZPOL-GC-04 becomes zpol, gc and 04, and no
    word is removed. An earlier version also removed common words such as "the",
    which the assignment does not specify.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def rank_from_scores(scores):
    return list(np.argsort(-np.asarray(scores), kind="stable"))


def bm25_scores(docs_tokens, query_tokens, k1=1.5, b=0.75):
    n = len(docs_tokens)
    avg_len = sum(len(d) for d in docs_tokens) / n
    df = Counter()
    for doc in docs_tokens:
        df.update(set(doc))
    scores = []
    for doc in docs_tokens:
        tf = Counter(doc)
        score = 0.0
        for term in query_tokens:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + k1 * (1 - b + b * len(doc) / avg_len)
            score += idf * tf[term] * (k1 + 1) / denom
        scores.append(score)
    return scores


def rrf(rankings, k=60):
    scores = Counter()
    for ranking in rankings:
        for position, doc_index in enumerate(ranking, start=1):
            scores[doc_index] += 1.0 / (k + position)
    return [doc for doc, _ in scores.most_common()]


def rank_of(ranking, expected, top_n=10):
    """Return the position of the expected document, or None for a miss.

    A document is a miss if it is absent from the ranking or below `top_n`. BM25 returns
    only documents with a positive score, so an expected document can be absent.
    """
    try:
        position = list(ranking).index(expected) + 1
    except ValueError:
        return None
    return position if position <= top_n else None


def hit_rate_and_mrr(ranks, k=3):
    """Return (Hit Rate at k, Mean Reciprocal Rank). A miss counts as 0 in both."""
    hits = sum(r is not None and r <= k for r in ranks)
    reciprocal = sum(1.0 / r for r in ranks if r is not None)
    return hits / len(ranks), reciprocal / len(ranks)
