"""Lexical retrieval primitives: tokenisation, Okapi BM25 and RRF.

Moved here out of `scripts/partD_retrieval.py` so that every caller shares one
implementation. There is a second, practical reason: this module imports only
the standard library and numpy. `scripts/partD_retrieval.py` also imports
scikit-learn for its TF-IDF baseline, and on Windows, importing scikit-learn in
the same process as ChromaDB's onnxruntime and then running an HNSW query
segmentation-faults, because the two ship conflicting OpenMP runtimes. Keeping
the primitives sklearn-free lets the dense retrieval path avoid that collision
entirely rather than suppressing it with KMP_DUPLICATE_LIB_OK.
"""

import math
import re
from collections import Counter

import numpy as np

STOP = set(
    "a an the is are was were i my me we you your it its this that "
    "what which who when where why how can do does did will would "
    "for of on in to from with and or but if then so as at by be "
    "been have has had not no yes get got".split()
)


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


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


def metrics(rankings, expected_indices):
    """Hit Rate@3 and MRR over parallel ranking / expected-index lists."""
    hits = 0
    reciprocal = 0.0
    for ranking, expected in zip(rankings, expected_indices):
        position = ranking.index(expected) + 1
        if position <= 3:
            hits += 1
        reciprocal += 1.0 / position
    n = len(expected_indices)
    return hits / n, reciprocal / n
