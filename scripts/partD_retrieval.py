"""Part D block 2: retrieval over help centre policy documents.

Methods compared on the 16 question golden set:
- dense: TF-IDF vectors with cosine similarity (free path, no download)
- bm25: Okapi BM25 implemented directly, k1=1.5, b=0.75
- hybrid: reciprocal rank fusion of dense and BM25 rankings, k=60
- reranked: hybrid top 6 re-scored by exact token overlap with the
  question, ties broken by hybrid rank

Metrics: Hit Rate at 3 and mean reciprocal rank (MRR).
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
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
    hits = 0
    reciprocal = 0.0
    for ranking, expected in zip(rankings, expected_indices):
        position = ranking.index(expected) + 1
        if position <= 3:
            hits += 1
        reciprocal += 1.0 / position
    n = len(expected_indices)
    return hits / n, reciprocal / n


def main():
    docs = json.loads((ROOT / "data" / "help_center.json").read_text())
    golden = json.loads((ROOT / "data" / "golden_set.json").read_text())
    doc_ids = [d["doc_id"] for d in docs]
    # Index the doc_id with the text so ID lookup questions can match.
    doc_texts = [d["doc_id"] + " " + d["text"] for d in docs]
    docs_tokens = [tokens(t) for t in doc_texts]

    vectorizer = TfidfVectorizer()
    doc_matrix = vectorizer.fit_transform(doc_texts)

    rankings = {"dense": [], "bm25": [], "hybrid": [], "reranked": []}
    expected_indices = []
    for item in golden:
        question = item["question"]
        expected_indices.append(doc_ids.index(item["expected_doc_id"]))
        q_tokens = tokens(question)

        dense_scores = cosine_similarity(
            vectorizer.transform([question]), doc_matrix
        )[0]
        dense_rank = rank_from_scores(dense_scores)
        bm25_rank = rank_from_scores(bm25_scores(docs_tokens, q_tokens))
        hybrid_rank = rrf([dense_rank, bm25_rank])

        head = hybrid_rank[:6]
        overlap = {
            i: len(set(q_tokens) & set(docs_tokens[i])) for i in head
        }
        reranked_head = sorted(
            head, key=lambda i: (-overlap[i], hybrid_rank.index(i))
        )
        reranked_rank = reranked_head + hybrid_rank[6:]

        rankings["dense"].append(dense_rank)
        rankings["bm25"].append(bm25_rank)
        rankings["hybrid"].append(hybrid_rank)
        rankings["reranked"].append(reranked_rank)

    print(f"docs {len(docs)} | golden questions {len(golden)}")
    for method in ["dense", "bm25", "hybrid", "reranked"]:
        hit3, mrr = metrics(rankings[method], expected_indices)
        print(f"{method}: Hit Rate@3 {hit3:.4f} | MRR {mrr:.4f}")

    print("reranked misses at rank 1:")
    for item, ranking, expected in zip(
        golden, rankings["reranked"], expected_indices
    ):
        if ranking[0] != expected:
            print(
                f"- expected {item['expected_doc_id']} at rank "
                f"{ranking.index(expected) + 1}, top {doc_ids[ranking[0]]}: "
                f"{item['question']}"
            )


if __name__ == "__main__":
    main()
