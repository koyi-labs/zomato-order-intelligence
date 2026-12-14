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
from pathlib import Path

import numpy as np
from src.lexical import STOP, bm25_scores, metrics, rank_from_scores, rrf, tokens
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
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
