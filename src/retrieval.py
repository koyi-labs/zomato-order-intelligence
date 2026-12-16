"""Retrieval functions for the help center policies.

The API, the support pipeline and the evaluation scripts use the same
implementation. It provides the four methods that Part D requires:

* `dense`    - sentence embeddings in the persistent ChromaDB collection created
               by `scripts/partD_build_index.py`
* `bm25`     - Okapi BM25 (k1=1.5, b=0.75) over `[a-z0-9]+` tokens, which returns
               only documents with a positive score
* `hybrid`   - reciprocal rank fusion of the top 10 of both rankings, k=60
* `reranked` - the hybrid top 10 reordered by a cross-encoder
               (`cross-encoder/ms-marco-MiniLM-L-6-v2`)

The embedding model and the Chroma client are loaded once for each process and
reused, because loading them for every request would be too slow.
"""

import json
from pathlib import Path

from src.lexical import bm25_scores, rank_from_scores, rrf, tokens

ROOT = Path(__file__).resolve().parent.parent
STORE_PATH = ROOT / "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
METHODS = ("dense", "bm25", "hybrid", "reranked")
RRF_K = 60
FUSION_TOP = 10      # number of documents from each ranking used for fusion
RERANK_POOL = 10     # number of hybrid results that the cross-encoder reorders

_model = None
_collection = None


def load_corpus():
    """Return the 18 policy documents in their original order."""
    return json.loads((ROOT / "data" / "help_center.json").read_text(encoding="utf-8"))


def indexed_text(doc):
    """Return the indexed text, which begins with the document identifier.

    The assignment requires the form "doc_id: text". The word-based and dense
    methods use the same text so that their rankings are comparable. The
    identifier is included because a question may quote it.
    """
    return f"{doc['doc_id']}: {doc['text']}"


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _model


def get_collection():
    """Open the persistent Chroma collection. Raises an error if it does not exist."""
    global _collection
    if _collection is None:
        import chromadb
        if not STORE_PATH.exists():
            raise FileNotFoundError(
                f"{STORE_PATH} does not exist. Run "
                "'PYTHONPATH=. python scripts/partD_build_index.py' first."
            )
        client = chromadb.PersistentClient(path=str(STORE_PATH))
        _collection = client.get_collection(COLLECTION)
    return _collection


def index_available():
    try:
        get_collection()
        return True
    except Exception:
        return False


def dense_ranking(question, doc_ids, category=None):
    """Rank all documents by the similarity of their embeddings.

    Returns indices into `doc_ids`, best first. `category` limits the search to
    one policy area with the metadata filter of Chroma. The result then contains
    only the documents in that category.
    """
    collection = get_collection()
    vector = get_model().encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    )[0]
    kwargs = {"query_embeddings": [vector.tolist()], "n_results": len(doc_ids)}
    if category is not None:
        kwargs["where"] = {"category": category}
    res = collection.query(**kwargs)
    index_of = {doc_id: i for i, doc_id in enumerate(doc_ids)}
    return [index_of[m["doc_id"]] for m in res["metadatas"][0]]


def bm25_ranking(question, docs_tokens):
    """Return a BM25 ranking of the documents with a positive score.

    The assignment requires this limit. A score of zero means that the document
    contains none of the words in the question, so any rank would be arbitrary.
    The returned list can therefore be short or empty, and a document that is not
    included counts as a miss.
    """
    scores = bm25_scores(docs_tokens, tokens(question))
    ordered = list(rank_from_scores(scores))
    return [i for i in ordered if scores[i] > 0]


def hybrid_ranking(dense_rank, bm25_rank):
    """Reciprocal rank fusion of the top 10 of each ranking, k=60."""
    fused = rrf([dense_rank[:FUSION_TOP], bm25_rank[:FUSION_TOP]], k=RRF_K)
    seen = set(fused)
    tail = [i for i in dense_rank if i not in seen]
    return fused + tail


def reranked_ranking(question, hybrid_rank, docs):
    """Reorder the hybrid top 10 with a cross-encoder."""
    from src.relevance import rerank as cross_rerank

    pool = hybrid_rank[:RERANK_POOL]
    if not pool:
        return list(hybrid_rank)
    ordered_docs, _ = cross_rerank(question, [docs[i] for i in pool])
    index_of = {docs[i]["doc_id"]: i for i in pool}
    return [index_of[d["doc_id"]] for d in ordered_docs] + hybrid_rank[RERANK_POOL:]


def all_rankings(question, docs=None):
    """Return {method: ranking} for the four methods, as corpus indices."""
    docs = docs or load_corpus()
    return {m: ranking_for(question, m, docs) for m in METHODS}


def ranking_for(question, method, docs):
    """Return the ranking of one method and calculate only what that method needs."""
    if method not in METHODS:
        raise ValueError(f"unknown retrieval method: {method!r}")
    if method == "bm25":
        return bm25_ranking(question, [tokens(indexed_text(d)) for d in docs])
    dense_rank = dense_ranking(question, [d["doc_id"] for d in docs])
    if method == "dense":
        return dense_rank
    hybrid_rank = hybrid_ranking(dense_rank, ranking_for(question, "bm25", docs))
    if method == "hybrid":
        return hybrid_rank
    return reranked_ranking(question, hybrid_rank, docs)


def retrieve(question, k=3, method="dense", docs=None):
    """Return the top-k documents as a list of dictionaries."""
    docs = docs or load_corpus()
    return [docs[i] for i in ranking_for(question, method, docs)[:k]]


def top_score(question, docs=None):
    """Return the highest cosine similarity, used to detect out-of-scope questions.

    Chroma returns the cosine distance, so the similarity is 1 - distance.
    """
    docs = docs or load_corpus()
    collection = get_collection()
    vector = get_model().encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    )[0]
    res = collection.query(query_embeddings=[vector.tolist()], n_results=1)
    return 1.0 - float(res["distances"][0][0])
