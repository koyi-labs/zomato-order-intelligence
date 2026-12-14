"""Reusable retrieval over the help-centre policy index.

Separated from the evaluation scripts so the API, the RAG pipeline and the
golden-set evaluation all call one implementation instead of three.

Four methods, matching the Part D requirement:

* `dense`    - sentence-transformer embeddings served from the persistent
               ChromaDB collection built by `scripts/partD_build_index.py`.
* `bm25`     - Okapi BM25 (k1=1.5, b=0.75), reusing the implementation already
               written for `scripts/partD_retrieval.py` rather than copying it.
* `hybrid`   - reciprocal rank fusion of dense and BM25 rankings, k=60.
* `reranked` - hybrid, then the fused top candidates re-scored by exact token
               overlap with the question, ties broken by hybrid rank.

The reranker is the deterministic fallback, not a cross-encoder. A cross-encoder
would need a second model download and is only worth adding if the brief asks
for it; what matters for honesty is that the evaluation reports when reranking
changes nothing, which on this corpus it frequently does.

The embedding model and Chroma client are loaded once per process and cached,
because the API must not reload a model per request.
"""

import json
from pathlib import Path

from src.lexical import bm25_scores, rank_from_scores, rrf, tokens

ROOT = Path(__file__).resolve().parent.parent
STORE_PATH = ROOT / "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60
RERANK_POOL = 6

_model = None
_collection = None


def load_corpus():
    """The 18 policy documents, in corpus order."""
    return json.loads((ROOT / "data" / "help_center.json").read_text(encoding="utf-8"))


def indexed_text(doc):
    """Text as indexed: the document id prepended to its prose.

    The assignment specifies the indexed form "doc_id: text". Both the lexical
    and the dense side must use the same string or their rankings are not
    comparable, and questions quoting a policy id need the id present to match.
    """
    return f"{doc['doc_id']}: {doc['text']}"


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _model


def get_collection():
    """Open the persistent Chroma collection; raises if it was never built."""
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
    """Rank every corpus document by embedding similarity.

    Returns indices into `doc_ids`, best first. `category` applies Chroma's
    metadata filter, which is how a caller restricts retrieval to one policy
    area.
    """
    collection = get_collection()
    vector = get_model().encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    )[0]
    kwargs = {"query_embeddings": [vector.tolist()], "n_results": len(doc_ids)}
    if category is not None:
        kwargs["where"] = {"category": category}
    res = collection.query(**kwargs)
    position = {m["doc_id"]: i for i, m in enumerate(res["metadatas"][0])}
    # Documents the filter excluded keep a stable position behind the hits.
    return sorted(range(len(doc_ids)),
                  key=lambda i: position.get(doc_ids[i], len(doc_ids) + i))


def bm25_ranking(question, docs_tokens):
    return list(rank_from_scores(bm25_scores(docs_tokens, tokens(question))))


def hybrid_ranking(dense_rank, bm25_rank):
    fused = rrf([dense_rank, bm25_rank], k=RRF_K)
    seen = set(fused)
    tail = [i for i in dense_rank if i not in seen]
    return fused + tail


def reranked_ranking(question, hybrid_rank, docs_tokens):
    """Re-score the fused top pool by exact token overlap with the question."""
    q = set(tokens(question))
    pool = hybrid_rank[:RERANK_POOL]
    scored = sorted(
        enumerate(pool),
        key=lambda pair: (-len(q & set(docs_tokens[pair[1]])), pair[0]),
    )
    return [pool[i] for i, _ in scored] + hybrid_rank[RERANK_POOL:]


def all_rankings(question, docs=None):
    """Return {method: ranking} for the four methods, as corpus indices."""
    docs = docs or load_corpus()
    doc_ids = [d["doc_id"] for d in docs]
    docs_tokens = [tokens(indexed_text(d)) for d in docs]
    dense_rank = dense_ranking(question, doc_ids)
    bm25_rank = bm25_ranking(question, docs_tokens)
    hybrid_rank = hybrid_ranking(dense_rank, bm25_rank)
    return {
        "dense": dense_rank,
        "bm25": bm25_rank,
        "hybrid": hybrid_rank,
        "reranked": reranked_ranking(question, hybrid_rank, docs_tokens),
    }


def retrieve(question, k=3, method="hybrid", docs=None):
    """Top-k documents for the pipeline. Returns a list of corpus dicts."""
    docs = docs or load_corpus()
    ranking = all_rankings(question, docs)[method]
    return [docs[i] for i in ranking[:k]]


def top_score(question, docs=None):
    """Best dense cosine similarity for the question, used for OOS gating.

    Chroma returns cosine *distance*, so similarity is 1 - distance.
    """
    docs = docs or load_corpus()
    collection = get_collection()
    vector = get_model().encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    )[0]
    res = collection.query(query_embeddings=[vector.tolist()], n_results=1)
    return 1.0 - float(res["distances"][0][0])
