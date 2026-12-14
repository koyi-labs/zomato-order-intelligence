"""Reusable retrieval over the help-centre policy index.

Separated from the evaluation scripts so the API, the RAG pipeline and the
golden-set evaluation all call one implementation instead of three.

Four methods, matching the Part D requirement:

* `dense`    - sentence-transformer embeddings served from the persistent
               ChromaDB collection built by `scripts/partD_build_index.py`.
* `bm25`     - Okapi BM25 (k1=1.5, b=0.75) over `[a-z0-9]+` tokens, returning
               only documents with a positive score, as the brief requires.
* `hybrid`   - reciprocal rank fusion of the top 10 of each ranking, k=60.
* `reranked` - the hybrid top 10 re-ordered by a genuine cross-encoder
               (`cross-encoder/ms-marco-MiniLM-L-6-v2`), not a lexical proxy.

An earlier version used token overlap for row (d). That is a lexical re-scorer,
not a cross-encoder, and reporting it as one would misrepresent the method, so
it was replaced with the real model. `src/lexical.py` still holds the lexical
primitives, which BM25 and the fusion use.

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
FUSION_TOP = 10      # top 10 of each ranking are fused, per the brief
RERANK_POOL = 10     # the hybrid top 10 is what the cross-encoder re-orders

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
    """BM25 ranking containing ONLY documents with a positive score.

    The brief requires returning only positive-scoring documents, and this is
    not cosmetic. A zero score means no query token occurs in the document at
    all, so any position assigned to it is arbitrary. On this corpus 14 of the
    16 golden questions have fewer than 10 positive-scoring documents and 3 have
    none, so padding the list to a full permutation would credit BM25 with
    retrieving documents it never matched. The returned list may therefore be
    short or empty, and a document absent from it is a genuine miss.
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
    """Re-order the hybrid top 10 with a genuine cross-encoder.

    An earlier version re-scored by exact token overlap. That is a lexical
    re-scorer, not a cross-encoder, and reporting it as row (d) would
    misrepresent the method, so it now calls the real model.
    """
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
    doc_ids = [d["doc_id"] for d in docs]
    docs_tokens = [tokens(indexed_text(d)) for d in docs]
    dense_rank = dense_ranking(question, doc_ids)
    bm25_rank = bm25_ranking(question, docs_tokens)
    hybrid_rank = hybrid_ranking(dense_rank, bm25_rank)
    return {
        "dense": dense_rank,
        "bm25": bm25_rank,
        "hybrid": hybrid_rank,
        "reranked": reranked_ranking(question, hybrid_rank, docs),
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
