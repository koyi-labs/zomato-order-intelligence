"""Part D: create the persistent vector index of the help center policies.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_build_index.py

The script loads data/help_center.json, splits the policy documents,
calculates embeddings with a free local model, normalizes the vectors to unit
length and writes a persistent ChromaDB collection to chroma_store/. This directory
is excluded from Git. Every run deletes and recreates the collection, so the index
always matches the policy file.

The script then verifies the index. It checks the number of chunks, the size and
length of the vectors, and a query with a metadata filter. It also prints the result of
one similarity query without a filter.

The embedding model is sentence-transformers/all-MiniLM-L6-v2 with 384 dimensions.
It is free, runs on a CPU, is downloaded only once and requires no API key.
"""

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking import CHUNK_SIZE, split_text                           # noqa: E402
from src.retrieval import (                                               # noqa: E402
    COLLECTION, EMBED_MODEL, STORE_PATH, indexed_text, load_corpus,
)

EXPECTED_DIMENSION = 384
UNIT_LENGTH_TOLERANCE = 1e-6       # required by the assignment

# The assignment requires a recursive character splitter with chunk size 300. All
# 18 documents remain single chunks: the longest policy text has 130 characters,
# and the longest indexed text "<doc_id>: <text>" has 142. The run reports both
# values. Each policy is one complete rule and should not be split. For example,
# "receives a refund of at most 50 percent of the food value" would be misleading
# without "An order cancelled after preparation has started".


def category_of(doc_id):
    """Return the two letters after ZPOL-, e.g. ZPOL-GC-04 -> GC."""
    return doc_id.split("-")[1]


def build_chunks():
    """Split every indexed string. Returns (documents, chunks)."""
    docs = load_corpus()
    chunks = []
    for doc in docs:
        for i, text in enumerate(split_text(indexed_text(doc))):
            chunks.append({
                "chunk_id": f"{doc['doc_id']}#{i:03d}",
                "doc_id": doc["doc_id"],
                "chunk_index": i,
                "text": text,
                "category": category_of(doc["doc_id"]),
                "char_count": len(text),
                "source": "help_center.json",
            })
    return docs, chunks


def assert_unit_length(vectors, label):
    """Verify that every vector has length 1 within the required tolerance."""
    import numpy as np

    # The length is calculated in float64, so rounding in float32 is not added.
    norms = np.linalg.norm(np.asarray(vectors, dtype=np.float64), axis=1)
    worst = float(np.abs(norms - 1.0).max())
    print(f"  {label}: largest deviation from unit length {worst:.2e}")
    assert worst <= UNIT_LENGTH_TOLERANCE, f"{label}: vectors are not unit length"


def main():
    import chromadb
    import numpy as np
    from sentence_transformers import SentenceTransformer

    docs, chunks = build_chunks()
    print(f"Corpus: {len(docs)} documents -> {len(chunks)} chunks "
          f"(recursive character splitter, at most {CHUNK_SIZE} characters)")
    assert max(c["char_count"] for c in chunks) <= CHUNK_SIZE
    per_doc = {}
    for c in chunks:
        per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1
    multi = {k: v for k, v in per_doc.items() if v > 1}
    print(f"  documents yielding more than one chunk: {multi or 'none'}")
    print(f"  categories: {sorted({c['category'] for c in chunks})}")
    longest_text = max(len(d["text"]) for d in docs)
    longest_indexed = max(len(f"{d['doc_id']}: {d['text']}") for d in docs)
    print(f"  longest policy text: {longest_text} characters")
    print(f"  longest indexed string '<doc_id>: <text>': {longest_indexed} characters")
    for label, texts in (("policy text", [d["text"] for d in docs]),
                         ("indexed string", [indexed_text(d) for d in docs])):
        single = sum(split_text(t) == [t] for t in texts)
        print(f"  chunk size {CHUNK_SIZE}, {label}: {single} of {len(docs)} documents "
              f"remain single chunks")
        assert single == len(docs)

    print(f"\nEmbedding with {EMBED_MODEL} (CPU, downloads once)...")
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    vectors = model.encode(
        [c["text"] for c in chunks],
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,     # unit length, so cosine similarity equals the dot product
        show_progress_bar=False,
    ).astype(np.float32)
    print(f"  vectors {vectors.shape}")
    assert vectors.shape == (len(chunks), EXPECTED_DIMENSION)
    assert_unit_length(vectors, "calculated vectors")

    # Recreate the collection so that the index matches the policy file.
    if STORE_PATH.exists():
        shutil.rmtree(STORE_PATH)
    STORE_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(STORE_PATH))
    collection = client.create_collection(
        name=COLLECTION, metadata={"hnsw:space": "cosine"}
    )
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=[v.tolist() for v in vectors],
        metadatas=[
            {k: c[k] for k in ("doc_id", "chunk_index", "category",
                               "char_count", "source")}
            for c in chunks
        ],
    )
    print(f"\nIndex written: {STORE_PATH} | collection '{COLLECTION}' "
          f"count {collection.count()}")

    # ---- verification ----
    print("\nVerification")
    assert collection.count() == len(chunks)
    print(f"  count matches chunk list: {collection.count()} == {len(chunks)}")

    stored = collection.get(include=["embeddings"])["embeddings"]
    print(f"  stored embedding dimension: {len(stored[0])}")
    assert len(stored[0]) == EXPECTED_DIMENSION
    assert_unit_length(stored, "stored vectors")

    probe = "How long until my cancelled order's money comes back?"
    q = model.encode([probe], convert_to_numpy=True, normalize_embeddings=True)
    assert_unit_length(q, "query vector")

    refunds = collection.query(query_embeddings=[q[0].tolist()], n_results=len(docs),
                               where={"category": "RF"})
    print(f"  query restricted to category RF: {probe!r}")
    for meta, distance in zip(refunds["metadatas"][0], refunds["distances"][0]):
        print(f"    {meta['doc_id']} | similarity {1 - distance:.4f}")
    expected = {c["doc_id"] for c in chunks if c["category"] == "RF"}
    assert {m["doc_id"] for m in refunds["metadatas"][0]} == expected
    res = collection.query(query_embeddings=[q[0].tolist()], n_results=3)
    top_ids = [m["doc_id"] for m in res["metadatas"][0]]
    print(f"  same query without a filter, top 3: {top_ids} | similarities "
          f"{[round(1 - d, 4) for d in res['distances'][0]]}")

    print("\nIndex build complete.")
    return collection.count()


if __name__ == "__main__":
    main()
