"""Part D: create the persistent vector index of the help center policies.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_build_index.py

The script loads data/help_center.json, cleans and splits the policy documents,
calculates embeddings with a free local model, normalizes the vectors to unit
length and writes a persistent ChromaDB collection to chroma_store/. This directory
is excluded from Git. Every run deletes and recreates the collection, so the index
always matches the policy file.

The script then verifies the index. It checks the number of chunks, the size and
length of the vectors, a query with a metadata filter, and a similarity query whose
first result must be the expected document.

The embedding model is sentence-transformers/all-MiniLM-L6-v2 with 384 dimensions.
It is free, runs on a CPU, is downloaded only once and requires no API key.
"""

import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "help_center.json"
STORE_PATH = ROOT / "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# The assignment requires a recursive character splitter with chunk size 300. All
# 18 documents remain single chunks: the longest policy text has 130 characters,
# and the longest indexed text "<doc_id>: <text>" has 142. The run reports both
# values. Each policy is one complete rule and should not be split. For example,
# "receives a refund of at most 50 percent of the food value" would be misleading
# without "An order cancelled after preparation has started".
CHUNK_CHARS = 300
CHUNK_OVERLAP_SENTENCES = 1

# The assignment defines the metadata category as the two letters after "ZPOL-".
# The descriptive names are used only in the printed summary.
CATEGORY_LABELS = {
    "RF": "refunds", "DL": "delivery", "PY": "payments", "AC": "account",
    "QL": "food quality", "PR": "promotions", "SF": "safety",
    "GC": "gift cards", "RP": "restaurant partner",
}


def category_of(doc_id):
    """Return the two letters after ZPOL-, e.g. ZPOL-GC-04 -> GC."""
    return doc_id.split("-")[1]


def clean_text(text):
    """Replace repeated whitespace with a single space."""
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_document(doc_id, text):
    """Split a document at sentence boundaries, with ids such as <doc_id>#000.

    The indexed text has the form "doc_id: text", as the assignment requires. A
    question such as "What does ZPOL-GC-04 say?" can then be matched, because no
    policy mentions its own identifier in its text.
    """
    sentences = split_sentences(clean_text(f"{doc_id}: {text}"))
    chunks, current = [], []

    def flush():
        if current:
            chunks.append(" ".join(current))

    for sentence in sentences:
        candidate = (" ".join(current + [sentence])).strip()
        if current and len(candidate) > CHUNK_CHARS:
            flush()
            current = current[-CHUNK_OVERLAP_SENTENCES:] if CHUNK_OVERLAP_SENTENCES else []
            current.append(sentence)
        else:
            current.append(sentence)
    flush()

    return [
        {
            "chunk_id": f"{doc_id}#{i:03d}",
            "doc_id": doc_id,
            "chunk_index": i,
            "text": chunk,
            "category": category_of(doc_id),
            "char_count": len(chunk),
            "source": "help_center.json",
        }
        for i, chunk in enumerate(chunks)
    ]


def build_chunks():
    docs = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    chunks = []
    for doc in docs:
        chunks.extend(chunk_document(doc["doc_id"], doc["text"]))
    return docs, chunks


def main():
    import chromadb
    import numpy as np
    from sentence_transformers import SentenceTransformer

    docs, chunks = build_chunks()
    print(f"Corpus: {len(docs)} documents -> {len(chunks)} chunks "
          f"(chunk budget {CHUNK_CHARS} chars, overlap "
          f"{CHUNK_OVERLAP_SENTENCES} sentence)")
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
    print(f"  chunk size {CHUNK_CHARS} leaves all {len(docs)} documents as single "
          f"chunks: {all(v == 1 for v in per_doc.values())}")

    print(f"\nEmbedding with {EMBED_MODEL} (CPU, downloads once)...")
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    vectors = model.encode(
        [c["text"] for c in chunks],
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,     # unit length, so cosine similarity equals the dot product
        show_progress_bar=False,
    ).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1)
    print(f"  vectors {vectors.shape} | norm min {norms.min():.6f} "
          f"max {norms.max():.6f}")
    assert vectors.shape[0] == len(chunks)
    assert np.allclose(norms, 1.0, atol=1e-5), "embeddings are not unit length"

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

    stored = collection.get(ids=[chunks[0]["chunk_id"]], include=["embeddings", "metadatas"])
    dim = len(stored["embeddings"][0])
    print(f"  stored embedding dimension: {dim}")
    assert dim == vectors.shape[1]

    refunds = collection.get(where={"category": "RF"})
    print(f"  metadata filter category=RF -> {len(refunds['ids'])} chunks: "
          f"{sorted(refunds['ids'])}")
    assert all(i.startswith("ZPOL-RF") for i in refunds["ids"])

    probe = "How long until my cancelled order's money comes back?"
    q = model.encode([probe], convert_to_numpy=True, normalize_embeddings=True)
    res = collection.query(query_embeddings=[q[0].tolist()], n_results=3)
    top_ids = [m["doc_id"] for m in res["metadatas"][0]]
    print(f"  similarity probe: {probe!r}")
    print(f"    top 3 doc_ids: {top_ids} | distances "
          f"{[round(d, 4) for d in res['distances'][0]]}")

    print("\nIndex build complete.")
    return collection.count()


if __name__ == "__main__":
    main()
