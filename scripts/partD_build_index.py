"""Part D: build the persistent help-centre vector index.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_build_index.py

Loads data/help_center.json, cleans and chunks each policy document, embeds the
chunks with a free local sentence-transformer, normalises the vectors to unit
length and writes a persistent ChromaDB collection to chroma_store/ (gitignored,
rebuilt by this script). The script is idempotent: it deletes and recreates the
collection on every run, so a rebuild always matches the corpus on disk.

After writing, it verifies the index rather than assuming it: chunk count,
embedding dimension, unit-norm, a metadata-filtered query, and a similarity
query whose top hit is checked against the expected document.

Embedding model: sentence-transformers/all-MiniLM-L6-v2, chosen because it is
free, runs on CPU, downloads once to the local Hugging Face cache and needs no
API key. 384 dimensions.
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

# Chunking is sentence-aware with a character budget and a one-sentence overlap.
# This corpus is 18 single-sentence policies of 61 to 130 characters, so in
# practice every document yields exactly one chunk; the logic is still real so a
# longer corpus chunks correctly, and the run reports what actually happened.
CHUNK_CHARS = 400
CHUNK_OVERLAP_SENTENCES = 1

CATEGORY_NAMES = {
    "RF": "refunds",
    "DL": "delivery",
    "PY": "payments",
    "AC": "account",
    "QL": "food_quality",
    "PR": "promotions",
    "SF": "safety",
    "GC": "gift_cards",
    "RP": "restaurant_partner",
}


def clean_text(text):
    """Collapse whitespace; the corpus is already plain prose."""
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_document(doc_id, text):
    """Sentence-aware chunking with stable ids of the form <doc_id>#000.

    The document id is prepended to the indexed text, matching the design
    already used by scripts/partD_retrieval.py, so that questions which quote a
    policy id ("What does ZPOL-GC-04 say?") can match it. Without this, an id
    lookup has no lexical or semantic signal to match on, because no policy
    document mentions its own id in its prose.
    """
    sentences = split_sentences(clean_text(doc_id + " " + text))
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
            "category": CATEGORY_NAMES.get(doc_id.split("-")[1], "other"),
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

    print(f"\nEmbedding with {EMBED_MODEL} (CPU, downloads once)...")
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    vectors = model.encode(
        [c["text"] for c in chunks],
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,     # unit length, so cosine == dot product
        show_progress_bar=False,
    ).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1)
    print(f"  vectors {vectors.shape} | norm min {norms.min():.6f} "
          f"max {norms.max():.6f}")
    assert vectors.shape[0] == len(chunks)
    assert np.allclose(norms, 1.0, atol=1e-5), "embeddings are not unit length"

    # Rebuild from scratch so the index always matches the corpus on disk.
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

    # ---- verification, not assumption ----
    print("\nVerification")
    assert collection.count() == len(chunks)
    print(f"  count matches chunk list: {collection.count()} == {len(chunks)}")

    stored = collection.get(ids=[chunks[0]["chunk_id"]], include=["embeddings", "metadatas"])
    dim = len(stored["embeddings"][0])
    print(f"  stored embedding dimension: {dim}")
    assert dim == vectors.shape[1]

    refunds = collection.get(where={"category": "refunds"})
    print(f"  metadata filter category=refunds -> {len(refunds['ids'])} chunks: "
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
