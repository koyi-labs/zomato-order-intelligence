"""Native-library load order for processes that use both ChromaDB and sklearn.

The problem, established by test (see docs/verification_log.md, Stage 2):

    from sklearn.pipeline import Pipeline   # first
    import chromadb
    ...collection.query(...)                -> exit code 139, segmentation fault

    import chromadb                         # first
    from sklearn.pipeline import Pipeline
    ...collection.query(...)                -> exit code 0, works

ChromaDB's vector search runs through onnxruntime, and scikit-learn ships its
own OpenMP runtime. On Windows, when scikit-learn's runtime is initialised
first, the later HNSW query crashes the process. Loading ChromaDB first leaves
both usable, including repeated mixed prediction and retrieval calls.

`preload()` makes that order explicit instead of depending on which module
happens to be imported first. Any process that serves both the sklearn
prediction pipelines and the ChromaDB support assistant - the FastAPI app, the
evaluation scripts, the test suite - must call it before importing sklearn,
joblib or anything that pulls them in.

This is a load-order fix, not a suppression: `KMP_DUPLICATE_LIB_OK` and similar
overrides let conflicting runtimes coexist by disabling a safety check, which
can produce wrong numerical results rather than an honest crash. Ordering the
imports avoids the conflict instead of hiding it.
"""

_preloaded = False


def preload(with_model=False):
    """Import ChromaDB (and optionally the embedding model) before sklearn.

    Idempotent. Returns True the first time it actually loads anything.
    """
    global _preloaded
    if _preloaded:
        return False
    import chromadb  # noqa: F401  - imported for its side effect: load order
    if with_model:
        from sentence_transformers import SentenceTransformer  # noqa: F401
    _preloaded = True
    return True


def sklearn_already_imported():
    """True if sklearn is in sys.modules, i.e. preload() would be too late."""
    import sys
    return any(m == "sklearn" or m.startswith("sklearn.") for m in sys.modules)
