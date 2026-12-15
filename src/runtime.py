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

import logging

_preloaded = False
_support_error = None


def support_unavailable():
    """Reason the support stack failed to warm, or None if it is usable."""
    return _support_error


def preload(with_model=False, warm=False):
    """Load the native retrieval stack before anything imports scikit-learn.

    `with_model` also imports sentence-transformers (and therefore torch).
    `warm` additionally instantiates the embedding model, the Chroma collection
    and the cross-encoder, so nothing native is left to load lazily later.

    Import order alone is not sufficient. Testing showed that loading
    sentence-transformers *after* scikit-learn crashes the next Chroma query
    with exit code 139, even from the main thread, and that a FastAPI request
    handler hit exactly this because the embedding model loaded lazily on the
    first request. Any process that serves both subsystems should therefore call
    `preload(with_model=True, warm=True)` at startup, before joblib or pandas
    pull scikit-learn in.

    If warming fails (no Chroma store, or the models cannot be downloaded) the
    failure is recorded instead of raised, so the ETA and cancellation endpoints
    still start. The support pipeline then refuses; it must not retry the load
    later, because a late native load is the crash described above.

    Idempotent. Returns True the first time it actually loads anything.
    """
    global _preloaded, _support_error
    if _preloaded:
        return False
    import chromadb  # noqa: F401  - imported for its side effect: load order
    if with_model or warm:
        from sentence_transformers import SentenceTransformer  # noqa: F401
    if warm:
        # Instantiate, do not merely import: the crash is triggered by the
        # first real initialisation, not by the import statement.
        from src.relevance import get_encoder
        from src.retrieval import STORE_PATH, get_collection, get_model
        try:
            if not STORE_PATH.exists():       # checked before any download
                raise FileNotFoundError("chroma_store is missing; run "
                                        "scripts/partD_build_index.py")
            get_model()
            get_collection()
            get_encoder()
        except Exception as exc:
            _support_error = f"{type(exc).__name__}: {exc}"
            logging.getLogger("zoi.runtime").warning(
                "support assistant unavailable, it will refuse: %s",
                _support_error)
    _preloaded = True
    return True


def sklearn_already_imported():
    """True if sklearn is in sys.modules, i.e. preload() would be too late."""
    import sys
    return any(m == "sklearn" or m.startswith("sklearn.") for m in sys.modules)
