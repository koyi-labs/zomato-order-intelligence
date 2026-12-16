"""Load order of native libraries for processes with ChromaDB and scikit-learn.

Tests showed the following behavior (see docs/verification_log.md, Stage 2):

    from sklearn.pipeline import Pipeline   # first
    import chromadb
    ...collection.query(...)                -> exit code 139, segmentation fault

    import chromadb                         # first
    from sklearn.pipeline import Pipeline
    ...collection.query(...)                -> exit code 0, works

ChromaDB uses onnxruntime for its vector search, and scikit-learn contains its
own OpenMP runtime. On Windows, a query crashes the process if the runtime of
scikit-learn was initialized first. If ChromaDB is loaded first, both libraries
work, including in repeated alternating calls.

The function `preload()` ensures the correct order. Every process that uses both
the scikit-learn pipelines and the ChromaDB support assistant must call it before
it imports scikit-learn, joblib or any module that depends on them. This applies
to the FastAPI application, the evaluation scripts and the tests.

The setting `KMP_DUPLICATE_LIB_OK` would also prevent the crash. However, it
disables a safety check and can lead to incorrect numerical results, so it is not
used.
"""

import logging

_preloaded = False
_support_error = None


def support_unavailable():
    """Return the reason why the support assistant could not be loaded, or None."""
    return _support_error


def preload(with_model=False, warm=False):
    """Load the native retrieval libraries before scikit-learn is imported.

    `with_model` also imports sentence-transformers (and therefore torch).
    `warm` also initializes the embedding model, the Chroma collection and the
    cross-encoder, so that no native library has to be loaded later.

    The import order alone is not sufficient. If sentence-transformers is loaded
    after scikit-learn, the next Chroma query crashes with exit code 139. This
    occurred in the API when the embedding model was loaded with the first
    request. A process that uses both components should therefore call
    `preload(with_model=True, warm=True)` at startup, before joblib or pandas are
    imported.

    If the Chroma store is missing or a model cannot be downloaded, the problem is
    recorded and no error is raised. The prediction endpoints remain available,
    and the support pipeline returns a refusal. Loading must not be repeated
    later, because this could cause the crash described above.

    The function can be called repeatedly. It returns True only when it loads
    something for the first time.
    """
    global _preloaded, _support_error
    if _preloaded:
        return False
    import chromadb  # noqa: F401  - imported for its side effect: load order
    if with_model or warm:
        from sentence_transformers import SentenceTransformer  # noqa: F401
    if warm:
        # Initialize the models and do not only import them, because the crash
        # depends on the first initialization and not on the import.
        from src.relevance import get_encoder
        from src.retrieval import STORE_PATH, get_collection, get_model
        try:
            if not STORE_PATH.exists():       # verified before any download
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
    """Return True if scikit-learn is already loaded and preload() is too late."""
    import sys
    return any(m == "sklearn" or m.startswith("sklearn.") for m in sys.modules)
