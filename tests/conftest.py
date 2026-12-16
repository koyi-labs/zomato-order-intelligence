"""Load the native libraries in the safe order before pytest imports any test file.

ChromaDB and the embedding model must be initialized before scikit-learn. Without this
file, the result would depend on which test files are selected (src/runtime.py).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.runtime import preload  # noqa: E402

preload(with_model=True, warm=True)
