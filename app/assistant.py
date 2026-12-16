"""Callable functions of the support assistant.

    from app.assistant import answer, classify_ticket

`answer(question)` runs the guarded retrieval pipeline and returns a
SupportResponse. `classify_ticket(text, prompt, model)` labels one ticket. Both are
implemented in src/, so the evaluation scripts and the API use the same code.
"""

# ChromaDB must be loaded before any module that imports scikit-learn (src/runtime.py).
from src.runtime import preload

preload(with_model=True, warm=True)      # the same call as app/services.py

from src.support_pipeline import DEFAULT_METHOD, answer, answer_question  # noqa: E402
from src.triage import classify_ticket                                    # noqa: E402

__all__ = ["DEFAULT_METHOD", "answer", "answer_question", "classify_ticket"]
