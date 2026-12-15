"""FastAPI application for the Zomato Order Intelligence platform.

Run from the repository root:
    PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000

Routing only. Schemas live in app/schemas.py, model loading and prediction in
app/services.py, and the support assistant in src/support_pipeline.py, so the
same code the API serves is the code the Part D evaluations measured.

Error handling returns structured messages and never a stack trace: unexpected
exceptions are logged server-side and answered with a generic 500, because a
traceback can disclose file paths and library versions.
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.schemas import (
    CancelRiskResponse, EtaResponse, HealthResponse, InfoResponse,
    OrderFeatures, SupportRequest, SupportResponseModel,
)
from app.services import load_bundle, get_bundle
from mlops.monitoring import monitor

logger = logging.getLogger("zoi.api")

# Imported after app.services so ChromaDB is already loaded before sklearn.
from src.support_pipeline import DEFAULT_METHOD, answer_question  # noqa: E402


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once at startup; never per request."""
    load_bundle()
    logger.info("models loaded")
    yield
    # Nothing to release: the pipelines are in-memory objects and the Chroma
    # client is process-wide and read-only.


app = FastAPI(
    title="Zomato Order Intelligence",
    description=(
        "ETA prediction, cancellation risk and a grounded support assistant. "
        "All data is synthetic; this is an academic exercise and not a real "
        "Zomato service."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500,
                        content={"detail": "internal error"})


@app.get("/")
def root():
    return {
        "service": "zomato-order-intelligence",
        "version": "1.0.0",
        "endpoints": ["/health", "/info", "/predict/eta",
                      "/predict/cancel-risk", "/support/ask", "/docs"],
        "note": "synthetic data, academic project",
    }


@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


@app.get("/info", response_model=InfoResponse)
def info():
    b = get_bundle()
    return {
        "service": "zomato-order-intelligence",
        "models": {
            "eta": {
                "artifact": "models/eta_pipeline.joblib",
                "version": b.eta_version,
                "algorithm": "Lasso regression in a leak-free pipeline",
                "restaurant_freq_counts": b.freq_counts_size,
                "numeric_features": b.numeric_features,
                "categorical_features": b.categorical_features,
            },
            "cancel_risk": {
                "artifact": "models/cancel_pipeline.joblib",
                "version": b.cancel_version,
                "algorithm": "logistic regression",
                "threshold": b.threshold,
                "threshold_basis": b.threshold_doc.get("chosen_on"),
                "numeric_features": b.numeric_features,
                "categorical_features": b.categorical_features,
            },
        },
        "retrieval": {
            "method": DEFAULT_METHOD,
            "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "index": "chroma_store/help_center",
        },
        "data_version": b.data_version,
    }


@app.post("/predict/eta", response_model=EtaResponse)
def predict_eta(features: OrderFeatures):
    b = get_bundle()
    started = time.perf_counter()
    try:
        eta = b.predict_eta(features)
    except Exception as exc:
        logger.exception("eta prediction failed")
        monitor.log_prediction(
            "/predict/eta", None, None,
            (time.perf_counter() - started) * 1000, b.eta_version,
            error=type(exc).__name__)
        raise HTTPException(status_code=500, detail="prediction failed")
    monitor.log_prediction(
        "/predict/eta", round(eta, 4), b.eta_confidence(eta),
        (time.perf_counter() - started) * 1000, b.eta_version)
    return {"eta_minutes": eta, "model_version": b.eta_version}


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def predict_cancel_risk(features: OrderFeatures):
    b = get_bundle()
    started = time.perf_counter()
    try:
        proba, flag = b.predict_cancel(features)
    except Exception as exc:
        logger.exception("cancellation prediction failed")
        monitor.log_prediction(
            "/predict/cancel-risk", None, None,
            (time.perf_counter() - started) * 1000, b.cancel_version,
            error=type(exc).__name__)
        raise HTTPException(status_code=500, detail="prediction failed")
    monitor.log_prediction(
        "/predict/cancel-risk", int(flag), round(proba, 6),
        (time.perf_counter() - started) * 1000, b.cancel_version, flagged=flag)
    return {
        "cancel_probability": proba,
        "flag": flag,
        "threshold": b.threshold,
        "model_version": b.cancel_version,
    }


@app.post("/support/ask", response_model=SupportResponseModel)
def support_ask(payload: SupportRequest):
    started = time.perf_counter()
    try:
        result = answer_question(payload.question)
    except Exception as exc:
        logger.exception("support pipeline failed")
        monitor.log_prediction(
            "/support/ask", None, None,
            (time.perf_counter() - started) * 1000, "support-pipeline",
            error=type(exc).__name__)
        raise HTTPException(status_code=500, detail="support request failed")
    # The question and answer are deliberately not logged; only whether the
    # pipeline refused and how confident retrieval was.
    monitor.log_prediction(
        "/support/ask", "refused" if result.refused else "answered",
        round(result.confidence, 6) if result.confidence is not None else None,
        (time.perf_counter() - started) * 1000, "support-pipeline")
    return {
        "answer": result.answer,
        "refused": result.refused,
        "refusal_reason": result.refusal_reason,
        "sources": [s["doc_id"] for s in result.sources],
        "guardrails": result.guardrails,
    }
