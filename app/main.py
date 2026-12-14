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
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.schemas import (
    CancelRiskResponse, EtaResponse, HealthResponse, InfoResponse,
    OrderFeatures, SupportRequest, SupportResponseModel,
)
from app.services import load_bundle, get_bundle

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
    try:
        eta = b.predict_eta(features)
    except Exception:
        logger.exception("eta prediction failed")
        raise HTTPException(status_code=500, detail="prediction failed")
    return {"eta_minutes": eta, "model_version": b.eta_version}


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def predict_cancel_risk(features: OrderFeatures):
    b = get_bundle()
    try:
        proba, flag = b.predict_cancel(features)
    except Exception:
        logger.exception("cancellation prediction failed")
        raise HTTPException(status_code=500, detail="prediction failed")
    return {
        "cancel_probability": proba,
        "flag": flag,
        "threshold": b.threshold,
        "model_version": b.cancel_version,
    }


@app.post("/support/ask", response_model=SupportResponseModel)
def support_ask(payload: SupportRequest):
    try:
        result = answer_question(payload.question)
    except Exception:
        logger.exception("support pipeline failed")
        raise HTTPException(status_code=500, detail="support request failed")
    return {
        "answer": result.answer,
        "refused": result.refused,
        "refusal_reason": result.refusal_reason,
        "sources": [s["doc_id"] for s in result.sources],
        "guardrails": result.guardrails,
    }
