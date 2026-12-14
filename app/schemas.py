"""Pydantic request and response schemas for the serving API.

Kept separate from routing so the contracts can be read, tested and reused
without importing the application.

Field constraints mirror the cleaned training data: `items` is at least 1
because Part A removes `items == 0` as impossible, `distance_km` is positive for
the same reason, and `weather` and `city` and `payment_mode` are closed
enumerations taken from the generator rather than free text, so an unknown
category is rejected with 422 instead of silently becoming an unseen one-hot
column.
"""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Weather(str, Enum):
    clear = "clear"
    rain = "rain"
    heavy_rain = "heavy_rain"


class City(str, Enum):
    bengaluru = "Bengaluru"
    mumbai = "Mumbai"
    delhi = "Delhi"
    hyderabad = "Hyderabad"
    pune = "Pune"


class PaymentMode(str, Enum):
    upi = "upi"
    card = "card"
    cod = "cod"
    wallet = "wallet"


class OrderFeatures(BaseModel):
    """One order, as it is known at prediction time.

    `prep_time_min` and `rider_load` are accepted because the Part B leakage
    register treats them as available when the ETA is quoted: prep time is the
    restaurant's own estimate and rider load is a live platform metric, both
    known before dispatch. They are inputs, not outcomes. See
    reports/partB_eta_model.md section 2 and docs/model_card_eta.md.
    """
    model_config = {"extra": "forbid"}

    restaurant_id: int = Field(..., ge=1, description="Restaurant identifier")
    city: City
    items: int = Field(..., ge=1, description="Number of items; 0 is impossible")
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0, le=50)
    prep_time_min: float = Field(..., ge=0, le=180)
    rider_load: float = Field(..., ge=0, le=20)
    weather: Weather
    payment_mode: PaymentMode
    promo_used: int = Field(..., ge=0, le=1)
    order_ts: str = Field(..., description="ISO timestamp, e.g. 2026-02-14 19:30")


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    """Field names follow the brief: cancel_probability, flag, threshold,
    model_version. `flag` is the saved-threshold decision, not a separate
    model."""
    cancel_probability: float
    flag: bool
    threshold: float
    model_version: str


class SupportRequest(BaseModel):
    model_config = {"extra": "forbid"}
    question: str = Field(..., min_length=1, max_length=2000)


class SupportResponseModel(BaseModel):
    answer: str
    refused: bool
    refusal_reason: str | None = None
    sources: list[str] = []
    guardrails: dict[str, Any] = {}


class HealthResponse(BaseModel):
    status: str


class InfoResponse(BaseModel):
    service: str
    models: dict[str, Any]
    retrieval: dict[str, Any]
    data_version: str


class ErrorResponse(BaseModel):
    detail: str
