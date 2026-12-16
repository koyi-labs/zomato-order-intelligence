"""Request and response schemas of the API (Pydantic).

The limits match the cleaned training data. `items` must be at least 1 and
`distance_km` must be positive, because Part A removes impossible values. The fields
`city`, `weather` and `payment_mode` accept only the categories in the training data. A
request with an unknown category or an invalid timestamp is rejected with 422.
"""

from datetime import datetime
from enum import Enum
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field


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


def _local_timestamp(value):
    """Convert an ISO 8601 timestamp in local order time to a datetime.

    Numbers are rejected, because Pydantic would otherwise interpret them as Unix
    time. A date without a time is rejected, because it would be read as midnight and
    the model uses the hour. Time zones are rejected, because the training data
    contains local times without a time zone.
    """
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and ":" in value:
        parsed = datetime.fromisoformat(value.strip())
    else:
        raise ValueError("order_ts must be text in the form YYYY-MM-DD HH:MM")
    if parsed.tzinfo is not None:
        raise ValueError("order_ts must be local time without a time zone")
    return parsed


OrderTimestamp = Annotated[
    datetime, BeforeValidator(_local_timestamp, json_schema_input_type=str)]


class OrderFeatures(BaseModel):
    """One order with the information available at prediction time.

    `prep_time_min` and `rider_load` are inputs because both are known before
    dispatch. The preparation time is the estimate of the restaurant, and the
    rider load is available from the platform. See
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
    order_ts: OrderTimestamp = Field(
        ..., description="Local order time, e.g. 2026-02-14 19:30")


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    """Response with the field names required by the assignment. `flag` shows
    whether the probability reaches the saved threshold."""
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
