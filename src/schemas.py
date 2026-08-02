"""Pydantic input/output schemas for every agent in the pipeline.

Each model doubles as the JSON schema deliverable via `Model.model_json_schema()`.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Destination agent
# ---------------------------------------------------------------------------

class DestinationInput(BaseModel):
    origin_city: str
    preferences: str = Field(..., description="Free-text trip preferences, e.g. 'warm beaches, budget-friendly'")
    budget_tier: Literal["low", "mid", "high"] = "mid"
    trip_length_days: int = Field(gt=0, le=60)


class DestinationOption(BaseModel):
    city: str
    country: str
    reason: str
    estimated_daily_budget_usd: float


class DestinationOutput(BaseModel):
    recommendations: list[DestinationOption] = Field(min_length=1, max_length=5)
    top_choice: str


# ---------------------------------------------------------------------------
# Flights agent
# ---------------------------------------------------------------------------

class FlightsInput(BaseModel):
    origin_city: str
    destination_city: str
    budget_tier: Literal["low", "mid", "high"] = "mid"
    trip_length_days: int = Field(gt=0, le=60)


class FlightOption(BaseModel):
    airline: str
    departure_time: str
    arrival_time: str
    duration_hours: float = Field(gt=0, le=24)
    price_usd: float = Field(gt=0)
    stops: int = Field(ge=0, le=3)


class FlightsOutput(BaseModel):
    origin_city: str
    destination_city: str
    options: list[FlightOption] = Field(min_length=1, max_length=5)
    cheapest_price_usd: float


# ---------------------------------------------------------------------------
# Hotels agent
# ---------------------------------------------------------------------------

class HotelsInput(BaseModel):
    destination_city: str
    budget_tier: Literal["low", "mid", "high"] = "mid"
    trip_length_days: int = Field(gt=0, le=60)


class HotelOption(BaseModel):
    name: str
    city: str
    neighborhood: str
    price_per_night_usd: float = Field(gt=0)
    rating: float = Field(ge=0, le=5)


class HotelsOutput(BaseModel):
    destination_city: str
    options: list[HotelOption] = Field(min_length=1, max_length=5)
    recommended: str


# ---------------------------------------------------------------------------
# Itinerary agent
# ---------------------------------------------------------------------------

class ItineraryInput(BaseModel):
    destination: DestinationOption
    flight: FlightOption
    hotel: HotelOption
    trip_length_days: int = Field(gt=0, le=60)
    preferences: str


class DayPlan(BaseModel):
    day: int
    activities: list[str] = Field(min_length=1)


class ItineraryOutput(BaseModel):
    destination_city: str
    days: list[DayPlan]
    total_estimated_cost_usd: float
    needs_human_review: bool = False
    review_reason: Optional[str] = None
