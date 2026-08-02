from __future__ import annotations

from ..schemas import FlightsInput, FlightsOutput
from .base import BaseAgent

SYSTEM_PROMPT = (
    "You are a flight-search specialist for a travel-planning system. Given an "
    "origin city, destination city, budget tier, and trip length, propose 1-2 "
    "realistic flight options with airline, departure/arrival times, duration in "
    "hours (never negative or over 20h), price in USD appropriate to the budget "
    "tier, and number of stops. Report the cheapest price. "
    "Respond only via the emit_structured_output tool."
)

_BASE_PRICE_USD = {"low": 250, "mid": 450, "high": 900}


class FlightsAgent(BaseAgent):
    name = "flights"
    system_prompt = SYSTEM_PROMPT
    input_model = FlightsInput
    output_model = FlightsOutput

    def build_user_message(self, input_data: FlightsInput) -> str:
        return (
            f"Origin city: {input_data.origin_city}\n"
            f"Destination city: {input_data.destination_city}\n"
            f"Budget tier: {input_data.budget_tier}\n"
            f"Trip length (days): {input_data.trip_length_days}"
        )

    def default_mock(self, input_data: FlightsInput) -> dict:
        base = _BASE_PRICE_USD[input_data.budget_tier]
        options = [
            {
                "airline": "SkyBridge Air",
                "departure_time": "08:00",
                "arrival_time": "14:30",
                "duration_hours": 6.5,
                "price_usd": float(base),
                "stops": 0,
            },
            {
                "airline": "Continental Wings",
                "departure_time": "19:00",
                "arrival_time": "05:45",
                "duration_hours": 8.75,
                "price_usd": round(base * 0.8, 2),
                "stops": 1,
            },
        ]
        return {
            "origin_city": input_data.origin_city,
            "destination_city": input_data.destination_city,
            "options": options,
            "cheapest_price_usd": min(o["price_usd"] for o in options),
        }
