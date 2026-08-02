from __future__ import annotations

from ..schemas import HotelsInput, HotelsOutput
from .base import BaseAgent

SYSTEM_PROMPT = (
    "You are a hotel-recommendation specialist for a travel-planning system. Given "
    "a destination city, budget tier, and trip length, propose 1-2 realistic hotel "
    "options with name, city (must exactly match the destination city), "
    "neighborhood, price per night in USD appropriate to the budget tier, and a "
    "rating from 0-5. Recommend one by name. "
    "Respond only via the emit_structured_output tool."
)

_BASE_RATE_USD = {"low": 60, "mid": 140, "high": 320}


class HotelsAgent(BaseAgent):
    name = "hotels"
    system_prompt = SYSTEM_PROMPT
    input_model = HotelsInput
    output_model = HotelsOutput

    def build_user_message(self, input_data: HotelsInput) -> str:
        return (
            f"Destination city: {input_data.destination_city}\n"
            f"Budget tier: {input_data.budget_tier}\n"
            f"Trip length (days): {input_data.trip_length_days}"
        )

    def default_mock(self, input_data: HotelsInput) -> dict:
        base = _BASE_RATE_USD[input_data.budget_tier]
        city = input_data.destination_city
        options = [
            {
                "name": f"{city} Central Inn",
                "city": city,
                "neighborhood": "Old Town",
                "price_per_night_usd": float(base),
                "rating": 4.2,
            },
            {
                "name": f"Grand {city} Suites",
                "city": city,
                "neighborhood": "Downtown",
                "price_per_night_usd": round(base * 1.4, 2),
                "rating": 4.6,
            },
        ]
        return {
            "destination_city": city,
            "options": options,
            "recommended": options[0]["name"],
        }
