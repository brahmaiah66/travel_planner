from __future__ import annotations

from ..schemas import DestinationInput, DestinationOutput
from .base import BaseAgent

SYSTEM_PROMPT = (
    "You are a destination-recommendation specialist for a travel-planning system. "
    "Given a traveler's origin city, free-text preferences, budget tier, and trip "
    "length, recommend 2-3 destinations that best fit. For each, give a one-sentence "
    "reason tied to the traveler's stated preferences and a realistic estimated daily "
    "budget in USD for that budget tier. Pick one as the top choice. "
    "Respond only via the emit_structured_output tool."
)

_BEACH = [("Lisbon", "Portugal"), ("Bali", "Indonesia"), ("Cancun", "Mexico")]
_MOUNTAIN = [("Interlaken", "Switzerland"), ("Queenstown", "New Zealand"), ("Aspen", "United States")]
_CITY = [("Paris", "France"), ("Tokyo", "Japan"), ("Barcelona", "Spain")]

DAILY_BUDGET_USD = {"low": 80, "mid": 180, "high": 400}

KNOWN_CITIES = {city for city, _ in (*_BEACH, *_MOUNTAIN, *_CITY)}


class DestinationAgent(BaseAgent):
    name = "destination"
    system_prompt = SYSTEM_PROMPT
    input_model = DestinationInput
    output_model = DestinationOutput

    def build_user_message(self, input_data: DestinationInput) -> str:
        return (
            f"Origin city: {input_data.origin_city}\n"
            f"Preferences: {input_data.preferences}\n"
            f"Budget tier: {input_data.budget_tier}\n"
            f"Trip length (days): {input_data.trip_length_days}"
        )

    def default_mock(self, input_data: DestinationInput) -> dict:
        prefs = input_data.preferences.lower()
        if any(w in prefs for w in ("beach", "tropical", "sun", "island", "coast")):
            pool = _BEACH
        elif any(w in prefs for w in ("mountain", "hike", "hiking", "ski", "trek")):
            pool = _MOUNTAIN
        else:
            pool = _CITY

        daily_budget = DAILY_BUDGET_USD[input_data.budget_tier]
        recommendations = [
            {
                "city": city,
                "country": country,
                "reason": (
                    f"Matches your preference for '{input_data.preferences}' with a "
                    f"{input_data.budget_tier}-budget-friendly travel scene."
                ),
                "estimated_daily_budget_usd": daily_budget,
            }
            for city, country in pool
        ]
        return {"recommendations": recommendations, "top_choice": pool[0][0]}
