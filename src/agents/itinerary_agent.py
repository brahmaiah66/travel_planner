from __future__ import annotations

from ..schemas import ItineraryInput, ItineraryOutput
from .base import BaseAgent

SYSTEM_PROMPT = (
    "You are an itinerary-assembly specialist for a travel-planning system. Given "
    "a chosen destination, flight, hotel, trip length, and the traveler's "
    "preferences, assemble a day-by-day plan covering arrival, activities each day "
    "tied to the stated preferences, and departure. Include a total estimated cost "
    "in USD covering flight, hotel, and a reasonable daily allowance for food and "
    "activities. Respond only via the emit_structured_output tool."
)

_FILLER_ACTIVITIES = [
    "Explore local landmarks and neighborhoods",
    "Try regional cuisine at a recommended restaurant",
    "Visit a museum or cultural site",
    "Free time for shopping or relaxation",
    "Take a guided walking tour of the city center",
]

_DAILY_FOOD_AND_ACTIVITIES_USD = 50


class ItineraryAgent(BaseAgent):
    name = "itinerary"
    system_prompt = SYSTEM_PROMPT
    input_model = ItineraryInput
    output_model = ItineraryOutput

    def build_user_message(self, input_data: ItineraryInput) -> str:
        return (
            f"Destination: {input_data.destination.city}, {input_data.destination.country}\n"
            f"Flight: {input_data.flight.airline}, {input_data.flight.duration_hours}h, "
            f"${input_data.flight.price_usd}\n"
            f"Hotel: {input_data.hotel.name} ({input_data.hotel.neighborhood}), "
            f"${input_data.hotel.price_per_night_usd}/night\n"
            f"Trip length (days): {input_data.trip_length_days}\n"
            f"Preferences: {input_data.preferences}"
        )

    def default_mock(self, input_data: ItineraryInput) -> dict:
        days = []
        n = input_data.trip_length_days
        for day_num in range(1, n + 1):
            if day_num == 1:
                activities = [
                    f"Arrive in {input_data.destination.city}",
                    f"Check into {input_data.hotel.name}",
                    "Settle in and take an easy evening stroll nearby",
                ]
            elif day_num == n and n > 1:
                activities = [
                    f"Check out of {input_data.hotel.name}",
                    f"Depart on {input_data.flight.airline}",
                ]
            else:
                activities = [_FILLER_ACTIVITIES[(day_num - 2) % len(_FILLER_ACTIVITIES)]]
            days.append({"day": day_num, "activities": activities})

        total_cost = (
            input_data.flight.price_usd
            + input_data.hotel.price_per_night_usd * n
            + _DAILY_FOOD_AND_ACTIVITIES_USD * n
        )

        return {
            "destination_city": input_data.destination.city,
            "days": days,
            "total_estimated_cost_usd": round(total_cost, 2),
            "needs_human_review": False,
            "review_reason": None,
        }
