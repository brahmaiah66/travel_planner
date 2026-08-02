"""Each of the four agents runs correctly in isolation, against the mock LLM client."""
from src.agents.destination_agent import DestinationAgent
from src.agents.flights_agent import FlightsAgent
from src.agents.hotels_agent import HotelsAgent
from src.agents.itinerary_agent import ItineraryAgent
from src.llm_client import MockLLMClient
from src.schemas import (
    DestinationInput,
    DestinationOutput,
    FlightsInput,
    FlightsOutput,
    HotelsInput,
    HotelsOutput,
    ItineraryInput,
    ItineraryOutput,
)


def test_destination_agent_runs_in_isolation():
    agent = DestinationAgent(MockLLMClient())
    result = agent.run(
        DestinationInput(
            origin_city="New York", preferences="beach vacation, relaxing",
            budget_tier="mid", trip_length_days=5,
        )
    )
    assert isinstance(result.output, DestinationOutput)
    assert len(result.output.recommendations) >= 1
    assert result.output.top_choice


def test_flights_agent_runs_in_isolation():
    agent = FlightsAgent(MockLLMClient())
    result = agent.run(
        FlightsInput(
            origin_city="New York", destination_city="Lisbon",
            budget_tier="low", trip_length_days=5,
        )
    )
    assert isinstance(result.output, FlightsOutput)
    assert result.output.cheapest_price_usd == min(o.price_usd for o in result.output.options)
    assert all(0 < o.duration_hours <= 20 for o in result.output.options)


def test_hotels_agent_runs_in_isolation():
    agent = HotelsAgent(MockLLMClient())
    result = agent.run(
        HotelsInput(destination_city="Lisbon", budget_tier="high", trip_length_days=5)
    )
    assert isinstance(result.output, HotelsOutput)
    assert all(o.city == "Lisbon" for o in result.output.options)
    assert result.output.recommended in {o.name for o in result.output.options}


def test_itinerary_agent_runs_in_isolation():
    dest_agent = DestinationAgent(MockLLMClient())
    dest = dest_agent.run(
        DestinationInput(
            origin_city="New York", preferences="beach vacation",
            budget_tier="mid", trip_length_days=3,
        )
    ).output.recommendations[0]

    flight = FlightsAgent(MockLLMClient()).run(
        FlightsInput(origin_city="New York", destination_city=dest.city, budget_tier="mid", trip_length_days=3)
    ).output.options[0]

    hotel = HotelsAgent(MockLLMClient()).run(
        HotelsInput(destination_city=dest.city, budget_tier="mid", trip_length_days=3)
    ).output.options[0]

    agent = ItineraryAgent(MockLLMClient())
    result = agent.run(
        ItineraryInput(
            destination=dest, flight=flight, hotel=hotel,
            trip_length_days=3, preferences="beach vacation",
        )
    )
    assert isinstance(result.output, ItineraryOutput)
    assert len(result.output.days) == 3
    assert result.output.total_estimated_cost_usd > 0
