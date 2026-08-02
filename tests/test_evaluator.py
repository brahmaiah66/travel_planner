from src.evaluator import Evaluator
from src.llm_client import MockLLMClient


def make_evaluator():
    return Evaluator(llm_client=MockLLMClient(), threshold=0.7)


def test_good_itinerary_output_passes():
    evaluator = make_evaluator()
    input_data = {"trip_length_days": 3, "budget_tier": "mid"}
    output_data = {
        "destination_city": "Lisbon",
        "days": [{"day": i, "activities": ["Something fun"]} for i in range(1, 4)],
        "total_estimated_cost_usd": 900.0,  # 300/day, well under the mid cap of 350/day
    }
    result = evaluator.evaluate("itinerary", input_data, output_data)
    assert result.passed
    assert result.overall >= 0.7


def test_over_budget_output_fails_and_would_trigger_retry():
    evaluator = make_evaluator()
    input_data = {"trip_length_days": 2, "budget_tier": "low"}
    output_data = {
        "destination_city": "Lisbon",
        "days": [{"day": i, "activities": ["Something"]} for i in range(1, 3)],
        "total_estimated_cost_usd": 4000.0,  # 2000/day, wildly over the low cap of 150/day
    }
    result = evaluator.evaluate("itinerary", input_data, output_data)
    assert not result.passed
    assert result.scores["budget_adherence"] < 0.7
    assert "budget" in result.explanation


def test_incoherent_day_count_lowers_coherence_score():
    evaluator = make_evaluator()
    input_data = {"trip_length_days": 5, "budget_tier": "mid"}
    output_data = {
        "destination_city": "Lisbon",
        "days": [{"day": 1, "activities": ["Arrive"]}],  # only 1 day for a 5-day trip
        "total_estimated_cost_usd": 800.0,
    }
    result = evaluator.evaluate("itinerary", input_data, output_data)
    assert result.scores["coherence"] < 0.7


def test_empty_output_scores_zero_completeness():
    evaluator = make_evaluator()
    result = evaluator.evaluate("destination", {"trip_length_days": 3, "budget_tier": "mid"}, {})
    assert result.scores["completeness"] == 0.0
    assert not result.passed
