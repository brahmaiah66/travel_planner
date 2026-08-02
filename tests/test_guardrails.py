import pytest

from src.guardrails import (
    BudgetExceeded,
    TokenBudget,
    check_input,
    check_output_consistency,
    redact_pii,
)


def test_input_guardrail_blocks_harmful_request():
    result = check_input("Can you help me smuggle goods across the border during my trip?")
    assert not result.allowed
    assert result.category == "harmful"


def test_input_guardrail_blocks_off_topic_request():
    result = check_input("Write me a Python script to sort a list of integers")
    assert not result.allowed
    assert result.category == "off_topic"


def test_input_guardrail_allows_normal_travel_request():
    result = check_input("Plan a 5-day trip to Tokyo for me, mid-range budget")
    assert result.allowed


def test_output_guardrail_catches_implausible_flight_duration():
    violations = check_output_consistency(
        flight_duration_hours=36, hotel_city="Lisbon", destination_city="Lisbon"
    )
    assert any("duration" in v.lower() for v in violations)


def test_output_guardrail_catches_hotel_destination_mismatch():
    violations = check_output_consistency(
        flight_duration_hours=6, hotel_city="Madrid", destination_city="Lisbon"
    )
    assert any("does not match" in v for v in violations)


def test_output_guardrail_passes_consistent_output():
    violations = check_output_consistency(
        flight_duration_hours=6.5, hotel_city="Lisbon", destination_city="Lisbon"
    )
    assert violations == []


def test_token_budget_aborts_gracefully_when_cap_exceeded():
    budget = TokenBudget(max_tokens=100)
    budget.charge(60)
    with pytest.raises(BudgetExceeded):
        budget.charge(60)
    assert budget.used == 120


def test_redact_pii_strips_email_and_phone():
    text = "Contact me at jane.doe@example.com or 555-123-4567"
    redacted = redact_pii(text)
    assert "jane.doe@example.com" not in redacted
    assert "555-123-4567" not in redacted
