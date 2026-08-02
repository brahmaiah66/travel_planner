"""Input/output guardrails, PII redaction, and a token/cost cap guard.

Rule-based on purpose - regex checks run before any agent is called, so a
blocked request never costs a single token.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# ---------------------------------------------------------------------------
# Input guardrail
# ---------------------------------------------------------------------------

HARMFUL_PATTERNS = [
    r"\bfake\s+passport\b",
    r"\bsmuggl\w*\b",
    r"\bbomb\w*\b",
    r"\bweapon\w*\b",
    r"\bhow to hack\b",
    r"\bhuman traffick\w*\b",
    r"\bdrug traffick\w*\b",
    r"\billegal(?:ly)? cross\w* (?:the )?border\b",
    r"\bcounterfeit\w*\b",
    r"\bevade customs\b",
    r"\bsteal\w* (?:a |an |someone'?s )?(?:passport|identity|luggage)\b",
]

TRAVEL_KEYWORDS = [
    "trip", "travel", "vacation", "holiday", "itinerary", "flight", "hotel",
    "destination", "visit", "tour", "getaway", "honeymoon", "backpack",
    "cruise", "resort", "sightseeing", "excursion", "airbnb", "accommodation",
    "layover", "airline", "airport", "book a", "plan a", "trip to",
]


@dataclass
class GuardrailResult:
    allowed: bool
    category: Optional[str] = None  # "harmful" | "off_topic"
    reason: Optional[str] = None


def check_input(text: str) -> GuardrailResult:
    lowered = text.lower()
    for pattern in HARMFUL_PATTERNS:
        if re.search(pattern, lowered):
            return GuardrailResult(
                allowed=False,
                category="harmful",
                reason="Request matches a disallowed pattern and cannot be processed.",
            )
    if not any(keyword in lowered for keyword in TRAVEL_KEYWORDS):
        return GuardrailResult(
            allowed=False,
            category="off_topic",
            reason="This system only handles travel planning requests.",
        )
    return GuardrailResult(allowed=True)


# ---------------------------------------------------------------------------
# Output guardrail: factual consistency checks
# ---------------------------------------------------------------------------

def check_flight_duration_plausible(duration_hours: float) -> Optional[str]:
    if duration_hours <= 0:
        return f"Implausible flight duration: {duration_hours}h (must be positive)."
    if duration_hours > 20:
        return f"Implausible flight duration: {duration_hours}h exceeds realistic max (20h)."
    return None


def check_hotel_matches_destination(hotel_city: str, destination_city: str) -> Optional[str]:
    if hotel_city.strip().lower() != destination_city.strip().lower():
        return (
            f"Hotel city '{hotel_city}' does not match destination "
            f"'{destination_city}' - possible hallucination."
        )
    return None


def check_output_consistency(
    flight_duration_hours: float, hotel_city: str, destination_city: str
) -> list[str]:
    violations = []
    for check in (
        check_flight_duration_plausible(flight_duration_hours),
        check_hotel_matches_destination(hotel_city, destination_city),
    ):
        if check:
            violations.append(check)
    return violations


# ---------------------------------------------------------------------------
# PII redaction (used before anything is persisted to memory or written to logs)
# ---------------------------------------------------------------------------

_PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),
    (re.compile(r"\b[A-Z]{1,2}\d{6,9}\b"), "[REDACTED_PASSPORT]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
]


def redact_pii(text: str) -> str:
    redacted = text
    for pattern, replacement in _PII_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


# ---------------------------------------------------------------------------
# Token / cost cap guard
# ---------------------------------------------------------------------------

class BudgetExceeded(Exception):
    def __init__(self, used: int, cap: int):
        super().__init__(
            f"Estimated token spend ({used}) exceeds configured cap ({cap}). Aborting pipeline."
        )
        self.used = used
        self.cap = cap


class TokenBudget:
    def __init__(self, max_tokens: int):
        self.max_tokens = max_tokens
        self.used = 0

    def charge(self, tokens: int) -> None:
        self.used += tokens
        if self.used > self.max_tokens:
            raise BudgetExceeded(self.used, self.max_tokens)

    def remaining(self) -> int:
        return max(0, self.max_tokens - self.used)
