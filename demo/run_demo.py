"""End-to-end demo: one full sample trip request through the whole pipeline
(guardrails -> conditional routing -> parallel flights/hotels -> evaluation ->
itinerary), plus a short demonstration of preference recall across two
separate planning sessions for the same user.

Runs entirely on MockLLMClient by default (no API key needed). Set
ANTHROPIC_API_KEY to route through the real Claude API instead.

Usage: python demo/run_demo.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluator import Evaluator  # noqa: E402
from src.llm_client import get_llm_client  # noqa: E402
from src.memory import MemoryStore  # noqa: E402
from src.orchestrator import Orchestrator  # noqa: E402

TRACE_LOG_PATH = Path(__file__).parent / "trace.jsonl"


def print_header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main() -> None:
    llm_client = get_llm_client()
    memory = MemoryStore(llm_client=llm_client)
    orchestrator = Orchestrator(
        llm_client=llm_client,
        memory=memory,
        evaluator=Evaluator(llm_client=llm_client, threshold=0.7),
    )

    user_id = "traveler-42"

    # ---------------------------------------------------------------------
    # Session A: the sample end-to-end trip request (this is what gets traced)
    # ---------------------------------------------------------------------
    print_header("SESSION A - full trip request (traced end-to-end)")

    request_text = (
        "I want a 5 day trip, mid budget, I love mountains and hiking - "
        "surprise me with a destination"
    )
    memory.set_preference(user_id, "budget_tier", "mid")
    memory.set_preference(user_id, "trip_style", "mountains and hiking")

    result = orchestrator.plan(
        user_id=user_id,
        session_id="session-A",
        request_text=request_text,
        origin_city="Denver",
        preferences="mountains, hiking, adventure",
        budget_tier="mid",
        trip_length_days=5,
        log_path=str(TRACE_LOG_PATH),
    )

    print(f"Status: {result['status']}")
    print(f"Trace ID: {result['trace_id']}")
    print(f"Total estimated tokens spent: {result['total_tokens']}")
    print(f"Escalations (flagged for human review): {result['escalations'] or 'none'}")
    print("\nFinal itinerary:")
    print(json.dumps(result["itinerary"], indent=2))
    print(f"\nFull step-by-step trace written to: {TRACE_LOG_PATH}")
    print(f"({len(result['trace'])} steps logged)")

    # ---------------------------------------------------------------------
    # Session B: a brand-new session for the same user, days later - no
    # budget/style repeated, but memory recalls it from Session A.
    # ---------------------------------------------------------------------
    print_header("SESSION B - new session, same user, preferences recalled from memory")

    recalled = memory.get_preferences(user_id)
    print(f"Recalled preferences for {user_id}: {recalled}")

    result_b = orchestrator.plan(
        user_id=user_id,
        session_id="session-B",
        request_text="Let's finalize a trip to Interlaken instead",
        origin_city="Denver",
        preferences=recalled.get("trip_style", "general sightseeing"),
        budget_tier=recalled.get("budget_tier", "mid"),
        trip_length_days=5,
    )
    print(f"Status: {result_b['status']}")
    print(f"Destination used: {result_b['itinerary']['destination_city']}")
    print(
        "(budget_tier and preferences for this brand-new session came from "
        "MemoryStore.get_preferences(), not from the request text)"
    )


if __name__ == "__main__":
    main()
