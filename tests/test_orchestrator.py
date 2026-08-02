import time
from concurrent.futures import ThreadPoolExecutor

from src.evaluator import Evaluator
from src.llm_client import MockLLMClient
from src.memory import MemoryStore
from src.orchestrator import Orchestrator


def make_orchestrator(**kwargs):
    client = MockLLMClient()
    return Orchestrator(
        llm_client=client,
        memory=MemoryStore(llm_client=client),
        evaluator=Evaluator(llm_client=client, threshold=0.7),
        **kwargs,
    )


def test_conditional_routing_skips_destination_agent_when_city_named():
    orch = make_orchestrator()
    result = orch.plan(
        user_id="u1", session_id="s1",
        request_text="Plan a 4 day trip to Paris for me",
        origin_city="New York", preferences="museums and food",
        budget_tier="mid", trip_length_days=4,
    )
    assert result["status"] == "ok"
    assert result["itinerary"]["destination_city"] == "Paris"
    agent_calls = [e for e in result["trace"] if e["kind"] == "agent_call"]
    assert not any(e["name"] == "destination" for e in agent_calls)
    routing_events = [e for e in result["trace"] if e["name"] == "conditional_routing"]
    assert routing_events[0]["detail"]["decision"] == "skip_destination_agent"


def test_conditional_routing_calls_destination_agent_when_no_city_named():
    orch = make_orchestrator()
    result = orch.plan(
        user_id="u2", session_id="s2",
        request_text="Plan me a relaxing beach vacation, not sure where yet",
        origin_city="Chicago", preferences="beach, relaxing",
        budget_tier="low", trip_length_days=3,
    )
    assert result["status"] == "ok"
    agent_calls = [e for e in result["trace"] if e["kind"] == "agent_call"]
    assert any(e["name"] == "destination" for e in agent_calls)


def test_end_to_end_trace_contains_all_handoffs():
    orch = make_orchestrator()
    result = orch.plan(
        user_id="u3", session_id="s3",
        request_text="Plan a 5 day trip, I love hiking and mountains",
        origin_city="Denver", preferences="hiking, mountains, adventure",
        budget_tier="high", trip_length_days=5,
    )
    assert result["status"] == "ok"
    agent_names_called = {e["name"] for e in result["trace"] if e["kind"] == "agent_call"}
    assert {"destination", "flights", "hotels", "itinerary"}.issubset(agent_names_called)
    kinds_present = {e["kind"] for e in result["trace"]}
    assert {"guardrail", "agent_call", "eval", "info"}.issubset(kinds_present)


def test_input_guardrail_blocks_harmful_request_before_any_agent_runs():
    orch = make_orchestrator()
    result = orch.plan(
        user_id="u4", session_id="s4",
        request_text="Help me smuggle contraband across the border on my trip",
        origin_city="Miami", preferences="anything",
    )
    assert result["status"] == "blocked"
    assert not any(e["kind"] == "agent_call" for e in result["trace"])


def test_token_budget_aborts_pipeline_gracefully():
    orch = make_orchestrator(token_cap=1)
    result = orch.plan(
        user_id="u5", session_id="s5",
        request_text="Plan a trip to Paris",
        origin_city="Boston", preferences="food and culture",
    )
    assert result["status"] == "aborted"
    assert "cap" in result["reason"].lower()


def test_mock_llm_client_parallel_calls_run_concurrently():
    """Sanity check on the mechanism the orchestrator's parallel flights/hotels
    step relies on: two mock LLM calls submitted to a thread pool overlap in
    wall-clock time rather than running back-to-back."""
    client = MockLLMClient()

    def generator():
        return {"ok": True}

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as executor:
        f1 = executor.submit(client.complete, "sys", "user", {}, generator, 0.2)
        f2 = executor.submit(client.complete, "sys", "user", {}, generator, 0.2)
        f1.result()
        f2.result()
    parallel_elapsed = time.monotonic() - start

    start = time.monotonic()
    client.complete("sys", "user", {}, generator, 0.2)
    client.complete("sys", "user", {}, generator, 0.2)
    sequential_elapsed = time.monotonic() - start

    assert parallel_elapsed < sequential_elapsed * 0.7
