"""Ties the four agents together: guardrail check, decide whether we even
need the destination agent, run flights/hotels in parallel once we know
where we're going, score everything along the way, then hand off to the
itinerary agent. See diagrams/agent_flow.md for the picture version.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from .agents import DestinationAgent, FlightsAgent, HotelsAgent, ItineraryAgent
from .agents.base import AgentRunResult
from .agents.destination_agent import DAILY_BUDGET_USD, KNOWN_CITIES
from .evaluator import EvalResult, Evaluator
from .guardrails import BudgetExceeded, TokenBudget, check_input, check_output_consistency
from .llm_client import LLMClient, get_llm_client
from .memory import MemoryStore
from .schemas import (
    DestinationInput,
    DestinationOption,
    FlightsInput,
    HotelsInput,
    ItineraryInput,
)
from .tracing import Tracer


class Orchestrator:
    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        memory: Optional[MemoryStore] = None,
        evaluator: Optional[Evaluator] = None,
        token_cap: int = 20_000,
        max_steps: int = 30,
    ):
        self.llm_client = llm_client or get_llm_client()
        self.memory = memory or MemoryStore(llm_client=self.llm_client)
        self.evaluator = evaluator or Evaluator(llm_client=self.llm_client)
        self.destination_agent = DestinationAgent(self.llm_client)
        self.flights_agent = FlightsAgent(self.llm_client)
        self.hotels_agent = HotelsAgent(self.llm_client)
        self.itinerary_agent = ItineraryAgent(self.llm_client)
        self.token_cap = token_cap
        self.max_steps = max_steps

    # -- helpers -------------------------------------------------------

    @staticmethod
    def _extract_named_city(request_text: str) -> Optional[str]:
        lowered = request_text.lower()
        for city in KNOWN_CITIES:
            if city.lower() in lowered:
                return city
        return None

    def _run_with_eval_and_retry(
        self, agent, input_obj, tracer: Tracer, lock: threading.Lock, budget: TokenBudget
    ) -> tuple[AgentRunResult, bool, EvalResult]:
        def charge(tokens: int) -> None:
            with lock:
                budget.charge(tokens)

        result = agent.run(input_obj)
        charge(result.token_estimate)
        with lock:
            tracer.log(
                "agent_call",
                agent.name,
                {"input": input_obj.model_dump(), "output": result.output.model_dump(), "attempt": 1},
                result.latency_ms,
                result.token_estimate,
            )

        eval_result = self.evaluator.evaluate(
            agent.name, input_obj.model_dump(), result.output.model_dump()
        )
        with lock:
            tracer.log(
                "eval",
                agent.name,
                {"scores": eval_result.scores, "overall": eval_result.overall,
                 "passed": eval_result.passed, "explanation": eval_result.explanation, "attempt": 1},
            )

        escalated = False
        if not eval_result.passed:
            with lock:
                tracer.log("retry", agent.name, {"reason": eval_result.explanation})
            result = agent.run(input_obj)
            charge(result.token_estimate)
            with lock:
                tracer.log(
                    "agent_call",
                    agent.name,
                    {"input": input_obj.model_dump(), "output": result.output.model_dump(), "attempt": 2},
                    result.latency_ms,
                    result.token_estimate,
                )
            eval_result = self.evaluator.evaluate(
                agent.name, input_obj.model_dump(), result.output.model_dump()
            )
            with lock:
                tracer.log(
                    "eval",
                    agent.name,
                    {"scores": eval_result.scores, "overall": eval_result.overall,
                     "passed": eval_result.passed, "explanation": eval_result.explanation, "attempt": 2},
                )
            if not eval_result.passed:
                escalated = True
                with lock:
                    tracer.log(
                        "escalate",
                        agent.name,
                        {"reason": "score below threshold after retry, flagging for human review",
                         "explanation": eval_result.explanation},
                    )
        return result, escalated, eval_result

    # -- main entry point ------------------------------------------------

    def plan(
        self,
        user_id: str,
        session_id: str,
        request_text: str,
        origin_city: str,
        preferences: str,
        budget_tier: str = "mid",
        trip_length_days: int = 5,
        log_path: Optional[str] = None,
    ) -> dict:
        tracer = Tracer(log_path=log_path)
        budget = TokenBudget(self.token_cap)
        lock = threading.Lock()

        self.memory.add_turn(session_id, "user", request_text)

        guardrail_result = check_input(request_text)
        tracer.log(
            "guardrail",
            "input_check",
            {"allowed": guardrail_result.allowed, "category": guardrail_result.category,
             "reason": guardrail_result.reason},
        )
        if not guardrail_result.allowed:
            return {
                "status": "blocked",
                "reason": guardrail_result.reason,
                "trace_id": tracer.trace_id,
                "trace": tracer.as_list(),
            }

        try:
            budget.charge(0)  # establishes accounting; real charges happen per agent call

            # -- conditional routing --------------------------------------
            named_city = self._extract_named_city(request_text)
            escalations: list[str] = []

            if named_city:
                tracer.log(
                    "info", "conditional_routing",
                    {"decision": "skip_destination_agent", "destination_city": named_city},
                )
                destination = DestinationOption(
                    city=named_city,
                    country="(user-specified)",
                    reason="User already named this destination explicitly.",
                    estimated_daily_budget_usd=DAILY_BUDGET_USD[budget_tier],
                )
            else:
                tracer.log(
                    "info", "conditional_routing",
                    {"decision": "call_destination_agent", "reason": "no explicit destination named"},
                )
                dest_input = DestinationInput(
                    origin_city=origin_city, preferences=preferences,
                    budget_tier=budget_tier, trip_length_days=trip_length_days,
                )
                dest_result, escalated, _ = self._run_with_eval_and_retry(
                    self.destination_agent, dest_input, tracer, lock, budget
                )
                if escalated:
                    escalations.append("destination")
                top_choice = dest_result.output.top_choice
                destination = next(
                    (r for r in dest_result.output.recommendations if r.city == top_choice),
                    dest_result.output.recommendations[0],
                )

            # -- parallel step: flights + hotels ---------------------------
            flights_input = FlightsInput(
                origin_city=origin_city, destination_city=destination.city,
                budget_tier=budget_tier, trip_length_days=trip_length_days,
            )
            hotels_input = HotelsInput(
                destination_city=destination.city, budget_tier=budget_tier,
                trip_length_days=trip_length_days,
            )

            with ThreadPoolExecutor(max_workers=2) as executor:
                flights_future = executor.submit(
                    self._run_with_eval_and_retry, self.flights_agent, flights_input, tracer, lock, budget
                )
                hotels_future = executor.submit(
                    self._run_with_eval_and_retry, self.hotels_agent, hotels_input, tracer, lock, budget
                )
                flights_result, flights_escalated, _ = flights_future.result()
                hotels_result, hotels_escalated, _ = hotels_future.result()

            if flights_escalated:
                escalations.append("flights")
            if hotels_escalated:
                escalations.append("hotels")

            best_flight = min(flights_result.output.options, key=lambda o: o.price_usd)
            best_hotel = next(
                (h for h in hotels_result.output.options if h.name == hotels_result.output.recommended),
                hotels_result.output.options[0],
            )

            # -- output guardrail: factual consistency ----------------------
            violations = check_output_consistency(
                flight_duration_hours=best_flight.duration_hours,
                hotel_city=best_hotel.city,
                destination_city=destination.city,
            )
            tracer.log("guardrail", "output_consistency_check", {"violations": violations})
            if violations:
                escalations.append("output_consistency")

            # -- itinerary assembly ------------------------------------------
            itinerary_input = ItineraryInput(
                destination=destination, flight=best_flight, hotel=best_hotel,
                trip_length_days=trip_length_days, preferences=preferences,
            )
            itinerary_result, itinerary_escalated, _ = self._run_with_eval_and_retry(
                self.itinerary_agent, itinerary_input, tracer, lock, budget
            )
            if itinerary_escalated:
                escalations.append("itinerary")

            itinerary_output = itinerary_result.output
            if escalations:
                itinerary_output.needs_human_review = True
                itinerary_output.review_reason = (
                    "Flagged for human review: " + ", ".join(sorted(set(escalations)))
                )

            self.memory.add_turn(
                session_id, "assistant",
                f"Proposed a {trip_length_days}-day trip to {destination.city} "
                f"for an estimated ${itinerary_output.total_estimated_cost_usd}.",
            )

            return {
                "status": "ok",
                "trace_id": tracer.trace_id,
                "itinerary": itinerary_output.model_dump(),
                "escalations": sorted(set(escalations)),
                "total_tokens": tracer.total_tokens(),
                "trace": tracer.as_list(),
            }

        except BudgetExceeded as exc:
            tracer.log("abort", "token_budget", {"used": exc.used, "cap": exc.cap})
            return {
                "status": "aborted",
                "reason": (
                    "This request was stopped before completion because it would exceed the "
                    "configured token/cost cap. Please try a shorter or narrower request."
                ),
                "trace_id": tracer.trace_id,
                "trace": tracer.as_list(),
            }
