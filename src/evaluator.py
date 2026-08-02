"""LLM-as-judge scoring for agent outputs: coherence, budget_adherence,
completeness, each 0-1. `EvalResult.passed` drives the orchestrator's
retry-then-escalate logic.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Optional

from .llm_client import LLMClient, get_llm_client

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "coherence": {"type": "number", "minimum": 0, "maximum": 1},
        "budget_adherence": {"type": "number", "minimum": 0, "maximum": 1},
        "completeness": {"type": "number", "minimum": 0, "maximum": 1},
        "explanation": {"type": "string"},
    },
    "required": ["coherence", "budget_adherence", "completeness", "explanation"],
}

BUDGET_CAPS_PER_DAY_USD = {"low": 150, "mid": 350, "high": 1000}

JUDGE_SYSTEM_PROMPT = (
    "You are a strict quality evaluator for a travel-planning multi-agent system. "
    "Score the given agent output against its input on three criteria, each 0.0-1.0: "
    "coherence (internally consistent, makes sense for the request), "
    "budget_adherence (estimated costs fit the stated budget tier), "
    "completeness (all expected fields present and non-trivial). "
    "Return numeric scores and a one-sentence explanation."
)


@dataclass
class EvalResult:
    scores: dict[str, float]
    overall: float
    passed: bool
    explanation: str


class Evaluator:
    def __init__(self, llm_client: Optional[LLMClient] = None, threshold: float = 0.7):
        self.llm_client = llm_client or get_llm_client()
        self.threshold = threshold

    def evaluate(
        self,
        agent_name: str,
        input_data: dict,
        output_data: dict,
        mock_generator: Optional[Callable[[], dict]] = None,
    ) -> EvalResult:
        if mock_generator is None:
            mock_generator = lambda: self._default_mock(agent_name, input_data, output_data)

        user = json.dumps({"agent": agent_name, "input": input_data, "output": output_data})
        response = self.llm_client.complete(
            JUDGE_SYSTEM_PROMPT, user, JUDGE_SCHEMA, mock_generator=mock_generator
        )
        scores = {
            k: float(response.data[k]) for k in ("coherence", "budget_adherence", "completeness")
        }
        overall = sum(scores.values()) / len(scores)
        # a single very weak dimension shouldn't get averaged away by two good ones
        passed = overall >= self.threshold and min(scores.values()) >= 0.6
        return EvalResult(
            scores=scores,
            overall=overall,
            passed=passed,
            explanation=response.data.get("explanation", ""),
        )

    def _default_mock(self, agent_name: str, input_data: dict, output_data: dict) -> dict:
        """Fallback scorer for when no test-specific mock is given. Actually looks
        at the data instead of returning a fixed stub, so bad synthetic cases fail."""
        completeness = 1.0 if output_data else 0.0
        if isinstance(output_data, dict) and not output_data:
            completeness = 0.0

        coherence = 0.95
        budget_adherence = 0.95

        days = input_data.get("trip_length_days") or 1
        budget_tier = input_data.get("budget_tier", "mid")
        cap = BUDGET_CAPS_PER_DAY_USD.get(budget_tier, 350)

        total_cost = output_data.get("total_estimated_cost_usd") if isinstance(output_data, dict) else None
        if total_cost is not None and days:
            per_day = total_cost / days
            if per_day > cap:
                overage_ratio = (per_day - cap) / cap
                budget_adherence = max(0.0, 1 - overage_ratio)

        days_list = output_data.get("days") if isinstance(output_data, dict) else None
        if days_list is not None:
            if len(days_list) != days:
                coherence = max(0.0, coherence - 0.4)
            for day in days_list:
                if not day.get("activities"):
                    coherence = max(0.0, coherence - 0.3)

        explanation_parts = []
        if budget_adherence < 0.7:
            explanation_parts.append("estimated cost exceeds the stated budget tier")
        if coherence < 0.7:
            explanation_parts.append("day plan is inconsistent with the trip length or has empty days")
        if completeness < 0.7:
            explanation_parts.append("output is missing expected content")
        explanation = "; ".join(explanation_parts) or "output looks consistent and complete"

        return {
            "coherence": round(coherence, 2),
            "budget_adherence": round(budget_adherence, 2),
            "completeness": round(completeness, 2),
            "explanation": explanation,
        }
