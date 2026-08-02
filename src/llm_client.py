"""Swappable LLM backend so nothing in this codebase calls the Anthropic SDK
directly. AnthropicLLMClient does real API calls when ANTHROPIC_API_KEY is
set; MockLLMClient just runs whatever mock_generator the caller hands it, no
network involved. Everything defaults to the mock so tests/eval/demo don't
need a key or cost anything to run.
"""
from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from typing import Callable, Optional


def estimate_tokens(*texts: str) -> int:
    """Very rough token estimate (chars/4) - good enough for a cost-cap guard."""
    return sum(len(t) for t in texts) // 4


class LLMResponse:
    def __init__(self, data: dict, token_estimate: int, latency_ms: float):
        self.data = data
        self.token_estimate = token_estimate
        self.latency_ms = latency_ms


class LLMClient(ABC):
    @abstractmethod
    def complete(
        self,
        system: str,
        user: str,
        json_schema: dict,
        mock_generator: Optional[Callable[[], dict]] = None,
        simulate_latency_s: float = 0.05,
    ) -> LLMResponse:
        ...


class MockLLMClient(LLMClient):
    """Deterministic offline stand-in for a real LLM call."""

    def complete(
        self,
        system: str,
        user: str,
        json_schema: dict,
        mock_generator: Optional[Callable[[], dict]] = None,
        simulate_latency_s: float = 0.05,
    ) -> LLMResponse:
        if mock_generator is None:
            raise ValueError("MockLLMClient requires a mock_generator callable")
        start = time.monotonic()
        if simulate_latency_s:
            time.sleep(simulate_latency_s)
        data = mock_generator()
        latency_ms = (time.monotonic() - start) * 1000
        tokens = estimate_tokens(system, user)
        return LLMResponse(data=data, token_estimate=tokens, latency_ms=latency_ms)


class AnthropicLLMClient(LLMClient):
    """Real Claude API calls, using forced tool-use to get schema-validated JSON back."""

    def __init__(self, model: str = "claude-sonnet-5", api_key: Optional[str] = None):
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self._model = model

    def complete(
        self,
        system: str,
        user: str,
        json_schema: dict,
        mock_generator: Optional[Callable[[], dict]] = None,
        simulate_latency_s: float = 0.05,
    ) -> LLMResponse:
        start = time.monotonic()
        tool_name = "emit_structured_output"
        response = self._client.messages.create(
            model=self._model,
            max_tokens=2000,
            system=system,
            messages=[{"role": "user", "content": user}],
            tools=[
                {
                    "name": tool_name,
                    "description": "Emit the structured output for this task.",
                    "input_schema": json_schema,
                }
            ],
            tool_choice={"type": "tool", "name": tool_name},
        )
        latency_ms = (time.monotonic() - start) * 1000
        tool_use = next(b for b in response.content if b.type == "tool_use")
        tokens = response.usage.input_tokens + response.usage.output_tokens
        return LLMResponse(data=tool_use.input, token_estimate=tokens, latency_ms=latency_ms)


def get_llm_client(force_mock: bool = False) -> LLMClient:
    """Factory: real Claude client if ANTHROPIC_API_KEY is set (and not forced mock),
    otherwise the deterministic mock client."""
    if not force_mock and os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicLLMClient()
    return MockLLMClient()
