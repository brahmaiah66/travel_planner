"""Shared agent scaffolding: validate input -> build prompt -> call LLM ->
validate output against the agent's own schema."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Optional

from pydantic import BaseModel

from ..llm_client import LLMClient, get_llm_client


@dataclass
class AgentRunResult:
    output: BaseModel
    token_estimate: int
    latency_ms: float


class BaseAgent(ABC):
    name: str
    system_prompt: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm_client = llm_client or get_llm_client()

    @abstractmethod
    def build_user_message(self, input_data: BaseModel) -> str:
        ...

    @abstractmethod
    def default_mock(self, input_data: BaseModel) -> dict:
        ...

    def run(
        self,
        input_data: BaseModel | dict,
        mock_generator: Optional[Callable[[], dict]] = None,
    ) -> AgentRunResult:
        validated_input = (
            input_data
            if isinstance(input_data, self.input_model)
            else self.input_model(**input_data)
        )
        user_message = self.build_user_message(validated_input)
        schema = self.output_model.model_json_schema()
        generator = mock_generator or (lambda: self.default_mock(validated_input))
        response = self.llm_client.complete(
            self.system_prompt, user_message, schema, mock_generator=generator
        )
        output = self.output_model(**response.data)
        return AgentRunResult(
            output=output, token_estimate=response.token_estimate, latency_ms=response.latency_ms
        )
