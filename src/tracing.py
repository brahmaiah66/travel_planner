"""Structured, trace-ID-scoped step logging for the orchestrator pipeline.

Every step (agent call, guardrail check, eval score, retry, abort) is appended
as one JSON object per line to a log file, plus kept in-memory so tests and
the demo script can assert on ordering/content without re-parsing the file.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class TraceEvent:
    trace_id: str
    step: int
    kind: str  # "agent_call" | "guardrail" | "eval" | "retry" | "abort" | "info"
    name: str
    detail: dict
    latency_ms: float = 0.0
    token_estimate: int = 0
    timestamp: float = field(default_factory=time.time)

    def to_json(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "step": self.step,
            "kind": self.kind,
            "name": self.name,
            "detail": self.detail,
            "latency_ms": round(self.latency_ms, 2),
            "token_estimate": self.token_estimate,
            "timestamp": self.timestamp,
        }


class Tracer:
    def __init__(self, log_path: Optional[str] = None, trace_id: Optional[str] = None):
        self.trace_id = trace_id or str(uuid.uuid4())
        self.log_path = Path(log_path) if log_path else None
        self.events: list[TraceEvent] = []
        self._step = 0
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("", encoding="utf-8")

    def log(
        self,
        kind: str,
        name: str,
        detail: Optional[dict] = None,
        latency_ms: float = 0.0,
        token_estimate: int = 0,
    ) -> TraceEvent:
        self._step += 1
        event = TraceEvent(
            trace_id=self.trace_id,
            step=self._step,
            kind=kind,
            name=name,
            detail=detail or {},
            latency_ms=latency_ms,
            token_estimate=token_estimate,
        )
        self.events.append(event)
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event.to_json()) + "\n")
        return event

    def total_tokens(self) -> int:
        return sum(e.token_estimate for e in self.events)

    def as_list(self) -> list[dict]:
        return [e.to_json() for e in self.events]
