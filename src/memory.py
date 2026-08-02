"""Short-term (in-context) memory with compression, plus a small cross-session
preference store. Everything goes through `redact_pii` before it's stored, so
we never end up holding onto a stray email or card number.
"""
from __future__ import annotations

import json
import time
from typing import Optional

from .guardrails import redact_pii
from .llm_client import LLMClient, get_llm_client

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
}


class MemoryStore:
    def __init__(self, llm_client: Optional[LLMClient] = None, max_raw_turns: int = 6, keep_recent: int = 3):
        self.llm_client = llm_client or get_llm_client()
        self.max_raw_turns = max_raw_turns
        self.keep_recent = keep_recent
        self._turns: dict[str, list[dict]] = {}
        self._summaries: dict[str, str] = {}
        self._preferences: dict[str, dict] = {}

    # -- short-term (in-context) memory ------------------------------------

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        safe_content = redact_pii(content)
        turns = self._turns.setdefault(session_id, [])
        turns.append({"role": role, "content": safe_content, "ts": time.time()})
        if len(turns) > self.max_raw_turns:
            self._compress(session_id)

    def _compress(self, session_id: str) -> None:
        turns = self._turns[session_id]
        older = turns[: -self.keep_recent]
        recent = turns[-self.keep_recent :]
        summary = self.compress_history(older, existing_summary=self._summaries.get(session_id))
        self._summaries[session_id] = summary
        self._turns[session_id] = recent

    def compress_history(self, turns: list[dict], existing_summary: Optional[str] = None) -> str:
        def mock_generator() -> dict:
            bullets = "; ".join(f"{t['role']}: {t['content'][:80]}" for t in turns)
            combined = f"{existing_summary} " if existing_summary else ""
            combined += bullets
            return {"summary": combined[:600]}

        system = (
            "Summarize the older turns of a travel-planning conversation into one "
            "concise paragraph. Preserve stated preferences (budget, destination "
            "interest, dates, trip style) - drop small talk."
        )
        user = json.dumps(turns)
        response = self.llm_client.complete(system, user, SUMMARY_SCHEMA, mock_generator=mock_generator)
        return response.data["summary"]

    def get_context(self, session_id: str) -> dict:
        return {
            "summary": self._summaries.get(session_id),
            "recent_turns": list(self._turns.get(session_id, [])),
        }

    # -- cross-session preference recall -----------------------------------

    def set_preference(self, user_id: str, key: str, value: str) -> None:
        safe_value = redact_pii(str(value))
        self._preferences.setdefault(user_id, {})[key] = safe_value

    def get_preferences(self, user_id: str) -> dict:
        return dict(self._preferences.get(user_id, {}))
