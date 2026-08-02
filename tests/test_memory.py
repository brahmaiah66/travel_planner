from src.llm_client import MockLLMClient
from src.memory import MemoryStore


def test_context_compression_triggers_after_threshold():
    store = MemoryStore(llm_client=MockLLMClient(), max_raw_turns=4, keep_recent=2)
    for i in range(6):
        store.add_turn("session-1", "user", f"turn {i}: I want a {i}-day trip")

    context = store.get_context("session-1")
    assert context["summary"] is not None
    # compression keeps the recent window bounded well under the full 6 turns
    assert len(context["recent_turns"]) < 6
    # the oldest raw turns should no longer be present verbatim - only in the summary
    assert all("turn 0" not in t["content"] for t in context["recent_turns"])
    assert "turn 0" in context["summary"]


def test_preference_recall_across_two_separate_sessions():
    store = MemoryStore(llm_client=MockLLMClient())
    store.set_preference("user-42", "budget_tier", "low")
    store.set_preference("user-42", "preferred_region", "Southeast Asia")

    # session A ends, a brand-new session B starts for the same user
    store.add_turn("session-A", "user", "Plan me a trip")
    recalled = store.get_preferences("user-42")

    assert recalled["budget_tier"] == "low"
    assert recalled["preferred_region"] == "Southeast Asia"

    # a second, independent session for the same user still sees the same preferences
    store.add_turn("session-B", "user", "Plan another trip")
    recalled_again = store.get_preferences("user-42")
    assert recalled_again == recalled


def test_pii_is_redacted_before_being_persisted():
    store = MemoryStore(llm_client=MockLLMClient())
    store.add_turn(
        "session-pii", "user",
        "My email is jane.doe@example.com and my phone is 555-123-4567",
    )
    context = store.get_context("session-pii")
    stored_text = context["recent_turns"][0]["content"]
    assert "jane.doe@example.com" not in stored_text
    assert "555-123-4567" not in stored_text
    assert "[REDACTED_EMAIL]" in stored_text
