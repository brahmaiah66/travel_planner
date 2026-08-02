# Multi-Agent Travel Planning System

A working agentic pipeline for end-to-end travel itinerary planning, built for the
"Agentic AI for Practitioners" final assessment. Covers single-agent design, memory/context
management, multi-agent orchestration, LLM-as-judge evaluation, and guardrails.

## Setup

```bash
cd travel_planner
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

By default everything runs on `MockLLMClient` - a deterministic, offline stand-in for a real
LLM call. No API key, no network access, no cost, fully reproducible. To route through the
real Claude API instead, copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`, or export
it directly:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

## Running it

```bash
# Unit tests - every agent in isolation, memory, evaluator, guardrails, orchestrator (25 tests)
pytest tests/ -v

# LLM-as-judge evaluation over 5 synthetic test cases -> eval/eval_report.md
python eval/run_eval.py

# One full end-to-end sample trip request -> prints the itinerary, writes demo/trace.jsonl,
# and demonstrates preference recall across two separate planning sessions
python demo/run_demo.py
```

## Project layout

| Path | What it is |
|---|---|
| `src/schemas.py` | Pydantic input/output schema for every agent |
| `src/llm_client.py` | `LLMClient` interface: `AnthropicLLMClient` (real) / `MockLLMClient` (offline) |
| `src/agents/` | `DestinationAgent`, `FlightsAgent`, `HotelsAgent`, `ItineraryAgent` |
| `src/memory.py` | `MemoryStore`: short-term memory, context compression, cross-session preference recall |
| `src/evaluator.py` | LLM-as-judge `Evaluator` (coherence / budget_adherence / completeness rubric) |
| `src/guardrails.py` | input classifier, output consistency checks, PII redaction, token-cost cap |
| `src/orchestrator.py` | the DAG: guardrail -> conditional routing -> parallel flights/hotels -> eval/retry -> itinerary |
| `src/tracing.py` | structured, trace-ID-scoped step logging |
| `tests/` | 25 unit tests, all passing against `MockLLMClient` |
| `eval/` | 5 synthetic test cases + generated `eval_report.md` |
| `demo/` | `run_demo.py` + generated `trace.jsonl` (end-to-end trace log deliverable) |
| `diagrams/agent_flow.md` | ASCII DAG of the orchestrator's call graph |

## Design rationale (150 words)

Travel planning decomposes naturally into independent, parallelizable lookups (destination,
flights, hotels) that converge into one dependent step (itinerary assembly) - that's why this
is multi-agent rather than one large agent: a single prompt would either serialize unrelated
lookups or become an unwieldy do-everything system prompt, while the orchestrator runs flights
and hotels concurrently and skips the destination lookup entirely when the user already named
a city, cutting latency and cost without losing quality. Every LLM call goes through a
swappable client, so the whole pipeline is deterministic and free to test (`MockLLMClient`) or
backed by real Claude calls with one environment variable. Memory only ever persists
PII-redacted content. The LLM-as-judge evaluator gates every handoff with retry-then-escalate
logic, so a bad output never silently reaches itinerary assembly. Guardrails and a token-cost
cap wrap every step, and each step writes to a shared `trace_id` for auditability.

## Notes / known limitations

- The mock agents pull from a small hardcoded pool of cities/hotels/airlines, so don't expect
  novel destinations out of it - that's fine for demonstrating the pipeline, not a real
  recommendation engine.
- `check_input`'s off-topic/harmful classifier is keyword-based, not a model call. It's easy to
  get past with paraphrasing; good enough to show the pattern, not production-hardened.
- The eval report and demo trace are checked into the repo so they're easy to look at without
  running anything, but `python eval/run_eval.py` and `python demo/run_demo.py` regenerate them.
