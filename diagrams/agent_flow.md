# Agent Flow Diagram

DAG of calls executed by `Orchestrator.plan()` (see [`src/orchestrator.py`](../src/orchestrator.py)).

```
                          ┌───────────────────────┐
                          │      User Request       │
                          └────────────┬─────────────┘
                                       │
                          ┌────────────▼─────────────┐
                          │     Input Guardrail       │──blocked──▶ refusal, pipeline aborts
                          │ (off-topic / harmful check)│            (no agent ever called)
                          └────────────┬─────────────┘
                                       │ allowed
                          ┌────────────▼─────────────┐
                          │   Conditional Routing      │
                          │ destination city already   │
                          │      named in request?     │
                          └──────┬─────────────┬───────┘
                        no        │             │  yes
                          ┌───────▼──────┐      │
                          │ Destination   │      │
                          │    Agent      │──────┤ (skipped when city already named)
                          │ +Evaluator/   │      │
                          │  retry        │      │
                          └───────┬──────┘      │
                                  └──────┬───────┘
                                         │ destination decided
                     ┌───────────────────┴───────────────────┐
                     │              PARALLEL STEP              │
                     │   ┌─────────────┐      ┌─────────────┐  │
                     │   │  Flights    │      │   Hotels     │  │
                     │   │   Agent     │      │    Agent     │  │
                     │   │ +Evaluator/ │      │  +Evaluator/ │  │
                     │   │   retry     │      │    retry     │  │
                     │   └──────┬──────┘      └──────┬──────┘  │
                     └──────────┴──────────┬─────────┘─────────┘
                                            │
                          ┌─────────────────▼─────────────────┐
                          │        Output Guardrail             │
                          │ - flight duration plausibility      │
                          │ - hotel city matches destination    │
                          └─────────────────┬─────────────────┘
                                            │
                          ┌─────────────────▼─────────────────┐
                          │          Itinerary Agent            │
                          │        +Evaluator/retry             │
                          └─────────────────┬─────────────────┘
                                            │
                          ┌─────────────────▼─────────────────┐
                          │           Final Itinerary            │
                          │  needs_human_review = true if any    │
                          │  step above failed eval twice or     │
                          │  violated an output guardrail        │
                          └───────────────────────────────────────┘
```

## Cross-cutting concerns (wrap every step above)

- **Tracer** - every guardrail check, agent call, and eval score is written to a shared `trace_id`
  as a JSON line (step, kind, name, detail, latency, token estimate). See `demo/trace.jsonl`.
- **TokenBudget** - a running token-estimate cap; exceeding it raises `BudgetExceeded`, which the
  orchestrator catches to abort the whole pipeline gracefully with a user-facing message.
- **Evaluator retry/escalation** - each agent's output is scored (coherence, budget_adherence,
  completeness) before being used downstream. A failing score triggers one retry of that agent;
  if the retry still fails, the run continues but the final itinerary is flagged
  `needs_human_review`.

## Legend

| Symbol | Meaning |
|---|---|
| Conditional Routing | one call decides whether the Destination Agent runs at all |
| PARALLEL STEP | Flights Agent and Hotels Agent run concurrently via a thread pool |
| +Evaluator/retry | LLM-as-judge scores the output; failing scores get one retry |
