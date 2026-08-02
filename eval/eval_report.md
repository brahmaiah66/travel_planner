# Evaluation Report

Threshold for pass: overall score >= 0.7

| Case | Agent | Coherence | Budget Adherence | Completeness | Overall | Result | Retry/Escalation | Explanation |
|---|---|---|---|---|---|---|---|---|
| TC-1 (Well-formed, on-budget 3-day itinerary) | itinerary | 0.95 | 0.95 | 1.0 | 0.97 | PASS | - | output looks consistent and complete |
| TC-2 (Realistic on-budget destination recommendation) | destination | 0.95 | 0.95 | 1.0 | 0.97 | PASS | - | output looks consistent and complete |
| TC-3 (Itinerary wildly over the stated low budget tier) | itinerary | 0.95 | 0.0 | 1.0 | 0.65 | FAIL | retry -> escalate if still failing | estimated cost exceeds the stated budget tier |
| TC-4 (Incoherent day plan - day count does not match a 5-day trip) | itinerary | 0.55 | 0.95 | 1.0 | 0.83 | FAIL | retry -> escalate if still failing | day plan is inconsistent with the trip length or has empty days |
| TC-5 (Empty / incomplete flights output) | flights | 0.95 | 0.95 | 0.0 | 0.63 | FAIL | retry -> escalate if still failing | output is missing expected content |

**Summary: 2/5 test cases passed.**
