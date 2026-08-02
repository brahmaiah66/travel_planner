"""Runs the Evaluator across 5 synthetic test cases and writes a scored
pass/fail report table to eval/eval_report.md.

Usage: python eval/run_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluator import Evaluator  # noqa: E402
from src.llm_client import MockLLMClient  # noqa: E402

THRESHOLD = 0.7


def run() -> None:
    cases_path = Path(__file__).parent / "test_cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))

    evaluator = Evaluator(llm_client=MockLLMClient(), threshold=THRESHOLD)

    rows = []
    for case in cases:
        result = evaluator.evaluate(case["agent"], case["input"], case["output"])
        rows.append(
            {
                "case_id": case["case_id"],
                "description": case["description"],
                "agent": case["agent"],
                "coherence": result.scores["coherence"],
                "budget_adherence": result.scores["budget_adherence"],
                "completeness": result.scores["completeness"],
                "overall": round(result.overall, 2),
                "pass_fail": "PASS" if result.passed else "FAIL",
                "retry_or_escalate": "-" if result.passed else "retry -> escalate if still failing",
                "explanation": result.explanation,
            }
        )

    lines = [
        "# Evaluation Report",
        "",
        f"Threshold for pass: overall score >= {THRESHOLD}",
        "",
        "| Case | Agent | Coherence | Budget Adherence | Completeness | Overall | Result | Retry/Escalation | Explanation |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['case_id']} ({row['description']}) | {row['agent']} | "
            f"{row['coherence']} | {row['budget_adherence']} | {row['completeness']} | "
            f"{row['overall']} | {row['pass_fail']} | {row['retry_or_escalate']} | {row['explanation']} |"
        )

    passed = sum(1 for r in rows if r["pass_fail"] == "PASS")
    lines += ["", f"**Summary: {passed}/{len(rows)} test cases passed.**"]

    report_path = Path(__file__).parent / "eval_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"\nWrote report to {report_path}")


if __name__ == "__main__":
    run()
