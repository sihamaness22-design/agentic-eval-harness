"""Offline tests for core schemas and the mock agent adapter."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from eval_harness.adapters.mock_adapter import MockAgentAdapter
from eval_harness.schemas import (
    AgentTrace,
    EvalCase,
    EvalResult,
    RunComparison,
    SuiteReport,
)


def test_eval_case_and_trace_schemas() -> None:
    case = EvalCase(
        case_id="case-001",
        input_prompt="What is the capital of France?",
        expected_output="Paris",
        expected_tool_calls=["geo_lookup"],
        tags=["geography"],
    )
    trace = AgentTrace(
        case_id=case.case_id,
        output="Paris",
        tool_calls=[{"name": "geo_lookup", "arguments": {"country": "France"}}],
        latency_ms=15.0,
        token_usage={"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
    )
    result = EvalResult(
        case_id=case.case_id,
        passed=True,
        score=1.0,
        grader_scores={"exact_match": 1.0},
        reasons=["Matched expected output."],
        trace=trace,
    )
    report = SuiteReport(
        suite_name="smoke",
        run_id="run-1",
        total_cases=1,
        passed_cases=1,
        failed_cases=0,
        pass_rate=1.0,
        mean_score=1.0,
        mean_latency_ms=15.0,
        results=[result],
    )
    comparison = RunComparison(
        baseline_run_id="run-0",
        candidate_run_id="run-1",
        baseline_pass_rate=0.5,
        candidate_pass_rate=1.0,
        pass_rate_delta=0.5,
        baseline_mean_score=0.5,
        candidate_mean_score=1.0,
        score_delta=0.5,
        improvements=["case-001"],
    )

    assert report.passed_cases == 1
    assert comparison.pass_rate_delta == pytest.approx(0.5)


def test_suite_report_rejects_mismatched_counts() -> None:
    with pytest.raises(ValidationError):
        SuiteReport(
            suite_name="invalid",
            run_id="run-bad",
            total_cases=2,
            passed_cases=1,
            failed_cases=0,
            pass_rate=0.5,
            mean_score=0.5,
            mean_latency_ms=10.0,
        )


def test_mock_adapter_default_and_override() -> None:
    adapter = MockAgentAdapter(
        responses={
            "case-override": {
                "output": "custom answer",
                "tool_calls": [{"name": "search", "arguments": {"q": "test"}}],
                "latency_ms": 5.0,
            }
        }
    )

    default_case = EvalCase(
        case_id="case-default",
        input_prompt="Hello",
        expected_output="Hi there",
        expected_tool_calls=["greet"],
    )
    default_trace = adapter.invoke(default_case)
    assert default_trace.output == "Hi there"
    assert default_trace.tool_calls == [{"name": "greet", "arguments": {}}]
    assert default_trace.error is None

    override_case = EvalCase(case_id="case-override", input_prompt="Ignored")
    override_trace = adapter.invoke(override_case)
    assert override_trace.output == "custom answer"
    assert override_trace.latency_ms == 5.0
    assert override_trace.metadata["overridden"] is True
