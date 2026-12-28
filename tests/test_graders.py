"""Offline unit tests for all graders."""

from __future__ import annotations

from pydantic import BaseModel

from eval_harness.graders import (
    LatencyBudgetGrader,
    RubricGrader,
    SchemaGrader,
    ToolGrader,
)
from eval_harness.schemas import AgentTrace, EvalCase


class _PersonModel(BaseModel):
    name: str
    age: int


def test_schema_grader_valid_and_invalid() -> None:
    grader = SchemaGrader(required_keys=["name"], pydantic_model=_PersonModel)
    case = EvalCase(case_id="s1", input_prompt="extract")

    good_trace = AgentTrace(case_id="s1", output='{"name": "Ada", "age": 36}')
    assert grader.grade(case, good_trace).passed is True

    bad_json = AgentTrace(case_id="s1", output="{not-json")
    assert grader.grade(case, bad_json).passed is False

    missing_key = AgentTrace(case_id="s1", output='{"age": 36}')
    assert grader.grade(case, missing_key).passed is False


def test_tool_grader_order_and_forbidden() -> None:
    case = EvalCase(
        case_id="t1",
        input_prompt="run tools",
        expected_tool_calls=["search", "summarize"],
        metadata={"forbidden_tools": ["delete_all"]},
    )
    unordered = ToolGrader(enforce_order=False)
    ordered = ToolGrader(enforce_order=True)

    swapped_trace = AgentTrace(
        case_id="t1",
        output="done",
        tool_calls=[{"name": "summarize"}, {"name": "search"}],
    )
    assert unordered.grade(case, swapped_trace).passed is True
    assert ordered.grade(case, swapped_trace).passed is False

    forbidden_trace = AgentTrace(
        case_id="t1",
        output="done",
        tool_calls=[{"name": "search"}, {"name": "delete_all"}],
    )
    assert unordered.grade(case, forbidden_trace).passed is False


def test_rubric_grader_deterministic_and_judge_hook() -> None:
    case = EvalCase(case_id="r1", input_prompt="hi", expected_output="Hello world")
    trace = AgentTrace(case_id="r1", output="Hello world!")

    det_grader = RubricGrader(required_substrings=["hello"], regex_pattern=r"world!?$")
    assert det_grader.grade(case, trace).passed is True

    judge_grader = RubricGrader(judge_fn=lambda c, t: (0.9, "Looks good"), pass_threshold=0.8)
    outcome = judge_grader.grade(case, trace)
    assert outcome.passed is True
    assert outcome.score == 0.9


def test_latency_budget_grader() -> None:
    grader = LatencyBudgetGrader(max_latency_ms=100.0, max_total_tokens=50)
    case = EvalCase(case_id="l1", input_prompt="fast")

    ok_trace = AgentTrace(case_id="l1", output="ok", latency_ms=40.0, token_usage={"total_tokens": 20})
    assert grader.grade(case, ok_trace).passed is True

    slow_trace = AgentTrace(
        case_id="l1", output="ok", latency_ms=250.0, token_usage={"total_tokens": 80}
    )
    outcome = grader.grade(case, slow_trace)
    assert outcome.passed is False
    assert "Latency" in outcome.reason
    assert "Tokens" in outcome.reason
