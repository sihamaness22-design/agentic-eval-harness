"""Core Pydantic v2 schemas for the evaluation harness."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field, model_validator


class EvalCase(BaseModel):
    """A single evaluation test case."""

    case_id: str = Field(..., min_length=1, description="Unique identifier for the test case.")
    input_prompt: str = Field(..., min_length=1, description="Prompt or query sent to the agent.")
    context: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional structured context or session state passed to the agent.",
    )
    expected_output: str | None = Field(
        default=None,
        description="Optional reference output for comparison.",
    )
    expected_tool_calls: list[str] = Field(
        default_factory=list,
        description="Optional list of expected tool names invoked during execution.",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Optional categorization tags for filtering and slicing.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary case-level metadata.",
    )


class AgentTrace(BaseModel):
    """Execution trace returned by an agent adapter."""

    case_id: str = Field(..., min_length=1, description="Identifier of the evaluated case.")
    output: str = Field(default="", description="Final text output produced by the agent.")
    tool_calls: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Recorded tool invocations, each with at least a 'name' key.",
    )
    latency_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="End-to-end execution latency in milliseconds.",
    )
    token_usage: dict[str, int] = Field(
        default_factory=dict,
        description="Token counts (e.g. prompt_tokens, completion_tokens, total_tokens).",
    )
    error: str | None = Field(
        default=None,
        description="Error message if agent execution failed.",
    )
    raw_response: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional raw payload returned by the underlying agent endpoint.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary trace-level metadata.",
    )


class EvalResult(BaseModel):
    """Evaluation outcome for a single case."""

    case_id: str = Field(..., min_length=1, description="Identifier of the evaluated case.")
    passed: bool = Field(..., description="Whether the case met all passing criteria.")
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized aggregate score in [0.0, 1.0].",
    )
    grader_scores: dict[str, float] = Field(
        default_factory=dict,
        description="Per-grader normalized scores.",
    )
    reasons: list[str] = Field(
        default_factory=list,
        description="Human-readable explanations from graders.",
    )
    trace: AgentTrace = Field(..., description="Execution trace associated with this result.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary result-level metadata.",
    )


class SuiteReport(BaseModel):
    """Aggregated report for an evaluation suite run."""

    suite_name: str = Field(..., min_length=1, description="Name of the evaluation suite.")
    run_id: str = Field(..., min_length=1, description="Unique identifier for this run.")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC timestamp when the report was generated.",
    )
    total_cases: int = Field(..., ge=0, description="Total number of evaluated cases.")
    passed_cases: int = Field(..., ge=0, description="Number of passed cases.")
    failed_cases: int = Field(..., ge=0, description="Number of failed cases.")
    pass_rate: float = Field(..., ge=0.0, le=1.0, description="Fraction of passed cases.")
    mean_score: float = Field(..., ge=0.0, le=1.0, description="Mean aggregate score.")
    mean_latency_ms: float = Field(..., ge=0.0, description="Mean execution latency in ms.")
    results: list[EvalResult] = Field(
        default_factory=list,
        description="Individual case evaluation results.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Run-level metadata (e.g. model, git sha, config).",
    )

    @model_validator(mode="after")
    def _validate_counts(self) -> SuiteReport:
        if self.passed_cases + self.failed_cases != self.total_cases:
            raise ValueError("passed_cases + failed_cases must equal total_cases")
        return self


class RunComparison(BaseModel):
    """Comparison between a baseline run and a candidate run."""

    baseline_run_id: str = Field(..., min_length=1, description="Run ID of the baseline.")
    candidate_run_id: str = Field(..., min_length=1, description="Run ID of the candidate.")
    baseline_pass_rate: float = Field(..., ge=0.0, le=1.0)
    candidate_pass_rate: float = Field(..., ge=0.0, le=1.0)
    pass_rate_delta: float = Field(..., description="candidate_pass_rate - baseline_pass_rate.")
    baseline_mean_score: float = Field(..., ge=0.0, le=1.0)
    candidate_mean_score: float = Field(..., ge=0.0, le=1.0)
    score_delta: float = Field(..., description="candidate_mean_score - baseline_mean_score.")
    regressions: list[str] = Field(
        default_factory=list,
        description="Case IDs that passed in baseline but failed in candidate.",
    )
    improvements: list[str] = Field(
        default_factory=list,
        description="Case IDs that failed in baseline but passed in candidate.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional comparison metadata.",
    )
