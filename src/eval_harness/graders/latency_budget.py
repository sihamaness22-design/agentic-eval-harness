"""Latency and token/cost SLA grader."""

from __future__ import annotations

from eval_harness.graders.base import BaseGrader, GraderOutcome
from eval_harness.schemas import AgentTrace, EvalCase


class LatencyBudgetGrader(BaseGrader):
    """Checks that execution latency and token usage stay within configured SLAs."""

    name = "latency_budget"

    def __init__(
        self,
        max_latency_ms: float | None = 5000.0,
        max_total_tokens: int | None = None,
    ) -> None:
        self._max_latency_ms = max_latency_ms
        self._max_total_tokens = max_total_tokens

    def grade(self, case: EvalCase, trace: AgentTrace) -> GraderOutcome:
        if trace.error:
            return GraderOutcome(
                name=self.name,
                passed=False,
                score=0.0,
                reason=f"Execution error: {trace.error}",
            )

        violations: list[str] = []
        if self._max_latency_ms is not None and trace.latency_ms > self._max_latency_ms:
            violations.append(
                f"Latency {trace.latency_ms:.1f}ms exceeded budget {self._max_latency_ms:.1f}ms"
            )

        total_tokens = trace.token_usage.get("total_tokens")
        if (
            self._max_total_tokens is not None
            and total_tokens is not None
            and total_tokens > self._max_total_tokens
        ):
            violations.append(
                f"Tokens {total_tokens} exceeded budget {self._max_total_tokens}"
            )

        if violations:
            return GraderOutcome(
                name=self.name,
                passed=False,
                score=0.0,
                reason="; ".join(violations),
            )

        return GraderOutcome(
            name=self.name,
            passed=True,
            score=1.0,
            reason="Within latency and token budgets.",
        )
