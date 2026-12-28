"""Tool-call verification grader."""

from __future__ import annotations

from eval_harness.graders.base import BaseGrader, GraderOutcome
from eval_harness.schemas import AgentTrace, EvalCase


class ToolGrader(BaseGrader):
    """Checks expected tool calls, optional ordering, and forbidden tools."""

    name = "tool"

    def __init__(
        self,
        enforce_order: bool = False,
        forbidden_tools: list[str] | None = None,
    ) -> None:
        self._enforce_order = enforce_order
        self._forbidden_tools = set(forbidden_tools or [])

    def grade(self, case: EvalCase, trace: AgentTrace) -> GraderOutcome:
        if trace.error:
            return GraderOutcome(
                name=self.name,
                passed=False,
                score=0.0,
                reason=f"Execution error: {trace.error}",
            )

        called = [str(tc.get("name", "")) for tc in trace.tool_calls if tc.get("name")]
        case_forbidden = set(case.metadata.get("forbidden_tools", []))
        forbidden = self._forbidden_tools | case_forbidden
        used_forbidden = sorted(set(called) & forbidden)
        if used_forbidden:
            return GraderOutcome(
                name=self.name,
                passed=False,
                score=0.0,
                reason=f"Forbidden tool(s) called: {', '.join(used_forbidden)}",
            )

        expected = list(case.expected_tool_calls)
        if not expected:
            return GraderOutcome(
                name=self.name,
                passed=True,
                score=1.0,
                reason="No expected tool calls required.",
            )

        if self._enforce_order:
            if called == expected:
                return GraderOutcome(
                    name=self.name,
                    passed=True,
                    score=1.0,
                    reason="Tool calls matched expected sequence.",
                )
            return GraderOutcome(
                name=self.name,
                passed=False,
                score=0.0,
                reason=f"Expected order {expected}, got {called}.",
            )

        missing = [t for t in expected if t not in called]
        if missing:
            matched = len(expected) - len(missing)
            score = matched / len(expected)
            return GraderOutcome(
                name=self.name,
                passed=False,
                score=score,
                reason=f"Missing expected tool(s): {', '.join(missing)}",
            )

        return GraderOutcome(
            name=self.name,
            passed=True,
            score=1.0,
            reason="All expected tools were called.",
        )
