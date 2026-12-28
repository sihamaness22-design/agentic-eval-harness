"""Deterministic rubric grader with optional LLM-as-judge hook."""

from __future__ import annotations

import re
from collections.abc import Callable

from eval_harness.graders.base import BaseGrader, GraderOutcome
from eval_harness.schemas import AgentTrace, EvalCase

JudgeFn = Callable[[EvalCase, AgentTrace], tuple[float, str]]


class RubricGrader(BaseGrader):
    """Evaluates output using deterministic checks and an optional judge callback."""

    name = "rubric"

    def __init__(
        self,
        exact_match: bool = False,
        case_sensitive: bool = False,
        required_substrings: list[str] | None = None,
        regex_pattern: str | None = None,
        judge_fn: JudgeFn | None = None,
        pass_threshold: float = 0.7,
    ) -> None:
        self._exact_match = exact_match
        self._case_sensitive = case_sensitive
        self._required_substrings = list(required_substrings or [])
        self._regex = re.compile(regex_pattern) if regex_pattern else None
        self._judge_fn = judge_fn
        self._pass_threshold = pass_threshold

    def grade(self, case: EvalCase, trace: AgentTrace) -> GraderOutcome:
        if trace.error:
            return GraderOutcome(
                name=self.name,
                passed=False,
                score=0.0,
                reason=f"Execution error: {trace.error}",
            )

        output = trace.output
        checks: list[tuple[bool, str]] = []

        if self._exact_match and case.expected_output is not None:
            lhs = output if self._case_sensitive else output.strip().lower()
            rhs = (
                case.expected_output
                if self._case_sensitive
                else case.expected_output.strip().lower()
            )
            ok = lhs == rhs
            checks.append((ok, "Exact match passed." if ok else "Exact match failed."))

        substrings = [*self._required_substrings, *case.metadata.get("required_substrings", [])]
        for sub in substrings:
            haystack = output if self._case_sensitive else output.lower()
            needle = sub if self._case_sensitive else sub.lower()
            ok = needle in haystack
            checks.append((ok, f"Contains '{sub}'." if ok else f"Missing substring '{sub}'."))

        if self._regex is not None:
            ok = bool(self._regex.search(output))
            checks.append((ok, "Regex matched." if ok else "Regex did not match."))

        if self._judge_fn is not None:
            judge_score, judge_reason = self._judge_fn(case, trace)
            clamped = max(0.0, min(1.0, float(judge_score)))
            if not checks:
                return GraderOutcome(
                    name=self.name,
                    passed=clamped >= self._pass_threshold,
                    score=clamped,
                    reason=judge_reason,
                )
            det_score = sum(1.0 for ok, _ in checks if ok) / len(checks)
            combined = (det_score + clamped) / 2.0
            reasons = [msg for ok, msg in checks if not ok]
            if judge_reason:
                reasons.append(judge_reason)
            return GraderOutcome(
                name=self.name,
                passed=combined >= self._pass_threshold,
                score=combined,
                reason="; ".join(reasons) if reasons else "Rubric and judge passed.",
            )

        if not checks:
            ok = bool(output.strip())
            return GraderOutcome(
                name=self.name,
                passed=ok,
                score=1.0 if ok else 0.0,
                reason="Non-empty output." if ok else "Empty output.",
            )

        score = sum(1.0 for ok, _ in checks if ok) / len(checks)
        failures = [msg for ok, msg in checks if not ok]
        return GraderOutcome(
            name=self.name,
            passed=score >= self._pass_threshold,
            score=score,
            reason="; ".join(failures) if failures else "All rubric checks passed.",
        )
