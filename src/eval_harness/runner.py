"""Concurrency-safe evaluation runner with retries, timeouts, and fault isolation."""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
from typing import Any

from eval_harness.adapters.base import AgentAdapter
from eval_harness.graders.base import BaseGrader
from eval_harness.schemas import AgentTrace, EvalCase, EvalResult, SuiteReport

_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_KV_SECRET_RE = re.compile(
    r"((?:api_key|token|secret|password|authorization)\s*[=:]\s*)([^\s,;'\"]+)",
    re.IGNORECASE,
)


def _redact_error_text(text: str) -> str:
    """Redact common credential patterns from error messages."""
    redacted = _BEARER_RE.sub(r"\1[REDACTED]", text)
    return _KV_SECRET_RE.sub(r"\1[REDACTED]", redacted)


class EvalRunner:
    """Executes an evaluation suite against an ``AgentAdapter`` and a list of graders."""

    def __init__(
        self,
        adapter: AgentAdapter,
        graders: Sequence[BaseGrader],
        max_workers: int = 4,
        retries: int = 1,
        case_timeout_seconds: float | None = 30.0,
    ) -> None:
        self._adapter = adapter
        self._graders = list(graders)
        self._max_workers = max(1, max_workers)
        self._retries = max(0, retries)
        self._case_timeout_seconds = case_timeout_seconds

    def _invoke_with_retries(self, case: EvalCase) -> AgentTrace:
        last_error: str | None = None
        for _ in range(self._retries + 1):
            try:
                trace = self._adapter.invoke(case)
                if trace.error is None:
                    return trace
                last_error = trace.error
            except Exception as exc:  # noqa: BLE001
                last_error = _redact_error_text(f"{type(exc).__name__}: {exc}")
        return AgentTrace(
            case_id=case.case_id,
            output="",
            error=_redact_error_text(last_error) if last_error else "Unknown error",
        )

    def _evaluate_case(self, case: EvalCase) -> EvalResult:
        trace = self._invoke_with_retries(case)
        if not self._graders:
            passed = trace.error is None
            return EvalResult(
                case_id=case.case_id,
                passed=passed,
                score=1.0 if passed else 0.0,
                grader_scores={},
                reasons=[] if passed else [trace.error or "Execution failed."],
                trace=trace,
            )

        grader_scores: dict[str, float] = {}
        reasons: list[str] = []
        all_passed = True

        for grader in self._graders:
            try:
                outcome = grader.grade(case, trace)
            except Exception as exc:  # noqa: BLE001
                grader_scores[grader.name] = 0.0
                reasons.append(f"[{grader.name}] Grader error: {exc}")
                all_passed = False
                continue

            grader_scores[outcome.name] = outcome.score
            if not outcome.passed:
                all_passed = False
                if outcome.reason:
                    reasons.append(f"[{outcome.name}] {outcome.reason}")

        mean_score = sum(grader_scores.values()) / len(grader_scores)
        return EvalResult(
            case_id=case.case_id,
            passed=all_passed,
            score=mean_score,
            grader_scores=grader_scores,
            reasons=reasons,
            trace=trace,
        )

    def run(
        self,
        cases: Sequence[EvalCase],
        suite_name: str = "default",
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SuiteReport:
        """Run all ``cases`` concurrently and return an aggregated ``SuiteReport``."""
        resolved_run_id = run_id or str(uuid.uuid4())
        results_by_id: dict[str, EvalResult] = {}

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            future_to_case = {
                executor.submit(self._evaluate_case, case): case for case in cases
            }
            for future in as_completed(future_to_case):
                case = future_to_case[future]
                try:
                    result = future.result(timeout=self._case_timeout_seconds)
                except FuturesTimeoutError:
                    timeout_trace = AgentTrace(
                        case_id=case.case_id,
                        output="",
                        error=f"Case timed out after {self._case_timeout_seconds}s",
                    )
                    result = EvalResult(
                        case_id=case.case_id,
                        passed=False,
                        score=0.0,
                        grader_scores={},
                        reasons=[timeout_trace.error or "Timeout"],
                        trace=timeout_trace,
                    )
                except Exception as exc:  # noqa: BLE001
                    err_trace = AgentTrace(
                        case_id=case.case_id,
                        output="",
                        error=f"Runner fault: {exc}",
                    )
                    result = EvalResult(
                        case_id=case.case_id,
                        passed=False,
                        score=0.0,
                        grader_scores={},
                        reasons=[err_trace.error or "Runner fault"],
                        trace=err_trace,
                    )
                results_by_id[case.case_id] = result

        ordered_results = [results_by_id[c.case_id] for c in cases]
        total = len(ordered_results)
        passed = sum(1 for r in ordered_results if r.passed)
        failed = total - passed
        pass_rate = (passed / total) if total > 0 else 0.0
        mean_score = (sum(r.score for r in ordered_results) / total) if total > 0 else 0.0
        mean_latency = (
            sum(r.trace.latency_ms for r in ordered_results) / total if total > 0 else 0.0
        )

        return SuiteReport(
            suite_name=suite_name,
            run_id=resolved_run_id,
            total_cases=total,
            passed_cases=passed,
            failed_cases=failed,
            pass_rate=pass_rate,
            mean_score=mean_score,
            mean_latency_ms=mean_latency,
            results=ordered_results,
            metadata=dict(metadata or {}),
        )
