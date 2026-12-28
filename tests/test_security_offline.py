"""Unit tests for credential redaction and offline MLflow fallback."""

from __future__ import annotations

from pathlib import Path

from eval_harness.adapters.base import AgentAdapter
from eval_harness.graders import RubricGrader
from eval_harness.runner import EvalRunner
from eval_harness.schemas import AgentTrace, EvalCase, SuiteReport
from eval_harness.tracker import MLflowTracker, _redact_sensitive


class _LeakyErrorAdapter(AgentAdapter):
    def invoke(self, case: EvalCase) -> AgentTrace:
        raise RuntimeError("Request failed with Authorization: Bearer secret-jwt-123 and api_key=my-secret-key")


def test_runner_redacts_secrets_from_error_traces() -> None:
    runner = EvalRunner(adapter=_LeakyErrorAdapter(), graders=[RubricGrader()], retries=0)
    report = runner.run([EvalCase(case_id="leak-1", input_prompt="test")], suite_name="sec")

    result = report.results[0]
    assert result.passed is False
    assert result.trace.error is not None
    assert "secret-jwt-123" not in result.trace.error
    assert "my-secret-key" not in result.trace.error
    assert "[REDACTED]" in result.trace.error


def test_tracker_redacts_sensitive_params() -> None:
    sanitized = _redact_sensitive(
        {
            "api_key": "sk-live-123",
            "auth_header": "Bearer xyz",
            "model_name": "gpt-4o-mini",
        }
    )
    assert sanitized["api_key"] == "[REDACTED]"
    assert sanitized["auth_header"] == "[REDACTED]"
    assert sanitized["model_name"] == "gpt-4o-mini"


def test_tracker_offline_unreachable_server_and_missing_dataset(tmp_path: Path) -> None:
    report = SuiteReport(
        suite_name="offline",
        run_id="run-offline",
        total_cases=0,
        passed_cases=0,
        failed_cases=0,
        pass_rate=0.0,
        mean_score=0.0,
        mean_latency_ms=0.0,
    )
    tracker = MLflowTracker(
        enabled=True,
        tracking_uri="http://127.0.0.1:59999",
        experiment_name="offline-test",
    )
    run_id = tracker.log_report(report, dataset_path=tmp_path / "does_not_exist.jsonl")
    assert run_id is None
