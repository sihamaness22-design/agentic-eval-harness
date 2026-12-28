"""Offline tests for runner fault isolation, comparison, and CLI regression gating."""

from __future__ import annotations

from pathlib import Path

from eval_harness.adapters.base import AgentAdapter
from eval_harness.adapters.mock_adapter import MockAgentAdapter
from eval_harness.cli import main as cli_main
from eval_harness.graders import RubricGrader
from eval_harness.reporter import compare_reports, export_report_json
from eval_harness.runner import EvalRunner
from eval_harness.schemas import AgentTrace, EvalCase


class _FlakyAdapter(AgentAdapter):
    def invoke(self, case: EvalCase) -> AgentTrace:
        if case.case_id == "boom":
            raise RuntimeError("Simulated crash")
        return AgentTrace(case_id=case.case_id, output="ok", latency_ms=5.0)


def test_runner_fault_isolation() -> None:
    cases = [
        EvalCase(case_id="ok-1", input_prompt="hi"),
        EvalCase(case_id="boom", input_prompt="crash"),
    ]
    runner = EvalRunner(
        adapter=_FlakyAdapter(),
        graders=[RubricGrader()],
        max_workers=2,
        retries=0,
    )
    report = runner.run(cases, suite_name="fault-test")
    assert report.total_cases == 2
    assert report.passed_cases == 1
    assert report.failed_cases == 1


def test_compare_and_cli_fail_on_regression(tmp_path: Path) -> None:
    cases = [
        EvalCase(case_id="c1", input_prompt="p1", expected_output="a"),
        EvalCase(case_id="c2", input_prompt="p2", expected_output="b"),
    ]
    graders = [RubricGrader(exact_match=True)]

    baseline_runner = EvalRunner(adapter=MockAgentAdapter(), graders=graders)
    baseline_report = baseline_runner.run(cases, suite_name="s", run_id="base")

    candidate_adapter = MockAgentAdapter(responses={"c2": {"output": "wrong"}})
    candidate_runner = EvalRunner(adapter=candidate_adapter, graders=graders)
    candidate_report = candidate_runner.run(cases, suite_name="s", run_id="cand")

    comparison = compare_reports(baseline_report, candidate_report)
    assert comparison.regressions == ["c2"]
    assert comparison.pass_rate_delta == -0.5

    base_path = export_report_json(baseline_report, tmp_path / "base.json")
    cand_path = export_report_json(candidate_report, tmp_path / "cand.json")

    exit_code = cli_main(["compare", str(base_path), str(cand_path), "--fail-on-regression"])
    assert exit_code == 1
