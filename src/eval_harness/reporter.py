"""Markdown reporting, failure diffing, and JSON export."""

from __future__ import annotations

from pathlib import Path

from eval_harness.schemas import RunComparison, SuiteReport


def render_markdown_summary(report: SuiteReport) -> str:
    """Render a Markdown summary table and failure details for ``report``."""
    lines = [
        f"# Evaluation Report: {report.suite_name}",
        "",
        f"- **Run ID**: `{report.run_id}`",
        f"- **Total Cases**: {report.total_cases}",
        f"- **Passed**: {report.passed_cases} | **Failed**: {report.failed_cases}",
        f"- **Pass Rate**: {report.pass_rate:.2%}",
        f"- **Mean Score**: {report.mean_score:.4f}",
        f"- **Mean Latency**: {report.mean_latency_ms:.1f} ms",
        "",
        "| Case ID | Passed | Score | Latency (ms) | Reasons |",
        "| --- | --- | --- | --- | --- |",
    ]
    for result in report.results:
        status = "PASS" if result.passed else "FAIL"
        reason_text = "; ".join(result.reasons) if result.reasons else "-"
        lines.append(
            f"| `{result.case_id}` | {status} | {result.score:.2f} | "
            f"{result.trace.latency_ms:.1f} | {reason_text} |"
        )
    return "\n".join(lines) + "\n"


def compare_reports(baseline: SuiteReport, candidate: SuiteReport) -> RunComparison:
    """Compare ``candidate`` against ``baseline`` and identify regressions/improvements."""
    baseline_map = {r.case_id: r.passed for r in baseline.results}
    candidate_map = {r.case_id: r.passed for r in candidate.results}

    regressions: list[str] = []
    improvements: list[str] = []

    for case_id in sorted(set(baseline_map) & set(candidate_map)):
        was_passed = baseline_map[case_id]
        now_passed = candidate_map[case_id]
        if was_passed and not now_passed:
            regressions.append(case_id)
        elif not was_passed and now_passed:
            improvements.append(case_id)

    return RunComparison(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        baseline_pass_rate=baseline.pass_rate,
        candidate_pass_rate=candidate.pass_rate,
        pass_rate_delta=candidate.pass_rate - baseline.pass_rate,
        baseline_mean_score=baseline.mean_score,
        candidate_mean_score=candidate.mean_score,
        score_delta=candidate.mean_score - baseline.mean_score,
        regressions=regressions,
        improvements=improvements,
    )


def render_comparison_markdown(comparison: RunComparison) -> str:
    """Render a Markdown diff summary for a ``RunComparison``."""
    lines = [
        "# Run Comparison",
        "",
        f"- **Baseline**: `{comparison.baseline_run_id}` "
        f"(pass_rate={comparison.baseline_pass_rate:.2%}, "
        f"mean_score={comparison.baseline_mean_score:.4f})",
        f"- **Candidate**: `{comparison.candidate_run_id}` "
        f"(pass_rate={comparison.candidate_pass_rate:.2%}, "
        f"mean_score={comparison.candidate_mean_score:.4f})",
        f"- **Pass Rate Delta**: {comparison.pass_rate_delta:+.2%}",
        f"- **Mean Score Delta**: {comparison.score_delta:+.4f}",
        f"- **Regressions ({len(comparison.regressions)})**: "
        f"{', '.join(comparison.regressions) if comparison.regressions else 'None'}",
        f"- **Improvements ({len(comparison.improvements)})**: "
        f"{', '.join(comparison.improvements) if comparison.improvements else 'None'}",
    ]
    return "\n".join(lines) + "\n"


def export_report_json(report: SuiteReport, output_path: Path) -> Path:
    """Write ``report`` to ``output_path`` as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return output_path
