"""Command-line interface for agentic-eval-harness."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

from eval_harness.adapters.http_adapter import HttpAgentAdapter
from eval_harness.adapters.mock_adapter import MockAgentAdapter
from eval_harness.graders import (
    BaseGrader,
    LatencyBudgetGrader,
    RubricGrader,
    ToolGrader,
)
from eval_harness.reporter import (
    compare_reports,
    export_report_json,
    render_comparison_markdown,
    render_markdown_summary,
)
from eval_harness.runner import EvalRunner
from eval_harness.schemas import EvalCase, SuiteReport
from eval_harness.tracker import MLflowTracker


def load_dataset(dataset_path: Path) -> list[EvalCase]:
    """Load and validate a JSONL dataset into ``EvalCase`` objects."""
    cases: list[EvalCase] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                cases.append(EvalCase.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Invalid case at line {line_no}: {exc}") from exc
    return cases


def _build_graders(config: dict[str, Any]) -> list[BaseGrader]:
    graders_cfg = config.get("graders", {})
    graders: list[BaseGrader] = [
        ToolGrader(
            enforce_order=bool(graders_cfg.get("enforce_tool_order", False)),
            forbidden_tools=list(graders_cfg.get("forbidden_tools", [])),
        ),
        RubricGrader(
            exact_match=bool(graders_cfg.get("exact_match", False)),
        ),
        LatencyBudgetGrader(
            max_latency_ms=graders_cfg.get("max_latency_ms", 5000.0),
            max_total_tokens=graders_cfg.get("max_total_tokens"),
        ),
    ]
    return graders


def _cmd_run(args: argparse.Namespace) -> int:
    config: dict[str, Any] = {}
    if args.config:
        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    dataset_path = Path(args.dataset or config.get("dataset", "datasets/sample_cases.jsonl"))
    cases = load_dataset(dataset_path)

    adapter_type = args.adapter or config.get("adapter", "mock")
    adapter = MockAgentAdapter() if adapter_type == "mock" else HttpAgentAdapter()

    runner = EvalRunner(
        adapter=adapter,
        graders=_build_graders(config),
        max_workers=int(config.get("max_workers", 4)),
        retries=int(config.get("retries", 1)),
        case_timeout_seconds=float(config.get("case_timeout_seconds", 30.0)),
    )
    report = runner.run(cases, suite_name=str(config.get("suite_name", "default")))

    tracker = MLflowTracker(
        enabled=not args.no_mlflow,
        prompt_version=str(config.get("prompt_version", "v1")),
    )
    tracker.log_report(report, dataset_path=dataset_path)

    output_json = Path(args.output or f"reports/{report.suite_name}_{report.run_id[:8]}.json")
    export_report_json(report, output_json)
    print(render_markdown_summary(report))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline = SuiteReport.model_validate_json(Path(args.baseline).read_text(encoding="utf-8"))
    candidate = SuiteReport.model_validate_json(Path(args.candidate).read_text(encoding="utf-8"))
    comparison = compare_reports(baseline, candidate)
    print(render_comparison_markdown(comparison))
    if args.fail_on_regression and comparison.regressions:
        return 1
    return 0


def _cmd_validate_dataset(args: argparse.Namespace) -> int:
    cases = load_dataset(Path(args.dataset))
    print(f"Validated {len(cases)} case(s) successfully.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(prog="eval-harness", description="Agentic Eval Harness CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Run an evaluation suite")
    run_p.add_argument("--config", type=str, default=None, help="Path to YAML eval config")
    run_p.add_argument("--dataset", type=str, default=None, help="Path to JSONL dataset")
    run_p.add_argument("--adapter", choices=["mock", "http"], default=None)
    run_p.add_argument("--output", type=str, default=None, help="Output JSON report path")
    run_p.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")
    run_p.set_defaults(func=_cmd_run)

    cmp_p = subparsers.add_parser("compare", help="Compare two JSON suite reports")
    cmp_p.add_argument("baseline", type=str, help="Path to baseline report JSON")
    cmp_p.add_argument("candidate", type=str, help="Path to candidate report JSON")
    cmp_p.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 if any regressions are detected",
    )
    cmp_p.set_defaults(func=_cmd_compare)

    val_p = subparsers.add_parser("validate-dataset", help="Validate a JSONL dataset")
    val_p.add_argument("dataset", type=str, help="Path to JSONL dataset")
    val_p.set_defaults(func=_cmd_validate_dataset)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
