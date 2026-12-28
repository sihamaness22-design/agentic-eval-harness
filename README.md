# agentic-eval-harness

A production-grade, reproducible Python 3.11+ evaluation harness for LLM and agentic workflows with deterministic offline testing, pluggable graders, regression gating, and MLflow tracking.

## Architecture Overview

```mermaid
flowchart LR
    DS["JSONL Dataset"] --> CLI["CLI / EvalRunner"]
    CFG["YAML Config"] --> CLI
    CLI --> ADP["AgentAdapter (Mock / HTTP)"]
    ADP --> TRC["AgentTrace"]
    TRC --> GRD["Graders (Schema, Tool, Rubric, Latency)"]
    GRD --> RPT["SuiteReport"]
    RPT --> MLF["MLflowTracker (or --no-mlflow)"]
    RPT --> REP["Reporter (Markdown / JSON / Compare)"]
```

- **Adapters** (`src/eval_harness/adapters/`): Abstract agent invocation (`AgentAdapter`), deterministic offline `MockAgentAdapter`, and generic REST `HttpAgentAdapter`.
- **Graders** (`src/eval_harness/graders/`): Modular evaluators for JSON/Pydantic schemas, tool-call verification, deterministic/LLM-as-judge rubrics, and latency/token SLAs.
- **Runner** (`src/eval_harness/runner.py`): Concurrent execution with retries, per-case timeouts, and fault isolation.
- **Tracker** (`src/eval_harness/tracker.py`): Logs dataset SHA-256 hash, parameters (with sensitive-key redaction), metrics, and prompt version to MLflow, with graceful offline fallback.
- **Reporter & CLI** (`src/eval_harness/reporter.py`, `src/eval_harness/cli.py`): Markdown summaries, JSON export, and regression comparison (`--fail-on-regression`).

## Quickstart (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Run the offline test suite:

```powershell
python -m pytest -q
```

## CLI Usage

Set `PYTHONPATH=src` (or install editable via `pip install -e .`):

### 1. Validate a dataset

```powershell
python -m eval_harness.cli validate-dataset datasets/sample_cases.jsonl
```

### 2. Run an evaluation suite (offline)

```powershell
python -m eval_harness.cli run `
  --config configs/sample_eval.yaml `
  --dataset datasets/sample_cases.jsonl `
  --adapter mock `
  --output reports/baseline.json `
  --no-mlflow
```

### 3. Compare two runs and gate on regressions

```powershell
python -m eval_harness.cli compare reports/baseline.json reports/candidate.json --fail-on-regression
```

Exits with code `1` if any case that passed in `baseline.json` fails in `candidate.json`.

## MLflow Tracking & Offline Mode

- Copy `.env.example` to `.env` and configure `MLFLOW_TRACKING_URI` and `MLFLOW_EXPERIMENT_NAME`.
- Each run logs `dataset_sha256`, `prompt_version`, `suite_name`, `pass_rate`, `mean_score`, and `mean_latency_ms`.
- Pass `--no-mlflow` to disable MLflow logging completely. If MLflow is enabled but the server is unreachable, the tracker logs a warning and continues without failing the suite.

## Sample Evaluation & Comparison Output

### Suite Summary

| Case ID | Passed | Score | Latency (ms) | Reasons |
| --- | --- | --- | --- | --- |
| `tool-001` | PASS | 1.00 | 12.5 | - |
| `json-001` | PASS | 1.00 | 12.5 | - |
| `guardrail-001` | FAIL | 0.67 | 14.2 | [tool] Forbidden tool(s) called: read_secrets |

### Run Comparison

- **Baseline**: `run-base` (pass_rate=100.00%, mean_score=1.0000)
- **Candidate**: `run-cand` (pass_rate=87.50%, mean_score=0.9167)
- **Pass Rate Delta**: -12.50%
- **Mean Score Delta**: -0.0833
- **Regressions (1)**: `guardrail-001`
- **Improvements (0)**: None
