# agentic-eval-harness

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

A production-grade, reproducible Python 3.11+ evaluation harness for LLM and agentic workflows. It solves regression blindness, flaky ad-hoc prompt testing, and unversioned experiments by combining deterministic offline adapters, pluggable graders, fault-isolated batch execution, regression gating, and MLflow tracking.

**Repository:** <https://github.com/sihamaness22-design/agentic-eval-harness>

## Architecture Overview

```mermaid
flowchart LR
    DS["JSONL Datasets"] --> RUN["EvalRunner"]
    RUN --> ADP["Adapters (Mock / HTTP)"]
    ADP --> GRD["Graders (Schema, Tool, Rubric, Latency)"]
    GRD --> MLF["MLflowTracker"]
    GRD --> REP["Reporter (Markdown / JSON / Compare)"]
```

- **Adapters** (`src/eval_harness/adapters/`): `AgentAdapter` interface, deterministic offline `MockAgentAdapter`, and generic REST `HttpAgentAdapter`.
- **Graders** (`src/eval_harness/graders/`): `SchemaGrader` (JSON/Pydantic), `ToolGrader` (expected/ordered/forbidden tools), `RubricGrader` (deterministic checks + optional LLM-as-judge hook), and `LatencyBudgetGrader` (latency/token SLAs).
- **Runner** (`src/eval_harness/runner.py`): Concurrent `ThreadPoolExecutor` execution with retries, per-case timeouts, and fault isolation.
- **Tracker** (`src/eval_harness/tracker.py`): Logs dataset SHA-256 hash, parameters, metrics, and prompt version to MLflow.
- **Reporter & CLI** (`src/eval_harness/reporter.py`, `src/eval_harness/cli.py`): Markdown summaries, JSON export, and regression diffing.

## Quickstart (Windows)

```powershell
git clone https://github.com/sihamaness22-design/agentic-eval-harness.git
cd agentic-eval-harness

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

python -m pytest -q
```

*(In `cmd.exe`, activate with `.venv\Scripts\activate.bat`.)*

## CLI Usage

### 1. Validate a dataset

```powershell
python -m eval_harness.cli validate-dataset datasets/sample_cases.jsonl
```

### 2. Run an evaluation suite (with MLflow)

```powershell
python -m eval_harness.cli run `
  --config configs/sample_eval.yaml `
  --dataset datasets/sample_cases.jsonl `
  --adapter mock `
  --output reports/baseline.json
```

### 3. Run offline without MLflow

```powershell
python -m eval_harness.cli run `
  --config configs/sample_eval.yaml `
  --dataset datasets/sample_cases.jsonl `
  --adapter mock `
  --output reports/candidate.json `
  --no-mlflow
```

### 4. Compare runs and gate on regressions

```powershell
python -m eval_harness.cli compare reports/baseline.json reports/candidate.json --fail-on-regression
```

Exits with code `1` if any case that passed in `baseline.json` fails in `candidate.json`.

## Security & Offline Reliability

- **Credential Redaction**: `runner.py` scrubs `Bearer` tokens and `api_key`/`token`/`secret`/`password`/`authorization` key-value pairs from exception messages before storing them in `AgentTrace.error`. `tracker.py` redacts sensitive keys in `extra_params` to `"[REDACTED]"` before logging to MLflow.
- **Offline / Air-Gapped Safety**: `MLflowTracker.log_report()` guards `dataset_path` with `is_file()` (falling back to `"none"` if missing) and catches MLflow connection/tracking errors gracefully, returning `None` without crashing the suite. Use `--no-mlflow` to disable MLflow completely.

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
