"""MLflow tracking integration with dataset hashing and offline fallback."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any

from eval_harness.schemas import SuiteReport

_LOGGER = logging.getLogger(__name__)
_SENSITIVE_KEY_FRAGMENTS = (
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "passwd",
    "authorization",
    "auth_header",
    "credential",
)


def _redact_sensitive(params: dict[str, Any]) -> dict[str, str]:
    """Redact values whose keys look like credentials or tokens."""
    sanitized: dict[str, str] = {}
    for key, value in params.items():
        lowered = key.lower()
        if any(frag in lowered for frag in _SENSITIVE_KEY_FRAGMENTS):
            sanitized[key] = "[REDACTED]"
        else:
            sanitized[key] = str(value)
    return sanitized


def compute_dataset_sha256(dataset_path: Path) -> str:
    """Compute the SHA-256 hex digest of a dataset file."""
    hasher = hashlib.sha256()
    with dataset_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class MLflowTracker:
    """Logs evaluation suite runs to MLflow with graceful offline fallback."""

    def __init__(
        self,
        enabled: bool = True,
        tracking_uri: str | None = None,
        experiment_name: str | None = None,
        prompt_version: str = "v1",
    ) -> None:
        self._enabled = enabled
        self._tracking_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI")
        self._experiment_name = (
            experiment_name or os.getenv("MLFLOW_EXPERIMENT_NAME", "agentic-eval-harness")
        )
        self._prompt_version = prompt_version

    def log_report(
        self,
        report: SuiteReport,
        dataset_path: Path | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> str | None:
        """Log ``report`` to MLflow if enabled; returns MLflow run ID or ``None``."""
        if not self._enabled:
            return None

        try:
            import mlflow
        except ImportError:
            return None

        dataset_hash = (
            compute_dataset_sha256(dataset_path)
            if dataset_path is not None and dataset_path.is_file()
            else "none"
        )
        params: dict[str, Any] = {
            "suite_name": report.suite_name,
            "harness_run_id": report.run_id,
            "prompt_version": self._prompt_version,
            "dataset_sha256": dataset_hash,
            **_redact_sensitive(extra_params or {}),
        }
        metrics: dict[str, float] = {
            "total_cases": float(report.total_cases),
            "passed_cases": float(report.passed_cases),
            "failed_cases": float(report.failed_cases),
            "pass_rate": report.pass_rate,
            "mean_score": report.mean_score,
            "mean_latency_ms": report.mean_latency_ms,
        }

        try:
            if self._tracking_uri:
                mlflow.set_tracking_uri(self._tracking_uri)
            mlflow.set_experiment(self._experiment_name)
            with mlflow.start_run(run_name=f"{report.suite_name}-{report.run_id[:8]}") as active_run:
                mlflow.log_params(params)
                mlflow.log_metrics(metrics)
                return str(active_run.info.run_id)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("MLflow logging skipped due to error: %s", exc)
            return None
