"""Generic HTTP/REST agent adapter."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from eval_harness.adapters.base import AgentAdapter
from eval_harness.schemas import AgentTrace, EvalCase


class HttpAgentAdapter(AgentAdapter):
    """Generic JSON/REST adapter for invoking an external agent service."""

    def __init__(
        self,
        endpoint_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        resolved_url = endpoint_url or os.getenv("AGENT_ENDPOINT_URL", "")
        if not resolved_url:
            raise ValueError(
                "endpoint_url must be provided or set via AGENT_ENDPOINT_URL."
            )
        self._endpoint_url = resolved_url
        self._api_key = api_key if api_key is not None else os.getenv("AGENT_API_KEY")
        self._timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else float(os.getenv("AGENT_TIMEOUT_SECONDS", "30.0"))
        )
        self._headers = dict(headers or {})

    def _build_headers(self) -> dict[str, str]:
        req_headers = {"Content-Type": "application/json", **self._headers}
        if self._api_key:
            req_headers.setdefault("Authorization", f"Bearer {self._api_key}")
        return req_headers

    def invoke(self, case: EvalCase) -> AgentTrace:
        """Send ``case`` as JSON to the configured endpoint and parse the trace."""
        payload: dict[str, Any] = {
            "case_id": case.case_id,
            "input": case.input_prompt,
            "context": case.context,
            "metadata": case.metadata,
        }
        start = time.perf_counter()
        try:
            with httpx.Client(timeout=self._timeout_seconds) as client:
                response = client.post(
                    self._endpoint_url,
                    json=payload,
                    headers=self._build_headers(),
                )
                response.raise_for_status()
                data: dict[str, Any] = response.json()
        except httpx.HTTPError as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return AgentTrace(
                case_id=case.case_id,
                output="",
                latency_ms=elapsed_ms,
                error=str(exc),
                metadata={"adapter": "http", "endpoint": self._endpoint_url},
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AgentTrace(
            case_id=case.case_id,
            output=str(data.get("output", "")),
            tool_calls=list(data.get("tool_calls", [])),
            latency_ms=float(data.get("latency_ms", elapsed_ms)),
            token_usage=dict(data.get("token_usage", {})),
            error=data.get("error"),
            raw_response=data,
            metadata={"adapter": "http", "endpoint": self._endpoint_url},
        )
