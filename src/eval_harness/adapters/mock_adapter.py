"""Deterministic offline mock adapter for testing and local development."""

from __future__ import annotations

from typing import Any

from eval_harness.adapters.base import AgentAdapter
from eval_harness.schemas import AgentTrace, EvalCase


class MockAgentAdapter(AgentAdapter):
    """Deterministic, offline agent adapter.

    Returns preconfigured responses by ``case_id`` or falls back to a
    predictable echo/expected-output response.
    """

    def __init__(
        self,
        responses: dict[str, dict[str, Any]] | None = None,
        default_latency_ms: float = 12.5,
    ) -> None:
        self._responses: dict[str, dict[str, Any]] = responses or {}
        self._default_latency_ms = default_latency_ms

    def invoke(self, case: EvalCase) -> AgentTrace:
        """Return a deterministic trace for ``case`` without network calls."""
        override = self._responses.get(case.case_id)
        if override is not None:
            return AgentTrace(
                case_id=case.case_id,
                output=str(override.get("output", "")),
                tool_calls=list(override.get("tool_calls", [])),
                latency_ms=float(override.get("latency_ms", self._default_latency_ms)),
                token_usage=dict(
                    override.get(
                        "token_usage",
                        {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                    )
                ),
                error=override.get("error"),
                raw_response=dict(override),
                metadata={"adapter": "mock", "overridden": True},
            )

        output = (
            case.expected_output
            if case.expected_output is not None
            else f"mock_response:{case.input_prompt}"
        )
        tool_calls = [{"name": tool_name, "arguments": {}} for tool_name in case.expected_tool_calls]
        return AgentTrace(
            case_id=case.case_id,
            output=output,
            tool_calls=tool_calls,
            latency_ms=self._default_latency_ms,
            token_usage={"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            error=None,
            raw_response={"output": output, "tool_calls": tool_calls},
            metadata={"adapter": "mock", "overridden": False},
        )
