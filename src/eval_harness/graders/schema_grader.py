"""JSON and Pydantic schema grader."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ValidationError

from eval_harness.graders.base import BaseGrader, GraderOutcome
from eval_harness.schemas import AgentTrace, EvalCase


class SchemaGrader(BaseGrader):
    """Validates that agent output is valid JSON and satisfies required keys or a Pydantic model."""

    name = "schema"

    def __init__(
        self,
        required_keys: list[str] | None = None,
        pydantic_model: type[BaseModel] | None = None,
    ) -> None:
        self._required_keys = list(required_keys or [])
        self._pydantic_model = pydantic_model

    def grade(self, case: EvalCase, trace: AgentTrace) -> GraderOutcome:
        if trace.error:
            return GraderOutcome(
                name=self.name,
                passed=False,
                score=0.0,
                reason=f"Execution error: {trace.error}",
            )

        try:
            parsed: Any = json.loads(trace.output)
        except json.JSONDecodeError as exc:
            return GraderOutcome(
                name=self.name,
                passed=False,
                score=0.0,
                reason=f"Invalid JSON output: {exc.msg}",
            )

        if not isinstance(parsed, dict):
            return GraderOutcome(
                name=self.name,
                passed=False,
                score=0.0,
                reason="JSON output must be an object.",
            )

        case_keys = case.metadata.get("required_keys", [])
        all_required = list(dict.fromkeys([*self._required_keys, *case_keys]))
        missing = [k for k in all_required if k not in parsed]
        if missing:
            return GraderOutcome(
                name=self.name,
                passed=False,
                score=0.0,
                reason=f"Missing required keys: {', '.join(missing)}",
            )

        if self._pydantic_model is not None:
            try:
                self._pydantic_model.model_validate(parsed)
            except ValidationError as exc:
                return GraderOutcome(
                    name=self.name,
                    passed=False,
                    score=0.0,
                    reason=f"Pydantic validation failed: {exc.error_count()} error(s)",
                )

        return GraderOutcome(
            name=self.name,
            passed=True,
            score=1.0,
            reason="Valid JSON matching schema requirements.",
        )
