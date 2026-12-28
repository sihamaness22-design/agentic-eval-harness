"""Base grader interface and outcome model."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

from eval_harness.schemas import AgentTrace, EvalCase


class GraderOutcome(BaseModel):
    """Result returned by an individual grader."""

    name: str = Field(..., min_length=1)
    passed: bool
    score: float = Field(..., ge=0.0, le=1.0)
    reason: str = ""


class BaseGrader(ABC):
    """Abstract base class for all evaluation graders."""

    name: str = "base"

    @abstractmethod
    def grade(self, case: EvalCase, trace: AgentTrace) -> GraderOutcome:
        """Evaluate ``trace`` against ``case`` and return a ``GraderOutcome``."""
