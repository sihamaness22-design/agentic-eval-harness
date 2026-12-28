"""Base interface for agent adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod

from eval_harness.schemas import AgentTrace, EvalCase


class AgentAdapter(ABC):
    """Abstract base class for invoking an agent and returning an execution trace."""

    @abstractmethod
    def invoke(self, case: EvalCase) -> AgentTrace:
        """Execute the agent on a single evaluation case and return its trace."""
