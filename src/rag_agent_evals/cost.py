"""Token accounting and per-run budget guard."""

from __future__ import annotations

import math
from dataclasses import dataclass

from rag_agent_evals.pricing import price_for


def estimate_tokens(text: str) -> int:
    """Cheap pre-call estimate (~4 characters per token); real usage replaces it afterwards."""
    return max(1, math.ceil(len(text) / 4))


def estimate_call_cost(model: str, prompt: str, max_output_tokens: int) -> float:
    """Worst-case cost of a call: the whole prompt plus ``max_output_tokens`` of output."""
    return price_for(model).cost(estimate_tokens(prompt), max_output_tokens)


@dataclass(frozen=True)
class BudgetGuard:
    budget_usd: float

    def allows(self, spent_usd: float, estimated_usd: float) -> bool:
        """True when spending ``estimated_usd`` more keeps the run within budget."""
        return spent_usd + estimated_usd <= self.budget_usd + 1e-12


class RunBudgetExceeded(RuntimeError):
    """The total budget of an evaluation run (answerers + judge) is used up."""


class RunBudget:
    """Total spend of one evaluation run, shared by the answering agent and the LLM judge.

    ``BudgetGuard`` caps one question; this caps the whole run. Calls are checked *before* they
    are made against their worst-case estimate (``require``) and the real cost is recorded
    afterwards (``charge``), which also fails if the billed cost overshot the estimate.
    """

    def __init__(self, limit_usd: float) -> None:
        if limit_usd <= 0:
            raise ValueError("run budget must be positive")
        self.limit_usd = limit_usd
        self.spent_usd = 0.0

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.limit_usd - self.spent_usd)

    def require(self, estimated_usd: float, what: str) -> None:
        if not BudgetGuard(self.limit_usd).allows(self.spent_usd, estimated_usd):
            raise RunBudgetExceeded(
                f"run budget ${self.limit_usd:.2f} would be exceeded before {what} "
                f"(spent ${self.spent_usd:.6f}, next call up to ${estimated_usd:.6f})"
            )

    def charge(self, usd: float) -> None:
        self.spent_usd += usd
        if self.spent_usd > self.limit_usd + 1e-12:
            raise RunBudgetExceeded(
                f"run budget ${self.limit_usd:.2f} exceeded (spent ${self.spent_usd:.6f})"
            )
