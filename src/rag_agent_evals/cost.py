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
