"""Provider call with retries + exponential backoff, fallback chain and budget guard."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from rag_agent_evals.cost import BudgetGuard, estimate_call_cost
from rag_agent_evals.pricing import price_for
from rag_agent_evals.providers.base import ChatModel, ChatResult, ProviderError


@dataclass
class CallOutcome:
    result: ChatResult | None = None
    cost_usd: float = 0.0
    errors: list[str] = field(default_factory=list)
    blocked_by_budget: bool = False
    provider_failed: bool = False


def call_with_fallback(
    chain: Sequence[ChatModel],
    system: str,
    user: str,
    *,
    max_tokens: int,
    spent_usd: float,
    budget_usd: float,
    max_retries: int = 3,
    backoff_base_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> CallOutcome:
    """Try each model in order; before every call check that the worst-case cost fits the budget."""
    out = CallOutcome()
    guard = BudgetGuard(budget_usd)
    for model in chain:
        estimate = estimate_call_cost(model.model_id, system + user, max_tokens)
        if not guard.allows(spent_usd, estimate):
            out.blocked_by_budget = True
            out.errors.append(
                f"{model.model_id}: skipped, worst-case ${estimate:.6f} exceeds budget"
            )
            continue
        for attempt in range(max_retries):
            try:
                res = model.complete(system, user, max_tokens=max_tokens)
            except ProviderError as exc:
                out.provider_failed = True
                out.errors.append(f"{model.model_id}: attempt {attempt + 1}: {exc}")
                if not exc.retryable:
                    break
                if attempt < max_retries - 1:
                    sleep(backoff_base_s * 2**attempt)
                continue
            out.result = res
            out.cost_usd = (
                res.cost_usd
                if res.cost_usd is not None
                else price_for(res.model).cost(res.prompt_tokens, res.completion_tokens)
            )
            return out
    return out
