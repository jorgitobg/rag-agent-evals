"""Claim-level faithfulness: every answer sentence must be supported by a cited passage."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from rag_agent_evals.cost import RunBudget, estimate_call_cost, estimate_tokens
from rag_agent_evals.pricing import price_for
from rag_agent_evals.providers.base import ChatModel, ProviderError, model_family
from rag_agent_evals.support import score_claims, split_claims

JUDGE_SYSTEM = (
    "You are a strict fact-checker. Given a CLAIM and the PASSAGES it cites, reply with exactly "
    "SUPPORTED if the passages state everything in the claim, otherwise UNSUPPORTED."
)


class FaithfulnessScorer(Protocol):
    label: str

    def score(self, answer: str, passages: Mapping[str, str]) -> tuple[int, int]:
        """Return (supported_claims, total_claims)."""
        ...


class LexicalScorer:
    """Deterministic: a claim is supported when its cited passages cover >= ``threshold`` of its
    content tokens and every number in it. Stricter than the agent's verifier (0.6 by default)."""

    def __init__(self, threshold: float = 0.8) -> None:
        self.threshold = threshold
        self.label = f"lexical-overlap>={threshold}"

    def score(self, answer: str, passages: Mapping[str, str]) -> tuple[int, int]:
        scores = score_claims(answer, passages, self.threshold)
        return sum(s.supported for s in scores), len(scores)


class LLMJudgeScorer:
    """LLM-as-judge.

    Refuses to run when the judge belongs to the same *family* (provider prefix) as any answering
    model, not only when the ids are equal: judges favour text written by their own family.
    Verdicts other than SUPPORTED / UNSUPPORTED (empty output, truncated reasoning) are counted in
    ``errors`` and scored unsupported, so they are visible instead of silently lowering the score.
    Every call is checked against the shared ``run_budget`` before it is made.
    """

    MAX_TOKENS = 8

    def __init__(
        self,
        judge: ChatModel,
        answerer_model_ids: list[str],
        run_budget: RunBudget | None = None,
    ) -> None:
        families = {model_family(m) for m in answerer_model_ids}
        if model_family(judge.model_id) in families:
            raise ValueError(
                f"judge model {judge.model_id!r} must belong to a different family than the "
                f"answering model(s) {sorted(answerer_model_ids)} (families: {sorted(families)})"
            )
        self.judge = judge
        self.run_budget = run_budget
        self.label = f"llm-judge:{judge.model_id}"
        self.cost_usd = 0.0
        self.errors = 0

    def score(self, answer: str, passages: Mapping[str, str]) -> tuple[int, int]:
        supported = 0
        claims = split_claims(answer)
        for claim in claims:
            cited = "\n".join(f"[{c}] {passages.get(c, '')}" for c in claim.citations)
            user = f"CLAIM: {claim.text}\nPASSAGES:\n{cited}"
            if self.run_budget is not None:
                self.run_budget.require(
                    estimate_call_cost(self.judge.model_id, JUDGE_SYSTEM + user, self.MAX_TOKENS),
                    "an LLM-judge call",
                )
            try:
                res = self.judge.complete(JUDGE_SYSTEM, user, max_tokens=self.MAX_TOKENS)
            except ProviderError:
                self.errors += 1
                continue  # an unjudged claim counts as unsupported (conservative)
            cost = (
                res.cost_usd
                if res.cost_usd is not None
                else price_for(res.model).cost(
                    res.prompt_tokens or estimate_tokens(user), res.completion_tokens
                )
            )
            self.cost_usd += cost
            if self.run_budget is not None:
                self.run_budget.charge(cost)
            verdict = res.text.strip().upper()
            if not verdict.startswith(("SUPPORTED", "UNSUPPORTED")):
                self.errors += 1
                continue
            supported += verdict.startswith("SUPPORTED") and bool(claim.citations)
        return supported, len(claims)
