"""Claim-level faithfulness: every answer sentence must be supported by a cited passage."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from rag_agent_evals.cost import estimate_tokens
from rag_agent_evals.pricing import price_for
from rag_agent_evals.providers.base import ChatModel, ProviderError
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
    """LLM-as-judge. Refuses to run when the judge is the answering model."""

    def __init__(self, judge: ChatModel, answerer_model_ids: list[str]) -> None:
        if judge.model_id in answerer_model_ids:
            raise ValueError(
                f"judge model {judge.model_id!r} must differ from the answering model(s)"
            )
        self.judge = judge
        self.label = f"llm-judge:{judge.model_id}"
        self.cost_usd = 0.0
        self.errors = 0

    def score(self, answer: str, passages: Mapping[str, str]) -> tuple[int, int]:
        supported = 0
        claims = split_claims(answer)
        for claim in claims:
            cited = "\n".join(f"[{c}] {passages.get(c, '')}" for c in claim.citations)
            user = f"CLAIM: {claim.text}\nPASSAGES:\n{cited}"
            try:
                res = self.judge.complete(JUDGE_SYSTEM, user, max_tokens=5)
            except ProviderError:
                self.errors += 1
                continue  # an unjudged claim counts as unsupported (conservative)
            self.cost_usd += (
                res.cost_usd
                if res.cost_usd is not None
                else price_for(res.model).cost(
                    res.prompt_tokens or estimate_tokens(user), res.completion_tokens
                )
            )
            supported += res.text.strip().upper().startswith("SUPPORTED") and bool(claim.citations)
        return supported, len(claims)
