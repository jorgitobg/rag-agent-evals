"""Typed agent state."""

from __future__ import annotations

from typing import Any, TypedDict


class Passage(TypedDict):
    id: str
    doc_id: str
    title: str
    text: str
    score: float


class AgentState(TypedDict):
    question: str
    plan: dict[str, Any]
    retrieved: list[Passage]
    answer: str
    citations: list[str]
    attempts: int
    errors: list[str]
    cost_usd: float
    budget_usd: float
    abstained: bool
    abstain_reason: str
    verified: bool
    model_used: str
    feedback: str
    trace_id: str | None


def initial_state(question: str, budget_usd: float) -> AgentState:
    return AgentState(
        question=question,
        plan={},
        retrieved=[],
        answer="",
        citations=[],
        attempts=0,
        errors=[],
        cost_usd=0.0,
        budget_usd=budget_usd,
        abstained=False,
        abstain_reason="",
        verified=False,
        model_used="",
        feedback="",
        trace_id=None,
    )
