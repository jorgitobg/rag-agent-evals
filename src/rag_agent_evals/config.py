"""Runtime settings read from environment variables (never from files)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

DEFAULT_PRIMARY = "anthropic/claude-sonnet-5.5"
DEFAULT_SECOND = "mistralai/mistral-medium-3-5"
DEFAULT_JUDGE = "anthropic/claude-haiku-5.5"


@dataclass(frozen=True)
class Settings:
    primary_model: str = DEFAULT_PRIMARY
    second_model: str = DEFAULT_SECOND
    judge_model: str = DEFAULT_JUDGE
    budget_usd: float = 0.05
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_api_key: str | None = field(default=None, repr=False)
    database_url: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        return cls(
            primary_model=e.get("RAG_PRIMARY_MODEL", DEFAULT_PRIMARY),
            second_model=e.get("RAG_SECOND_MODEL", DEFAULT_SECOND),
            judge_model=e.get("RAG_JUDGE_MODEL", DEFAULT_JUDGE),
            budget_usd=float(e.get("RAG_BUDGET_USD", "0.05")),
            openrouter_base_url=e.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            openrouter_api_key=e.get("OPENROUTER_API_KEY") or None,
            database_url=e.get("RAG_DATABASE_URL") or None,
        )
