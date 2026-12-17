"""ChatModel abstraction shared by the answerer, the fallback chain and the LLM judge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


def model_family(model_id: str) -> str:
    """Model family = provider prefix of an OpenRouter id (``anthropic/claude-x`` -> ``anthropic``).

    Used to keep a judge out of the family of the models it grades (self-preference bias):
    comparing exact ids would let ``anthropic/claude-haiku`` judge ``anthropic/claude-sonnet``.
    Ids without a prefix are their own family.
    """
    return model_id.strip().lower().split("/", 1)[0]


class ProviderError(Exception):
    """A provider call failed; ``retryable`` ones (429, 5xx, timeouts) are retried."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class ChatResult:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None = None  # reported by the API when available, else priced from tokens


class ChatModel(Protocol):
    model_id: str

    def complete(self, system: str, user: str, *, max_tokens: int = 400) -> ChatResult: ...
