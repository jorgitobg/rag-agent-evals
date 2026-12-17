"""Deterministic offline chat models."""

from __future__ import annotations

from collections.abc import Sequence

from rag_agent_evals.agent.prompts import NO_ANSWER, parse_user_prompt
from rag_agent_evals.cost import estimate_tokens
from rag_agent_evals.providers.base import ChatResult, ProviderError
from rag_agent_evals.text import content_tokens, split_sentences


class FakeChatModel:
    """Extractive "LLM": quotes the best-overlapping passage sentences, with citations."""

    def __init__(self, model_id: str = "fake/extractive", max_sentences: int = 2) -> None:
        self.model_id = model_id
        self.max_sentences = max_sentences

    def complete(self, system: str, user: str, *, max_tokens: int = 400) -> ChatResult:
        question, passages = parse_user_prompt(user)
        q = set(content_tokens(question))
        ranked: list[tuple[float, int, str, str]] = []
        for order, (pid, text) in enumerate(passages):
            best = max(
                (
                    (len(q & set(content_tokens(s))) / max(1, len(q)), s)
                    for part in text.split("¶")
                    for s in split_sentences(part)
                ),
                default=(0.0, ""),
            )
            if best[0] > 0:
                ranked.append((-best[0], order, pid, best[1]))
        ranked.sort()
        # keep a second sentence only when it is nearly as relevant as the best one
        picked = [r for r in ranked[: self.max_sentences] if r[0] <= 0.75 * ranked[0][0]]
        out = " ".join(f"{s.strip().rstrip('.;')[:400]} [{pid}]." for _, _, pid, s in picked)
        out = out or NO_ANSWER
        return ChatResult(out, self.model_id, estimate_tokens(system + user), estimate_tokens(out))


class ScriptedChatModel:
    """Test double: replays ``script`` (str = answer, Exception = raised); repeats the last."""

    def __init__(
        self, script: Sequence[str | Exception], model_id: str = "fake/extractive"
    ) -> None:
        self.model_id = model_id
        self._script = list(script)
        self.calls = 0

    def complete(self, system: str, user: str, *, max_tokens: int = 400) -> ChatResult:
        item = self._script[min(self.calls, len(self._script) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return ChatResult(
            item, self.model_id, estimate_tokens(system + user), estimate_tokens(item)
        )


def retryable(msg: str = "overloaded") -> ProviderError:
    return ProviderError(msg, retryable=True)
