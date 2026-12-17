"""OpenRouter (OpenAI-compatible) chat adapter using only the standard library."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from rag_agent_evals.providers.base import ChatResult, ProviderError

# (url, headers, payload, timeout) -> (status, parsed JSON body)
Transport = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, dict[str, Any]]]


def urllib_transport(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
) -> tuple[int, dict[str, Any]]:  # pragma: no cover - real network
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read())
        except ValueError:
            body = {}
        return exc.code, body
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ProviderError(f"network error: {exc}", retryable=True) from exc


class OpenRouterChatModel:
    def __init__(
        self,
        model_id: str,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        *,
        transport: Transport = urllib_transport,
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required")
        self.model_id = model_id
        self._key = api_key
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._transport = transport
        self._timeout = timeout

    def __repr__(self) -> str:
        return f"OpenRouterChatModel({self.model_id!r})"

    def complete(self, system: str, user: str, *, max_tokens: int = 400) -> ChatResult:
        payload = {
            "model": self.model_id,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "usage": {"include": True},  # ask OpenRouter to return the billed cost
        }
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        status, body = self._transport(self._url, headers, payload, self._timeout)
        if status != 200:
            detail = str(body.get("error", {}).get("message", "")) if body else ""
            raise ProviderError(
                f"HTTP {status} {detail}".strip(), retryable=status in (408, 429) or status >= 500
            )
        try:
            text = str(body["choices"][0]["message"]["content"] or "")
            usage = body.get("usage") or {}
            cost = usage.get("cost")
            return ChatResult(
                text,
                self.model_id,
                int(usage.get("prompt_tokens", 0)),
                int(usage.get("completion_tokens", 0)),
                float(cost) if cost is not None else None,
            )
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderError(f"malformed response: {exc}", retryable=False) from exc
