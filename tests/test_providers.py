from typing import Any

import pytest

from rag_agent_evals.agent.prompts import NO_ANSWER, build_user_prompt, parse_user_prompt
from rag_agent_evals.providers.base import ProviderError
from rag_agent_evals.providers.fake import FakeChatModel, ScriptedChatModel
from rag_agent_evals.providers.openrouter import OpenRouterChatModel


def test_prompt_roundtrip() -> None:
    user = build_user_prompt("¿Cuántas?", [("D#0", "texto\ncon salto"), ("D#1", "otro")], "uncited")
    q, passages = parse_user_prompt(user)
    assert q == "¿Cuántas?" and passages == [("D#0", "texto ¶ con salto"), ("D#1", "otro")]
    assert "REJECTED" in user


def test_fake_model_extractive_and_cited() -> None:
    user = build_user_prompt(
        "¿Cuántas plazas de Subalterno convoca Torrox?",
        [("D#0", "Torrox convoca 8 plazas de Subalterno. Otra frase."), ("D#1", "Nada que ver.")],
    )
    res = FakeChatModel().complete("sys", user)
    assert res.text == "Torrox convoca 8 plazas de Subalterno [D#0]."
    assert res.prompt_tokens > 0 and res.completion_tokens > 0 and res.cost_usd is None


def test_fake_model_no_answer_without_overlap() -> None:
    user = build_user_prompt("capital de Francia", [("D#0", "Nada que ver.")])
    assert FakeChatModel().complete("s", user).text == NO_ANSWER
    assert FakeChatModel().complete("s", build_user_prompt("x", [])).text == NO_ANSWER


def test_scripted_model_repeats_last() -> None:
    m = ScriptedChatModel([ProviderError("boom"), "ok"])
    with pytest.raises(ProviderError):
        m.complete("s", "u")
    assert m.complete("s", "u").text == "ok" and m.complete("s", "u").text == "ok"


def _transport(status: int, body: dict[str, Any]) -> Any:
    seen: dict[str, Any] = {}

    def t(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> Any:
        seen.update(url=url, headers=headers, payload=payload)
        return status, body

    t.seen = seen  # type: ignore[attr-defined]
    return t


def test_openrouter_success_uses_reported_cost() -> None:
    body = {
        "choices": [{"message": {"content": "hola [D#0]."}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.00123},
    }
    t = _transport(200, body)
    m = OpenRouterChatModel("anthropic/x", "sk-secret", transport=t)
    res = m.complete("sys", "user", max_tokens=50)
    assert (res.text, res.prompt_tokens, res.completion_tokens, res.cost_usd) == (
        "hola [D#0].",
        100,
        20,
        0.00123,
    )
    assert t.seen["url"].endswith("/chat/completions")
    assert t.seen["payload"]["usage"] == {"include": True}
    assert "sk-secret" not in repr(m)


def test_openrouter_cost_absent_is_none() -> None:
    body = {"choices": [{"message": {"content": "x"}}], "usage": {"prompt_tokens": 1}}
    res = OpenRouterChatModel("m", "k", transport=_transport(200, body)).complete("s", "u")
    assert res.cost_usd is None and res.completion_tokens == 0


@pytest.mark.parametrize(
    "status,retryable", [(429, True), (503, True), (408, True), (401, False), (400, False)]
)
def test_openrouter_http_errors(status: int, retryable: bool) -> None:
    m = OpenRouterChatModel("m", "k", transport=_transport(status, {"error": {"message": "nope"}}))
    with pytest.raises(ProviderError) as ei:
        m.complete("s", "u")
    assert ei.value.retryable is retryable and "nope" in str(ei.value)


def test_openrouter_malformed_and_missing_key() -> None:
    m = OpenRouterChatModel("m", "k", transport=_transport(200, {"choices": []}))
    with pytest.raises(ProviderError) as ei:
        m.complete("s", "u")
    assert not ei.value.retryable
    with pytest.raises(ValueError):
        OpenRouterChatModel("m", "")
