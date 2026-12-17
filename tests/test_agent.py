from typing import Any

import pytest
from langchain_core.callbacks import BaseCallbackHandler

from rag_agent_evals.agent.graph import AgentConfig, RagAgent
from rag_agent_evals.agent.prompts import ABSTAIN_MESSAGE, NO_ANSWER
from rag_agent_evals.agent.resilience import call_with_fallback
from rag_agent_evals.corpus import Document
from rag_agent_evals.observability import LangfuseTracer
from rag_agent_evals.providers.base import ProviderError
from rag_agent_evals.providers.fake import FakeChatModel, ScriptedChatModel
from tests.helpers import FakeLangfuseClient, build_retriever


class RecordingHandler(BaseCallbackHandler):
    """Stands in for Langfuse's LangChain CallbackHandler: records which runnables started."""

    def __init__(self) -> None:
        self.started: list[str] = []

    def on_chain_start(self, serialized: Any, inputs: Any, **kwargs: Any) -> None:
        self.started.append(str(kwargs.get("name")))


TORROX = "¿Cuántas plazas de Subalterno convoca el Ayuntamiento de Torrox?"


def _agent(corpus: list[Document], chain, sleeps: list[float] | None = None, **cfg) -> RagAgent:  # type: ignore[no-untyped-def]
    return RagAgent(
        build_retriever(corpus),
        chain,
        config=AgentConfig(**cfg),
        sleep=(sleeps.append if sleeps is not None else (lambda _s: None)),
    )


def test_answerable_question_is_cited_and_costed(corpus: list[Document]) -> None:
    s = _agent(corpus, [FakeChatModel()]).run(TORROX)
    assert not s["abstained"] and s["verified"] and s["attempts"] == 1
    assert s["citations"] and all(c.startswith("BOE-A-2026-23041#") for c in s["citations"])
    assert "8 plazas" in s["answer"] and s["cost_usd"] > 0 and s["model_used"] == "fake/extractive"


def test_out_of_corpus_question_abstains_without_calling_model(corpus: list[Document]) -> None:
    model = ScriptedChatModel(["should not be called"])
    s = _agent(corpus, [model]).run("¿Cuál es la capital de Francia?")
    assert s["abstained"] and s["abstain_reason"] == "low_relevance" and model.calls == 0
    assert s["answer"] == ABSTAIN_MESSAGE and s["citations"] == [] and s["cost_usd"] == 0


def test_empty_question_abstains(corpus: list[Document]) -> None:
    s = _agent(corpus, [FakeChatModel()]).run("   ¿? ")
    assert s["abstained"] and s["abstain_reason"] == "empty_question"


def test_retry_with_exponential_backoff_then_success(corpus: list[Document]) -> None:
    good = _agent(corpus, [FakeChatModel()]).run(TORROX)["answer"]
    flaky = ScriptedChatModel(
        [
            ProviderError("429"),
            ProviderError("503"),
            good,
        ]
    )
    sleeps: list[float] = []
    s = _agent(corpus, [flaky], sleeps, max_retries=3, backoff_base_s=0.5).run(TORROX)
    assert sleeps == [0.5, 1.0] and flaky.calls == 3
    assert len(s["errors"]) == 2 and s["errors"][0].startswith("fake/extractive: attempt 1")


def test_fallback_provider_used_when_primary_fails(corpus: list[Document]) -> None:
    primary = ScriptedChatModel([ProviderError("down")], model_id="primary/m")
    second = FakeChatModel("second/m")
    s = _agent(corpus, [primary, second], max_retries=2).run(TORROX)
    assert not s["abstained"] and s["model_used"] == "second/m" and primary.calls == 2


def test_all_providers_down_abstains_gracefully(corpus: list[Document]) -> None:
    down = [ScriptedChatModel([ProviderError("down")], model_id=m) for m in ("a/x", "b/y")]
    s = _agent(corpus, down, max_retries=2).run(TORROX)
    assert s["abstained"] and s["abstain_reason"] == "provider_error" and len(s["errors"]) == 4


def test_non_retryable_error_is_not_retried(corpus: list[Document]) -> None:
    bad = ScriptedChatModel([ProviderError("401", retryable=False)])
    s = _agent(corpus, [bad], max_retries=3).run(TORROX)
    assert bad.calls == 1 and s["abstain_reason"] == "provider_error"


def test_budget_stops_before_any_call(corpus: list[Document]) -> None:
    model = ScriptedChatModel(["x"])
    s = _agent(corpus, [model]).run(TORROX, budget_usd=1e-9)
    assert s["abstained"] and s["abstain_reason"] == "budget_exceeded" and model.calls == 0


def test_budget_blocks_expensive_primary_but_allows_cheap_fallback(corpus: list[Document]) -> None:
    pricey = ScriptedChatModel(["x"], model_id="anthropic/claude-opus-4.1")
    cheap = FakeChatModel()
    s = _agent(corpus, [pricey, cheap]).run(TORROX, budget_usd=0.002)
    assert pricey.calls == 0 and not s["abstained"] and s["model_used"] == "fake/extractive"
    assert s["cost_usd"] <= 0.002


def test_uncited_answer_regenerates_then_abstains(corpus: list[Document]) -> None:
    liar = ScriptedChatModel(["Convoca 100 plazas de bombero."])
    s = _agent(corpus, [liar]).run(TORROX)
    assert s["abstained"] and s["abstain_reason"] == "unsupported_answer"
    assert s["attempts"] == 2 and liar.calls == 2


def test_regeneration_can_recover(corpus: list[Document]) -> None:
    good = _agent(corpus, [FakeChatModel()]).run(TORROX)["answer"]
    m = ScriptedChatModel(["Sin cita.", good])
    s = _agent(corpus, [m]).run(TORROX)
    assert not s["abstained"] and s["attempts"] == 2 and s["verified"]


def test_hallucinated_citation_id_rejected(corpus: list[Document]) -> None:
    m = ScriptedChatModel(["Torrox convoca 8 plazas [BOE-A-2026-99999#0]."])
    assert _agent(corpus, [m]).run(TORROX)["abstain_reason"] == "unsupported_answer"


def test_model_no_answer_abstains(corpus: list[Document]) -> None:
    s = _agent(corpus, [ScriptedChatModel([NO_ANSWER])]).run(TORROX)
    assert s["abstain_reason"] == "model_no_answer"


@pytest.mark.parametrize("mode", ["bm25", "dense", "rrf"])
def test_modes_without_reranker_have_no_gate(corpus: list[Document], mode: str) -> None:
    s = _agent(corpus, [FakeChatModel()], mode=mode).run(TORROX)
    assert not s["abstained"]


def test_agent_requires_a_model(corpus: list[Document]) -> None:
    with pytest.raises(ValueError):
        RagAgent(build_retriever(corpus), [])


def test_call_with_fallback_empty_chain() -> None:
    out = call_with_fallback([], "s", "u", max_tokens=10, spent_usd=0, budget_usd=1)
    assert out.result is None and not out.provider_failed and not out.blocked_by_budget


def test_trace_has_root_span_per_node_and_tags(corpus: list[Document]) -> None:
    client = FakeLangfuseClient()
    handler = RecordingHandler()
    tracer = LangfuseTracer(client, handler_factory=lambda: handler)
    agent = RagAgent(
        build_retriever(corpus),
        [FakeChatModel()],
        tracer=tracer,
        chunker_name="fixed",
        sleep=lambda _s: None,
    )
    s = agent.run(TORROX)
    names = [sp.name for sp in client.spans]
    assert names == ["rag-agent-run", "plan", "retrieve", "rerank", "answer", "verify"]
    tags = client.trace_updates[0]["tags"]
    assert "provider:fake/extractive" in tags and "chunker:fixed" in tags
    assert "retrieval:rrf+rerank" in tags
    assert s["trace_id"] == "0123456789abcdef0123456789abcdef" and client.flushed == 1
    assert {"plan", "retrieve", "rerank", "answer", "verify"} <= set(handler.started)
    assert client.spans[0].updates[-1]["output"]["abstained"] is False
