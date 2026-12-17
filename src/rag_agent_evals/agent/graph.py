"""LangGraph agent: plan -> retrieve -> rerank -> answer -> verify -> (END | answer | abstain)."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

from langgraph.graph import END, StateGraph

from rag_agent_evals.agent.prompts import (
    ABSTAIN_MESSAGE,
    NO_ANSWER,
    SYSTEM_PROMPT,
    build_user_prompt,
)
from rag_agent_evals.agent.resilience import call_with_fallback
from rag_agent_evals.agent.state import AgentState, Passage, initial_state
from rag_agent_evals.agent.tools import make_search_tool
from rag_agent_evals.corpus import Chunk
from rag_agent_evals.observability import NoopTracer, Tracer
from rag_agent_evals.providers.base import ChatModel
from rag_agent_evals.retrieval.hybrid import HybridRetriever, Mode, ScoredChunk
from rag_agent_evals.support import verify_answer
from rag_agent_evals.text import content_tokens

NodeFn = Callable[[AgentState], dict[str, Any]]


@dataclass(frozen=True)
class AgentConfig:
    mode: Mode = "rrf+rerank"
    top_k: int = 4
    max_attempts: int = 2  # generations per question (1 + regeneration after failed verification)
    max_retries: int = 3  # provider retries per model
    backoff_base_s: float = 0.5
    max_output_tokens: int = 400
    support_threshold: float = 0.6
    budget_usd: float = 0.05


class RagAgent:
    def __init__(
        self,
        retriever: HybridRetriever,
        chain: Sequence[ChatModel],
        *,
        tracer: Tracer | None = None,
        config: AgentConfig | None = None,
        chunker_name: str = "unknown",
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not chain:
            raise ValueError("at least one chat model is required")
        self.retriever, self.chain = retriever, list(chain)
        self.tracer: Tracer = tracer or NoopTracer()
        self.config = config or AgentConfig()
        self.chunker_name = chunker_name
        self._sleep = sleep
        self._tool = make_search_tool(retriever)
        self.graph = self._build()

    # ----- nodes -------------------------------------------------------------------------
    def _plan(self, s: AgentState) -> dict[str, Any]:
        query = " ".join(s["question"].split())
        if not content_tokens(query):
            return {"plan": {"query": query, "retrieve": False}, "abstain_reason": "empty_question"}
        return {
            "plan": {
                "query": query,
                "retrieve": True,
                "mode": self.config.mode,
                "top_k": self.config.top_k,
            }
        }

    def _retrieve(self, s: AgentState) -> dict[str, Any]:
        found = self._tool.invoke({"query": s["plan"]["query"], "mode": self.config.mode})
        return {"retrieved": cast("list[Passage]", found)}

    def _rerank(self, s: AgentState) -> dict[str, Any]:
        cands = [
            ScoredChunk(Chunk(p["id"], p["doc_id"], p["title"], p["text"]), p["score"], "rrf")
            for p in s["retrieved"]
        ]
        k = self.config.top_k
        if self.config.mode == "rrf+rerank":
            top = self.retriever.rerank(s["plan"]["query"], cands, k)
        else:
            top = cands[:k]
        passages = [
            Passage(
                id=h.chunk.id,
                doc_id=h.chunk.doc_id,
                title=h.chunk.title,
                text=h.chunk.text,
                score=h.score,
            )
            for h in top
        ]
        gated = self.config.mode == "rrf+rerank" and (
            not passages or passages[0]["score"] < self.retriever.reranker.min_relevance
        )
        if not passages:
            return {"retrieved": passages, "abstain_reason": "no_results"}
        return {"retrieved": passages, "abstain_reason": "low_relevance" if gated else ""}

    def _answer(self, s: AgentState) -> dict[str, Any]:
        user = build_user_prompt(
            s["question"], [(p["id"], p["text"]) for p in s["retrieved"]], s["feedback"] or None
        )
        out = call_with_fallback(
            self.chain,
            SYSTEM_PROMPT,
            user,
            max_tokens=self.config.max_output_tokens,
            spent_usd=s["cost_usd"],
            budget_usd=s["budget_usd"],
            max_retries=self.config.max_retries,
            backoff_base_s=self.config.backoff_base_s,
            sleep=self._sleep,
        )
        update: dict[str, Any] = {
            "attempts": s["attempts"] + 1,
            "errors": [*s["errors"], *out.errors],
            "cost_usd": s["cost_usd"] + out.cost_usd,
        }
        if out.result is None:
            update["abstain_reason"] = (
                "provider_error" if out.provider_failed else "budget_exceeded"
            )
            return update
        update["answer"] = out.result.text.strip()
        update["model_used"] = out.result.model
        if update["answer"] == NO_ANSWER:
            update["abstain_reason"] = "model_no_answer"
        return update

    def _verify(self, s: AgentState) -> dict[str, Any]:
        result = verify_answer(
            s["answer"], {p["id"]: p["text"] for p in s["retrieved"]}, self.config.support_threshold
        )
        if result.ok:
            return {"verified": True, "citations": list(result.citations), "feedback": ""}
        return {
            "verified": False,
            "feedback": "; ".join(result.issues)[:300],
            "errors": [*s["errors"], f"verify failed (attempt {s['attempts']}): {result.issues}"],
        }

    def _abstain(self, s: AgentState) -> dict[str, Any]:
        return {
            "abstained": True,
            "answer": ABSTAIN_MESSAGE,
            "citations": [],
            "verified": False,
            "abstain_reason": s["abstain_reason"] or "unsupported_answer",
        }

    # ----- graph -------------------------------------------------------------------------
    def _traced(self, name: str, fn: NodeFn) -> NodeFn:
        def run(state: AgentState) -> dict[str, Any]:
            with self.tracer.span(name, input={"question": state["question"]}) as span:
                update = fn(state)
                span.update(output={k: v for k, v in update.items() if k != "retrieved"})
                return update

        return run

    def _build(self) -> Any:
        g = StateGraph(AgentState)
        nodes: dict[str, NodeFn] = {
            "plan": self._plan,
            "retrieve": self._retrieve,
            "rerank": self._rerank,
            "answer": self._answer,
            "verify": self._verify,
            "abstain": self._abstain,
        }
        for name, fn in nodes.items():
            g.add_node(name, self._traced(name, fn))  # type: ignore[call-overload]
        g.set_entry_point("plan")
        g.add_conditional_edges(
            "plan",
            lambda s: "abstain" if s["abstain_reason"] else "retrieve",
            {"abstain": "abstain", "retrieve": "retrieve"},
        )
        g.add_edge("retrieve", "rerank")
        g.add_conditional_edges(
            "rerank",
            lambda s: "abstain" if s["abstain_reason"] else "answer",
            {"abstain": "abstain", "answer": "answer"},
        )
        g.add_conditional_edges(
            "answer",
            lambda s: "abstain" if s["abstain_reason"] else "verify",
            {"abstain": "abstain", "verify": "verify"},
        )
        g.add_conditional_edges(
            "verify", self._after_verify, {"end": END, "answer": "answer", "abstain": "abstain"}
        )
        g.add_edge("abstain", END)
        return g.compile()

    def _after_verify(self, s: AgentState) -> str:
        if s["verified"]:
            return "end"
        return "answer" if s["attempts"] < self.config.max_attempts else "abstain"

    def tags(self) -> list[str]:
        r = self.retriever
        return [
            f"provider:{self.chain[0].model_id}",
            *([f"fallback:{self.chain[1].model_id}"] if len(self.chain) > 1 else []),
            f"chunker:{self.chunker_name}",
            f"retrieval:{self.config.mode}",
            f"embedder:{r.embedder.name}",
            f"reranker:{r.reranker.name}",
        ]

    def run(self, question: str, budget_usd: float | None = None) -> AgentState:
        budget = self.config.budget_usd if budget_usd is None else budget_usd
        state = initial_state(question, budget)
        with self.tracer.trace(
            "rag-agent-run",
            input={"question": question},
            tags=self.tags(),
            metadata={"config": self.config.__dict__, "budget_usd": budget},
        ) as root:
            final = cast(
                AgentState,
                self.graph.invoke(state, config={"callbacks": self.tracer.callbacks()}),
            )
            final["trace_id"] = root.trace_id
            root.update(
                output={
                    "answer": final["answer"],
                    "abstained": final["abstained"],
                    "abstain_reason": final["abstain_reason"],
                    "cost_usd": final["cost_usd"],
                }
            )
        self.tracer.flush()
        return final
