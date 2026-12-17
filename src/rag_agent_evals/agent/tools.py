"""LangChain tool wrapping the retriever (first stage: candidates before reranking)."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool

from rag_agent_evals.agent.state import Passage
from rag_agent_evals.retrieval.hybrid import HybridRetriever, Mode


def make_search_tool(retriever: HybridRetriever) -> StructuredTool:
    def search_corpus(query: str, mode: str = "rrf+rerank") -> list[dict[str, Any]]:
        """Search the BOE corpus; returns candidate passages with ids and first-stage scores."""
        m: Mode = "rrf" if mode == "rrf+rerank" else mode  # type: ignore[assignment]
        hits = retriever.candidates_for(query, m)
        return [
            dict(
                Passage(
                    id=h.chunk.id,
                    doc_id=h.chunk.doc_id,
                    title=h.chunk.title,
                    text=h.chunk.text,
                    score=h.score,
                )
            )
            for h in hits
        ]

    return StructuredTool.from_function(search_corpus, name="search_corpus")
