"""Shared test doubles and builders."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

from rag_agent_evals.chunking import FixedChunker
from rag_agent_evals.chunking.base import chunk_all
from rag_agent_evals.corpus import Document
from rag_agent_evals.embeddings import FakeHashEmbedder
from rag_agent_evals.rerank import LexicalFakeReranker
from rag_agent_evals.retrieval.hybrid import HybridRetriever
from rag_agent_evals.vectorstore import InMemoryVectorStore


def build_retriever(corpus: list[Document]) -> HybridRetriever:
    chunks = chunk_all(FixedChunker(), corpus)
    return HybridRetriever(
        chunks, FakeHashEmbedder(), InMemoryVectorStore(), LexicalFakeReranker(chunks)
    )


class FakeSpan:
    def __init__(self, name: str, kwargs: dict[str, Any]) -> None:
        self.name, self.kwargs, self.updates = name, kwargs, []  # type: ignore[var-annotated]

    def update(self, **kw: Any) -> None:
        self.updates.append(kw)


class FakeLangfuseClient:
    """Records the subset of the Langfuse v3 client API that the code under test uses."""

    def __init__(self) -> None:
        self.spans: list[FakeSpan] = []
        self.trace_updates: list[dict[str, Any]] = []
        self.scores: list[dict[str, Any]] = []
        self.flushed = 0

    @contextlib.contextmanager
    def start_as_current_span(self, **kwargs: Any) -> Iterator[FakeSpan]:
        span = FakeSpan(kwargs["name"], kwargs)
        self.spans.append(span)
        yield span

    def update_current_trace(self, **kwargs: Any) -> None:
        self.trace_updates.append(kwargs)

    def get_current_trace_id(self) -> str:
        return "0123456789abcdef0123456789abcdef"

    def create_score(self, **kwargs: Any) -> None:
        self.scores.append(kwargs)

    def flush(self) -> None:
        self.flushed += 1
