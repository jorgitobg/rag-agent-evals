"""Wiring: choose offline (fakes, in-memory) or real (sentence-transformers, pgvector) parts."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rag_agent_evals.chunking import Chunker, FixedChunker, SemanticChunker
from rag_agent_evals.chunking.base import chunk_all
from rag_agent_evals.config import Settings
from rag_agent_evals.corpus import Chunk, Document
from rag_agent_evals.embeddings import Embedder, FakeHashEmbedder
from rag_agent_evals.rerank import LexicalFakeReranker, Reranker
from rag_agent_evals.retrieval.hybrid import HybridRetriever
from rag_agent_evals.vectorstore import InMemoryVectorStore, VectorStore

CHUNKERS = ("fixed", "semantic")


@dataclass(frozen=True)
class Components:
    kind: str  # "offline-fixture" | "real"
    embedder: Embedder
    reranker_factory: Callable[[Sequence[Chunk]], Reranker]
    store_factory: Callable[[str], VectorStore]


def offline_components() -> Components:
    return Components(
        "offline-fixture",
        FakeHashEmbedder(),
        lambda chunks: LexicalFakeReranker(chunks),
        lambda _chunker: InMemoryVectorStore(),
    )


def real_components(settings: Settings) -> Components:  # pragma: no cover - integration only
    from rag_agent_evals.embeddings import SentenceTransformerEmbedder
    from rag_agent_evals.rerank import CrossEncoderReranker

    embedder = SentenceTransformerEmbedder()

    def store(chunker: str) -> VectorStore:
        if settings.database_url:
            from rag_agent_evals.pgvector_store import PgVectorStore

            return PgVectorStore(settings.database_url, chunker, embedder.dim)
        return InMemoryVectorStore()

    return Components("real", embedder, lambda _chunks: CrossEncoderReranker(), store)


def build_chunker(name: str, embedder: Embedder) -> Chunker:
    if name == "fixed":
        return FixedChunker()
    if name == "semantic":
        return SemanticChunker(embedder)
    raise ValueError(f"unknown chunker {name!r}; choose from {CHUNKERS}")


def build_retriever(
    corpus: Sequence[Document], chunker_name: str, comps: Components
) -> tuple[HybridRetriever, Chunker, list[Chunk]]:
    chunker = build_chunker(chunker_name, comps.embedder)
    chunks = chunk_all(chunker, corpus)
    retriever = HybridRetriever(
        chunks, comps.embedder, comps.store_factory(chunker_name), comps.reranker_factory(chunks)
    )
    return retriever, chunker, chunks
