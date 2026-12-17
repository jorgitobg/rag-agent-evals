"""Hybrid retriever: BM25 + dense -> RRF -> reranker, with selectable modes for ablations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from rag_agent_evals.corpus import Chunk
from rag_agent_evals.embeddings import Embedder
from rag_agent_evals.rerank import Reranker
from rag_agent_evals.retrieval.bm25 import BM25Index
from rag_agent_evals.retrieval.fusion import rrf
from rag_agent_evals.vectorstore import VectorStore

Mode = Literal["bm25", "dense", "rrf", "rrf+rerank"]
MODES: tuple[Mode, ...] = ("bm25", "dense", "rrf", "rrf+rerank")


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    source: str  # bm25 | dense | rrf | rerank


class HybridRetriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker,
        *,
        candidates: int = 20,
        rrf_k: int = 60,
        index_store: bool = True,
    ) -> None:
        self.chunks = list(chunks)
        self.embedder, self.store, self.reranker = embedder, store, reranker
        self.candidates, self.rrf_k = candidates, rrf_k
        self._by_id = {c.id: c for c in self.chunks}
        self.bm25 = BM25Index(self.chunks)
        if index_store and len(store) == 0:
            store.add(self.chunks, embedder.embed_documents([c.index_text for c in self.chunks]))

    def _bm25(self, query: str) -> list[ScoredChunk]:
        return [ScoredChunk(c, s, "bm25") for c, s in self.bm25.search(query, self.candidates)]

    def _dense(self, query: str) -> list[ScoredChunk]:
        hits = self.store.search(self.embedder.embed_query(query), self.candidates)
        return [ScoredChunk(c, s, "dense") for c, s in hits]

    def candidates_for(self, query: str, mode: Mode = "rrf+rerank") -> list[ScoredChunk]:
        """First stage: everything before the reranker."""
        if mode == "bm25":
            return self._bm25(query)
        if mode == "dense":
            return self._dense(query)
        fused = rrf(
            [[h.chunk.id for h in self._bm25(query)], [h.chunk.id for h in self._dense(query)]],
            k=self.rrf_k,
        )
        return [ScoredChunk(self._by_id[i], s, "rrf") for i, s in fused[: self.candidates]]

    def rerank(self, query: str, cands: Sequence[ScoredChunk], k: int) -> list[ScoredChunk]:
        scores = self.reranker.score(query, [h.chunk for h in cands])
        order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))
        return [ScoredChunk(cands[i].chunk, scores[i], "rerank") for i in order[:k]]

    def search(self, query: str, k: int = 5, mode: Mode = "rrf+rerank") -> list[ScoredChunk]:
        cands = self.candidates_for(query, mode)
        if mode == "rrf+rerank":
            return self.rerank(query, cands, k)
        return cands[:k]
