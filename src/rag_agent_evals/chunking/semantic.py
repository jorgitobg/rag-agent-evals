"""Semantic chunker: split where embedding similarity between adjacent sentences drops."""

from __future__ import annotations

from typing import Any

import numpy as np

from rag_agent_evals.corpus import Chunk, Document
from rag_agent_evals.embeddings import Embedder
from rag_agent_evals.text import count_tokens, split_sentences


class SemanticChunker:
    """Breakpoints are the adjacent-sentence similarities below the ``percentile``-th percentile.

    ``max_tokens`` forces a split of oversized groups; groups smaller than ``min_tokens`` are
    merged into the previous group so tiny fragments do not become chunks.
    """

    name = "semantic"

    def __init__(
        self,
        embedder: Embedder,
        percentile: float = 30.0,
        min_tokens: int = 25,
        max_tokens: int = 200,
    ) -> None:
        if not 0 < percentile < 100 or min_tokens < 1 or max_tokens < min_tokens:
            raise ValueError("invalid semantic chunker parameters")
        self.embedder = embedder
        self.percentile = percentile
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens

    def describe(self) -> dict[str, Any]:
        return {
            "chunker": self.name,
            "embedder": self.embedder.name,
            "percentile": self.percentile,
            "min_tokens": self.min_tokens,
            "max_tokens": self.max_tokens,
        }

    def _groups(self, sentences: list[str]) -> list[list[int]]:
        """Group consecutive sentence indices at similarity breakpoints."""
        n = len(sentences)
        if n < 2:
            return [list(range(n))]
        vecs = self.embedder.embed_documents(sentences)
        sims = np.sum(vecs[:-1] * vecs[1:], axis=1)
        cut = float(np.percentile(sims, self.percentile))
        size = [count_tokens(s) for s in sentences]
        groups: list[list[int]] = [[0]]
        for i in range(1, n):
            too_big = sum(size[j] for j in groups[-1]) + size[i] > self.max_tokens
            if sims[i - 1] < cut or too_big:
                groups.append([i])
            else:
                groups[-1].append(i)
        merged: list[list[int]] = []
        for g in groups:
            if merged and sum(size[j] for j in g) < self.min_tokens:
                merged[-1].extend(g)
            else:
                merged.append(g)
        return merged

    def chunk(self, doc: Document) -> list[Chunk]:
        items = [(s, pi) for pi, p in enumerate(doc.paragraphs) for s in split_sentences(p)]
        if not items:
            return []
        chunks: list[Chunk] = []
        for n, group in enumerate(self._groups([s for s, _ in items])):
            text = ""
            for j in group:
                sent, para = items[j]
                text += sent if not text else ("\n" if para != items[j - 1][1] else " ") + sent
            chunks.append(Chunk(id=f"{doc.id}#{n}", doc_id=doc.id, title=doc.title, text=text))
        return chunks
