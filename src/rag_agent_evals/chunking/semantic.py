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

    def _groups(self, sentences: list[str]) -> list[list[str]]:
        if len(sentences) < 2:
            return [sentences]
        vecs = self.embedder.embed_documents(sentences)
        sims = np.sum(vecs[:-1] * vecs[1:], axis=1)
        cut = float(np.percentile(sims, self.percentile))
        groups: list[list[str]] = [[sentences[0]]]
        for sentence, sim in zip(sentences[1:], sims, strict=True):
            size = sum(count_tokens(s) for s in groups[-1])
            if sim < cut or size + count_tokens(sentence) > self.max_tokens:
                groups.append([sentence])
            else:
                groups[-1].append(sentence)
        merged: list[list[str]] = []
        for g in groups:
            if merged and sum(count_tokens(s) for s in g) < self.min_tokens:
                merged[-1].extend(g)
            else:
                merged.append(g)
        return merged

    def chunk(self, doc: Document) -> list[Chunk]:
        sentences = [s for p in doc.paragraphs for s in split_sentences(p)]
        if not sentences:
            return []
        return [
            Chunk(id=f"{doc.id}#{i}", doc_id=doc.id, title=doc.title, text=" ".join(g))
            for i, g in enumerate(self._groups(sentences))
        ]
