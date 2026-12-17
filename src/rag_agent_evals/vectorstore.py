"""VectorStore protocol and the in-memory numpy implementation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from rag_agent_evals.corpus import Chunk
from rag_agent_evals.embeddings import Matrix


class VectorStore(Protocol):
    def add(self, chunks: Sequence[Chunk], vectors: Matrix) -> None: ...

    def search(self, vector: Matrix, k: int) -> list[tuple[Chunk, float]]: ...

    def clear(self) -> None: ...

    def __len__(self) -> int: ...


class InMemoryVectorStore:
    """Exact cosine search (vectors are expected L2-normalised) with deterministic tie-breaks."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._matrix: Matrix | None = None

    def add(self, chunks: Sequence[Chunk], vectors: Matrix) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors differ in length")
        if not chunks:
            return
        self._chunks.extend(chunks)
        self._matrix = vectors if self._matrix is None else np.vstack([self._matrix, vectors])

    def search(self, vector: Matrix, k: int) -> list[tuple[Chunk, float]]:
        if self._matrix is None:
            return []
        scores = self._matrix @ vector
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self._chunks[i], float(scores[i])) for i in order]

    def clear(self) -> None:
        self._chunks, self._matrix = [], None

    def __len__(self) -> int:
        return len(self._chunks)
