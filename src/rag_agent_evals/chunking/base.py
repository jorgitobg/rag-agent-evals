"""Chunker protocol."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol

from rag_agent_evals.corpus import Chunk, Document


class Chunker(Protocol):
    name: str

    def chunk(self, doc: Document) -> list[Chunk]: ...

    def describe(self) -> dict[str, Any]: ...


def chunk_all(chunker: Chunker, docs: Iterable[Document]) -> list[Chunk]:
    return [c for d in docs for c in chunker.chunk(d)]
