"""Fixed-size token window chunker with overlap (token = whitespace-delimited word)."""

from __future__ import annotations

from typing import Any

from rag_agent_evals.corpus import Chunk, Document


def _join(window: list[tuple[str, int]]) -> str:
    out: list[str] = []
    for i, (word, para) in enumerate(window):
        out.append(("\n" if para != window[i - 1][1] else " ") + word if i else word)
    return "".join(out)


class FixedChunker:
    name = "fixed"

    def __init__(self, size: int = 120, overlap: int = 30) -> None:
        if size <= 0 or not 0 <= overlap < size:
            raise ValueError("require size > 0 and 0 <= overlap < size")
        self.size = size
        self.overlap = overlap

    def describe(self) -> dict[str, Any]:
        return {"chunker": self.name, "size": self.size, "overlap": self.overlap}

    def chunk(self, doc: Document) -> list[Chunk]:
        # (word, paragraph index): windows slide over words but keep paragraph breaks as "\\n"
        words = [(w, i) for i, p in enumerate(doc.paragraphs) for w in p.split()]
        step = self.size - self.overlap
        chunks: list[Chunk] = []
        start = 0
        while start < len(words):
            window = words[start : start + self.size]
            chunks.append(
                Chunk(
                    id=f"{doc.id}#{len(chunks)}",
                    doc_id=doc.id,
                    title=doc.title,
                    text=_join(window),
                )
            )
            if start + self.size >= len(words):
                break
            start += step
        return chunks
