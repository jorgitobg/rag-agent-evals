"""Okapi BM25 over chunk index text (own implementation, no dependency, unit-tested)."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from rag_agent_evals.corpus import Chunk
from rag_agent_evals.text import content_tokens


class BM25Index:
    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self._tf = [Counter(content_tokens(c.index_text)) for c in self.chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(self.chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        q = content_tokens(query)
        scored: list[tuple[int, float]] = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    norm = 1 - self.b + self.b * self._len[i] / (self._avg or 1.0)
                    s += self._idf[t] * f * (self.k1 + 1) / (f + self.k1 * norm)
            if s > 0:
                scored.append((i, s))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [(self.chunks[i], s) for i, s in scored[:k]]
