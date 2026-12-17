"""Reranker protocol, deterministic lexical fake, and a cross-encoder adapter."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol

from rag_agent_evals.corpus import Chunk
from rag_agent_evals.text import content_tokens


class Reranker(Protocol):
    name: str
    min_relevance: float  # abstention gate: top score below this means "no evidence"

    def score(self, query: str, chunks: Sequence[Chunk]) -> list[float]: ...


class LexicalFakeReranker:
    """IDF-weighted fraction of query terms found in the passage, in [0, 1].

    Query terms never seen in the corpus get the largest IDF, so a question about something
    absent from the corpus (e.g. "bombero") scores low even if generic words match.

    The default gate (0.5) was picked by inspecting the score distribution of this repository's
    own dataset (no held-out set), so abstention numbers measured here are optimistic.
    """

    def __init__(self, corpus_chunks: Sequence[Chunk], min_relevance: float = 0.5) -> None:
        self.name = "lexical-fake"
        self.min_relevance = min_relevance
        df: Counter[str] = Counter()
        for c in corpus_chunks:
            df.update(set(content_tokens(c.index_text)))
        self._n = max(1, len(corpus_chunks))
        self._df = df

    def _idf(self, term: str) -> float:
        return math.log(1 + self._n / (self._df.get(term, 0) + 0.5))

    def score(self, query: str, chunks: Sequence[Chunk]) -> list[float]:
        terms = set(content_tokens(query))
        total = sum(self._idf(t) for t in terms)
        if not terms or total == 0:
            return [0.0 for _ in chunks]
        out: list[float] = []
        for c in chunks:
            present = set(content_tokens(c.index_text))
            out.append(sum(self._idf(t) for t in terms if t in present) / total)
        return out


class CrossEncoderReranker:  # pragma: no cover - needs model download (integration only)
    """Multilingual cross-encoder; logits are squashed with a sigmoid into (0, 1).

    ``min_relevance`` is NOT calibrated for this model yet (see README, limitations).
    """

    def __init__(
        self,
        model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        min_relevance: float = 0.05,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self._model: Any = CrossEncoder(model)
        self.name = model
        self.min_relevance = min_relevance

    def score(self, query: str, chunks: Sequence[Chunk]) -> list[float]:
        if not chunks:
            return []
        logits = self._model.predict([(query, c.index_text) for c in chunks])
        return [1.0 / (1.0 + math.exp(-float(x))) for x in logits]
