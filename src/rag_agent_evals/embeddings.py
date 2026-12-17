"""Embedder protocol, deterministic hash embedder (offline) and SentenceTransformers adapter."""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from rag_agent_evals.text import content_tokens

Matrix = NDArray[np.float32]


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> Matrix: ...

    def embed_query(self, text: str) -> Matrix: ...


class FakeHashEmbedder:
    """Signed feature hashing of stemmed unigrams and bigrams; L2-normalised; no randomness."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"fake-hash-{dim}"

    def _vec(self, text: str) -> Matrix:
        toks = content_tokens(text)
        feats = Counter(toks) + Counter(f"{a}_{b}" for a, b in itertools.pairwise(toks))
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat, tf in feats.items():
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[h % self.dim] += sign * (1.0 + math.log(tf))
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm else vec

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> Matrix:
        return self._vec(text)


class SentenceTransformerEmbedder:  # pragma: no cover - needs model download (integration only)
    """``intfloat/multilingual-e5-small`` by default; applies the e5 query/passage prefixes."""

    def __init__(self, model: str = "intfloat/multilingual-e5-small") -> None:
        from sentence_transformers import SentenceTransformer

        self._model: Any = SentenceTransformer(model)
        self.name = model
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def _encode(self, texts: Sequence[str], prefix: str) -> Matrix:
        out = self._model.encode(
            [prefix + t for t in texts], normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(out, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        return self._encode(texts, "passage: ")

    def embed_query(self, text: str) -> Matrix:
        vec: Matrix = self._encode([text], "query: ")[0]
        return vec
