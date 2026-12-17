import pytest

from rag_agent_evals.chunking import FixedChunker
from rag_agent_evals.chunking.base import chunk_all
from rag_agent_evals.corpus import Chunk, Document
from rag_agent_evals.embeddings import FakeHashEmbedder
from rag_agent_evals.rerank import LexicalFakeReranker
from rag_agent_evals.retrieval.bm25 import BM25Index
from rag_agent_evals.retrieval.fusion import rrf
from rag_agent_evals.retrieval.hybrid import MODES, HybridRetriever
from rag_agent_evals.vectorstore import InMemoryVectorStore


def test_rrf_formula_and_order() -> None:
    fused = dict(rrf([["a", "b"], ["b", "c"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert [i for i, _ in rrf([["a", "b"], ["b", "c"]])] == ["b", "a", "c"]
    assert rrf([]) == []


def test_rrf_tie_break_first_seen() -> None:
    assert [i for i, _ in rrf([["x"], ["y"]])] == ["x", "y"]


def test_bm25_ranks_matching_chunk_first_and_ignores_zero() -> None:
    chunks = [
        Chunk("a#0", "a", "t", "plazas de subalterno en Torrox"),
        Chunk("b#0", "b", "t", "recurso contencioso en Madrid"),
    ]
    idx = BM25Index(chunks)
    hits = idx.search("subalterno Torrox", 5)
    assert [c.id for c, _ in hits] == ["a#0"]
    assert idx.search("zzz", 5) == []
    assert BM25Index([]).search("x", 3) == []


def _retriever(corpus: list[Document]) -> HybridRetriever:
    chunks = chunk_all(FixedChunker(), corpus)
    return HybridRetriever(
        chunks, FakeHashEmbedder(), InMemoryVectorStore(), LexicalFakeReranker(chunks)
    )


def test_all_modes_find_torrox(corpus: list[Document]) -> None:
    r = _retriever(corpus)
    for mode in MODES:
        hits = r.search("¿Cuántas plazas de Subalterno convoca el Ayuntamiento de Torrox?", 3, mode)
        assert hits and hits[0].chunk.doc_id == "BOE-A-2026-23041", mode
    assert r.search("x", 2, "rrf+rerank")[0].source == "rerank"
    assert r.search("plazas", 2, "rrf")[0].source == "rrf"


def test_reranker_scores_in_unit_interval_and_gate(corpus: list[Document]) -> None:
    r = _retriever(corpus)
    top_in = r.search("plazas de Subalterno Torrox", 1)[0].score
    top_out = r.search("capital de Francia bomberos Sevilla", 1)[0].score
    assert 0 <= top_out < r.reranker.min_relevance <= top_in <= 1


def test_reranker_empty_query() -> None:
    chunks = [Chunk("a#0", "a", "t", "algo")]
    assert LexicalFakeReranker(chunks).score("la de el", chunks) == [0.0]
