import numpy as np
import pytest

from rag_agent_evals.corpus import Chunk
from rag_agent_evals.embeddings import FakeHashEmbedder
from rag_agent_evals.vectorstore import InMemoryVectorStore


def test_hash_embedder_deterministic_normalised() -> None:
    e = FakeHashEmbedder(64)
    a, b = e.embed_query("plazas de subalterno"), e.embed_query("plazas de subalterno")
    assert np.array_equal(a, b) and a.shape == (64,)
    assert float(np.linalg.norm(a)) == pytest.approx(1.0, abs=1e-5)
    assert e.embed_documents([]).shape == (0, 64)
    assert float(np.linalg.norm(e.embed_query("la de el"))) == 0.0  # stopwords only


def test_similar_texts_closer() -> None:
    e = FakeHashEmbedder()
    q = e.embed_query("plazas de subalterno en Torrox")
    near = e.embed_query("Torrox convoca plazas de Subalterno")
    far = e.embed_query("recurso contencioso en el Tribunal Superior")
    assert float(q @ near) > float(q @ far)


def test_store_search_order_and_clear() -> None:
    e = FakeHashEmbedder()
    chunks = [Chunk(f"d#{i}", "d", "t", t) for i, t in enumerate(["gato negro", "perro blanco"])]
    store = InMemoryVectorStore()
    assert store.search(e.embed_query("gato"), 3) == []
    store.add([], np.zeros((0, 256), dtype=np.float32))
    store.add(chunks, e.embed_documents([c.text for c in chunks]))
    assert len(store) == 2
    assert store.search(e.embed_query("gato"), 1)[0][0].id == "d#0"
    store.clear()
    assert len(store) == 0


def test_store_length_mismatch() -> None:
    with pytest.raises(ValueError):
        InMemoryVectorStore().add([Chunk("a", "a", "t", "x")], np.zeros((2, 4), dtype=np.float32))
