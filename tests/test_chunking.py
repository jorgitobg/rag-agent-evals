import pytest

from rag_agent_evals.chunking import FixedChunker, SemanticChunker
from rag_agent_evals.chunking.base import chunk_all
from rag_agent_evals.corpus import Document
from rag_agent_evals.embeddings import FakeHashEmbedder


def _doc(paragraphs: tuple[str, ...]) -> Document:
    return Document("D1", "Titulo", "Dep", None, "u", paragraphs)


def test_fixed_windows_overlap() -> None:
    words = [f"w{i}" for i in range(25)]
    chunks = FixedChunker(size=10, overlap=3).chunk(_doc((" ".join(words),)))
    assert [c.id for c in chunks] == ["D1#0", "D1#1", "D1#2", "D1#3"]
    assert chunks[0].text.split()[-3:] == chunks[1].text.split()[:3]
    assert chunks[-1].text.split()[-1] == "w24"


def test_fixed_short_doc_single_chunk_and_empty() -> None:
    assert len(FixedChunker(size=50, overlap=5).chunk(_doc(("a b c",)))) == 1
    assert FixedChunker().chunk(_doc(())) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (5, 5), (5, -1)])
def test_fixed_rejects_bad_params(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        FixedChunker(size, overlap)


def test_fixed_describe() -> None:
    assert FixedChunker(10, 2).describe() == {"chunker": "fixed", "size": 10, "overlap": 2}


def test_semantic_splits_on_topic_change() -> None:
    a = "Las plazas de policia local se convocan por oposicion libre en el ayuntamiento."
    b = "Las plazas de policia local requieren titulacion de bachiller para el ayuntamiento."
    c = "El recurso contencioso administrativo se interpuso ante el tribunal superior de justicia."
    d = "El tribunal superior de justicia emplaza a los interesados en el recurso contencioso."
    doc = _doc((" ".join([a, b, c, d]),))
    chunks = SemanticChunker(FakeHashEmbedder(), percentile=40, min_tokens=5, max_tokens=100).chunk(
        doc
    )
    assert len(chunks) == 2
    assert "policia" in chunks[0].text and "recurso" in chunks[1].text


def test_semantic_max_tokens_forces_split_and_min_merges() -> None:
    sents = " ".join(f"Frase numero {i} con varias palabras repetidas aqui." for i in range(6))
    forced = SemanticChunker(FakeHashEmbedder(), percentile=1.0, min_tokens=1, max_tokens=16)
    assert len(forced.chunk(_doc((sents,)))) >= 3
    merged = SemanticChunker(FakeHashEmbedder(), percentile=99.0, min_tokens=60, max_tokens=200)
    assert len(merged.chunk(_doc((sents,)))) < 6


def test_semantic_edge_cases_and_params() -> None:
    sc = SemanticChunker(FakeHashEmbedder())
    assert sc.chunk(_doc(())) == []
    assert len(sc.chunk(_doc(("Una sola frase.",)))) == 1
    assert sc.describe()["chunker"] == "semantic"
    with pytest.raises(ValueError):
        SemanticChunker(FakeHashEmbedder(), percentile=0)


def test_chunk_all_on_corpus_has_unique_ids(corpus: list[Document]) -> None:
    for chunker in (FixedChunker(), SemanticChunker(FakeHashEmbedder())):
        chunks = chunk_all(chunker, corpus)
        ids = [c.id for c in chunks]
        assert len(ids) == len(set(ids)) > 11
        assert {c.doc_id for c in chunks} == {d.id for d in corpus}
