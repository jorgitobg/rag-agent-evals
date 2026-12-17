from pathlib import Path

import pytest

from rag_agent_evals.corpus import Chunk, Document, load_corpus, parse_boe


def test_load_corpus_has_eleven_documents(corpus: list[Document]) -> None:
    assert len(corpus) == 11
    assert [d.id for d in corpus] == sorted(d.id for d in corpus)
    for d in corpus:
        assert d.id.startswith("BOE-A-2026-") and d.title and d.paragraphs
        assert d.url.endswith(d.id)
        assert d.published is not None


def test_parse_boe_rejects_garbage() -> None:
    with pytest.raises(ValueError, match="invalid XML"):
        parse_boe(b"<nope")
    with pytest.raises(ValueError, match="missing"):
        parse_boe(b"<documento><metadatos/></documento>")


def test_bad_date_is_none() -> None:
    xml = (
        b"<documento><metadatos><identificador>X</identificador><titulo>T</titulo>"
        b"<fecha_publicacion>zzzz</fecha_publicacion></metadatos></documento>"
    )
    assert parse_boe(xml).published is None


def test_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path)


def test_chunk_index_text_contains_title() -> None:
    c = Chunk(id="D#0", doc_id="D", title="Titulo", text="cuerpo")
    assert c.index_text == "Titulo\ncuerpo"
