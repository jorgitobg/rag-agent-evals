from rag_agent_evals import text


def test_fold_strips_accents_and_case() -> None:
    assert text.fold("Ñandú ÁÉ") == "nandu ae"


def test_stem_plural() -> None:
    assert text.stem("plazas") == "plaza"
    assert text.stem("dias") == "dia"
    assert text.stem("ley") == "ley"


def test_content_tokens_drop_stopwords() -> None:
    assert text.content_tokens("¿Cuántas plazas de Subalterno?") == ["plaza", "subalterno"]


def test_count_tokens_whitespace() -> None:
    assert text.count_tokens("a b  c\n d") == 4


def test_split_sentences_keeps_abbreviation() -> None:
    s = "Publicado en el núm. 167 del boletín. Segunda frase aquí. Tercera; cuarta."
    assert text.split_sentences(s) == [
        "Publicado en el núm. 167 del boletín.",
        "Segunda frase aquí.",
        "Tercera; cuarta.",
    ]


def test_normalize_ws() -> None:
    assert text.normalize_ws("  Hola   MUNDO ") == "hola mundo"
