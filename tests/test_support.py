from rag_agent_evals.support import (
    claim_support,
    parse_citations,
    score_claims,
    split_claims,
    verify_answer,
)

PASSAGES = {
    "D#0": "El Ayuntamiento de Torrox convoca 8 plazas de Subalterno por concurso-oposición.",
    "D#1": "El plazo de presentación es de veinte días naturales.",
}


def test_parse_citations_unique_ordered() -> None:
    assert parse_citations("a [D#1] b [D#0] c [D#1]") == ["D#1", "D#0"]


def test_split_claims_citation_after_full_stop() -> None:
    claims = split_claims("Convoca 8 plazas. [D#0] El plazo es de veinte días [D#1].")
    assert [(c.text, c.citations) for c in claims] == [
        ("Convoca 8 plazas", ("D#0",)),
        ("El plazo es de veinte días", ("D#1",)),
    ]


def test_claim_support_numbers_must_match() -> None:
    assert claim_support("convoca 8 plazas de subalterno", [PASSAGES["D#0"]]) == 1.0
    assert claim_support("convoca 9 plazas de subalterno", [PASSAGES["D#0"]]) == 0.0
    assert claim_support("de la", [PASSAGES["D#0"]]) == 1.0


def test_score_claims_issues() -> None:
    answer = "Convoca 8 plazas [D#0]. Sin cita aquí. Cita falsa [X#9]. Inventado totalmente [D#1]."
    issues = [s.issue for s in score_claims(answer, PASSAGES, 0.6)]
    assert issues == [None, "uncited", "unknown_citation", "unsupported"]


def test_verify_answer_ok_and_empty() -> None:
    ok = verify_answer("Convoca 8 plazas de Subalterno [D#0].", PASSAGES, 0.6)
    assert ok.ok and ok.citations == ("D#0",)
    empty = verify_answer("", PASSAGES, 0.6)
    assert not empty.ok and empty.issues == ("empty_answer",)
    bad = verify_answer("Sin cita.", PASSAGES, 0.6)
    assert not bad.ok and bad.issues[0].startswith("uncited")
