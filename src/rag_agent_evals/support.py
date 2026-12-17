"""Citation parsing and claim-level support scoring (deterministic, lexical)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from rag_agent_evals.text import content_tokens, split_sentences

_CITE = re.compile(r"\[([^\[\]\s]+#\d+)\]")
_CITE_GROUP_AFTER_PUNCT = re.compile(r"([.!?;])\s*((?:\[[^\[\]\s]+#\d+\]\s*)+)")


def parse_citations(text: str) -> list[str]:
    """Cited chunk ids in order of first appearance."""
    return list(dict.fromkeys(_CITE.findall(text)))


@dataclass(frozen=True)
class Claim:
    text: str
    citations: tuple[str, ...]


def split_claims(answer: str) -> list[Claim]:
    """One claim per sentence; citations written after the full stop belong to that sentence."""
    normalised = _CITE_GROUP_AFTER_PUNCT.sub(
        lambda m: f" {m.group(2).strip()}{m.group(1)} ", answer
    )
    claims: list[Claim] = []
    for sentence in split_sentences(normalised):
        body = _CITE.sub("", sentence).strip(" .;")
        if body:
            claims.append(Claim(body, tuple(dict.fromkeys(_CITE.findall(sentence)))))
    return claims


def claim_support(claim: str, passage_texts: list[str]) -> float:
    """Fraction of the claim's content tokens present in the cited passages.

    Any number in the claim that is absent from the passages makes the claim unsupported.
    """
    tokens = content_tokens(claim)
    if not tokens:
        return 1.0
    pool = {t for text in passage_texts for t in content_tokens(text)}
    if any(t.isdigit() and t not in pool for t in tokens):
        return 0.0
    return sum(t in pool for t in tokens) / len(tokens)


@dataclass(frozen=True)
class ClaimScore:
    claim: Claim
    support: float
    supported: bool
    issue: str | None  # None | "uncited" | "unknown_citation" | "unsupported"


def score_claims(answer: str, passages: Mapping[str, str], threshold: float) -> list[ClaimScore]:
    scores: list[ClaimScore] = []
    for claim in split_claims(answer):
        if not claim.citations:
            scores.append(ClaimScore(claim, 0.0, False, "uncited"))
        elif any(c not in passages for c in claim.citations):
            scores.append(ClaimScore(claim, 0.0, False, "unknown_citation"))
        else:
            s = claim_support(claim.text, [passages[c] for c in claim.citations])
            ok = s >= threshold
            scores.append(ClaimScore(claim, s, ok, None if ok else "unsupported"))
    return scores


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    citations: tuple[str, ...]
    issues: tuple[str, ...]


def verify_answer(answer: str, passages: Mapping[str, str], threshold: float) -> VerifyResult:
    scores = score_claims(answer, passages, threshold)
    if not scores:
        return VerifyResult(False, (), ("empty_answer",))
    issues = tuple(f"{s.issue}: {s.claim.text[:60]}" for s in scores if s.issue)
    cites = tuple(dict.fromkeys(c for s in scores for c in s.claim.citations if c in passages))
    return VerifyResult(not issues, cites, issues)
