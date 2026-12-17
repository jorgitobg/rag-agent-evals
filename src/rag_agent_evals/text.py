"""Small, deterministic text utilities (Spanish-aware, dependency free)."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS_ES = frozenset(
    [
        "a",
        "al",
        "algo",
        "ante",
        "con",
        "contra",
        "cual",
        "cuales",
        "cuando",
        "cuanto",
        "cuantos",
        "cuantas",
        "de",
        "del",
        "desde",
        "donde",
        "el",
        "ella",
        "ellos",
        "en",
        "entre",
        "era",
        "es",
        "esta",
        "estan",
        "este",
        "esto",
        "estos",
        "fue",
        "ha",
        "han",
        "hay",
        "la",
        "las",
        "le",
        "les",
        "lo",
        "los",
        "mas",
        "me",
        "mi",
        "muy",
        "no",
        "nos",
        "o",
        "para",
        "pero",
        "por",
        "que",
        "quien",
        "quienes",
        "se",
        "ser",
        "si",
        "sin",
        "sobre",
        "su",
        "sus",
        "te",
        "un",
        "una",
        "uno",
        "unas",
        "unos",
        "y",
        "ya",
        "como",
        "cuyo",
    ]
)

_ABBREVIATIONS = ("num", "art", "arts", "apdo", "sr", "sra", "dna", "d", "dr", "pag", "ref", "n")
_WORD = re.compile(r"\w+", re.UNICODE)
_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-ZÁÉÍÓÚÑÜ¿¡0-9«\"(\[])")


def fold(text: str) -> str:
    """Lowercase and strip diacritics."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def stem(token: str) -> str:
    """Very light plural stripping so that plaza/plazas match."""
    if len(token) > 5 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Folded word tokens (keeps digits)."""
    return _WORD.findall(fold(text))


def content_tokens(text: str) -> list[str]:
    """Tokens without stopwords, lightly stemmed; used by lexical scorers."""
    return [
        stem(t) for t in tokenize(text) if t not in STOPWORDS_ES and (len(t) > 1 or t.isdigit())
    ]


def count_tokens(text: str) -> int:
    """Token count used for chunk windows: whitespace-delimited words."""
    return len(text.split())


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation, re-merging after common Spanish abbreviations."""
    parts = [
        p.strip()
        for line in text.splitlines()
        for p in _SENT_SPLIT.split(line.strip())
        if p.strip()
    ]
    merged: list[str] = []
    for part in parts:
        if merged:
            last_word = fold(merged[-1].rstrip(".").split()[-1]) if merged[-1].split() else ""
            if merged[-1].endswith(".") and last_word.rstrip(".") in _ABBREVIATIONS:
                merged[-1] = f"{merged[-1]} {part}"
                continue
        merged.append(part)
    return merged


def normalize_ws(text: str) -> str:
    return " ".join(fold(text).split())
