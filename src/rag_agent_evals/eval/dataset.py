"""Evaluation dataset: JSONL with gold source ids and an ``answerable`` flag."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rag_agent_evals.corpus import Document
from rag_agent_evals.text import normalize_ws


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    answerable: bool
    gold_docs: tuple[str, ...]
    expect: str
    origin: str
    # "dev": the questions the pipeline and its thresholds were built and tuned against.
    # "test": written after the thresholds were frozen, never used to choose anything.
    split: str = "dev"


SPLITS = ("dev", "test")


def load_questions(path: str | Path) -> list[Question]:
    out: list[Question] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out.append(
                Question(
                    r["id"],
                    r["question"],
                    bool(r["answerable"]),
                    tuple(r["gold_docs"]),
                    r.get("expect", ""),
                    r.get("origin", "unknown"),
                    r.get("split", "dev"),
                )
            )
    return out


def validate_questions(questions: Sequence[Question], corpus: Sequence[Document]) -> list[str]:
    """Return a list of problems (empty = valid). Checks that every gold id and every
    ``expect`` string really exists in the corpus, so labels cannot silently rot."""
    docs = {d.id: normalize_ws(f"{d.title} {d.text}") for d in corpus}
    problems: list[str] = []
    seen: set[str] = set()
    for q in questions:
        if q.id in seen:
            problems.append(f"{q.id}: duplicate id")
        seen.add(q.id)
        if q.split not in SPLITS:
            problems.append(f"{q.id}: split {q.split!r} not in {SPLITS}")
        if q.answerable and not q.gold_docs:
            problems.append(f"{q.id}: answerable without gold_docs")
        if not q.answerable and (q.gold_docs or q.expect):
            problems.append(f"{q.id}: unanswerable question must have no gold_docs/expect")
        for g in q.gold_docs:
            if g not in docs:
                problems.append(f"{q.id}: unknown gold doc {g}")
            elif q.expect and normalize_ws(q.expect) not in docs[g]:
                problems.append(f"{q.id}: expect {q.expect!r} not found in {g}")
    return problems
