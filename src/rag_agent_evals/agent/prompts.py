"""Prompt construction and parsing (the fake model parses what the real prompt contains)."""

from __future__ import annotations

import re
from collections.abc import Sequence

PARA = " ¶ "
NO_ANSWER = "NO_ANSWER"
ABSTAIN_MESSAGE = "No hay evidencia suficiente en el corpus para responder con seguridad."

SYSTEM_PROMPT = (
    "You answer questions about Spanish BOE documents using ONLY the numbered passages given. "
    "Write the answer in Spanish. Every sentence must end with the id of the passage that "
    "supports it, in square brackets, e.g. [BOE-A-2026-00000#1]. Do not add facts that are not in "
    f"the passages. If the passages do not contain the answer, reply exactly {NO_ANSWER}."
)

_PASSAGE_LINE = re.compile(r"^\[([^\[\]\s]+#\d+)\] (.*)$")


def build_user_prompt(
    question: str, passages: Sequence[tuple[str, str]], feedback: str | None = None
) -> str:
    lines = [f"QUESTION: {question}", "PASSAGES:"]
    # one passage per line; paragraph breaks inside a passage are written as "¶"
    lines += [f"[{pid}] {PARA.join(text.split(chr(10)))}" for pid, text in passages]
    if feedback:
        lines.append(f"PREVIOUS ANSWER REJECTED ({feedback}). Cite every sentence.")
    return "\n".join(lines)


def parse_user_prompt(user: str) -> tuple[str, list[tuple[str, str]]]:
    question = ""
    passages: list[tuple[str, str]] = []
    for line in user.splitlines():
        if line.startswith("QUESTION: "):
            question = line[len("QUESTION: ") :]
        elif m := _PASSAGE_LINE.match(line):
            passages.append((m.group(1), m.group(2)))
    return question, passages
