from __future__ import annotations

from pathlib import Path

import pytest

from rag_agent_evals.corpus import Document, load_corpus

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def corpus() -> list[Document]:
    return load_corpus(ROOT / "data" / "boe")
