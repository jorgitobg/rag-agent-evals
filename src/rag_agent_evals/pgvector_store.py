"""pgvector-backed VectorStore (needs a live Postgres with the ``vector`` extension).

Excluded from the offline coverage gate (see pyproject); exercised by integration.yml.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib import resources
from typing import Any

import numpy as np

from rag_agent_evals.corpus import Chunk
from rag_agent_evals.embeddings import Matrix

MIGRATION_RESOURCE = "001_init.sql"


def migration_sql(dim: int) -> str:
    """The schema script shipped inside the package (works from an installed wheel, not only
    from a source checkout), with the embedding dimension substituted."""
    text = (
        resources.files("rag_agent_evals")
        .joinpath("migrations", MIGRATION_RESOURCE)
        .read_text(encoding="utf-8")
    )
    return text.replace("{dim}", str(dim))


class PgVectorStore:
    """One table, ``chunker`` column partitions the data; cosine distance via HNSW index."""

    def __init__(self, dsn: str, chunker: str, dim: int = 384) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self.chunker, self.dim = chunker, dim
        self._conn: Any = psycopg.connect(dsn, autocommit=True)
        self.migrate()
        register_vector(self._conn)

    def migrate(self) -> None:
        self._conn.execute(migration_sql(self.dim))

    def add(self, chunks: Sequence[Chunk], vectors: Matrix) -> None:
        with self._conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (chunker, id, doc_id, title, body, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (chunker, id) DO UPDATE SET body = EXCLUDED.body, "
                "embedding = EXCLUDED.embedding",
                [
                    (self.chunker, c.id, c.doc_id, c.title, c.text, np.asarray(v))
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )

    def search(self, vector: Matrix, k: int) -> list[tuple[Chunk, float]]:
        rows = self._conn.execute(
            "SELECT id, doc_id, title, body, 1 - (embedding <=> %s) AS sim FROM chunks "
            "WHERE chunker = %s ORDER BY embedding <=> %s, id LIMIT %s",
            (np.asarray(vector), self.chunker, np.asarray(vector), k),
        ).fetchall()
        return [(Chunk(r[0], r[1], r[2], r[3]), float(r[4])) for r in rows]

    def clear(self) -> None:
        self._conn.execute("DELETE FROM chunks WHERE chunker = %s", (self.chunker,))

    def __len__(self) -> int:
        row = self._conn.execute(
            "SELECT count(*) FROM chunks WHERE chunker = %s", (self.chunker,)
        ).fetchone()
        return int(row[0])
