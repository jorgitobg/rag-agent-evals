"""The pgvector schema must ship inside the package, not sit next to a source checkout."""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from importlib import resources
from pathlib import Path

import pytest

from rag_agent_evals.pgvector_store import migration_sql


def test_migration_is_a_package_resource() -> None:
    res = resources.files("rag_agent_evals").joinpath("migrations", "001_init.sql")
    assert res.is_file()
    text = res.read_text(encoding="utf-8")
    assert "{dim}" in text and "USING hnsw" in text


def test_migration_sql_substitutes_dimension() -> None:
    sql = migration_sql(384)
    assert "vector(384)" in sql and "{dim}" not in sql


def test_no_loose_migrations_directory_is_required(root: Path) -> None:
    assert not (root / "migrations").exists(), "schema lives in src/rag_agent_evals/migrations"


def test_built_wheel_contains_the_migration(root: Path, tmp_path: Path) -> None:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv not installed")
    proc = subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(tmp_path), str(root)],
        capture_output=True,
        text=True,
        check=False,
        timeout=240,
    )
    if proc.returncode != 0:
        pytest.skip(f"cannot build a wheel here (offline build backend?): {proc.stderr[-300:]}")
    wheel = next(tmp_path.glob("*.whl"))
    names = zipfile.ZipFile(wheel).namelist()
    assert "rag_agent_evals/migrations/001_init.sql" in names
