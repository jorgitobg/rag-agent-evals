"""Structural checks of the CI workflows and the compose file (no Docker, no network)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

PINNED = re.compile(r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}( #.*)?$")


def _load(path: Path) -> dict[Any, Any]:
    data: dict[Any, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def _uses(wf: dict[Any, Any]) -> list[str]:
    return [s["uses"] for j in wf["jobs"].values() for s in j["steps"] if "uses" in s]


@pytest.mark.parametrize("name", ["ci", "integration"])
def test_workflow_least_privilege_and_pinned(root: Path, name: str) -> None:
    wf = _load(root / ".github" / "workflows" / f"{name}.yml")
    assert wf["permissions"] == {"contents": "read"}
    uses = _uses(wf)
    assert uses and all(PINNED.match(u) for u in uses), uses


def test_ci_triggers_and_gates(root: Path) -> None:
    wf = _load(root / ".github" / "workflows" / "ci.yml")
    triggers = wf[True] if True in wf else wf["on"]  # PyYAML parses bare `on` as True
    assert "push" in triggers and "pull_request" in triggers
    steps = " ".join(s.get("run", "") for s in wf["jobs"]["test"]["steps"])
    for needle in ("ruff check", "mypy", "pytest --cov", "eval --check", "render-readme --check"):
        assert needle in steps


def test_integration_is_guarded_and_never_on_pr(root: Path) -> None:
    wf = _load(root / ".github" / "workflows" / "integration.yml")
    triggers = wf[True] if True in wf else wf["on"]
    assert "pull_request" not in triggers and "pull_request_target" not in triggers
    assert "workflow_dispatch" in triggers
    job = wf["jobs"]["integration"]
    assert job["if"] == "github.repository == 'jorgitobg/rag-agent-evals'"
    run = " ".join(s.get("run", "") for s in job["steps"])
    assert "check-langfuse" in run and "feedback --trace-id" in run and "SKIPPED" in run


def test_compose_services_pinned_with_healthchecks(root: Path) -> None:
    compose = _load(root / "docker-compose.yml")
    services = compose["services"]
    assert set(services) == {
        "pgvector", "langfuse-web", "langfuse-worker", "langfuse-postgres",
        "clickhouse", "minio", "redis",
    }  # fmt: skip
    for name, svc in services.items():
        assert "healthcheck" in svc, name
        image = svc["image"]
        assert (":" in image and not image.endswith(":latest")) or "chainguard/minio" in image, name
        for port in svc.get("ports", []):
            assert port.startswith("127.0.0.1:"), (name, port)
    assert services["langfuse-web"]["image"].endswith(":3.227.1")


def test_no_default_secrets_in_compose_or_env_example(root: Path) -> None:
    text = (root / "docker-compose.yml").read_text(encoding="utf-8")
    assert ":-" not in re.sub(r"#.*", "", text), "secrets must be required (:?), never defaulted"
    example = (root / ".env.example").read_text(encoding="utf-8")
    for line in example.splitlines():
        if "=" in line and not line.startswith("#"):
            value = line.split("=", 1)[1]
            assert "<" in value or value.startswith(
                ("http", "anthropic/", "mistralai/", "0.", "admin@")
            ), line


def test_workflows_pass_actionlint(root: Path) -> None:
    exe = Path(sys.executable).parent / "actionlint"
    if not exe.exists():
        pytest.skip("actionlint not installed")
    proc = subprocess.run(
        [str(exe)], cwd=root, capture_output=True, text=True, check=False, timeout=60
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
