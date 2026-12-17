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
    # dependencies come from the hash-checked lock file, not from a floating resolve
    assert "--require-hashes -r requirements-dev.lock" in steps
    assert (root / "requirements-dev.lock").read_text(encoding="utf-8").count("--hash=sha256:") > 50


def test_ci_scans_full_history_with_pinned_checksummed_gitleaks(root: Path) -> None:
    wf = _load(root / ".github" / "workflows" / "ci.yml")
    job = wf["jobs"]["secrets-scan"]
    checkout = next(s for s in job["steps"] if "checkout" in s.get("uses", ""))
    assert checkout["with"]["fetch-depth"] == 0 and checkout["with"]["persist-credentials"] is False
    install = next(s for s in job["steps"] if "gitleaks" in s.get("name", "") and "env" in s)
    assert re.fullmatch(r"\d+\.\d+\.\d+", install["env"]["GITLEAKS_VERSION"])
    assert re.fullmatch(r"[0-9a-f]{64}", install["env"]["GITLEAKS_SHA256"])
    assert "sha256sum -c" in install["run"]
    scan = " ".join(s.get("run", "") for s in job["steps"])
    assert "gitleaks" in scan and " git " in scan and "--redact" in scan
    assert "permissions" not in job  # inherits the workflow-level `contents: read`


def test_integration_is_guarded_and_never_on_pr(root: Path) -> None:
    wf = _load(root / ".github" / "workflows" / "integration.yml")
    triggers = wf[True] if True in wf else wf["on"]
    assert "pull_request" not in triggers and "pull_request_target" not in triggers
    assert set(triggers) == {"workflow_dispatch"}, "no schedule: nothing may spend money unattended"
    for job in wf["jobs"].values():
        assert job["if"] == "github.repository == 'jorgitobg/rag-agent-evals'"
        assert "OPENROUTER_API_KEY" not in job.get("env", {}), "the key must be step-scoped"
    stack, providers = wf["jobs"]["stack"], wf["jobs"]["providers"]
    run = " ".join(s.get("run", "") for s in stack["steps"])
    assert "check-langfuse --trace-id" in run and "--min-traces" not in run
    assert "feedback --trace-id" in run
    # the secret lives in the `integration` Environment (reviewers); only the paid step sees it
    assert providers["environment"] == "integration" and providers["needs"] == "stack"
    assert "environment" not in stack
    holders = [
        (name, s["name"])
        for name, job in wf["jobs"].items()
        for s in job["steps"]
        if "OPENROUTER_API_KEY" in s.get("env", {})
    ]
    assert len(holders) == 1 and holders[0][0] == "providers"
    paid = next(s for s in providers["steps"] if "env" in s)
    assert paid["env"]["RAG_RUN_BUDGET_USD"] == "2.00"
    assert "SKIPPED" in paid["run"] and "--faithfulness llm-judge" in paid["run"]


def test_integration_masks_every_generated_secret(root: Path) -> None:
    text = (root / ".github" / "workflows" / "integration.yml").read_text(encoding="utf-8")
    wf = _load(root / ".github" / "workflows" / "integration.yml")
    step = next(s for s in wf["jobs"]["stack"]["steps"] if "Generate" in s.get("name", ""))
    run = step["run"]
    # every random value goes through gen(), which masks it before writing it anywhere
    assert run.count("openssl rand") == 1
    gen = run[run.index("gen()") : run.index("gen RAG_PG_PASSWORD")]
    assert gen.index("::add-mask::") < gen.index(">> .env")
    assert "ci-pg-secret" not in text, "no static password"
    # the derived database URL embeds the password: masked too
    assert run.index("::add-mask::$url") < run.index('echo "RAG_DATABASE_URL=$url"')
    generated = set(re.findall(r"^\s*gen (\w+) ", run, flags=re.M))
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    required = set(re.findall(r"\$\{(\w+):\?", compose)) - {"LANGFUSE_INIT_USER_EMAIL"}
    assert required <= generated, required - generated


def test_compose_services_and_image_pinning(root: Path) -> None:
    compose = _load(root / "docker-compose.yml")
    services = compose["services"]
    assert set(services) == {
        "pgvector", "langfuse-web", "langfuse-worker", "langfuse-postgres",
        "clickhouse", "minio", "redis",
    }  # fmt: skip
    for name, svc in services.items():
        image = svc["image"]
        by_digest = re.search(r"@sha256:[0-9a-f]{64}$", image) is not None
        by_tag = re.search(r":\w[\w.-]*$", image) is not None and not image.endswith(":latest")
        assert by_digest or by_tag, (name, image)
        for port in svc.get("ports", []):
            assert port.startswith("127.0.0.1:"), (name, port)
    # the only rolling-tag image is pinned by digest
    assert "@sha256:" in services["minio"]["image"] and "latest" not in services["minio"]["image"]
    assert services["langfuse-web"]["image"].endswith(":3.227.1")
    assert services["langfuse-worker"]["image"].endswith(":3.227.1")
    # healthchecks everywhere except where upstream defines none (readiness is polled instead)
    no_hc = {n for n, svc in services.items() if "healthcheck" not in svc}
    assert no_hc == {"langfuse-web", "langfuse-worker"}
    header = (root / "docker-compose.yml").read_text(encoding="utf-8").split("\nname:")[0]
    assert "pinned image tags" not in header, "tags are mutable: do not claim immutability"
    assert "by digest" in header and "never been executed" in header


def test_no_default_secrets_in_compose_or_env_example(root: Path) -> None:
    text = (root / "docker-compose.yml").read_text(encoding="utf-8")
    assert ":-" not in re.sub(r"#.*", "", text), "secrets must be required (:?), never defaulted"
    example = (root / ".env.example").read_text(encoding="utf-8")
    for line in example.splitlines():
        if "=" in line and not line.startswith("#"):
            value = line.split("=", 1)[1]
            assert "<" in value or value.startswith(
                ("http", "anthropic/", "mistralai/", "openai/", "0.", "2.", "admin@")
            ), line


def test_workflows_pass_actionlint(root: Path) -> None:
    exe = Path(sys.executable).parent / "actionlint"
    if not exe.exists():
        pytest.skip("actionlint not installed")
    proc = subprocess.run(
        [str(exe)], cwd=root, capture_output=True, text=True, check=False, timeout=60
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
