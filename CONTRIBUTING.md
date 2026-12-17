# Contributing

1. `python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"`
2. Work test-first for logic. Before pushing, run: `ruff check . && ruff format --check . && mypy && pytest --cov`
3. If you change retrieval, agent or metric code, regenerate the committed results and the README
   table, and commit them with the change:
   ```bash
   rag-agent-evals eval --out results/offline-fixture.json
   rag-agent-evals compare-chunkers --out results/chunker-comparison.json
   rag-agent-evals render-readme
   ```
   CI re-runs the eval and fails on any difference. Never edit numbers in the README by hand.
4. Follow the spec-kit flow in `specs/`: update `spec.md`/`plan.md` when behaviour changes and tick
   `tasks.md` in the commit that completes a task.
5. Conventional commits (`feat:`, `fix:`, `docs:`, `ci:`, `test:`, `chore:`).
6. Offline tests must stay offline: no network, model downloads or Docker. CI installs from
   `requirements-dev.lock` with `--require-hashes`; regenerate it with
   `uv pip compile pyproject.toml --extra dev --universal --python-version 3.12 --generate-hashes -o requirements-dev.lock`
   when dependencies change. Run the secrets scan locally with `gitleaks git --redact .`.
