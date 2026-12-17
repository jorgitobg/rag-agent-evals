# rag-agent-evals Constitution

## Core Principles

### I. Every Number Is Produced by a Script (NON-NEGOTIABLE)
No metric, latency, cost or percentage appears in the README, docs or commit messages unless a
script wrote it into `results/*.json` and the README table was rendered from that file.
CI fails when the README table drifts from the results. Results that came from deterministic
test doubles are labelled as *fixture results*; results that need real providers are marked
*pending* until an integration run produced them.

### II. Offline First, Real Second
The full unit suite, the offline eval and the README check run with no network, no model
download, no API key and no Docker. Real adapters (sentence-transformers, pgvector, Langfuse,
OpenRouter) sit behind small interfaces (`Embedder`, `Reranker`, `VectorStore`, `ChatModel`,
`Tracer`) and are exercised only by the integration workflow.

### III. Test-First for Logic
Pure logic (chunking, BM25, RRF, metrics, budget guard, citation verifier, graph routing) is
written test-first. Coverage on the core package must stay at or above 85%; adapters that need
a network or heavyweight dependency are excluded explicitly in `pyproject.toml`, never silently.

### IV. Answers Are Cited or Withheld
A generated answer must cite retrieved chunk ids for every claim. Uncited or unsupported
claims, exhausted budget, or exhausted providers lead to an explicit abstention, never to a
best-effort guess.

### V. Honest Evaluation
Datasets keep gold source ids and an `answerable` flag. The judge model must differ from the
answering model. Known weaknesses (tiny corpus, thresholds chosen on the same questions) are
documented in the README, not hidden.

### VI. Small, Typed, Pluggable Modules
`src/` layout, type hints everywhere (mypy strict on the package), one responsibility per module,
dependencies injected rather than imported at call sites.

## Additional Constraints

- Licence Apache-2.0. No secrets in the repository; `.env.example` has placeholders only.
- Corpus attribution ("Fuente: Agencia Estatal Boletín Oficial del Estado") is kept in
  `NOTICE` and `DATA.md`.
- CI uses least-privilege `permissions:` and pinned action versions. Anything that spends
  money or needs secrets runs only in the integration workflow, only on the main repository,
  never on pull requests.

## Development Workflow

Spec-Driven Development with GitHub spec-kit: constitution -> spec -> plan -> tasks ->
implementation. `specs/001-rag-agent-evals/tasks.md` is kept up to date; a task is ticked in
the same commit that completes it. Conventional commits, small and incremental.

**Version**: 1.0.0 | **Ratified**: 2026-12-17 | **Last Amended**: 2026-12-17
