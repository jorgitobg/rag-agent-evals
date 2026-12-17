# Feature Specification: Production-grade RAG + agent evaluation harness

**Feature Branch**: `001-rag-agent-evals`
**Status**: Implemented offline; real-provider path pending first integration run
**Input**: A public portfolio repository that demonstrates a RAG pipeline and a LangGraph agent
with reproducible, honest evaluation, over a small public Spanish corpus (BOE).

## User Scenarios & Testing

### User Story 1 - Retrieve evidence with a hybrid pipeline (Priority: P1)
A developer ingests the BOE corpus, picks a chunker (fixed or semantic) and queries a hybrid
retriever (BM25 + dense, fused by Reciprocal Rank Fusion, then reranked).

**Independent Test**: `pytest tests/test_retrieval*.py` and `rag-agent-evals compare-chunkers`
run offline and produce hit@k / MRR per chunker and per retrieval configuration.

**Acceptance Scenarios**
1. Given the 11 BOE XML files, when loaded, then each document yields id, title, paragraphs.
2. Given a chunker config, when chunking, then chunk ids are `<doc-id>#<n>`, stable and unique.
3. Given a query, when retrieving, then BM25-only, dense-only, RRF and RRF+rerank are all
   selectable and return ranked chunks with provenance scores.
4. Given any `Embedder`/`Reranker`/`VectorStore` implementation, then the retriever works
   unchanged (fake doubles offline; sentence-transformers / cross-encoder / pgvector in real mode).

### User Story 2 - Ask a question and get a cited answer or an abstention (Priority: P1)
**Independent Test**: `rag-agent-evals ask "..."` offline uses the fake chat model.

**Acceptance Scenarios**
1. Given an answerable question, then the answer cites chunk ids that were retrieved and each
   sentence is supported by its cited passage.
2. Given an out-of-corpus question, then the agent abstains (`abstained = true`, reason recorded).
3. Given a provider error, then it retries with backoff, then falls back to the second provider,
   then abstains gracefully; every error is recorded in state.
4. Given `budget_usd`, when the next call would exceed it, then the agent stops and abstains.
5. Given an uncited or unsupported answer, then verification fails, one regeneration is tried,
   then the agent abstains.

### User Story 3 - Observe every run (Priority: P2)
**Acceptance Scenarios**
1. With `LANGFUSE_*` env vars absent, tracing is a no-op and nothing imports the SDK.
2. With them present, each run is one trace with a span per graph node and tags for
   provider/chunker/config; the LangChain callback handler is attached.
3. `rag-agent-evals feedback --trace-id X --score 1 --comment ...` sends a `user_feedback` score.

### User Story 4 - Evaluate offline and detect regressions (Priority: P1)
**Acceptance Scenarios**
1. The dataset has >= 40 questions with gold source ids and an `answerable` flag; every derived
   question's `expect` string is verified against its gold document by a test.
2. The eval reports hit@1/3/5, MRR, claim-level faithfulness, abstention precision/recall,
   latency p50/p95 and cost per query, and writes `results/*.json` with config, git SHA, timestamp.
3. The README results table is rendered from `results/*.json` between markers; CI fails on drift.
4. An optional LLM-judge faithfulness mode refuses to run when the judge is in the same model
   family as any answering model (not only the same id); the default judge is a third family.
5. Every question has a `split` (`dev`/`test`); results report both, and the README discloses which
   thresholds were tuned on `dev` and that `test` is small.
6. A run-level budget (`RAG_RUN_BUDGET_USD`, default 2.00) covers answerers and judge; exceeding it
   aborts the run (exit code 3) without writing results.

### User Story 5 - Run the real stack and CI (Priority: P2)
1. `docker compose up` brings up pgvector Postgres and the Langfuse v3 self-host stack. Services
   have healthchecks except `langfuse-web`/`langfuse-worker` (none upstream): their readiness is
   polled over HTTP. The file has not been executed before the first integration run.
2. `ci.yml` runs lint, types, unit tests with coverage gate, offline eval and drift check.
3. `integration.yml` (`workflow_dispatch` only, main repo only) runs real embedder/reranker/
   pgvector/Langfuse in a secret-free job and, in a second job bound to the `integration`
   Environment, real providers; it asserts that *the run's own trace* and its `user_feedback` score
   reached Langfuse, and uploads results.

## Requirements

- **FR-001** Loader for BOE XML; fixed and semantic chunkers behind a `Chunker` protocol.
- **FR-002** Own BM25, dense search via `VectorStore`, RRF fusion, reranker stage, all pluggable.
- **FR-003** LangGraph `StateGraph` with typed state (question, plan, retrieved, answer,
  citations, attempts, errors, cost_usd, budget_usd, abstained) and nodes plan, retrieve (LangChain
  tool), rerank, answer, verify, abstain.
- **FR-004** `ChatModel` abstraction; `FakeChatModel` (extractive); OpenRouter OpenAI-compatible
  adapter with primary + second provider, ids overridable by env; price table with source URL.
- **FR-005** Langfuse v3 tracing with no-op fallback, feedback score hook and CLI.
- **FR-006** Metrics: retrieval, faithfulness (lexical + optional LLM judge), abstention, latency, cost.
- **FR-007** Deterministic offline results JSON and generated README table with drift check.
- **FR-008** Docker Compose (pgvector + Langfuse v3 stack; explicit version tags, never `latest`,
  MinIO pinned by digest; healthchecks where upstream defines them) and `.env.example`. Tags are
  mutable: this is version pinning, not immutability.
- **FR-009** CI workflows as above, least-privilege permissions, pinned actions, hash-checked
  dependency lock, and a gitleaks full-history scan (pinned, checksum-verified binary).
- **FR-010** Honest README, SECURITY.md, CONTRIBUTING.md, NOTICE/DATA.md attribution.

## Success Criteria
- **SC-001** `pytest` passes offline with core coverage >= 85%.
- **SC-002** The offline eval is bit-for-bit deterministic for all metrics except latency.
- **SC-003** README table equals the render of `results/*.json` (checked in CI).
- **SC-004** No secret, personal path or host identifier in the tree or in history (gitleaks clean,
  enforced by the `secrets-scan` CI job).

## Out of Scope / Known Limits
- Corpus is 11 documents from one BOE issue: scores are easy to saturate and not indicative of
  production quality. Real-provider numbers do not exist until the integration workflow runs.
