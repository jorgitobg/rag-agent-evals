# Tasks: RAG + agent evaluation harness

**Input**: `specs/001-rag-agent-evals/` (spec.md, plan.md, research.md, data-model.md)
Format: `[ID] [P?] [Story] Description` — `[P]` = parallelisable, a task is ticked in the commit that completes it.

## Phase 1: Setup
- [x] T001 Scaffold with `specify init`, LICENSE, NOTICE, DATA.md, BOE fixtures (`.specify/`, `data/boe/`)
- [x] T002 Constitution, spec, plan, research, data-model, tasks (`specs/001-rag-agent-evals/`, `.specify/memory/constitution.md`)
- [x] T003 pyproject.toml (extras, ruff, mypy strict, pytest, coverage gate), `.gitignore`, `.env.example`

## Phase 2: Foundations
- [x] T004 [P] Text utils: tokenizer, accent folding, sentence splitter, stopwords (`src/rag_agent_evals/text.py`)
- [x] T005 [P] BOE loader (`src/rag_agent_evals/corpus.py`)
- [x] T006 [P] Pricing table + cost/budget accounting (`pricing.py`, `cost.py`)
- [x] T007 [P] Config from env (`config.py`)

## Phase 3: US1 Retrieval (P1)
- [x] T008 [P] [US1] Chunker protocol + fixed chunker (`chunking/base.py`, `chunking/fixed.py`)
- [x] T009 [P] [US1] Embedder protocol, FakeHashEmbedder, SentenceTransformers adapter (`embeddings.py`)
- [x] T010 [P] [US1] VectorStore protocol + in-memory store (`vectorstore.py`)
- [x] T011 [US1] Semantic chunker (`chunking/semantic.py`)
- [x] T012 [P] [US1] BM25 and RRF (`retrieval/bm25.py`, `retrieval/fusion.py`)
- [x] T013 [P] [US1] Reranker protocol, lexical fake, cross-encoder adapter (`rerank.py`)
- [x] T014 [US1] HybridRetriever (`retrieval/hybrid.py`)
- [x] T015 [P] [US1] pgvector store + migration with HNSW (`pgvector_store.py`, packaged `migrations/001_init.sql`)

## Phase 4: US2 Agent (P1)
- [x] T016 [P] [US2] ChatModel protocol, FakeChatModel, scripted failing model (`providers/`)
- [x] T017 [P] [US2] OpenRouter adapter with injectable transport (`providers/openrouter.py`)
- [x] T018 [US2] Typed state, retrieve tool, nodes (`agent/state.py`, `agent/tools.py`; node functions live in `agent/graph.py`)
- [x] T019 [US2] Graph: retries/backoff, fallback, budget, verify, abstain (`agent/graph.py`)

## Phase 5: US3 Observability (P2)
- [x] T020 [US3] Tracer protocol, no-op, Langfuse tracer, feedback hook (`observability.py`)
- [x] T021 [P] [US3] Langfuse public-API assertions used by CI (`langfuse_check.py`)

## Phase 6: US4 Evaluation (P1)
- [x] T022 [US4] Dataset (>=40) with derived questions + validation test (`data/eval/questions.jsonl`, `eval/dataset.py`)
- [x] T023 [P] [US4] Metrics + faithfulness (lexical, LLM judge) (`eval/metrics.py`, `eval/faithfulness.py`)
- [x] T024 [US4] Runner, chunker comparison, results JSON (`eval/runner.py`)
- [x] T025 [US4] README renderer + drift check (`eval/report.py`)
- [x] T026 [US4] CLI (`cli.py`): ask, eval, compare-chunkers, render-readme, feedback, ingest, migrate

## Phase 7: US5 Stack, CI, docs (P2)
- [x] T027 [P] [US5] docker-compose.yml, `.env.example`
- [x] T028 [P] [US5] `.github/workflows/ci.yml`
- [x] T029 [P] [US5] `.github/workflows/integration.yml`
- [x] T030 [US5] README, SECURITY.md, CONTRIBUTING.md
- [x] T031 Final verification: tests, coverage, gitleaks, identity, workflow lint

## Phase 8: Pre-publication review fixes
- [x] T032 Judge family guard + `openai/gpt-6-luna` default, run-level budget (`RunBudget`), dev/test split
- [x] T033 Compose: MinIO by digest, honest wording, no invented healthchecks; integration.yml dispatch-only, Environment, step-scoped key, masked secrets
- [x] T034 `check-langfuse` bound to the run's trace id; migrations packaged as resources
- [x] T035 CI: gitleaks full-history job, hash-locked dependencies
