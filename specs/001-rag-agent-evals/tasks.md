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
- [ ] T008 [P] [US1] Chunker protocol + fixed chunker (`chunking/base.py`, `chunking/fixed.py`)
- [ ] T009 [P] [US1] Embedder protocol, FakeHashEmbedder, SentenceTransformers adapter (`embeddings.py`)
- [ ] T010 [P] [US1] VectorStore protocol + in-memory store (`vectorstore.py`)
- [ ] T011 [US1] Semantic chunker (`chunking/semantic.py`)
- [ ] T012 [P] [US1] BM25 and RRF (`retrieval/bm25.py`, `retrieval/fusion.py`)
- [ ] T013 [P] [US1] Reranker protocol, lexical fake, cross-encoder adapter (`rerank.py`)
- [ ] T014 [US1] HybridRetriever (`retrieval/hybrid.py`)
- [ ] T015 [P] [US1] pgvector store + migration with HNSW (`pgvector_store.py`, `migrations/001_init.sql`)

## Phase 4: US2 Agent (P1)
- [ ] T016 [P] [US2] ChatModel protocol, FakeChatModel, scripted failing model (`providers/`)
- [ ] T017 [P] [US2] OpenRouter adapter with injectable transport (`providers/openrouter.py`)
- [ ] T018 [US2] Typed state, retrieve tool, nodes (`agent/state.py`, `agent/tools.py`, `agent/nodes.py`)
- [ ] T019 [US2] Graph: retries/backoff, fallback, budget, verify, abstain (`agent/graph.py`)

## Phase 5: US3 Observability (P2)
- [ ] T020 [US3] Tracer protocol, no-op, Langfuse tracer, feedback hook (`observability.py`)
- [ ] T021 [P] [US3] Langfuse public-API assertions used by CI (`langfuse_check.py`)

## Phase 6: US4 Evaluation (P1)
- [ ] T022 [US4] Dataset (>=40) with derived questions + validation test (`data/eval/questions.jsonl`, `eval/dataset.py`)
- [ ] T023 [P] [US4] Metrics + faithfulness (lexical, LLM judge) (`eval/metrics.py`, `eval/faithfulness.py`)
- [ ] T024 [US4] Runner, chunker comparison, results JSON (`eval/runner.py`)
- [ ] T025 [US4] README renderer + drift check (`eval/report.py`)
- [ ] T026 [US4] CLI (`cli.py`): ask, eval, compare-chunkers, render-readme, feedback, ingest, migrate

## Phase 7: US5 Stack, CI, docs (P2)
- [ ] T027 [P] [US5] docker-compose.yml, `.env.example`
- [ ] T028 [P] [US5] `.github/workflows/ci.yml`
- [ ] T029 [P] [US5] `.github/workflows/integration.yml`
- [ ] T030 [US5] README, SECURITY.md, CONTRIBUTING.md
- [ ] T031 Final verification: tests, coverage, gitleaks, identity, workflow lint (`docs/HANDOFF.md` if anything remains)
