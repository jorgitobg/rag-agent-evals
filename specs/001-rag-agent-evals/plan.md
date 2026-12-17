# Implementation Plan: RAG + agent evaluation harness

**Spec**: [spec.md](spec.md) | **Constitution**: `.specify/memory/constitution.md`

## Technical Context
- Python >=3.12, `src/` layout, package `rag_agent_evals`, CLI `rag-agent-evals`.
- Core deps: `numpy`, `langgraph`, `langchain-core`. Optional extra `[real]`: `sentence-transformers`,
  `psycopg[binary]`, `pgvector`, `langfuse>=3,<4`, `langchain`. Dev extra: pytest, pytest-cov, ruff, mypy, pyyaml.
- Storage: in-memory numpy store (offline) / Postgres + pgvector with HNSW (real).
- Testing: pytest, all offline; deterministic doubles for embedder, reranker, chat model, tracer.
- Constraints: no network/models/Docker in local tests; Langfuse and OpenRouter calls only in CI integration.

## Constitution Check
I (scripted numbers) -> `eval/report.py` + drift check. II (offline first) -> protocols + fakes.
III (tests, 85% gate) -> `--cov-fail-under=85`, explicit omit list. IV (cite or abstain) -> verify node.
V (honest eval) -> judge != answerer guard, limitations section. VI (typed, small) -> mypy strict.

## Architecture
```
data/boe/*.xml -> corpus.load_boe -> Chunker(fixed|semantic) -> chunks
chunks -> Embedder -> VectorStore (memory|pgvector)      chunks -> BM25
query -> [BM25 top-N] + [dense top-N] -> RRF -> Reranker -> top-k passages
LangGraph: plan -> retrieve(tool) -> rerank -> answer(ChatModel chain, retries, budget)
           -> verify(citations+support) -> END | answer (retry) | abstain
Tracer (Langfuse | no-op) wraps each node; CallbackHandler on graph invoke
eval: dataset -> runner -> metrics -> results/*.json -> report -> README table
```

## Source layout
```
src/rag_agent_evals/
  text.py corpus.py config.py pricing.py cost.py
  chunking/{base,fixed,semantic}.py
  embeddings.py rerank.py vectorstore.py pgvector_store.py
  retrieval/{bm25,fusion,hybrid}.py
  providers/{base,fake,openrouter}.py
  agent/{state,tools,prompts,resilience,graph}.py   # graph.py holds the node functions
  observability.py langfuse_check.py
  eval/{dataset,metrics,faithfulness,runner,report}.py
  cli.py
data/boe/ data/eval/questions.jsonl results/ docker-compose.yml
# schema ships as package data: src/rag_agent_evals/migrations/001_init.sql (importlib.resources)
.github/workflows/{ci,integration}.yml
```

## Key decisions
- Own BM25 (small, testable, no extra dependency) instead of `rank-bm25`.
- RRF with k=60: score-free fusion, no calibration between BM25 and cosine scores.
- Reranker stage also provides the abstention gate (`min_relevance`), calibrated per reranker.
- Evidence-hit metric: a chunk counts when it contains the question's `expect` string. It is
  defined for any chunker (doc-level hit is nearly trivial on 11 docs) but is sensitive to chunk
  size: longer chunks contain the string more often, so it favours chunkers with longer chunks.
- Judge independence: the LLM judge must be in a different model *family* (provider prefix) from
  every answerer; default judge `openai/gpt-6-luna` vs. Anthropic + Mistral answerers.
- Spend control: per-question `BudgetGuard` plus a run-level `RunBudget` (default $2.00) shared by
  answerers and judge; the run aborts rather than overspend.
- Questions carry `split = dev | test`; thresholds were tuned on `dev` only, results are reported
  for both. `test` is small and written by the same author: a sanity check, not a benchmark.
- Dependencies for CI are installed from `requirements-dev.lock` with `--require-hashes`.
- Results JSON separates deterministic `metrics` from machine-dependent `latency_ms` and `meta`;
  CI re-runs the offline eval and compares only the deterministic block.
- Langfuse v3 pinned (see research.md).

## Complexity tracking
No constitution violations.
