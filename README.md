# rag-agent-evals

A small **RAG + agent evaluation harness**: hybrid retrieval (BM25 + dense, fused with
Reciprocal Rank Fusion, then a reranker), a LangGraph agent that must **cite or abstain**,
per-run cost budgets, Langfuse v3 tracing, and an evaluation suite whose numbers are written by
scripts, never by hand. The offline results are deterministic and CI re-checks them against the
committed JSON; CI dependencies are pinned by hash (`requirements-dev.lock`). Runs against real
models are *not* reproducible in that sense (hosted models, hardware): they are recorded, not
re-derived.

The corpus is deliberately tiny and public: 11 documents from the Spanish *Boletín Oficial del
Estado* (BOE). The point is the engineering around the model — evaluation, failure handling,
cost control, observability — not the corpus.

> **Status.** The offline path (quickstart, tests, the committed results) runs with no network,
> no model download and no API key. The real path (sentence-transformers, cross-encoder, pgvector,
> Langfuse, OpenRouter providers) and `docker-compose.yml` are implemented and wired into
> `integration.yml`, but **have never been executed**: the first real run is the first
> integration run. See [Limitations](#limitations).

## What it demonstrates

| Area | Where |
|---|---|
| Two chunkers (fixed window + overlap, semantic breakpoints) with a measured comparison | `src/rag_agent_evals/chunking/` |
| Own BM25, dense search behind a `VectorStore` interface, RRF, reranker stage | `retrieval/`, `rerank.py`, `vectorstore.py` |
| Pluggable `Embedder`, `Reranker`, `VectorStore`, `ChatModel`, `Tracer` with deterministic fakes | `embeddings.py`, `rerank.py`, `providers/` |
| LangGraph `StateGraph` with typed state, retries + backoff, fallback provider, budget guard, citation verification, abstention | `agent/` |
| Langfuse v3 trace per run, span per node, tags, `user_feedback` score hook | `observability.py` |
| Offline evaluation: retrieval, claim-level faithfulness, abstention, latency, cost | `eval/` |
| README table rendered from `results/*.json`; CI fails if it drifts | `eval/report.py` |
| pgvector schema with HNSW index, Docker Compose with the Langfuse v3 stack | `src/rag_agent_evals/migrations/`, `docker-compose.yml` |
| Spec-driven development with GitHub spec-kit | `.specify/`, `specs/001-rag-agent-evals/` |

## Architecture

```mermaid
flowchart LR
    BOE[(BOE XML<br/>11 documents)] --> L[corpus loader]
    L --> C{{Chunker<br/>fixed | semantic}}
    C --> E[Embedder]
    E --> V[(VectorStore<br/>numpy | pgvector+HNSW)]
    C --> B[BM25 index]
    subgraph Agent [LangGraph agent]
        P[plan] --> R[retrieve tool<br/>BM25 + dense -> RRF]
        R --> RR[rerank + relevance gate]
        RR -->|score too low| AB[abstain]
        RR --> A[answer<br/>retry, fallback, budget]
        A -->|provider down / over budget| AB
        A --> VF[verify citations<br/>+ claim support]
        VF -->|ok| OUT([cited answer])
        VF -->|failed, attempts left| A
        VF -->|failed| AB
    end
    V --> R
    B --> R
    A -. ChatModel .-> LLM[(FakeChatModel<br/>or OpenRouter x2)]
    Agent -. spans .-> LF[(Langfuse v3<br/>or no-op)]
```

## Quickstart (offline, three commands)

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
rag-agent-evals ask "¿Cuántas plazas de Subalterno convoca el Ayuntamiento de Torrox?"
rag-agent-evals eval            # prints metrics; add --out results/x.json to save
```

`pytest` runs the whole offline suite (coverage gate 85%, see `pyproject.toml`). `rag-agent-evals
ask "¿Cuál es la capital de Francia?"` shows the abstain path.

## Full stack with Docker

```bash
cp .env.example .env            # replace every <placeholder>; never commit .env
pip install -e ".[real,dev]"     # sentence-transformers, psycopg, pgvector, langfuse v3
docker compose up -d --wait      # pgvector + Langfuse v3 (web, worker, postgres, clickhouse, redis, minio)
until curl -fsS http://127.0.0.1:3000/api/public/health; do sleep 3; done   # web/worker have no healthcheck
set -a; . ./.env; set +a
export RAG_DATABASE_URL="postgresql://rag:${RAG_PG_PASSWORD}@localhost:5433/rag"
export LANGFUSE_PUBLIC_KEY="$LANGFUSE_INIT_PROJECT_PUBLIC_KEY" LANGFUSE_SECRET_KEY="$LANGFUSE_INIT_PROJECT_SECRET_KEY"
rag-agent-evals ingest --real
rag-agent-evals eval --real --provider openrouter --faithfulness llm-judge --out results/integration-openrouter.json
rag-agent-evals feedback --trace-id <id from `ask --json`> --score 1 --comment "good"
```

**This compose file has not been executed yet** (the development host has no Docker); it is
linted and structurally tested only, and the first real run will be `integration.yml`. It follows
the upstream Langfuse v3.227.1 compose file, including one deliberate non-upstream choice: all
images use explicit version tags and MinIO, which Chainguard only publishes as a rolling tag, is
pinned by digest. Tags are mutable, so this is version pinning, not immutability. Upstream defines
no healthcheck for `langfuse-web` / `langfuse-worker`, and neither does this file; readiness is
polled from the host (the `curl` line above, a step in `integration.yml`).

Models are OpenRouter ids and can be overridden with `RAG_PRIMARY_MODEL`, `RAG_SECOND_MODEL`
(fallback) and `RAG_JUDGE_MODEL`. Without `LANGFUSE_*` variables tracing is a no-op and the
Langfuse SDK is never imported. `RAG_RUN_BUDGET_USD` (default `2.00`) is a hard cap on the
*whole* `eval` run, answerers and judge together: calls are checked against it before they are
made and the run aborts (exit code 3, nothing written) instead of overspending. `RAG_BUDGET_USD`
(default `0.05`) caps a single question.

### Running the integration workflow

`integration.yml` is `workflow_dispatch` only (no schedule, never on pull requests) and guarded to
this repository. Job `stack` uses no secrets. Job `providers` makes the paid calls and uses the
GitHub Environment `integration`: **the repository owner must create that Environment, add
required reviewers, and store `OPENROUTER_API_KEY` as an Environment secret** (Settings →
Environments). Until then the job has no key, skips the provider step and spends nothing. The
key is exposed to that single step only; every generated secret is masked with `::add-mask::`.

## How the evaluation works

* **Dataset** (`data/eval/questions.jsonl`): each row has `answerable`, `gold_docs`, an `expect`
  string, its `origin` and a `split`. `origin = sovereign-rag` rows were hand-written for an
  earlier project (answerable and out-of-corpus questions); `origin = derived` rows were written
  for this repo by reading the same documents. Both are `split = dev`: the questions the system,
  its abstention gate and its thresholds were built and tuned on. `origin = heldout` rows
  (`split = test`, 10 answerable and 7 out-of-corpus) were written afterwards, after the
  thresholds were frozen, and were never used to choose anything; results are reported for both
  splits. A test checks that every gold id exists and that every `expect` string occurs verbatim
  in its gold document, so labels cannot silently rot.
* **Retrieval**: *doc hit@k / MRR* (a chunk of the gold document is in the top-k) and *evidence
  hit@k* (a top-k chunk contains the expected string). With 11 documents the doc-level metric
  saturates quickly; evidence hit@k discriminates better. It is defined for any chunker but is
  sensitive to chunk size: longer chunks contain the string more often, so it favours chunkers
  that produce longer chunks and is not a neutral comparison between them.
* **Faithfulness** is claim level: the answer is split into sentences, each must cite a retrieved
  chunk, and the cited passages must cover the claim's content words and every number in it.
  The offline scorer is lexical and deterministic. An optional **LLM judge** mode is available. It
  refuses to run if the judge is in the same model *family* (provider prefix) as any answering
  model, not only if the ids are equal, because judges favour text from their own family. The
  answerers are Anthropic + Mistral, so the default judge is `openai/gpt-6-luna` (a third family,
  priced in `pricing.py` from the public OpenRouter model list). A judge reply that is not
  `SUPPORTED`/`UNSUPPORTED` (empty, truncated) is counted in the judge's error counter and scored
  unsupported rather than silently trusted. The judge has not been run against the real API.
* **Abstention** is scored on the out-of-corpus questions: precision (of abstentions, how many
  were right), recall (of out-of-corpus questions, how many were abstained) and the false-abstain
  rate on answerable ones.
* **Cost and latency**: cost is the API-reported `usage.cost` when present, otherwise tokens ×
  the price table in `pricing.py` (source URL in the module docstring). Latency is wall-clock and
  therefore machine-dependent; it is excluded from drift checks.
* **Determinism check**: `results/*.json` hold config, git SHA, timestamp and per-question rows.
  CI re-runs the offline eval and compares everything except `meta` and latency, then re-renders
  this table and fails if it differs. That is a regression check for the offline doubles, not a
  claim that real-model runs can be reproduced.

## Results

<!-- RESULTS:START -->
#### Offline fixture results (agent, deterministic test doubles)

These come from `FakeHashEmbedder`, `LexicalFakeReranker` and the extractive `FakeChatModel`. They check that the pipeline, metrics and abstention logic work; they say **nothing** about the quality of real models. Faithfulness is high by construction because the fake model quotes the passages.

The `dev` column is the question set the pipeline, the abstention gate and the verification/scorer thresholds were built and tuned on, so it is optimistic. The `test` column holds questions written afterwards and never used to choose anything; it is small (a handful of questions per cell), so read it as a sanity check on the dev numbers, not as a benchmark.

Config: chunker `fixed` (33 chunks), mode `rrf+rerank`, top-k 4, embedder `fake-hash-256`, reranker `lexical-fake` (gate 0.5), models `fake/extractive`. Dataset: 74 questions (49 answerable, 25 out-of-corpus). Price note: synthetic price for `fake/extractive` (not real money)

| Metric | dev (n=57) | test (n=17) |
|---|---|---|
| Retrieval doc hit@1 / @3 / @5 | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / 100.0% |
| Retrieval doc MRR | 1.000 | 1.000 |
| Retrieval evidence hit@1 / @3 / @5 | 87.2% / 100.0% / 100.0% | 60.0% / 100.0% / 100.0% |
| Answerable questions answered | 92.3% | 90.0% |
| Expected string in answer | 66.7% | 77.8% |
| Gold document cited | 94.4% | 100.0% |
| Claim support (lexical-overlap>=0.8) | 61/61 = 100.0% | 23/23 = 100.0% |
| Abstention precision / recall (out-of-corpus) | 83.3% / 83.3% | 75.0% / 42.9% |
| False-abstain rate (answerable) | 7.7% | 10.0% |
| Cost per query (USD) | 0.000380 | 0.000478 |
| Latency p50 / p95 (ms, machine-dependent) | 7.5 / 13.8 | 8.2 / 9.8 |

_Run at commit `2445bf6`, 2026-12-17T20:11:56Z, Python 3.14.9._

#### Chunker comparison (offline fixture embedder)

Embedder `fake-hash-256`, reranker `lexical-fake`, 49 answerable questions. *Doc* = a chunk of the gold document is in the top-k; *Evidence* = a top-k chunk contains the expected answer string.

| Chunker | Chunks | Mean tokens | Retrieval | Doc hit@1 | @3 | @5 | Doc MRR | Evidence @1 | @3 | @5 |
|---|---|---|---|---|---|---|---|---|---|---|
| fixed | 33 | 101.2 | `bm25` | 98.0% | 100.0% | 100.0% | 0.990 | 73.5% | 100.0% | 100.0% |
| fixed | 33 | 101.2 | `dense` | 83.7% | 95.9% | 100.0% | 0.905 | 63.3% | 87.8% | 91.8% |
| fixed | 33 | 101.2 | `rrf` | 95.9% | 100.0% | 100.0% | 0.980 | 73.5% | 93.9% | 98.0% |
| fixed | 33 | 101.2 | `rrf+rerank` | 100.0% | 100.0% | 100.0% | 1.000 | 81.6% | 100.0% | 100.0% |
| semantic | 25 | 107.1 | `bm25` | 98.0% | 100.0% | 100.0% | 0.990 | 87.8% | 100.0% | 100.0% |
| semantic | 25 | 107.1 | `dense` | 81.6% | 98.0% | 100.0% | 0.900 | 63.3% | 89.8% | 91.8% |
| semantic | 25 | 107.1 | `rrf` | 95.9% | 100.0% | 100.0% | 0.980 | 81.6% | 100.0% | 100.0% |
| semantic | 25 | 107.1 | `rrf+rerank` | 100.0% | 100.0% | 100.0% | 1.000 | 93.9% | 100.0% | 100.0% |

_Run at commit `2445bf6`, 2026-12-17T20:11:58Z, Python 3.14.9._

#### Real providers and models

_Pending first integration run._ No real-model, real-provider or Langfuse numbers exist yet: they appear here only after `integration.yml` has produced `results/integration-*.json`.
<!-- RESULTS:END -->

## Design decisions and trade-offs

* **RRF instead of score blending.** BM25 scores and cosine similarities live on different scales;
  RRF fuses ranks only, so there is nothing to calibrate. It costs the ability to weight one
  retriever over the other and ignores how confident each was.
* **A reranker stage that doubles as the abstention gate.** The first stage is recall-oriented;
  the reranker orders the survivors, and its top score decides whether there is any evidence at
  all. The gate threshold is a per-reranker constant and must be recalibrated when the reranker
  changes.
* **Verify, then regenerate once, then abstain.** A failed citation/support check gets one retry
  with the failure reason in the prompt; after that the agent abstains instead of returning an
  unsupported answer.
* **Budget as a pre-call check.** Before each call the worst-case cost (prompt + max output
  tokens at the price table) must fit the remaining budget; otherwise that provider is skipped.
  Unknown models are priced pessimistically.
* **Own BM25** (`retrieval/bm25.py`) rather than a dependency: fewer moving parts and fully
  testable.
* **Chunking.** Chunks are prefixed with the document title at index time, because many BOE
  paragraphs ("Plazo de presentación…") carry no entity name. Observations from the committed
  *fixture* run (see the chunker table; they depend on the hash embedder and 11 documents and
  should not be extrapolated): doc-level hit is saturated for the lexical modes, so evidence-level
  hit@1 is the informative column; the semantic chunker produced fewer, longer chunks than the
  fixed window (which also favours it on the chunk-size-sensitive evidence metric); and
  dense-only retrieval with the hash embedder is the weakest mode, which is
  expected for a lexical-feature embedder and says nothing about `multilingual-e5-small`.
* **Langfuse v3 pinned.** The upstream compose now defaults to v4; this repo pins the v3 images and
  the `langfuse>=3,<4` SDK. Moving to v4 is a deliberate follow-up (see `specs/…/research.md`).

## Limitations

* **No real-model numbers exist yet.** The offline results use deterministic doubles: a hashed
  bag-of-words embedder, a lexical reranker and an extractive "LLM" that quotes passages. They
  validate the pipeline and the metrics, not model quality. Faithfulness is high by construction.
* **The real path has never been executed** (the development host has no Docker and no model
  downloads). `docker-compose.yml`, `pgvector_store.py`, the sentence-transformers/cross-encoder
  adapters, the OpenRouter transport, the LLM judge and the Langfuse client wiring are linted and
  unit-tested only through fakes; the first real execution will be `integration.yml`. Its health
  polling, the pinned MinIO digest and the Langfuse v3 API paths used by `check-langfuse` are
  untested assumptions until then. The real cross-encoder's abstention threshold is **not
  calibrated**.
* **Tiny corpus; the thresholds were tuned on the questions they are reported on.** 11 documents
  from one BOE issue. Three numbers were set while looking at the `dev` questions and have no
  held-out justification: the fixture reranker's abstention gate (moved from 0.6 to 0.5 after
  inspecting this dataset's score distribution), the agent's claim-verification threshold (0.6)
  and the lexical faithfulness scorer's threshold (0.8). The `dev` abstention numbers are
  therefore optimistic. The `test` split was written afterwards to check exactly that, and it
  does: abstention recall drops from 83.3% (dev) to 42.9% (test; 3 of 7 out-of-corpus questions
  refused, the near-miss ones such as another town or a different fact of a known document are
  answered). The thresholds were deliberately **not** re-tuned on it. With 17 questions the test
  split is a sanity check, not a benchmark; the author also wrote both splits, from the same 11
  documents. Per-question rows in `results/` list every wrong abstention and answer.
* **The derived and held-out questions favour lexical retrieval.** Their `expect` strings are
  literal spans of the source text (checked by a test), and the questions reuse the document's
  own wording, so BM25 and the lexical reranker/fake model are structurally advantaged over dense
  or paraphrase-heavy retrieval. Treat the chunker/mode comparison as a statement about this
  dataset and these doubles, not about retrieval methods in general.
* **Lexical faithfulness is a proxy.** It catches uncited claims and invented numbers, not
  paraphrased contradictions. The LLM-judge mode addresses that but is itself unvalidated here
  (no agreement check against human labels), and the default judge is a reasoning-capable model
  whose tiny `max_tokens` budget may truncate verdicts: those show up as judge errors.
* **Answers are extractive in offline mode**, so "expected string in answer" under-reports what a
  generative model would do.
* Not legal advice; the BOE texts are used as test data only.

## Data attribution

Corpus: **Fuente: Agencia Estatal Boletín Oficial del Estado** (<https://www.boe.es>), unmodified
XML, reused under the BOE reuse conditions. See [`NOTICE`](NOTICE) and [`DATA.md`](DATA.md) for
provenance and the origin of each question. Reference-question set and corpus selection come from
the Apache-2.0 project `jorgitobg/sovereign-rag`.

## Development

Specification, plan and tasks live in [`specs/001-rag-agent-evals/`](specs/001-rag-agent-evals/) and
the constitution in [`.specify/memory/constitution.md`](.specify/memory/constitution.md). See
[CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

Apache-2.0 — see [LICENSE](LICENSE). Copyright 2026 jorgitobg. BOE texts keep their own reuse
conditions (see [DATA.md](DATA.md)).
