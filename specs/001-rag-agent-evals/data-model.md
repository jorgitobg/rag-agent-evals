# Data model

- **Document**: `id`, `title`, `department`, `published`, `url`, `paragraphs: tuple[str, ...]`.
- **Chunk**: `id` (`<doc>#<n>`), `doc_id`, `text`, `title`.
- **ScoredChunk**: `chunk`, `score`, `source` (`bm25|dense|rrf|rerank`).
- **Question**: `id`, `question`, `answerable`, `gold_docs`, `expect`, `origin`.
- **AgentState** (TypedDict): `question`, `plan`, `retrieved`, `answer`, `citations`, `attempts`,
  `errors`, `cost_usd`, `budget_usd`, `abstained`, plus `abstain_reason`, `trace_id`.
- **ChatResult**: `text`, `model`, `prompt_tokens`, `completion_tokens`, `cost_usd | None`.
- **Results JSON**: `meta{git_sha,dirty,timestamp,python,version}`, `config{...}`,
  `metrics{retrieval,faithfulness,abstention,cost,latency_ms}`, `per_question[]`.
