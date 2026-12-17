# Research notes (verified 2026-12-17)

- **spec-kit CLI**: installed from `github/spec-kit` (`specify` 1.5.2.dev0). `specify init --here --force
  --non-interactive --integration claude` scaffolds `.specify/` and `.claude/skills/`; there is no
  `--no-git` flag in this version, and the generated slash-skills are executed by a coding agent.
  Constitution, spec, plan and tasks in this repo follow the generated templates.
- **Langfuse**: the upstream self-host compose now defaults to major version 4. The task asks for the
  v3 stack and SDK, so the compose pins `langfuse/langfuse` and `langfuse/langfuse-worker` to
  `3.227.1` (tags verified on Docker Hub) and the Python SDK is constrained to `langfuse>=3,<4`
  (3.15.0 resolved). Moving to v4 is a deliberate follow-up. The LangChain `CallbackHandler`
  requires the `langchain` package in addition to `langchain-core`.
- **OpenRouter model ids and prices** were read from the public model list
  (`https://openrouter.ai/api/v1/models`, no API key needed). Defaults: answerer
  `anthropic/claude-sonnet-5.5`, second provider `mistralai/mistral-medium-3-5`, judge
  `openai/gpt-6-luna` (a third family, to avoid self-preference bias; $0.1/$0.5 per MTok, read
  2026-12-17). Prices in `src/rag_agent_evals/pricing.py` are copies of that list
  and are only a fallback: costs use the API `usage.cost` field when present.
- **MinIO image**: Chainguard publishes only a rolling `latest`, so the compose pins the multi-arch
  index digest (`sha256:2ef0154c...fae5`, resolved from `cgr.dev` on 2026-12-17). Langfuse web and
  worker define no healthcheck upstream (v3.227.1 compose), so none is invented here.
- **pgvector image**: `pgvector/pgvector:0.8.7-pg17` (tag verified).
- **Python**: 3.14 on the dev host; package requires >=3.12 (CI matrix 3.12 and 3.14).
