# Security policy

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting ("Security" tab -> "Report a vulnerability")
rather than a public issue. Expect an acknowledgement within a few days; this is a personal
portfolio project maintained on a best-effort basis.

## Scope and handling of secrets

* The repository contains no credentials. `.env.example` has placeholders only; `.env` is git-ignored.
* Provider keys (`OPENROUTER_API_KEY`) and Langfuse keys are read from environment variables only
  and are excluded from `repr()` of settings and clients.
* `integration.yml` generates throwaway secrets per run, never runs on pull requests, and is
  guarded to the main repository. Workflow permissions are `contents: read`; actions are pinned by SHA.
* The Docker Compose file binds every published port to `127.0.0.1` and refuses to start without
  secrets set (`${VAR:?}`); there are no default passwords.
* The full git history is scanned with `gitleaks` on every push and pull request (`secrets-scan`
  job in `ci.yml`, pinned and checksum-verified binary).
