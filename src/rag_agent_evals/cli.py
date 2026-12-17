"""Command line interface: ``rag-agent-evals``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rag_agent_evals.agent.graph import AgentConfig, RagAgent
from rag_agent_evals.config import Settings
from rag_agent_evals.corpus import Document, load_corpus
from rag_agent_evals.cost import RunBudget, RunBudgetExceeded
from rag_agent_evals.eval import report
from rag_agent_evals.eval.dataset import Question, load_questions, validate_questions
from rag_agent_evals.eval.faithfulness import FaithfulnessScorer, LexicalScorer, LLMJudgeScorer
from rag_agent_evals.eval.runner import (
    compare_chunkers,
    deterministic_view,
    run_eval,
    write_json,
)
from rag_agent_evals.observability import make_tracer, send_feedback
from rag_agent_evals.pipeline import CHUNKERS, Components, build_retriever, offline_components
from rag_agent_evals.providers.base import ChatModel
from rag_agent_evals.providers.fake import FakeChatModel
from rag_agent_evals.retrieval.hybrid import MODES

FAKE_JUDGE_ID = "fake-judge/extractive"


def _data_dir(args: argparse.Namespace) -> Path:
    return Path(args.data_dir or os.environ.get("RAG_DATA_DIR", "data"))


def _load(args: argparse.Namespace) -> tuple[list[Document], list[Question], str]:
    d = _data_dir(args)
    corpus = load_corpus(d / "boe")
    qpath = d / "eval" / "questions.jsonl"
    questions = load_questions(qpath)
    problems = validate_questions(questions, corpus)
    if problems:
        raise SystemExit("invalid dataset:\n  " + "\n  ".join(problems))
    return corpus, questions, qpath.as_posix()


def _components(args: argparse.Namespace, settings: Settings) -> Components:
    if getattr(args, "real", False):  # pragma: no cover - integration only
        from rag_agent_evals.pipeline import real_components

        return real_components(settings)
    return offline_components()


def _openrouter(model_id: str, settings: Settings) -> ChatModel:  # pragma: no cover - network
    from rag_agent_evals.providers.openrouter import OpenRouterChatModel

    if not settings.openrouter_api_key:
        raise SystemExit("OPENROUTER_API_KEY is not set; use --provider fake for offline runs")
    return OpenRouterChatModel(model_id, settings.openrouter_api_key, settings.openrouter_base_url)


def _chain(args: argparse.Namespace, settings: Settings) -> list[ChatModel]:
    if args.provider == "fake":
        return [FakeChatModel()]
    ids = args.models.split(",") if args.models else [settings.primary_model, settings.second_model]
    return [_openrouter(m, settings) for m in ids]  # pragma: no cover - network


def _scorer(
    args: argparse.Namespace,
    settings: Settings,
    chain: list[ChatModel],
    run_budget: RunBudget | None = None,
) -> FaithfulnessScorer:
    if args.faithfulness == "lexical":
        return LexicalScorer()
    judge = (
        FakeChatModel(FAKE_JUDGE_ID)  # own family: the offline judge guard still applies
        if args.provider == "fake"
        else _openrouter(settings.judge_model, settings)
    )  # pragma: no cover - network
    return LLMJudgeScorer(judge, [m.model_id for m in chain], run_budget)


def _agent(
    args: argparse.Namespace, settings: Settings, corpus: list[Document]
) -> tuple[RagAgent, Components, int]:
    comps = _components(args, settings)
    retriever, _chunker, chunks = build_retriever(corpus, args.chunker, comps)
    cfg = AgentConfig(
        mode=args.mode, top_k=args.top_k, budget_usd=args.budget or settings.budget_usd
    )
    agent = RagAgent(
        retriever,
        _chain(args, settings),
        tracer=make_tracer(),
        config=cfg,
        chunker_name=args.chunker,
    )
    return agent, comps, len(chunks)


def cmd_ask(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    corpus, _q, _p = _load(args)
    agent, _c, _n = _agent(args, settings, corpus)
    state = agent.run(args.question)
    out: dict[str, Any] = {
        k: state[k]
        for k in (
            "answer",
            "citations",
            "abstained",
            "abstain_reason",
            "cost_usd",
            "attempts",
            "model_used",
            "errors",
            "trace_id",
        )
    }
    if args.json:
        print(json.dumps(out, ensure_ascii=False))
    else:
        label = f"ABSTAINED ({out['abstain_reason']})" if out["abstained"] else "ANSWER"
        print(f"{label}: {out['answer']}")
        print(f"citations: {', '.join(out['citations']) or '-'}  cost_usd: {out['cost_usd']:.6f}")
        if out["trace_id"]:
            print(f"trace_id: {out['trace_id']}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    corpus, questions, qpath = _load(args)
    agent, comps, n_chunks = _agent(args, settings, corpus)
    run_budget = RunBudget(settings.run_budget_usd)
    try:
        scorer = _scorer(args, settings, agent.chain, run_budget)
    except ValueError as exc:  # judge in the same family as an answerer
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    fake = args.provider == "fake"
    note = (
        "synthetic price for `fake/extractive` (not real money)"
        if fake
        else "API-reported `usage.cost` when present, else price table (see `pricing.py`)"
    )
    try:
        result = run_eval(
            agent=agent,
            corpus=corpus,
            questions=questions,
            comps=comps,
            scorer=scorer,
            chunker_name=args.chunker,
            n_chunks=n_chunks,
            dataset_path=qpath,
            price_note=note,
            run_budget=run_budget,
        )
    except RunBudgetExceeded as exc:
        print(f"RUN BUDGET EXCEEDED, no results written: {exc}", file=sys.stderr)
        return 3
    if args.check:
        committed = json.loads(Path(args.check).read_text(encoding="utf-8"))
        if deterministic_view(committed) != deterministic_view(result):
            print(f"DRIFT: deterministic results differ from {args.check}", file=sys.stderr)
            return 1
        print(f"OK: deterministic results match {args.check}")
        return 0
    if args.out:
        write_json(args.out, result)
    m = result["metrics"]
    print(
        json.dumps(
            {
                "all": {
                    k: m[k] for k in ("retrieval", "answers", "faithfulness", "abstention", "cost")
                },
                "judge_cost_usd": m["judge_cost_usd"],
                "run_spent_usd": round(run_budget.spent_usd, 8),
                "by_split": {
                    name: {k: v[k] for k in ("n", "answers", "abstention")}
                    for name, v in result["metrics_by_split"].items()
                },
            },
            indent=2,
        )
    )
    return 0


def cmd_compare_chunkers(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    corpus, questions, _p = _load(args)
    result = compare_chunkers(corpus, questions, _components(args, settings))
    if args.check:
        committed = json.loads(Path(args.check).read_text(encoding="utf-8"))
        if deterministic_view(committed) != deterministic_view(result):
            print(f"DRIFT: deterministic results differ from {args.check}", file=sys.stderr)
            return 1
        print(f"OK: deterministic results match {args.check}")
        return 0
    if args.out:
        write_json(args.out, result)
    print(json.dumps({k: v["modes"] for k, v in result["chunkers"].items()}, indent=2))
    return 0


def cmd_render_readme(args: argparse.Namespace) -> int:
    ok, diff = report.sync_readme(args.readme, args.results_dir, check=args.check)
    if args.check:
        if not ok:
            print("README results table drifted from results/*.json:\n" + diff, file=sys.stderr)
            return 1
        print("OK: README results table matches results/*.json")
        return 0
    print("README already up to date" if ok else "README results table updated")
    return 0


def cmd_feedback(args: argparse.Namespace) -> int:  # pragma: no cover - needs Langfuse
    send_feedback(args.trace_id, args.score, args.comment)
    print(f"sent user_feedback={args.score} for trace {args.trace_id}")
    return 0


def cmd_check_langfuse(args: argparse.Namespace) -> int:  # pragma: no cover - needs Langfuse
    from rag_agent_evals.langfuse_check import check_langfuse

    env = os.environ
    try:
        out = check_langfuse(
            env["LANGFUSE_HOST"],
            env["LANGFUSE_PUBLIC_KEY"],
            env["LANGFUSE_SECRET_KEY"],
            args.trace_id,
            expected_score=float(args.expected_score),
        )
    except AssertionError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(out))
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:  # pragma: no cover - needs Postgres
    settings = Settings.from_env()
    if not settings.database_url:
        raise SystemExit("RAG_DATABASE_URL is not set")
    corpus, _q, _p = _load(args)
    comps = _components(args, settings)
    for name in CHUNKERS:
        retriever, _c, chunks = build_retriever(corpus, name, comps)
        print(f"ingested {len(chunks)} chunks for chunker={name} ({len(retriever.store)} rows)")
    return 0


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--data-dir", default=None, help="directory with boe/ and eval/ (default: ./data)"
    )
    p.add_argument(
        "--real", action="store_true", help="real embedder/reranker/pgvector (needs [real])"
    )


def _agent_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--provider", choices=["fake", "openrouter"], default="fake")
    p.add_argument(
        "--models", default=None, help="comma-separated OpenRouter ids (primary,fallback)"
    )
    p.add_argument("--chunker", choices=CHUNKERS, default="fixed")
    p.add_argument("--mode", choices=MODES, default="rrf+rerank")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--budget", type=float, default=None, help="USD budget per question")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rag-agent-evals", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="answer one question with citations or abstain")
    a.add_argument("question")
    a.add_argument("--json", action="store_true")
    _common(a)
    _agent_opts(a)
    a.set_defaults(func=cmd_ask)

    e = sub.add_parser("eval", help="run the evaluation set")
    e.add_argument("--out", default=None, help="write results JSON here")
    e.add_argument("--check", default=None, help="compare deterministic metrics with this JSON")
    e.add_argument("--faithfulness", choices=["lexical", "llm-judge"], default="lexical")
    _common(e)
    _agent_opts(e)
    e.set_defaults(func=cmd_eval)

    c = sub.add_parser("compare-chunkers", help="retrieval metrics per chunker and retrieval mode")
    c.add_argument("--out", default=None)
    c.add_argument("--check", default=None)
    _common(c)
    c.set_defaults(func=cmd_compare_chunkers)

    r = sub.add_parser("render-readme", help="render the results table into README.md")
    r.add_argument("--readme", default="README.md")
    r.add_argument("--results-dir", default="results")
    r.add_argument("--check", action="store_true", help="exit 1 if README differs from results")
    r.set_defaults(func=cmd_render_readme)

    f = sub.add_parser("feedback", help="send a user_feedback score to Langfuse")
    f.add_argument("--trace-id", required=True)
    f.add_argument("--score", type=int, choices=[0, 1], required=True)
    f.add_argument("--comment", default=None)
    f.set_defaults(func=cmd_feedback)

    k = sub.add_parser(
        "check-langfuse", help="assert this trace and its feedback score reached Langfuse"
    )
    k.add_argument("--trace-id", required=True)
    k.add_argument(
        "--expected-score", type=int, choices=[0, 1], default=1, help="user_feedback value sent"
    )
    k.set_defaults(func=cmd_check_langfuse)

    i = sub.add_parser("ingest", help="chunk, embed and store the corpus in pgvector")
    _common(i)
    i.add_argument("--chunker", default="fixed")
    i.set_defaults(func=cmd_ingest)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
