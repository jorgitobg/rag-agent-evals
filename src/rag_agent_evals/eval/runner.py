"""Evaluation runner: retrieval metrics, chunker comparison, agent eval, results JSON."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_agent_evals import __version__
from rag_agent_evals.agent.graph import RagAgent
from rag_agent_evals.corpus import Document
from rag_agent_evals.cost import RunBudget, RunBudgetExceeded
from rag_agent_evals.eval.dataset import SPLITS, Question
from rag_agent_evals.eval.faithfulness import FaithfulnessScorer
from rag_agent_evals.eval.metrics import (
    abstention_stats,
    doc_hit_at_k,
    evidence_hit_at_k,
    percentile,
    rate,
    reciprocal_rank,
)
from rag_agent_evals.pipeline import CHUNKERS, Components, build_retriever
from rag_agent_evals.retrieval.hybrid import MODES, HybridRetriever, Mode
from rag_agent_evals.support import parse_citations
from rag_agent_evals.text import count_tokens, normalize_ws

KS = (1, 3, 5)


def git_info(repo: Path | None = None) -> dict[str, Any]:
    cwd = str(repo) if repo else None

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()

    try:
        return {"git_sha": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"git_sha": os.environ.get("GITHUB_SHA", "unknown"), "dirty": None}


def meta() -> dict[str, Any]:
    return {
        **git_info(),
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": platform.python_version(),
        "package_version": __version__,
    }


def retrieval_metrics(
    retriever: HybridRetriever, questions: Sequence[Question], mode: Mode
) -> dict[str, Any]:
    """Doc-level hit@k / MRR and evidence-level hit@k over the answerable questions."""
    qs = [q for q in questions if q.answerable]
    doc_hits = {k: 0 for k in KS}
    ev_hits = {k: 0 for k in KS}
    rr = 0.0
    for q in qs:
        hits = retriever.search(q.question, max(KS), mode)
        docs = [h.chunk.doc_id for h in hits]
        texts = [h.chunk.index_text for h in hits]
        rr += reciprocal_rank(docs, q.gold_docs)
        for k in KS:
            doc_hits[k] += doc_hit_at_k(docs, q.gold_docs, k)
            ev_hits[k] += evidence_hit_at_k(texts, q.expect, k)
    n = len(qs)
    out: dict[str, Any] = {"n_questions": n}
    for k in KS:
        out[f"doc_hit@{k}"] = rate(doc_hits[k], n)
    out["doc_mrr"] = round(rr / n, 4) if n else None
    for k in KS:
        out[f"evidence_hit@{k}"] = rate(ev_hits[k], n)
    return out


def compare_chunkers(
    corpus: Sequence[Document], questions: Sequence[Question], comps: Components
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in CHUNKERS:
        retriever, chunker, chunks = build_retriever(corpus, name, comps)
        sizes = [count_tokens(c.text) for c in chunks]
        result[name] = {
            "params": chunker.describe(),
            "n_chunks": len(chunks),
            "mean_tokens": round(sum(sizes) / len(sizes), 1),
            "modes": {m: retrieval_metrics(retriever, questions, m) for m in MODES},
        }
    return {
        "meta": meta(),
        "config": {
            "kind": comps.kind,
            "embedder": comps.embedder.name,
            "reranker": retriever.reranker.name,
            "n_docs": len(corpus),
            "n_questions_answerable": sum(q.answerable for q in questions),
        },
        "chunkers": result,
    }


def evaluate_agent(
    agent: RagAgent,
    questions: Sequence[Question],
    scorer: FaithfulnessScorer,
    clock: Callable[[], float] = time.perf_counter,
    run_budget: RunBudget | None = None,
) -> list[dict[str, Any]]:
    """Run every question. ``run_budget`` caps the whole run: each question gets at most what is
    left of it, and the run aborts with ``RunBudgetExceeded`` instead of overspending."""
    rows: list[dict[str, Any]] = []
    for q in questions:
        per_query = agent.config.budget_usd
        if run_budget is not None:
            if run_budget.remaining_usd <= 0:
                raise RunBudgetExceeded(
                    f"run budget ${run_budget.limit_usd:.2f} is used up before question {q.id}"
                )
            per_query = min(per_query, run_budget.remaining_usd)
        t0 = clock()
        state = agent.run(q.question, budget_usd=per_query)
        latency_ms = (clock() - t0) * 1000
        if run_budget is not None:
            run_budget.charge(state["cost_usd"])
            if state["abstain_reason"] == "budget_exceeded" and per_query < agent.config.budget_usd:
                # the *run* cap, not the per-question cap, starved this question: recording it as
                # an abstention would silently corrupt the metrics, so stop instead
                raise RunBudgetExceeded(
                    f"run budget ${run_budget.limit_usd:.2f} exhausted at question {q.id} "
                    f"(spent ${run_budget.spent_usd:.6f})"
                )
        abstained = state["abstained"]
        passages = {p["id"]: p["text"] for p in state["retrieved"]}
        supported = total = 0
        if not abstained:
            supported, total = scorer.score(state["answer"], passages)
        cited_docs = {c.split("#")[0] for c in parse_citations(state["answer"])}
        rows.append(
            {
                "id": q.id,
                "split": q.split,
                "answerable": q.answerable,
                "abstained": abstained,
                "abstain_reason": state["abstain_reason"],
                "answer": state["answer"],
                "citations": state["citations"],
                "cited_gold_doc": (
                    bool(cited_docs & set(q.gold_docs)) if q.answerable and not abstained else None
                ),
                "expect_in_answer": (
                    normalize_ws(q.expect) in normalize_ws(state["answer"])
                    if q.answerable and not abstained and q.expect
                    else None
                ),
                "claims_supported": supported,
                "claims_total": total,
                "attempts": state["attempts"],
                "n_errors": len(state["errors"]),
                "cost_usd": round(state["cost_usd"], 8),
                "latency_ms": round(latency_ms, 3),
            }
        )
    return rows


def aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    answered = [r for r in rows if r["answerable"] and not r["abstained"]]
    claims = sum(r["claims_total"] for r in rows)
    supported = sum(r["claims_supported"] for r in rows)
    costs = [r["cost_usd"] for r in rows]
    lat = [r["latency_ms"] for r in rows]
    n_answerable = sum(r["answerable"] for r in rows)
    return {
        "answers": {
            "answered_rate_on_answerable": rate(len(answered), n_answerable),
            "expect_in_answer_rate": rate(
                sum(bool(r["expect_in_answer"]) for r in answered),
                sum(r["expect_in_answer"] is not None for r in answered),
            ),
            "cited_gold_doc_rate": rate(
                sum(bool(r["cited_gold_doc"]) for r in answered), len(answered)
            ),
        },
        "faithfulness": {
            "claims": claims,
            "supported": supported,
            "claim_support_rate": rate(supported, claims),
        },
        "abstention": abstention_stats(rows),
        "cost": {
            "total_usd": round(sum(costs), 8),
            "mean_usd_per_query": round(sum(costs) / len(costs), 8) if costs else 0.0,
        },
        "latency_ms": {"p50": round(percentile(lat, 50), 3), "p95": round(percentile(lat, 95), 3)},
    }


def run_eval(
    *,
    agent: RagAgent,
    corpus: Sequence[Document],
    questions: Sequence[Question],
    comps: Components,
    scorer: FaithfulnessScorer,
    chunker_name: str,
    n_chunks: int,
    dataset_path: str,
    price_note: str,
    run_budget: RunBudget | None = None,
) -> dict[str, Any]:
    rows = evaluate_agent(agent, questions, scorer, run_budget=run_budget)
    cfg = agent.config
    judge_usd = round(float(getattr(scorer, "cost_usd", 0.0)), 8)
    by_split = {
        name: {
            "n": len(qs),
            "retrieval": retrieval_metrics(agent.retriever, qs, cfg.mode),
            **aggregate([r for r in rows if r["split"] == name]),
        }
        for name in SPLITS
        if (qs := [q for q in questions if q.split == name])
    }
    return {
        "meta": meta(),
        "config": {
            "kind": comps.kind,
            "chunker": chunker_name,
            "n_docs": len(corpus),
            "n_chunks": n_chunks,
            "embedder": comps.embedder.name,
            "reranker": agent.retriever.reranker.name,
            "min_relevance": agent.retriever.reranker.min_relevance,
            "retrieval_mode": cfg.mode,
            "top_k": cfg.top_k,
            "models": [m.model_id for m in agent.chain],
            "faithfulness_scorer": scorer.label,
            "support_threshold_verifier": cfg.support_threshold,
            "budget_usd_per_query": cfg.budget_usd,
            "price_note": price_note,
            "dataset": {
                "path": dataset_path,
                "n": len(questions),
                "answerable": sum(q.answerable for q in questions),
                "unanswerable": sum(not q.answerable for q in questions),
                "splits": {name: m["n"] for name, m in by_split.items()},
            },
            "run_budget_usd": run_budget.limit_usd if run_budget else None,
        },
        "metrics": {
            "retrieval": retrieval_metrics(agent.retriever, questions, cfg.mode),
            **aggregate(rows),
            "judge_cost_usd": judge_usd,
        },
        "metrics_by_split": by_split,
        "per_question": rows,
    }


def deterministic_view(result: Any) -> Any:
    """Drop everything machine- or time-dependent (meta, latency) before comparing runs."""
    if isinstance(result, dict):
        return {
            k: deterministic_view(v) for k, v in result.items() if k not in ("meta", "latency_ms")
        }
    if isinstance(result, list):
        return [deterministic_view(v) for v in result]
    return result


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8"
    )
