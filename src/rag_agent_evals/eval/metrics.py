"""Metric primitives (pure functions)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rag_agent_evals.text import normalize_ws


def doc_hit_at_k(ranked_doc_ids: Sequence[str], gold: Sequence[str], k: int) -> bool:
    return any(d in set(gold) for d in ranked_doc_ids[:k])


def reciprocal_rank(ranked_doc_ids: Sequence[str], gold: Sequence[str]) -> float:
    for i, d in enumerate(ranked_doc_ids, start=1):
        if d in set(gold):
            return 1.0 / i
    return 0.0


def evidence_hit_at_k(ranked_texts: Sequence[str], expect: str, k: int) -> bool:
    """True when one of the top-k chunks contains the expected answer string."""
    needle = normalize_ws(expect)
    return bool(needle) and any(needle in normalize_ws(t) for t in ranked_texts[:k])


def percentile(values: Sequence[float], p: float) -> float:
    return float(np.percentile(values, p)) if values else 0.0


def rate(num: int | float, den: int | float) -> float | None:
    return round(num / den, 4) if den else None


def abstention_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Positive class = "abstained". Precision: of abstentions, how many were out-of-corpus.
    Recall: of out-of-corpus questions, how many were abstained. Also the false-abstain rate."""
    tp = sum(1 for r in rows if r["abstained"] and not r["answerable"])
    fp = sum(1 for r in rows if r["abstained"] and r["answerable"])
    fn = sum(1 for r in rows if not r["abstained"] and not r["answerable"])
    n_answerable = sum(1 for r in rows if r["answerable"])
    return {
        "precision": rate(tp, tp + fp),
        "recall": rate(tp, tp + fn),
        "false_abstain_rate": rate(fp, n_answerable),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }
