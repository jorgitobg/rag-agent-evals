import dataclasses
from pathlib import Path

import pytest

from rag_agent_evals.config import DEFAULT_JUDGE, DEFAULT_PRIMARY, DEFAULT_SECOND
from rag_agent_evals.corpus import Document
from rag_agent_evals.cost import RunBudget, RunBudgetExceeded
from rag_agent_evals.eval.dataset import Question, load_questions, validate_questions
from rag_agent_evals.eval.faithfulness import LexicalScorer, LLMJudgeScorer
from rag_agent_evals.eval.metrics import (
    abstention_stats,
    doc_hit_at_k,
    evidence_hit_at_k,
    percentile,
    rate,
    reciprocal_rank,
)
from rag_agent_evals.pricing import UNKNOWN_MODEL_PRICE, price_for
from rag_agent_evals.providers.base import ProviderError, model_family
from rag_agent_evals.providers.fake import FakeChatModel, ScriptedChatModel

PASSAGES = {"D#0": "Torrox convoca 8 plazas de Subalterno por concurso-oposición."}


def test_dataset_is_large_enough_and_valid(root: Path, corpus: list[Document]) -> None:
    qs = load_questions(root / "data" / "eval" / "questions.jsonl")
    assert len(qs) >= 40
    base = [q for q in qs if q.origin == "sovereign-rag"]
    assert len(base) == 40
    assert sum(q.answerable for q in base) == 26 and sum(not q.answerable for q in base) == 14
    assert any(q.origin == "derived" for q in qs)
    # every gold id exists and every expected string really occurs in its gold document
    assert validate_questions(qs, corpus) == []


def test_validate_detects_problems(corpus: list[Document]) -> None:
    good = Question("q1", "?", True, ("BOE-A-2026-23041",), "8 plazas", "x")
    bad = [
        dataclasses.replace(good, id="q1"),
        dataclasses.replace(good, gold_docs=("BOE-NOPE",)),
        dataclasses.replace(good, id="q3", expect="texto que no existe"),
        dataclasses.replace(good, id="q4", gold_docs=()),
        dataclasses.replace(good, id="q5", answerable=False),
        dataclasses.replace(good, id="q6", split="validation"),
    ]
    problems = validate_questions(bad, corpus)
    assert any("duplicate" in p for p in problems)
    assert any("unknown gold doc" in p for p in problems)
    assert any("not found" in p for p in problems)
    assert any("answerable without gold" in p for p in problems)
    assert any("unanswerable question must have no" in p for p in problems)
    assert any("split 'validation'" in p for p in problems)


def test_retrieval_metrics_primitives() -> None:
    ranked = ["a", "b", "c"]
    assert doc_hit_at_k(ranked, ["b"], 1) is False and doc_hit_at_k(ranked, ["b"], 2) is True
    assert reciprocal_rank(ranked, ["c"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, ["z"]) == 0.0
    assert evidence_hit_at_k(["Ocho PLAZAS", "x"], "ocho plazas", 1)
    assert not evidence_hit_at_k(["x"], "", 1)


def test_percentile_rate_abstention() -> None:
    assert percentile([1, 2, 3, 4, 5], 50) == 3 and percentile([], 95) == 0.0
    assert rate(1, 3) == 0.3333 and rate(1, 0) is None
    rows = [
        {"abstained": True, "answerable": False},
        {"abstained": True, "answerable": True},
        {"abstained": False, "answerable": False},
        {"abstained": False, "answerable": True},
    ]
    s = abstention_stats(rows)
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1)
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["false_abstain_rate"] == 0.5


def test_lexical_scorer_counts_supported_claims() -> None:
    sc = LexicalScorer()
    assert sc.score("Torrox convoca 8 plazas de Subalterno [D#0].", PASSAGES) == (1, 1)
    assert sc.score("Torrox convoca 9 plazas [D#0]. Sin cita.", PASSAGES) == (0, 2)
    assert sc.score("", PASSAGES) == (0, 0)


def test_llm_judge_must_differ_from_answerer() -> None:
    with pytest.raises(ValueError, match="different family"):
        LLMJudgeScorer(FakeChatModel("a/model"), ["a/model", "b/other"])


def test_llm_judge_guard_compares_family_not_only_exact_id() -> None:
    # same provider family, different model id: still self-preference bias
    with pytest.raises(ValueError, match="different family"):
        LLMJudgeScorer(FakeChatModel("anthropic/claude-haiku-5.5"), ["anthropic/claude-sonnet-5.5"])
    with pytest.raises(ValueError, match="different family"):
        LLMJudgeScorer(
            FakeChatModel("Mistralai/other"), ["anthropic/claude-sonnet-5.5", "mistralai/medium"]
        )
    # a third family is accepted
    LLMJudgeScorer(FakeChatModel("openai/gpt-6-luna"), ["anthropic/x", "mistralai/y"])


def test_model_family() -> None:
    assert model_family("anthropic/claude-sonnet-5.5") == "anthropic"
    assert model_family(" OpenAI/GPT-6-luna:batch ") == "openai"
    assert model_family("standalone") == "standalone"


def test_default_models_are_three_distinct_families() -> None:
    fams = {model_family(m) for m in (DEFAULT_PRIMARY, DEFAULT_SECOND, DEFAULT_JUDGE)}
    assert len(fams) == 3
    LLMJudgeScorer(FakeChatModel(DEFAULT_JUDGE), [DEFAULT_PRIMARY, DEFAULT_SECOND])
    assert price_for(DEFAULT_JUDGE) != UNKNOWN_MODEL_PRICE  # priced, not pessimistic fallback


def test_llm_judge_counts_unparseable_verdicts_as_errors() -> None:
    judge = ScriptedChatModel(["", "I think so", "SUPPORTED."], "judge/m")
    sc = LLMJudgeScorer(judge, ["answerer/m"])
    assert sc.score("Uno [D#0]. Dos [D#0]. Tres [D#0].", PASSAGES) == (1, 3)
    assert sc.errors == 2


def test_llm_judge_is_bound_by_the_run_budget() -> None:
    judge = ScriptedChatModel(["SUPPORTED"], "judge/m")  # unknown model -> pessimistic price
    budget = RunBudget(1e-9)
    sc = LLMJudgeScorer(judge, ["answerer/m"], budget)
    with pytest.raises(RunBudgetExceeded, match="LLM-judge"):
        sc.score("Uno [D#0].", PASSAGES)
    assert judge.calls == 0  # refused before spending anything
    budget = RunBudget(10.0)
    sc = LLMJudgeScorer(ScriptedChatModel(["SUPPORTED"], "judge/m"), ["answerer/m"], budget)
    assert sc.score("Uno [D#0].", PASSAGES) == (1, 1)
    assert budget.spent_usd == pytest.approx(sc.cost_usd) and sc.cost_usd > 0


def test_llm_judge_scores_and_tracks_cost_and_errors() -> None:
    judge = ScriptedChatModel(["SUPPORTED", "UNSUPPORTED", ProviderError("down")], "judge/m")
    sc = LLMJudgeScorer(judge, ["answerer/m"])
    answer = "Uno [D#0]. Dos [D#0]. Tres [D#0]."
    assert sc.score(answer, PASSAGES) == (1, 3)
    assert sc.errors == 1 and sc.cost_usd > 0 and sc.label == "llm-judge:judge/m"
