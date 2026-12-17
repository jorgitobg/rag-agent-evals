import pytest

from rag_agent_evals.config import DEFAULT_PRIMARY, Settings
from rag_agent_evals.cost import (
    BudgetGuard,
    RunBudget,
    RunBudgetExceeded,
    estimate_call_cost,
    estimate_tokens,
)
from rag_agent_evals.pricing import UNKNOWN_MODEL_PRICE, Price, price_for


def test_price_cost() -> None:
    assert Price(2.0, 10.0).cost(1_000_000, 100_000) == pytest.approx(3.0)


def test_unknown_model_is_pessimistic() -> None:
    assert price_for("nobody/unknown") == UNKNOWN_MODEL_PRICE
    assert price_for("anthropic/claude-sonnet-5.5").input_per_mtok == 2.0


def test_estimate_tokens_and_call_cost() -> None:
    assert estimate_tokens("abcd" * 10) == 10
    assert estimate_tokens("") == 1
    assert estimate_call_cost("fake/extractive", "x" * 4000, 500) == pytest.approx(
        (1000 * 0.5 + 500 * 1.5) / 1e6
    )


def test_budget_guard() -> None:
    g = BudgetGuard(0.01)
    assert g.allows(0.0, 0.01)
    assert not g.allows(0.009, 0.0011)


def test_settings_from_env_defaults_and_overrides() -> None:
    s = Settings.from_env({})
    assert s.primary_model == DEFAULT_PRIMARY and s.openrouter_api_key is None
    s2 = Settings.from_env(
        {"RAG_SECOND_MODEL": "x/y", "OPENROUTER_API_KEY": "sk-test", "RAG_BUDGET_USD": "0.5"}
    )
    assert s2.second_model == "x/y" and s2.budget_usd == 0.5
    assert "sk-test" not in repr(s2)


def test_run_budget_require_charge_and_remaining() -> None:
    b = RunBudget(1.0)
    b.require(0.4, "a")
    b.charge(0.4)
    b.require(0.6, "b")  # exactly what is left is allowed
    assert b.remaining_usd == pytest.approx(0.6)
    with pytest.raises(RunBudgetExceeded, match="before call c"):
        b.require(0.61, "call c")
    b.charge(0.6)
    assert b.remaining_usd == 0.0
    with pytest.raises(RunBudgetExceeded, match="exceeded"):
        b.charge(0.01)  # billed cost overshot the estimate


def test_run_budget_must_be_positive() -> None:
    with pytest.raises(ValueError):
        RunBudget(0.0)


def test_run_budget_setting_defaults_to_two_dollars() -> None:
    assert Settings.from_env({}).run_budget_usd == 2.0
    assert Settings.from_env({"RAG_RUN_BUDGET_USD": "0.25"}).run_budget_usd == 0.25
