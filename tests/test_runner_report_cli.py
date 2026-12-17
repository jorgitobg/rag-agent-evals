import json
from pathlib import Path

import pytest

from rag_agent_evals import cli
from rag_agent_evals.agent.graph import AgentConfig, RagAgent
from rag_agent_evals.corpus import Document
from rag_agent_evals.cost import RunBudget, RunBudgetExceeded
from rag_agent_evals.eval import report
from rag_agent_evals.eval.dataset import load_questions
from rag_agent_evals.eval.faithfulness import LexicalScorer, LLMJudgeScorer
from rag_agent_evals.eval.runner import (
    compare_chunkers,
    deterministic_view,
    evaluate_agent,
    git_info,
    run_eval,
)
from rag_agent_evals.pipeline import build_chunker, build_retriever, offline_components
from rag_agent_evals.providers.fake import FakeChatModel, ScriptedChatModel


def _result(root: Path, corpus: list[Document]) -> dict:  # type: ignore[type-arg]
    comps = offline_components()
    retriever, _c, chunks = build_retriever(corpus, "fixed", comps)
    agent = RagAgent(retriever, [FakeChatModel()], config=AgentConfig(), chunker_name="fixed")
    qs = load_questions(root / "data" / "eval" / "questions.jsonl")
    return run_eval(
        agent=agent,
        corpus=corpus,
        questions=qs,
        comps=comps,
        scorer=LexicalScorer(),
        chunker_name="fixed",
        n_chunks=len(chunks),
        dataset_path="data/eval/questions.jsonl",
        price_note="synthetic",
    )


def test_run_eval_shape_and_determinism(root: Path, corpus: list[Document]) -> None:
    a, b = _result(root, corpus), _result(root, corpus)
    assert deterministic_view(a) == deterministic_view(b)
    m = a["metrics"]
    assert set(m) >= {"retrieval", "answers", "faithfulness", "abstention", "cost", "latency_ms"}
    assert a["config"]["dataset"]["n"] == len(a["per_question"]) >= 40
    assert a["meta"]["timestamp"].endswith("Z") and "git_sha" in a["meta"]
    assert m["latency_ms"]["p95"] >= m["latency_ms"]["p50"] >= 0
    assert m["cost"]["total_usd"] > 0
    assert "meta" not in deterministic_view(a) and "latency_ms" not in str(deterministic_view(a))


def test_compare_chunkers_covers_all_modes(root: Path, corpus: list[Document]) -> None:
    qs = load_questions(root / "data" / "eval" / "questions.jsonl")
    res = compare_chunkers(corpus, qs, offline_components())
    assert set(res["chunkers"]) == {"fixed", "semantic"}
    for data in res["chunkers"].values():
        assert set(data["modes"]) == {"bm25", "dense", "rrf", "rrf+rerank"}
        assert data["n_chunks"] > 11


def test_git_info_outside_repo(tmp_path: Path) -> None:
    info = git_info(tmp_path)
    assert "git_sha" in info


def test_build_chunker_unknown() -> None:
    with pytest.raises(ValueError, match="unknown chunker"):
        build_chunker("nope", offline_components().embedder)


def test_report_render_and_drift(root: Path, corpus: list[Document], tmp_path: Path) -> None:
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    (res_dir / "offline-fixture.json").write_text(json.dumps(_result(root, corpus)))
    qs = load_questions(root / "data" / "eval" / "questions.jsonl")
    (res_dir / "chunker-comparison.json").write_text(
        json.dumps(compare_chunkers(corpus, qs, offline_components()))
    )
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{report.START}\nstale\n{report.END}\noutro\n")
    ok, diff = report.sync_readme(readme, res_dir, check=True)
    assert not ok and "stale" in diff and "stale" in readme.read_text()  # check mode: no write
    ok, _ = report.sync_readme(readme, res_dir, check=False)
    assert not ok
    ok, diff = report.sync_readme(readme, res_dir, check=True)
    assert ok and diff == ""
    text = readme.read_text()
    assert text.startswith("intro\n") and text.endswith("outro\n")
    assert "Pending first integration run" in text and "Doc hit@1" in text
    # tampering with the table is detected
    readme.write_text(text.replace("| Retrieval doc MRR |", "| Retrieval doc MRR (edited) |"))
    assert report.sync_readme(readme, res_dir, check=True)[0] is False


def test_report_renders_integration_results(
    root: Path, corpus: list[Document], tmp_path: Path
) -> None:
    r = _result(root, corpus)
    (tmp_path / "integration-x.json").write_text(json.dumps(r))
    out = report.render(tmp_path)
    assert "Models | Scorer" in out and "Pending" not in out
    assert "results/offline-fixture.json` missing" in out


def test_report_requires_markers() -> None:
    with pytest.raises(ValueError):
        report.apply("no markers", "x")


def test_cli_ask_answers_and_abstains(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = str(root / "data")
    assert (
        cli.main(
            ["ask", "--data-dir", d, "--json", "¿Cuántas plazas de Subalterno convoca Torrox?"]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert not out["abstained"] and out["citations"] and out["trace_id"] is None
    assert cli.main(["ask", "--data-dir", d, "¿Cuál es la capital de Francia?"]) == 0
    assert "ABSTAINED (low_relevance)" in capsys.readouterr().out
    assert cli.main(["ask", "--data-dir", d, "Torrox plazas Subalterno"]) == 0
    assert capsys.readouterr().out.startswith("ANSWER:")


def test_cli_eval_out_check_and_drift(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d, out = str(root / "data"), tmp_path / "r.json"
    assert cli.main(["eval", "--data-dir", d, "--out", str(out), "--chunker", "semantic"]) == 0
    capsys.readouterr()
    assert cli.main(["eval", "--data-dir", d, "--check", str(out), "--chunker", "semantic"]) == 0
    assert "OK" in capsys.readouterr().out
    data = json.loads(out.read_text())
    data["metrics"]["retrieval"]["doc_mrr"] = 0.0
    out.write_text(json.dumps(data))
    assert cli.main(["eval", "--data-dir", d, "--check", str(out), "--chunker", "semantic"]) == 1
    assert "DRIFT" in capsys.readouterr().err


def test_cli_llm_judge_with_fake_provider(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["eval", "--data-dir", str(root / "data"), "--faithfulness", "llm-judge"]) == 0
    assert '"claims"' in capsys.readouterr().out


def test_cli_compare_and_render(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d, out = str(root / "data"), tmp_path / "c.json"
    assert cli.main(["compare-chunkers", "--data-dir", d, "--out", str(out)]) == 0
    assert cli.main(["compare-chunkers", "--data-dir", d, "--check", str(out)]) == 0
    data = json.loads(out.read_text())
    data["chunkers"]["fixed"]["n_chunks"] += 1
    out.write_text(json.dumps(data))
    assert cli.main(["compare-chunkers", "--data-dir", d, "--check", str(out)]) == 1
    capsys.readouterr()
    res = tmp_path / "res"
    res.mkdir()
    readme = tmp_path / "README.md"
    readme.write_text(f"{report.START}\n{report.END}\n")
    args = ["render-readme", "--readme", str(readme), "--results-dir", str(res)]
    assert cli.main([*args, "--check"]) == 1
    assert cli.main(args) == 0
    assert cli.main([*args, "--check"]) == 0
    assert cli.main(args) == 0


def test_cli_invalid_dataset(tmp_path: Path, root: Path) -> None:
    import shutil

    shutil.copytree(root / "data" / "boe", tmp_path / "boe")
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "questions.jsonl").write_text(
        json.dumps(
            {"id": "x", "question": "?", "answerable": True, "gold_docs": ["NOPE"], "expect": ""}
        )
        + "\n"
    )
    with pytest.raises(SystemExit, match="invalid dataset"):
        cli.main(["ask", "--data-dir", str(tmp_path), "hola"])


def _fixed_agent(corpus: list[Document]) -> RagAgent:
    retriever, _c, _chunks = build_retriever(corpus, "fixed", offline_components())
    return RagAgent(retriever, [FakeChatModel()], config=AgentConfig(), chunker_name="fixed")


def test_results_are_reported_per_split(root: Path, corpus: list[Document]) -> None:
    res = _result(root, corpus)
    by = res["metrics_by_split"]
    assert set(by) == {"dev", "test"}
    assert by["dev"]["n"] + by["test"]["n"] == res["config"]["dataset"]["n"]
    assert res["config"]["dataset"]["splits"] == {"dev": by["dev"]["n"], "test": by["test"]["n"]}
    assert {r["split"] for r in res["per_question"]} == {"dev", "test"}
    # per-split counts of abstentions add up to the overall ones
    ab = res["metrics"]["abstention"]
    assert sum(by[s]["abstention"]["tp"] for s in by) == ab["tp"]
    assert sum(by[s]["abstention"]["fn"] for s in by) == ab["fn"]
    assert res["config"]["run_budget_usd"] is None  # no run budget passed


def test_dev_and_test_questions_are_disjoint_and_both_usable(root: Path) -> None:
    qs = load_questions(root / "data" / "eval" / "questions.jsonl")
    for split in ("dev", "test"):
        part = [q for q in qs if q.split == split]
        assert any(q.answerable for q in part) and any(not q.answerable for q in part), split
    assert all(q.split == "test" for q in qs if q.origin == "heldout")
    assert all(q.split == "dev" for q in qs if q.origin != "heldout")


def test_run_budget_is_charged_and_recorded(root: Path, corpus: list[Document]) -> None:
    qs = load_questions(root / "data" / "eval" / "questions.jsonl")[:8]
    budget = RunBudget(1.0)
    rows = evaluate_agent(_fixed_agent(corpus), qs, LexicalScorer(), run_budget=budget)
    assert (
        budget.spent_usd == pytest.approx(sum(r["cost_usd"] for r in rows)) and budget.spent_usd > 0
    )


def test_run_aborts_instead_of_overspending(root: Path, corpus: list[Document]) -> None:
    qs = load_questions(root / "data" / "eval" / "questions.jsonl")
    with pytest.raises(RunBudgetExceeded):
        evaluate_agent(_fixed_agent(corpus), qs, LexicalScorer(), run_budget=RunBudget(1e-6))
    # a budget that is used up *between* questions also stops the run
    tight = RunBudget(0.0008)
    with pytest.raises(RunBudgetExceeded):
        evaluate_agent(_fixed_agent(corpus), qs, LexicalScorer(), run_budget=tight)
    assert tight.spent_usd <= tight.limit_usd + 1e-12


def test_judge_cost_counts_against_the_same_run_budget(root: Path, corpus: list[Document]) -> None:
    qs = load_questions(root / "data" / "eval" / "questions.jsonl")[:6]
    answerers_only = RunBudget(1.0)
    evaluate_agent(_fixed_agent(corpus), qs, LexicalScorer(), run_budget=answerers_only)
    # enough for every answerer call but not for one judge call (unknown model: pessimistic price)
    budget = RunBudget(answerers_only.spent_usd + 1e-6)
    judge = LLMJudgeScorer(ScriptedChatModel(["SUPPORTED"], "judge/m"), ["fake/extractive"], budget)
    with pytest.raises(RunBudgetExceeded, match="LLM-judge"):
        evaluate_agent(_fixed_agent(corpus), qs, judge, run_budget=budget)
    assert budget.spent_usd <= budget.limit_usd + 1e-12


def test_cli_aborts_with_exit_code_3_and_writes_nothing(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "r.json"
    monkeypatch.setenv("RAG_RUN_BUDGET_USD", "0.000001")
    code = cli.main(["eval", "--data-dir", str(root / "data"), "--out", str(out)])
    assert code == 3 and not out.exists()
    assert "RUN BUDGET EXCEEDED" in capsys.readouterr().err


def test_cli_refuses_judge_from_an_answerer_family(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["eval", "--data-dir", str(root / "data"), "--faithfulness", "llm-judge"]
    assert cli.main(args) == 0  # the offline judge has its own family
    capsys.readouterr()
    monkeypatch.setattr(cli, "FAKE_JUDGE_ID", "fake/other-model")  # same family as fake/extractive
    assert cli.main(args) == 2
    assert "different family" in capsys.readouterr().err
