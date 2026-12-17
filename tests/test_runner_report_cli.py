import json
from pathlib import Path

import pytest

from rag_agent_evals import cli
from rag_agent_evals.agent.graph import AgentConfig, RagAgent
from rag_agent_evals.corpus import Document
from rag_agent_evals.eval import report
from rag_agent_evals.eval.dataset import load_questions
from rag_agent_evals.eval.faithfulness import LexicalScorer
from rag_agent_evals.eval.runner import (
    compare_chunkers,
    deterministic_view,
    git_info,
    run_eval,
)
from rag_agent_evals.pipeline import build_chunker, build_retriever, offline_components
from rag_agent_evals.providers.fake import FakeChatModel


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
