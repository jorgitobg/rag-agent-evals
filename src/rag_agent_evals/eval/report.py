"""Render the README results block from ``results/*.json`` and detect drift."""

from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Any

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"

PENDING = (
    "_Pending first integration run._ No real-model, real-provider or Langfuse numbers exist "
    "yet: they appear here only after `integration.yml` has produced `results/integration-*.json`."
)


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def _meta_line(result: dict[str, Any]) -> str:
    m = result["meta"]
    return f"_Run at commit `{str(m['git_sha'])[:7]}`, {m['timestamp']}, Python {m['python']}._"


def _metric_rows(m: dict[str, Any], scorer_label: str) -> list[tuple[str, str]]:
    ret, ans, fa, ab, co, la = (
        m["retrieval"],
        m["answers"],
        m["faithfulness"],
        m["abstention"],
        m["cost"],
        m["latency_ms"],
    )
    return [
        ("Retrieval doc hit@1 / @3 / @5", " / ".join(pct(ret[f"doc_hit@{k}"]) for k in (1, 3, 5))),
        ("Retrieval doc MRR", f"{ret['doc_mrr']:.3f}" if ret["doc_mrr"] is not None else "n/a"),
        (
            "Retrieval evidence hit@1 / @3 / @5",
            " / ".join(pct(ret[f"evidence_hit@{k}"]) for k in (1, 3, 5)),
        ),
        ("Answerable questions answered", pct(ans["answered_rate_on_answerable"])),
        ("Expected string in answer", pct(ans["expect_in_answer_rate"])),
        ("Gold document cited", pct(ans["cited_gold_doc_rate"])),
        (
            f"Claim support ({scorer_label})",
            f"{fa['supported']}/{fa['claims']} = {pct(fa['claim_support_rate'])}",
        ),
        (
            "Abstention precision / recall (out-of-corpus)",
            f"{pct(ab['precision'])} / {pct(ab['recall'])}",
        ),
        ("False-abstain rate (answerable)", pct(ab["false_abstain_rate"])),
        ("Cost per query (USD)", f"{co['mean_usd_per_query']:.6f}"),
        ("Latency p50 / p95 (ms, machine-dependent)", f"{la['p50']:.1f} / {la['p95']:.1f}"),
    ]


def _single_run_table(r: dict[str, Any]) -> str:
    c = r["config"]
    d = c["dataset"]
    # one column per split: ``dev`` drove every design decision and threshold, ``test`` did not
    columns: list[tuple[str, dict[str, Any]]] = [
        (f"{name} (n={m['n']})", m) for name, m in r.get("metrics_by_split", {}).items()
    ] or [("all", r["metrics"])]
    per_col = [_metric_rows(m, c["faithfulness_scorer"]) for _, m in columns]
    head = (
        f"Config: chunker `{c['chunker']}` ({c['n_chunks']} chunks), mode `{c['retrieval_mode']}`, "
        f"top-k {c['top_k']}, embedder `{c['embedder']}`, reranker `{c['reranker']}` "
        f"(gate {c['min_relevance']}), models {', '.join(f'`{x}`' for x in c['models'])}. "
        f"Dataset: {d['n']} questions ({d['answerable']} answerable, {d['unanswerable']} "
        f"out-of-corpus). Price note: {c['price_note']}\n\n"
    )
    header = "| Metric | " + " | ".join(name for name, _ in columns) + " |"
    sep = "|---|" + "---|" * len(columns)
    body = "\n".join(
        f"| {per_col[0][i][0]} | " + " | ".join(col[i][1] for col in per_col) + " |"
        for i in range(len(per_col[0]))
    )
    return head + header + "\n" + sep + "\n" + body + "\n\n" + _meta_line(r)


def _chunker_table(r: dict[str, Any]) -> str:
    c = r["config"]
    lines = [
        f"Embedder `{c['embedder']}`, reranker `{c['reranker']}`, {c['n_questions_answerable']} "
        "answerable questions. *Doc* = a chunk of the gold document is in the top-k; "
        "*Evidence* = a top-k chunk contains the expected answer string.",
        "",
        "| Chunker | Chunks | Mean tokens | Retrieval | Doc hit@1 | @3 | @5 | Doc MRR | "
        "Evidence @1 | @3 | @5 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, data in r["chunkers"].items():
        for mode, x in data["modes"].items():
            lines.append(
                f"| {name} | {data['n_chunks']} | {data['mean_tokens']} | `{mode}` | "
                f"{pct(x['doc_hit@1'])} | {pct(x['doc_hit@3'])} | {pct(x['doc_hit@5'])} | "
                f"{x['doc_mrr']:.3f} | {pct(x['evidence_hit@1'])} | {pct(x['evidence_hit@3'])} | "
                f"{pct(x['evidence_hit@5'])} |"
            )
    return "\n".join(lines) + "\n\n" + _meta_line(r)


def _integration_table(results: list[dict[str, Any]]) -> str:
    lines = [
        "| Models | Scorer | Answered | Expected in answer | Claim support | Abstention P / R | "
        "$/query | p50 / p95 ms | Doc hit@1 | Evidence hit@3 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        c, m = r["config"], r["metrics"]
        a, f, b = m["answers"], m["faithfulness"], m["abstention"]
        lines.append(
            f"| {', '.join(f'`{x}`' for x in c['models'])} | {c['faithfulness_scorer']} | "
            f"{pct(a['answered_rate_on_answerable'])} | {pct(a['expect_in_answer_rate'])} | "
            f"{pct(f['claim_support_rate'])} | {pct(b['precision'])} / {pct(b['recall'])} | "
            f"{m['cost']['mean_usd_per_query']:.6f} | {m['latency_ms']['p50']:.0f} / "
            f"{m['latency_ms']['p95']:.0f} | {pct(m['retrieval']['doc_hit@1'])} | "
            f"{pct(m['retrieval']['evidence_hit@3'])} |"
        )
    return "\n".join(lines) + "\n\n" + _meta_line(results[0])


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def render(results_dir: str | Path) -> str:
    d = Path(results_dir)
    parts: list[str] = []
    off = _load(d / "offline-fixture.json")
    parts.append("#### Offline fixture results (agent, deterministic test doubles)\n")
    parts.append(
        "These come from `FakeHashEmbedder`, `LexicalFakeReranker` and the extractive "
        "`FakeChatModel`. They check that the pipeline, metrics and abstention logic work; "
        "they say **nothing** about the quality of real models. Faithfulness is high by "
        "construction because the fake model quotes the passages.\n\n"
        "The `dev` column is the question set the pipeline, the abstention gate and the "
        "verification/scorer thresholds were built and tuned on, so it is optimistic. The `test` "
        "column holds questions written afterwards and never used to choose anything; it is small "
        "(a handful of questions per cell), so read it as a sanity check on the dev numbers, not "
        "as a benchmark.\n"
    )
    parts.append(_single_run_table(off) if off else "_`results/offline-fixture.json` missing._")
    chunk = _load(d / "chunker-comparison.json")
    parts.append("\n#### Chunker comparison (offline fixture embedder)\n")
    parts.append(_chunker_table(chunk) if chunk else "_`results/chunker-comparison.json` missing._")
    parts.append("\n#### Real providers and models\n")
    real = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(d.glob("integration-*.json"))
        if p.name != "integration-chunker-comparison.json"
    ]
    parts.append(_integration_table(real) if real else PENDING)
    real_chunk = _load(d / "integration-chunker-comparison.json")
    if real_chunk:
        parts.append("\n#### Chunker comparison (real embedder and reranker)\n")
        parts.append(_chunker_table(real_chunk))
    return "\n".join(parts).rstrip() + "\n"


def apply(readme: str, rendered: str) -> str:
    if START not in readme or END not in readme:
        raise ValueError(f"README must contain {START} and {END} markers")
    head, rest = readme.split(START, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{START}\n{rendered}{END}{tail}"


def sync_readme(
    readme_path: str | Path, results_dir: str | Path, *, check: bool
) -> tuple[bool, str]:
    """Return (in_sync, unified diff). With ``check=False`` the README is rewritten."""
    path = Path(readme_path)
    current = path.read_text(encoding="utf-8")
    expected = apply(current, render(results_dir))
    if expected == current:
        return True, ""
    diff = "".join(
        difflib.unified_diff(
            current.splitlines(True), expected.splitlines(True), "README.md", "rendered", n=1
        )
    )
    if not check:
        path.write_text(expected, encoding="utf-8")
    return False, diff
