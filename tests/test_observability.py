import pytest

from rag_agent_evals.langfuse_check import check_langfuse
from rag_agent_evals.observability import (
    LangfuseTracer,
    NoopTracer,
    langfuse_configured,
    make_tracer,
    send_feedback,
)
from tests.helpers import FakeLangfuseClient


def test_noop_tracer_is_inert() -> None:
    t = NoopTracer()
    with t.trace("x", input=1, tags=["a"]) as h, t.span("y") as s:
        h.update(output=1)
        s.update(output=2)
        assert h.trace_id is None
    assert t.callbacks() == [] and not t.enabled
    t.flush()


def test_make_tracer_noop_without_env() -> None:
    assert not langfuse_configured({})
    assert not langfuse_configured({"LANGFUSE_PUBLIC_KEY": "pk"})
    assert isinstance(make_tracer({}), NoopTracer)


def test_langfuse_tracer_callbacks_and_span() -> None:
    c = FakeLangfuseClient()
    t = LangfuseTracer(c, handler_factory=lambda: "H")
    assert t.callbacks() == ["H"] and t.enabled
    with t.span("n", input={"a": 1}) as s:
        s.update(output="o")
    assert c.spans[0].updates == [{"output": "o"}]


def test_send_feedback_creates_user_feedback_score() -> None:
    c = FakeLangfuseClient()
    send_feedback("abc", 1, "great", client=c)
    assert c.scores == [
        {
            "trace_id": "abc",
            "name": "user_feedback",
            "value": 1.0,
            "data_type": "NUMERIC",
            "comment": "great",
        }
    ]
    assert c.flushed == 1


@pytest.mark.parametrize("trace_id,score", [("abc", 2), ("", 1)])
def test_send_feedback_validates(trace_id: str, score: int) -> None:
    with pytest.raises(ValueError):
        send_feedback(trace_id, score, client=FakeLangfuseClient())


def test_check_langfuse_polls_until_ready() -> None:
    calls: list[str] = []
    state = {"n": 0}

    def http_get(url: str, headers: dict[str, str]) -> dict[str, object]:
        calls.append(url)
        assert headers["Authorization"].startswith("Basic ")
        if "traces" in url:
            return {"data": [{"id": "t"}] * 3}
        state["n"] += 1
        return {"data": [] if state["n"] < 2 else [{"traceId": "abc"}, {"traceId": "other"}]}

    out = check_langfuse("http://h/", "pk", "sk", "abc", http_get=http_get, sleep=lambda _s: None)
    assert out == {"traces": 3, "feedback_scores": 1}


def test_check_langfuse_times_out() -> None:
    def http_get(url: str, headers: dict[str, str]) -> dict[str, object]:
        raise OSError("down")

    with pytest.raises(AssertionError, match="Langfuse check failed"):
        check_langfuse(
            "http://h", "pk", "sk", "abc", timeout_s=0, http_get=http_get, sleep=lambda _s: None
        )
