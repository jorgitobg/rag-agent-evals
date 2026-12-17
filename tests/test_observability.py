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


class FakeLangfuseApi:
    """Minimal stand-in for the Langfuse public REST API, with leftovers from other runs."""

    def __init__(self, traces: dict[str, dict[str, object]], scores: list[dict[str, object]]):
        self.traces, self.scores, self.calls = traces, scores, []  # type: ignore[var-annotated]
        self.fail_first = 0

    def __call__(self, url: str, headers: dict[str, str]) -> dict[str, object]:
        self.calls.append(url)
        assert headers["Authorization"].startswith("Basic ")
        if self.fail_first > 0:
            self.fail_first -= 1
            raise OSError("not ingested yet (404)")
        path = url.split("/api/public/", 1)[1]
        if path.startswith("traces/"):
            tid = path.split("?")[0].removeprefix("traces/")
            if tid not in self.traces:
                raise OSError("404")
            return self.traces[tid]
        # scores endpoint ignores the traceId filter on purpose: the code must still check it
        return {"data": self.scores}


def test_check_langfuse_asserts_the_specific_trace_and_its_score() -> None:
    api = FakeLangfuseApi(
        {"abc": {"id": "abc"}, "old": {"id": "old"}},
        [
            {"traceId": "old", "name": "user_feedback", "value": 1},
            {"traceId": "abc", "name": "other_score", "value": 1},
            {"traceId": "abc", "name": "user_feedback", "value": 1.0},
        ],
    )
    api.fail_first = 2
    out = check_langfuse("http://h/", "pk", "sk", "abc", http_get=api, sleep=lambda _s: None)
    assert out == {"trace_id": "abc", "trace_found": True, "feedback_score": 1.0}
    assert any("/api/public/traces/abc" in u for u in api.calls)
    assert any("traceId=abc" in u and "name=user_feedback" in u for u in api.calls)


@pytest.mark.parametrize(
    "traces,scores",
    [
        # many other traces and feedback exist, but not for this run's trace
        ({"old": {"id": "old"}}, [{"traceId": "old", "name": "user_feedback", "value": 1}]),
        # trace exists but the feedback belongs to another trace
        ({"abc": {"id": "abc"}}, [{"traceId": "old", "name": "user_feedback", "value": 1}]),
        # trace exists, feedback exists but with the wrong value
        ({"abc": {"id": "abc"}}, [{"traceId": "abc", "name": "user_feedback", "value": 0}]),
        # feedback exists, trace does not
        ({}, [{"traceId": "abc", "name": "user_feedback", "value": 1}]),
    ],
)
def test_check_langfuse_ignores_global_state(
    traces: dict[str, dict[str, object]], scores: list[dict[str, object]]
) -> None:
    with pytest.raises(AssertionError, match="trace abc"):
        check_langfuse(
            "http://h",
            "pk",
            "sk",
            "abc",
            timeout_s=0,
            http_get=FakeLangfuseApi(traces, scores),
            sleep=lambda _s: None,
        )


def test_check_langfuse_requires_trace_id() -> None:
    with pytest.raises(ValueError):
        check_langfuse("http://h", "pk", "sk", "")
