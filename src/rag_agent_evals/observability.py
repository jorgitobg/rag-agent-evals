"""Tracing: no-op by default, Langfuse v3 when ``LANGFUSE_*`` env vars are present.

The Langfuse SDK is imported lazily, only when credentials exist, so the core install and the
offline test-suite never touch it.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Iterator, Mapping
from typing import Any, Protocol


class SpanHandle(Protocol):
    trace_id: str | None

    def update(self, **kwargs: Any) -> None: ...


class Tracer(Protocol):
    enabled: bool

    def trace(
        self,
        name: str,
        *,
        input: Any = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> contextlib.AbstractContextManager[SpanHandle]: ...

    def span(
        self, name: str, *, input: Any = None
    ) -> contextlib.AbstractContextManager[SpanHandle]: ...

    def callbacks(self) -> list[Any]: ...

    def flush(self) -> None: ...


class _NoopHandle:
    trace_id: str | None = None

    def update(self, **kwargs: Any) -> None:
        return None


class NoopTracer:
    enabled = False

    @contextlib.contextmanager
    def trace(
        self,
        name: str,
        *,
        input: Any = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        yield _NoopHandle()

    @contextlib.contextmanager
    def span(self, name: str, *, input: Any = None) -> Iterator[SpanHandle]:
        yield _NoopHandle()

    def callbacks(self) -> list[Any]:
        return []

    def flush(self) -> None:
        return None


class _LangfuseHandle:
    def __init__(self, span: Any, trace_id: str | None) -> None:
        self._span, self.trace_id = span, trace_id

    def update(self, **kwargs: Any) -> None:
        self._span.update(**kwargs)


class LangfuseTracer:
    """One trace per run (root span), one child span per graph node, plus the LangChain handler."""

    enabled = True

    def __init__(self, client: Any, handler_factory: Callable[[], Any] | None = None) -> None:
        self._client = client
        self._handler_factory = handler_factory or _default_handler

    @contextlib.contextmanager
    def trace(
        self,
        name: str,
        *,
        input: Any = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        with self._client.start_as_current_span(name=name, input=input) as span:
            self._client.update_current_trace(tags=tags or [], metadata=metadata or {})
            yield _LangfuseHandle(span, self._client.get_current_trace_id())

    @contextlib.contextmanager
    def span(self, name: str, *, input: Any = None) -> Iterator[SpanHandle]:
        with self._client.start_as_current_span(name=name, input=input) as span:
            yield _LangfuseHandle(span, self._client.get_current_trace_id())

    def callbacks(self) -> list[Any]:
        return [self._handler_factory()]

    def flush(self) -> None:
        self._client.flush()


def _default_handler() -> Any:  # pragma: no cover - needs the langfuse + langchain extras
    from langfuse.langchain import CallbackHandler

    return CallbackHandler()


def langfuse_configured(env: Mapping[str, str] | None = None) -> bool:
    e = os.environ if env is None else env
    return bool(e.get("LANGFUSE_PUBLIC_KEY") and e.get("LANGFUSE_SECRET_KEY"))


def get_langfuse_client() -> Any:  # pragma: no cover - needs the langfuse extra
    from langfuse import get_client

    return get_client()


def make_tracer(env: Mapping[str, str] | None = None) -> Tracer:
    """Langfuse tracer when configured and installed, otherwise a no-op tracer."""
    if not langfuse_configured(env):
        return NoopTracer()
    try:  # pragma: no cover - needs the langfuse extra
        return LangfuseTracer(get_langfuse_client())
    except ImportError:  # pragma: no cover
        return NoopTracer()


def send_feedback(
    trace_id: str, score: int, comment: str | None = None, client: Any | None = None
) -> None:
    """Attach an online ``user_feedback`` score (1 = good, 0 = bad) to a trace."""
    if score not in (0, 1):
        raise ValueError("score must be 0 or 1")
    if not trace_id:
        raise ValueError("trace_id is required")
    c = client if client is not None else get_langfuse_client()  # pragma: no cover
    c.create_score(
        trace_id=trace_id,
        name="user_feedback",
        value=float(score),
        data_type="NUMERIC",
        comment=comment,
    )
    c.flush()
