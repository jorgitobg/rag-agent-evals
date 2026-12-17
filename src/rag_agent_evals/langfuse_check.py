"""Assert (via Langfuse's public REST API) that one specific run reached Langfuse.

The check is bound to the ``trace_id`` produced by the run under test: that exact trace must exist
and must carry the ``user_feedback`` score sent for it. Counting traces or scores globally would
pass on leftovers from earlier runs. The HTTP layer is injectable so the logic is unit-tested.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

HttpGet = Callable[[str, dict[str, str]], dict[str, Any]]

SCORE_NAME = "user_feedback"


def _urllib_get(url: str, headers: dict[str, str]) -> dict[str, Any]:  # pragma: no cover
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        data: dict[str, Any] = json.loads(resp.read())
        return data


def check_langfuse(
    host: str,
    public_key: str,
    secret_key: str,
    trace_id: str,
    *,
    expected_score: float = 1.0,
    timeout_s: float = 90.0,
    interval_s: float = 3.0,
    http_get: HttpGet = _urllib_get,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Poll until trace ``trace_id`` exists and has a ``user_feedback`` score equal to
    ``expected_score``; raise ``AssertionError`` on timeout. Other traces are ignored."""
    if not trace_id:
        raise ValueError("trace_id is required")
    token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    headers = {"Authorization": f"Basic {token}"}
    base = host.rstrip("/")
    tid = urllib.parse.quote(trace_id, safe="")
    deadline = time.monotonic() + timeout_s
    trace_found, values = False, []
    while True:
        try:
            trace = http_get(f"{base}/api/public/traces/{tid}", headers)
            trace_found = trace.get("id") == trace_id
            scores = http_get(
                f"{base}/api/public/scores?traceId={tid}&name={SCORE_NAME}&limit=100", headers
            )
            values = [
                s.get("value")
                for s in scores.get("data", [])
                if s.get("traceId") == trace_id and s.get("name") == SCORE_NAME
            ]
        except OSError:  # 404 until ingestion has caught up, connection errors while starting
            trace_found, values = False, []
        if trace_found and any(v == expected_score for v in values):
            return {"trace_id": trace_id, "trace_found": True, "feedback_score": expected_score}
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"Langfuse check failed for trace {trace_id}: trace_found={trace_found}, "
                f"{SCORE_NAME} values on that trace={values} (expected {expected_score})"
            )
        sleep(interval_s)
