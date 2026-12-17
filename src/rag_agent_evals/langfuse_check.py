"""Assert (via Langfuse's public REST API) that traces and a feedback score arrived.

Used by the integration workflow; the HTTP layer is injectable so the logic is unit-tested.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.request
from collections.abc import Callable
from typing import Any

HttpGet = Callable[[str, dict[str, str]], dict[str, Any]]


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
    min_traces: int = 1,
    timeout_s: float = 90.0,
    interval_s: float = 3.0,
    http_get: HttpGet = _urllib_get,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, int]:
    """Poll until ``min_traces`` traces and a ``user_feedback`` score for ``trace_id`` exist."""
    token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    headers = {"Authorization": f"Basic {token}"}
    base = host.rstrip("/")
    deadline = time.monotonic() + timeout_s
    traces = scores = 0
    while True:
        try:
            tr = http_get(f"{base}/api/public/traces?limit=100", headers)
            sc = http_get(f"{base}/api/public/scores?name=user_feedback&limit=100", headers)
            traces = len(tr.get("data", []))
            scores = sum(1 for s in sc.get("data", []) if s.get("traceId") == trace_id)
        except OSError:
            traces = scores = 0
        if traces >= min_traces and scores >= 1:
            return {"traces": traces, "feedback_scores": scores}
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"Langfuse check failed: traces={traces} (need {min_traces}), "
                f"user_feedback scores for trace={scores} (need 1)"
            )
        sleep(interval_s)
