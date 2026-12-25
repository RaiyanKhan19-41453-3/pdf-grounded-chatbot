"""Small in-process counters for lightweight observability."""
from __future__ import annotations

import threading
import time

_lock = threading.Lock()
_requests = 0
_errors = 0
_total_latency_ms = 0.0
_started = time.time()


def record(status_code: int, elapsed_ms: float) -> None:
    global _requests, _errors, _total_latency_ms
    with _lock:
        _requests += 1
        if status_code >= 500:
            _errors += 1
        _total_latency_ms += elapsed_ms


def snapshot(cache_stats: dict | None = None) -> dict:
    with _lock:
        out = {
            "requests": _requests,
            "errors_5xx": _errors,
            "avg_latency_ms": round(_total_latency_ms / _requests, 2) if _requests else 0.0,
            "uptime_seconds": round(time.time() - _started, 1),
        }
    if cache_stats is not None:
        out["cache"] = cache_stats
    return out
