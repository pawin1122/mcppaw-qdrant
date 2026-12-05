"""Thread-safe in-process counters and snapshots."""

from __future__ import annotations

import threading
from datetime import UTC

from mcppaw_qdrant.runtime.clock import Clock, SystemClock


class Metrics:
    """Process-local counters for the ``event=metrics`` periodic log entry."""

    def __init__(self, *, clock: Clock | None = None) -> None:
        self._clock: Clock = SystemClock() if clock is None else clock
        self._lock = threading.Lock()
        self._counters: dict[str, int] = {}
        self._since = self._timestamp()

    def incr(self, name: str, **labels: str) -> None:
        """Increment the counter identified by *name* and *labels*."""
        key = _counter_key(name, labels)
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + 1

    def snapshot(self) -> dict[str, object]:
        """Return a consistent copy of the counters and derived in-flight count."""
        with self._lock:
            counters = dict(self._counters)
        inflight = counters.get("tool_call_started", 0) - counters.get("tool_call_finished", 0)
        return {"counters": counters, "inflight": inflight, "since": self._since}

    def _timestamp(self) -> str:
        return (
            self._clock.now_utc()
            .astimezone(UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )


def _counter_key(name: str, labels: dict[str, str]) -> str:
    if not labels:
        return name
    rendered = ",".join(f"{key}={labels[key]}" for key in sorted(labels))
    return f"{name}|{rendered}"
