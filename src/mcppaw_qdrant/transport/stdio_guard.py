"""Stdio stdout purity guard."""

from __future__ import annotations

import asyncio
import io
import logging
import sys
from typing import Any

from mcppaw_qdrant.runtime.errors import StdoutGuardViolation


class _GuardedStream:
    """Replace ``sys.stdout`` without touching fd 1.

    ``buffer`` forwards to the original binary stream so the MCP SDK can still
    emit protocol frames; only accidental text writes through ``sys.stdout``
    are guarded.
    """

    def __init__(self, guard: StdoutGuard, original: Any) -> None:
        self._guard = guard
        self.buffer = getattr(original, "buffer", original)
        self.encoding = getattr(original, "encoding", "utf-8")
        self.errors = getattr(original, "errors", "strict")

    def write(self, text: str) -> int:
        self._guard.trip(text)
        raise AssertionError("unreachable")  # pragma: no cover

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        raise io.UnsupportedOperation("stdout guarded")

    def writable(self) -> bool:
        return False


class StdoutGuard:
    """Track and abort non-MCP writes to ``sys.stdout``."""

    def __init__(self, *, logger: logging.Logger) -> None:
        self._logger = logger
        self.violated = False
        self.violation_event = asyncio.Event()
        self._original: Any = None
        self._stream: _GuardedStream | None = None
        self._installed = False

    def install(self) -> None:
        if self._installed:
            return
        self._original = sys.stdout
        self._stream = _GuardedStream(self, self._original)
        sys.stdout = self._stream
        self._installed = True

    def restore(self) -> None:
        if not self._installed:
            return
        if sys.stdout is self._stream and self._original is not None:
            sys.stdout = self._original
        self._installed = False
        self._stream = None

    def trip(self, text: str) -> None:
        self.violated = True
        self.violation_event.set()
        self._logger.warning(
            "stdout 守卫检测到非 MCP 写",
            extra={
                "event": "stdout_guard_violation",
                "stage": "stdio",
                "content_bytes": len(text),
            },
        )
        raise StdoutGuardViolation("non-MCP write to stdout")


def install_stdout_guard(*, logger: logging.Logger) -> StdoutGuard:
    guard = StdoutGuard(logger=logger)
    guard.install()
    return guard


__all__ = ["StdoutGuard", "install_stdout_guard"]
