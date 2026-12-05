"""Stdout guard tests."""

from __future__ import annotations

import io
import logging
import sys

import pytest

from mcppaw_qdrant.runtime.errors import StdoutGuardViolation
from mcppaw_qdrant.transport.stdio_guard import StdoutGuard, install_stdout_guard


def test_non_mcp_write_trips_and_restores(capsys: pytest.CaptureFixture[str]) -> None:
    original = sys.stdout
    guard = StdoutGuard(logger=logging.getLogger("test.stdio_guard"))
    guard.install()
    try:
        with pytest.raises(StdoutGuardViolation):
            sys.stdout.write("not an MCP frame")
        assert guard.violated is True
        assert guard.violation_event.is_set()
        assert sys.stdout.fileno is not None
        with pytest.raises(io.UnsupportedOperation):
            sys.stdout.fileno()
    finally:
        guard.restore()
    assert sys.stdout is original
    assert capsys.readouterr().out == ""


def test_install_helper_and_double_restore() -> None:
    original = sys.stdout
    guard = install_stdout_guard(logger=logging.getLogger("test.stdio_guard"))
    try:
        assert sys.stdout is not original
        guard.restore()
        guard.restore()
        assert sys.stdout is original
    finally:
        guard.restore()


def test_buffer_forwards_to_original_stream() -> None:
    original = sys.stdout
    guard = StdoutGuard(logger=logging.getLogger("test.stdio_guard"))
    guard.install()
    try:
        assert getattr(sys.stdout, "buffer", None) is getattr(original, "buffer", original)
    finally:
        guard.restore()
