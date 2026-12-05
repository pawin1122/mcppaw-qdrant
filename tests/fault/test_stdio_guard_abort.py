"""Stdio guard abort fault test."""

from __future__ import annotations

from tests.contract.test_stdio_smoke import _VIOLATION, _run


def test_stdout_violation_aborts_without_half_frames() -> None:
    result = _run(_VIOLATION)
    assert result.returncode == 5
    assert result.stdout == b""
    assert b"stdout" in result.stderr.lower()
