"""CLI tests for the version surface."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from mcppaw_qdrant import __version__


@pytest.mark.parametrize("args", [["--version"], ["version"]])
def test_version_exit_zero(args: list[str]) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "mcppaw_qdrant", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stderr == ""
    assert result.stdout.splitlines() == [f"mcppaw-qdrant {__version__}"]


def test_version_json_surface() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "mcppaw_qdrant", "version", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stderr == ""
    payload = json.loads(result.stdout)
    assert payload["program_version"] == __version__
    assert payload["schema_version"] == 1
    assert payload["payload_index_version"] == 1
    assert payload["chunker_version"] == 1
    assert isinstance(payload["python_version"], str)
    assert isinstance(payload["mcp_sdk_version"], str)
