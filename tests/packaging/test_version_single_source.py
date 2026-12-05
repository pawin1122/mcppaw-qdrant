"""Packaging tests for the single version source and buildability."""

from __future__ import annotations

import importlib.metadata
import subprocess
from pathlib import Path

import pytest

from mcppaw_qdrant import __version__

ROOT = Path(__file__).resolve().parents[2]


def test_metadata_version_equals_dunder() -> None:
    assert importlib.metadata.version("mcppaw-qdrant") == __version__


@pytest.mark.packaging
def test_uv_build(tmp_path: Path) -> None:
    result = subprocess.run(
        ["uv", "build", "--out-dir", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.glob("*.whl"))
