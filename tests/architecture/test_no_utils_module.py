"""Architecture test: no catch-all utils/helpers/common modules."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src" / "mcppaw_qdrant"
_FORBIDDEN_STEMS = frozenset({"utils", "helpers", "common"})


def test_no_utils_module() -> None:
    offenders = [
        path.relative_to(PACKAGE_ROOT).as_posix()
        for path in PACKAGE_ROOT.rglob("*")
        if (path.is_file() and path.stem in _FORBIDDEN_STEMS)
        or (path.is_dir() and path.name in _FORBIDDEN_STEMS)
    ]
    assert not offenders, f"forbidden catch-all modules: {offenders}"
