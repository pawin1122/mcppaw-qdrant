"""Architecture test: the domain layer stays pure."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src" / "mcppaw_qdrant"
_ALLOWED_TOP_LEVEL = frozenset(
    {
        "__future__",
        "datetime",
        "enum",
        "hashlib",
        "json",
        "math",
        "pydantic",
        "typing",
        "unicodedata",
        "uuid",
    }
)


def _is_allowed_import(name: str) -> bool:
    top_level = name.split(".", 1)[0]
    if top_level == "mcppaw_qdrant":
        return name == "mcppaw_qdrant.domain" or name.startswith("mcppaw_qdrant.domain.")
    return top_level in _ALLOWED_TOP_LEVEL


def _violations(source: str, label: str) -> list[str]:
    tree = ast.parse(source, filename=f"{label}.py")
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_allowed_import(alias.name):
                    violations.append(f"import {alias.name} in {label}")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0:
                violations.append(f"relative import in {label}")
            elif node.module is None:
                violations.append(f"unresolved import in {label}")
            elif not _is_allowed_import(node.module):
                violations.append(f"from {node.module} in {label}")
        elif isinstance(node, ast.AsyncFunctionDef):
            violations.append(f"async function in {label}")
        elif isinstance(node, ast.Await):
            violations.append(f"await in {label}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "open":
                violations.append(f"open() in {label}")
    return violations


def test_domain_imports() -> None:
    domain_root = PACKAGE_ROOT / "domain"
    assert domain_root.is_dir()
    violations: list[str] = []
    for path in sorted(domain_root.rglob("*.py")):
        relative = path.relative_to(PACKAGE_ROOT)
        violations.extend(_violations(path.read_text(encoding="utf-8"), str(relative)))
    assert not violations, "\n".join(violations)


def test_domain_internal_import_rules() -> None:
    assert not _violations(
        "from mcppaw_qdrant.domain.enums import RecordType\n",
        "allowed_submodule",
    )
    assert not _violations(
        "import mcppaw_qdrant.domain.constants\n",
        "allowed_package",
    )
    assert _violations(
        "from mcppaw_qdrant.config.models import AppConfig\n",
        "forbidden_layer",
    )
    assert _violations(
        "import mcppaw_qdrant.storage\n",
        "forbidden_package",
    )
    assert _violations(
        "from .enums import RecordType\n",
        "relative_import",
    )
