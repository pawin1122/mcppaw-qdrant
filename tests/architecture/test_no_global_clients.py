"""Architecture test: no module-level client instances."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src" / "mcppaw_qdrant"
_CLIENT_NAMES = frozenset(
    {"AsyncClient", "AsyncQdrantClient", "Client", "FastMCP", "QdrantClient"}
)


def _callee_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def test_no_module_level_clients() -> None:
    violations: list[str] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            value: ast.expr | None = None
            if isinstance(node, ast.Assign):
                value = node.value
            elif isinstance(node, ast.AnnAssign):
                value = node.value
            if isinstance(value, ast.Call):
                name = _callee_name(value.func)
                if name is not None and (
                    name in _CLIENT_NAMES or name.endswith("Client")
                ):
                    violations.append(
                        f"module-level {name} in {path.relative_to(PACKAGE_ROOT)}"
                    )
    assert not violations, "\n".join(violations)
