"""Architecture tests: forbidden external types and the dependency whitelist."""

from __future__ import annotations

import ast
import importlib.metadata
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = ROOT / "src" / "mcppaw_qdrant"

_ALLOWED_LAYERS = {"mcp": "transport", "qdrant_client": "storage", "httpx": "channels"}
_EXPECTED_DEPENDENCIES = {
    "mcp",
    "qdrant-client",
    "pydantic",
    "httpx",
    "uvicorn",
    "platformdirs",
}
_DENIED_DEPENDENCIES = {"torch", "fastembed", "sentence-transformers", "onnxruntime"}


def _layer(path: Path) -> str:
    relative = path.relative_to(PACKAGE_ROOT)
    if len(relative.parts) == 1:
        return relative.stem
    return relative.parts[0]


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".", 1)[0])
    return names


def _dependency_name(requirement: str) -> str:
    name = requirement.split(";", 1)[0].strip()
    for separator in ("[", " ", "<", ">", "=", "!", "~"):
        name = name.split(separator, 1)[0]
    return name.strip().lower().replace("_", "-")


def _installed(distribution: str) -> bool:
    try:
        importlib.metadata.distribution(distribution)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def test_no_internal_external_types() -> None:
    violations: list[str] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        layer = _layer(path)
        for name in _top_level_imports(path):
            allowed_layer = _ALLOWED_LAYERS.get(name)
            if allowed_layer is not None and layer != allowed_layer:
                violations.append(
                    f"{name} imported outside {allowed_layer}: "
                    f"{path.relative_to(PACKAGE_ROOT)}"
                )
    assert not violations, "\n".join(violations)


def test_no_model_runtime_dependencies() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert isinstance(project, dict)
    raw_dependencies = project["dependencies"]
    assert isinstance(raw_dependencies, list)
    dependencies = [item for item in raw_dependencies if isinstance(item, str)]
    assert len(dependencies) == len(raw_dependencies)

    names = {_dependency_name(item) for item in dependencies}
    assert names == _EXPECTED_DEPENDENCIES, (
        f"unexpected direct dependencies: {names ^ _EXPECTED_DEPENDENCIES}"
    )
    assert not names & _DENIED_DEPENDENCIES

    installed = sorted(name for name in _DENIED_DEPENDENCIES if _installed(name))
    assert not installed, f"model runtime packages installed: {installed}"
