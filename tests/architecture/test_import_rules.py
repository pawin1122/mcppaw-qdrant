"""Architecture tests: dependency direction and external-library boundaries."""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
PACKAGE_ROOT = SRC_ROOT / "mcppaw_qdrant"

LAYERS = frozenset(
    {
        "domain",
        "config",
        "runtime",
        "storage",
        "channels",
        "chunking",
        "lifecycle",
        "retrieval",
        "tools",
        "transport",
    }
)
_INTERNAL_TARGETS = LAYERS | {"app", "__main__"}

_ALLOWED_LAYER_TARGETS: dict[str, frozenset[str]] = {
    "domain": frozenset({"domain"}),
    "runtime": frozenset({"domain", "config", "runtime"}),
    "config": frozenset({"domain", "runtime", "config"}),
    "storage": frozenset({"domain", "runtime", "config", "storage"}),
    "chunking": frozenset({"domain", "runtime", "config", "chunking"}),
    "channels": frozenset({"domain", "runtime", "config", "channels"}),
    "lifecycle": frozenset(
        {
            "domain",
            "runtime",
            "config",
            "storage",
            "chunking",
            "retrieval",
            "lifecycle",
        }
    ),
    "retrieval": frozenset({"domain", "runtime", "config", "storage", "retrieval"}),
    "tools": frozenset({"domain", "runtime", "config", "lifecycle", "retrieval", "tools"}),
    "transport": frozenset({"domain", "runtime", "config", "tools", "transport"}),
    "app": frozenset(LAYERS),
    "__main__": frozenset({"domain", "runtime", "config", "app"}),
}

_SPECIAL_TARGETS: dict[tuple[str, str], tuple[str, ...]] = {
    ("config", "runtime"): ("mcppaw_qdrant.runtime.errors",),
    ("runtime", "config"): ("mcppaw_qdrant.config.models",),
    ("channels", "config"): ("mcppaw_qdrant.config.models",),
}


def _iter_modules() -> list[Path]:
    return sorted(PACKAGE_ROOT.rglob("*.py"))


def _relative(path: Path) -> str:
    return path.relative_to(SRC_ROOT).as_posix()


def _module_name(path: Path) -> str:
    relative = path.relative_to(SRC_ROOT).with_suffix("")
    return ".".join(relative.parts)


def _layer(path: Path) -> str:
    relative = path.relative_to(PACKAGE_ROOT)
    if len(relative.parts) == 1:
        return relative.stem
    return relative.parts[0]


def _layer_for_module(module: str) -> str:
    parts = module.split(".")
    if len(parts) < 2 or parts[0] != "mcppaw_qdrant":
        return "__external__"
    return parts[1]


def _resolve_relative(module: str, level: int, target: str | None) -> str | None:
    if level == 0:
        return target
    package_parts = module.split(".")[:-1]
    if level > len(package_parts):
        return None
    base = package_parts[: len(package_parts) - (level - 1)]
    if target is not None:
        base.append(target)
    return ".".join(base)


def _imports_from_source(source: str, module: str) -> set[str]:
    tree = ast.parse(source, filename=f"{module}.py")
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_relative(module, node.level, node.module)
            if resolved is None:
                continue
            modules.add(resolved)
            modules.update(f"{resolved}.{alias.name}" for alias in node.names)
    return modules


def _imports(path: Path) -> set[str]:
    return _imports_from_source(
        path.read_text(encoding="utf-8"),
        _module_name(path),
    )


def _dependency_violations(module: str, source: str) -> list[str]:
    source_layer = _layer_for_module(module)
    allowed = _ALLOWED_LAYER_TARGETS.get(source_layer)
    if allowed is None:
        return []
    violations: list[str] = []
    for imported in _imports_from_source(source, module):
        target_layer = _internal_target(imported)
        if target_layer is None:
            continue
        if target_layer not in allowed:
            violations.append(
                f"forbidden dependency {source_layer} -> {target_layer} "
                f"in {module} ({imported})"
            )
            continue
        special = _SPECIAL_TARGETS.get((source_layer, target_layer))
        if special is not None:
            # Accept the parent package form (e.g. ``from pkg import errors``)
            # as well as the expanded submodule; the expanded name is checked
            # again and rejects a forbidden sibling.
            if not any(
                imported == prefix
                or imported.startswith(f"{prefix}.")
                or prefix.startswith(f"{imported}.")
                for prefix in special
            ):
                violations.append(f"forbidden module import {imported} in {module}")
    return violations


def _internal_target(module: str) -> str | None:
    if not module.startswith("mcppaw_qdrant."):
        return None
    parts = module.split(".")
    if len(parts) < 2 or parts[1] not in _INTERNAL_TARGETS:
        return None
    return parts[1]


def _top_level_imports(path: Path) -> set[str]:
    module = _module_name(path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_relative(module, node.level, node.module)
            if resolved is None:
                continue
            top_level = resolved.split(".", 1)[0]
            if top_level != "mcppaw_qdrant":
                names.add(top_level)
    return names


def test_layer_direction() -> None:
    for layer in sorted(LAYERS):
        assert (PACKAGE_ROOT / layer / "__init__.py").is_file(), f"missing package: {layer}"

    modules = _iter_modules()
    assert modules, "no source modules found"

    violations: list[str] = []
    for path in modules:
        violations.extend(
            _dependency_violations(
                _module_name(path),
                path.read_text(encoding="utf-8"),
            )
        )
    assert not violations, "\n".join(violations)

    if (PACKAGE_ROOT / "app.py").is_file():
        for path in modules:
            if _module_name(path) in {"mcppaw_qdrant.__main__", "mcppaw_qdrant.app"}:
                continue
            assert "mcppaw_qdrant.app" not in _imports(path), (
                f"only __main__ may import app: {_relative(path)}"
            )


def test_domain_layer_internal_imports() -> None:
    assert not _dependency_violations(
        "mcppaw_qdrant.domain.models",
        "from mcppaw_qdrant.domain.enums import RecordType\n",
    )
    assert _dependency_violations(
        "mcppaw_qdrant.domain.models",
        "from mcppaw_qdrant.config.models import AppConfig\n",
    )


def test_same_layer_imports_allowed() -> None:
    assert not _dependency_violations(
        "mcppaw_qdrant.config.loader",
        "from mcppaw_qdrant.config.models import AppConfig\n",
    )
    assert not _dependency_violations(
        "mcppaw_qdrant.storage.repository",
        "from mcppaw_qdrant.storage.documents import DocumentStore\n",
    )
    assert not _dependency_violations(
        "mcppaw_qdrant.lifecycle.service",
        "from mcppaw_qdrant.lifecycle.upload import upload_document\n",
    )
    assert not _dependency_violations(
        "mcppaw_qdrant.lifecycle.service",
        "from mcppaw_qdrant.retrieval.vectorization import VectorizationService\n",
    )
    assert _dependency_violations(
        "mcppaw_qdrant.config.loader",
        "from mcppaw_qdrant.storage.repository import VectorRepository\n",
    )
    assert _dependency_violations(
        "mcppaw_qdrant.lifecycle.service",
        "from mcppaw_qdrant.channels.ports import EmbeddingProvider\n",
    )
    assert _dependency_violations(
        "mcppaw_qdrant.retrieval.search",
        "from mcppaw_qdrant.chunking.chunker import chunk\n",
    )
    assert _dependency_violations(
        "mcppaw_qdrant.retrieval.search",
        "from mcppaw_qdrant.lifecycle.service import DocumentLifecycleService\n",
    )


def test_relative_import_resolution() -> None:
    forbidden = _dependency_violations(
        "mcppaw_qdrant.lifecycle.service",
        "from ..channels import EmbeddingProvider\n",
    )
    assert any("lifecycle -> channels" in item for item in forbidden)

    forbidden_from_init = _dependency_violations(
        "mcppaw_qdrant.lifecycle.__init__",
        "from ..channels import __doc__ as _ch\n",
    )
    assert any("lifecycle -> channels" in item for item in forbidden_from_init)

    allowed = _dependency_violations(
        "mcppaw_qdrant.lifecycle.service",
        "from ..storage import VectorRepository\n",
    )
    assert not allowed


def test_only_transport_imports_mcp() -> None:
    for path in _iter_modules():
        for name in _top_level_imports(path):
            if name in {"mcp", "starlette", "uvicorn"}:
                assert _layer(path) == "transport", (
                    f"{name} imported outside transport: {_relative(path)}"
                )


def test_only_storage_imports_qdrant_client() -> None:
    for path in _iter_modules():
        for name in _top_level_imports(path):
            if name == "qdrant_client":
                assert _layer(path) == "storage", (
                    f"qdrant_client imported outside storage: {_relative(path)}"
                )


def test_only_channels_imports_httpx() -> None:
    for path in _iter_modules():
        for name in _top_level_imports(path):
            if name == "httpx":
                assert _layer(path) == "channels", (
                    f"httpx imported outside channels: {_relative(path)}"
                )


def test_config_only_reads_env_and_toml() -> None:
    violations: list[str] = []
    for path in _iter_modules():
        if _layer(path) == "config":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if (
                    isinstance(node.value, ast.Name)
                    and node.value.id == "os"
                    and node.attr == "environ"
                ):
                    violations.append(f"os.environ in {_relative(path)}")
            elif isinstance(node, ast.Call):
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "os"
                    and func.attr == "getenv"
                ):
                    violations.append(f"os.getenv in {_relative(path)}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "tomllib" or alias.name.startswith("tomllib."):
                        violations.append(f"tomllib in {_relative(path)}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module == "os":
                    if any(alias.name == "getenv" for alias in node.names):
                        violations.append(f"os.getenv import in {_relative(path)}")
                if node.level == 0 and node.module is not None:
                    if node.module == "tomllib" or node.module.startswith("tomllib."):
                        violations.append(f"tomllib in {_relative(path)}")
    assert not violations, "\n".join(violations)


def test_only_logging_configures_handlers() -> None:
    violations: list[str] = []
    for path in _iter_modules():
        if _module_name(path) == "mcppaw_qdrant.runtime.logging":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in {
                "addHandler",
                "basicConfig",
                "dictConfig",
                "fileConfig",
            }:
                violations.append(f"{func.attr} in {_relative(path)}")
    assert not violations, "\n".join(violations)
