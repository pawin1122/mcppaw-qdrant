"""Security invariants for production source."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src" / "mcppaw_qdrant"

_DANGEROUS_MODULES = frozenset(
    {"ctypes", "marshal", "multiprocessing", "pickle", "pty", "shelve", "subprocess"}
)
_DANGEROUS_BUILTINS = frozenset({"__import__", "compile", "eval", "exec"})
_OS_DANGEROUS = frozenset({"popen", "system"})
_MODEL_RUNTIMES = frozenset(
    {"fastembed", "onnxruntime", "sentence_transformers", "torch", "transformers"}
)
_ADDRESS_EXEMPT = frozenset({"runtime/redact.py"})
_TOKEN_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
)
_PRIVATE_IPV4 = re.compile(
    r"(?<![\d.])("
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r"|169\.254\.\d{1,3}\.\d{1,3}"
    r")(?![\d.])"
)
_PRIVATE_IPV6 = re.compile(r"(?i)(?<![\w:])(?:f[cd][0-9a-f]{2}:|fe[89ab][0-9a-f]:)")
_LOCAL_HOST = re.compile(
    r"(?i)\b[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(?:local|lan|internal)\b"
)


def _iter_modules() -> list[Path]:
    return sorted(PACKAGE_ROOT.rglob("*.py"))


def _top_level_imports(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".", 1)[0])
    return names


def _is_os_exec(name: str) -> bool:
    return name.startswith("exec")


def _call_violations(source: str, label: str) -> list[str]:
    tree = ast.parse(source, filename=label)
    aliases: dict[str, str] = {}
    imported_os: set[str] = set()
    imported_builtins: set[str] = set()
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level = alias.name.split(".", 1)[0]
                aliases[alias.asname or top_level] = top_level
                if top_level in _DANGEROUS_MODULES:
                    violations.append(f"import {alias.name} in {label}")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top_level = node.module.split(".", 1)[0]
            if top_level in _DANGEROUS_MODULES:
                violations.append(f"from {node.module} in {label}")
            for alias in node.names:
                local = alias.asname or alias.name
                if top_level == "os" and (
                    alias.name in _OS_DANGEROUS or _is_os_exec(alias.name)
                ):
                    imported_os.add(local)
                    violations.append(f"from os import {alias.name} in {label}")
                elif top_level == "builtins" and alias.name in _DANGEROUS_BUILTINS:
                    imported_builtins.add(local)
                    violations.append(f"from builtins import {alias.name} in {label}")

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in _DANGEROUS_BUILTINS:
                violations.append(f"{func.id}() in {label}")
            elif func.id in imported_os:
                violations.append(f"{func.id}() from os in {label}")
            elif func.id in imported_builtins:
                violations.append(f"{func.id}() from builtins in {label}")
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            local = func.value.id
            module = aliases.get(local, local)
            if module == "os" and (
                func.attr in _OS_DANGEROUS or _is_os_exec(func.attr)
            ):
                violations.append(f"{local}.{func.attr}() in {label}")
            elif module == "builtins" and func.attr in _DANGEROUS_BUILTINS:
                violations.append(f"{local}.{func.attr}() in {label}")
            elif module == "subprocess":
                violations.append(f"{local}.{func.attr}() in {label}")
        for keyword in node.keywords:
            if (
                keyword.arg == "shell"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is True
            ):
                violations.append(f"shell=True in {label}")
    return violations


def _literal_violations(text: str, relative: str) -> list[str]:
    violations: list[str] = []
    for pattern in _TOKEN_PATTERNS:
        if pattern.search(text) is not None:
            violations.append(f"secret-like token in {relative}")
    if relative in _ADDRESS_EXEMPT:
        return violations
    if _PRIVATE_IPV4.search(text) is not None:
        violations.append(f"private/sensitive IPv4 literal in {relative}")
    if _PRIVATE_IPV6.search(text) is not None:
        violations.append(f"private IPv6 literal in {relative}")
    if _LOCAL_HOST.search(text) is not None:
        violations.append(f"local/internal hostname in {relative}")
    return violations


def test_no_dangerous_execution_sinks() -> None:
    violations: list[str] = []
    for path in _iter_modules():
        relative = path.relative_to(PACKAGE_ROOT)
        violations.extend(
            _call_violations(path.read_text(encoding="utf-8"), str(relative))
        )
    assert not violations, "\n".join(violations)


def test_no_hardcoded_secrets_or_private_hosts() -> None:
    violations: list[str] = []
    for path in _iter_modules():
        relative = path.relative_to(PACKAGE_ROOT)
        violations.extend(
            _literal_violations(path.read_text(encoding="utf-8"), str(relative))
        )
    assert not violations, "\n".join(violations)


def test_no_model_runtime_imports() -> None:
    violations: list[str] = []
    for path in _iter_modules():
        relative = path.relative_to(PACKAGE_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for name in _top_level_imports(tree):
            if name in _MODEL_RUNTIMES:
                violations.append(f"{name} imported in {relative}")
    assert not violations, "\n".join(violations)


def test_detects_dangerous_import_aliases() -> None:
    assert _call_violations("from os import system\n", "probe.py")
    assert _call_violations("from os import execv as run\nrun('/bin/x')\n", "probe.py")
    assert _call_violations("import os as o\no.system('x')\n", "probe.py")
    assert _call_violations("import os as o\no.execv('/bin/x', [])\n", "probe.py")
    assert _call_violations("import builtins as b\nb.eval('x')\n", "probe.py")
    assert _call_violations("from builtins import exec as e\ne('x')\n", "probe.py")
    assert _call_violations("import subprocess as sp\nsp.run(['x'])\n", "probe.py")
    assert not _call_violations("import os\nos.getcwd()\n", "probe.py")
    assert not _call_violations("import re\nre.compile('x')\n", "probe.py")


def test_detects_private_and_local_address_literals() -> None:
    assert _literal_violations("http://100.64.0.8", "probe.py")
    assert _literal_violations("http://169.254.1.2", "probe.py")
    assert _literal_violations("http://[fd00::1]", "probe.py")
    assert _literal_violations("http://nas.lan", "probe.py")
    assert not _literal_violations("http://127.0.0.1:6333", "probe.py")
    assert not _literal_violations("http://example.com", "probe.py")
