"""Architecture test: no stdout writes in production code.

``transport/stdio_guard.py`` owns stdout protection. ``__main__.py`` may write
stdout only inside CLI command functions named ``cmd_*``; serve-time stdout stays
guarded by ``stdio_guard``. Low-level bypasses are never allowed.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src" / "mcppaw_qdrant"
_EXEMPT = frozenset({"transport/stdio_guard.py"})
_CLI_ENTRY = "__main__.py"


def _relative(path: Path) -> str:
    return path.relative_to(PACKAGE_ROOT).as_posix()


def _is_sys_attr(node: ast.expr, names: frozenset[str]) -> bool:
    current: ast.expr = node
    while isinstance(current, ast.Attribute):
        if (
            current.attr in names
            and isinstance(current.value, ast.Name)
            and current.value.id == "sys"
        ):
            return True
        current = current.value
    return False


def _is_stdout_fd(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        value = node.value
        return isinstance(value, int) and not isinstance(value, bool) and value == 1
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fileno"
        and _is_sys_attr(node.func.value, frozenset({"stdout"}))
    )


class _StdoutVisitor(ast.NodeVisitor):
    def __init__(self, relative: str, allow_cmd_stdout: bool) -> None:
        self.relative = relative
        self.allow_cmd_stdout = allow_cmd_stdout
        self.stack: list[str] = []
        self.violations: list[str] = []

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _allowed_stdout(self) -> bool:
        return (
            self.allow_cmd_stdout
            and bool(self.stack)
            and self.stack[-1].startswith("cmd_")
        )

    def _is_os_write_stdout(self, node: ast.Call) -> bool:
        func = node.func
        if not (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "os"
            and func.attr == "write"
        ):
            return False
        if node.args and _is_stdout_fd(node.args[0]):
            return True
        return any(
            keyword.arg == "fd" and _is_stdout_fd(keyword.value)
            for keyword in node.keywords
        )

    def _is_getattr_stdout(self, node: ast.Call) -> bool:
        func = node.func
        if not (isinstance(func, ast.Name) and func.id == "getattr"):
            return False
        if len(node.args) < 2:
            return False
        first, second = node.args[0], node.args[1]
        return (
            isinstance(first, ast.Name)
            and first.id == "sys"
            and isinstance(second, ast.Constant)
            and isinstance(second.value, str)
            and second.value in {"stdout", "__stdout__"}
        )

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name) and func.id == "print":
            if not self._allowed_stdout():
                self.violations.append(f"print in {self.relative}")
        elif (
            isinstance(func, ast.Attribute)
            and func.attr == "write"
            and _is_sys_attr(func.value, frozenset({"stdout"}))
        ):
            if not self._allowed_stdout():
                self.violations.append(f"sys.stdout.write in {self.relative}")
        elif self._is_os_write_stdout(node):
            self.violations.append(f"os.write(stdout) in {self.relative}")
        elif self._is_getattr_stdout(node):
            self.violations.append(f"getattr(sys, stdout) in {self.relative}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (
            node.attr == "__stdout__"
            and isinstance(node.value, ast.Name)
            and node.value.id == "sys"
        ):
            self.violations.append(f"sys.__stdout__ in {self.relative}")
        self.generic_visit(node)


def _violations(source: str, relative: str) -> list[str]:
    tree = ast.parse(source, filename=relative)
    visitor = _StdoutVisitor(relative, allow_cmd_stdout=relative == _CLI_ENTRY)
    visitor.visit(tree)
    return visitor.violations


def test_no_print_calls() -> None:
    violations: list[str] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        relative = _relative(path)
        if relative in _EXEMPT:
            continue
        violations.extend(_violations(path.read_text(encoding="utf-8"), relative))
    assert not violations, "\n".join(violations)


def test_stdout_rules_self_check() -> None:
    assert not _violations(
        "def cmd_config_check():\n    print('{}')\n",
        _CLI_ENTRY,
    )
    assert _violations(
        "def main():\n    print('x')\n",
        _CLI_ENTRY,
    )
    assert _violations(
        "def cmd_config_check():\n    import os\n    os.write(1, b'x')\n",
        _CLI_ENTRY,
    )
    assert _violations(
        "def cmd_config_check():\n    import sys\n"
        "    getattr(sys, 'stdout').write('x')\n",
        _CLI_ENTRY,
    )
    assert _violations(
        "import sys\nsys.__stdout__.write('x')\n",
        "some_module.py",
    )
    assert _violations(
        "def main():\n    import sys\n    sys.stdout.write('x')\n",
        "some_module.py",
    )
