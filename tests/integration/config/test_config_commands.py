"""Integration tests for ``config init`` / ``config check`` / ``config export``."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest import mock

import pytest

from mcppaw_qdrant.__main__ import main
from mcppaw_qdrant.config.loader import CliOverrides, load_config

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests" / "fixtures" / "configs"
MINIMAL = FIXTURES / "minimal.toml"


def _run(
    args: list[str],
    *,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    base = {key: value for key, value in os.environ.items() if not key.startswith("MCPPAW_")}
    if env:
        base.update(env)
    return subprocess.run(
        [sys.executable, "-m", "mcppaw_qdrant", *args],
        capture_output=True,
        text=True,
        env=base,
        cwd=ROOT,
        timeout=60,
        check=False,
    )


def _flatten(value: object, prefix: str = "") -> set[str]:
    if isinstance(value, dict):
        flattened: set[str] = set()
        for key, item in value.items():
            flattened |= _flatten(item, f"{prefix}.{key}" if prefix else str(key))
        return flattened
    if isinstance(value, list):
        flattened = set()
        for index, item in enumerate(value):
            flattened |= _flatten(item, f"{prefix}[{index}]")
        return flattened
    return {prefix}


def test_config_check_exit_codes(tmp_path: Path) -> None:
    valid = _run(["config", "check", "--config", str(MINIMAL), "--json"])
    assert valid.returncode == 0, valid.stderr
    report = json.loads(valid.stdout)
    assert report["ok"] is True
    assert report["config_path"].endswith("minimal.toml")
    assert report["collection"].startswith("mcppaw_")
    assert report["data_space_id"] is None
    assert report["secrets"] == {
        "qdrant.api_key": "unset",
        "channels[].api_key": "unset",
    }

    invalid = _run(
        [
            "config",
            "check",
            "--config",
            str(FIXTURES / "invalid_unknown_key.toml"),
            "--json",
        ]
    )
    assert invalid.returncode == 2
    failed = json.loads(invalid.stdout)
    assert failed["ok"] is False
    assert failed["errors"]

    missing = _run(
        [
            "config",
            "check",
            "--config",
            str(tmp_path / "missing.toml"),
            "--json",
        ]
    )
    assert missing.returncode == 2
    assert json.loads(missing.stdout)["ok"] is False

    env_missing = tmp_path / "env-missing.toml"
    env_case = _run(
        ["config", "check", "--json"],
        env={"MCPPAW_CONFIG": str(env_missing)},
    )
    assert env_case.returncode == 2
    assert json.loads(env_case.stdout)["config_path"] == str(env_missing.resolve())

    top_level = tmp_path / "top-level-unknown.toml"
    top_level.write_text(
        "unknown_setting = 1\n" + MINIMAL.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    unknown = _run(
        ["config", "check", "--config", str(top_level), "--json"]
    )
    assert unknown.returncode == 2
    unknown_report = json.loads(unknown.stdout)
    assert unknown_report["ok"] is False
    assert "unknown_setting" in unknown_report["errors"][0]["message"]

    human = _run(["config", "check", "--config", str(MINIMAL)])
    assert human.returncode == 0
    assert "[PASS]" in human.stdout
    assert "退出码：0" in human.stdout

    human_failed = _run(
        ["config", "check", "--config", str(FIXTURES / "invalid_timeout_hierarchy.toml")]
    )
    assert human_failed.returncode == 2
    assert "[FAIL]" in human_failed.stderr
    assert "Traceback" not in human_failed.stderr


def test_config_init_placeholders(tmp_path: Path) -> None:
    target = tmp_path / "cfg" / "config.toml"
    result = _run(["config", "init", "--path", str(target)])
    assert result.returncode == 0, result.stderr
    assert target.is_file()
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert stat.S_IMODE(target.parent.stat().st_mode) == 0o700

    content = target.read_text(encoding="utf-8")
    tomllib.loads(content)
    assert "<知识库名>" in content
    assert "YOUR_QDRANT_HOST" in content
    assert "not-a-real-secret" not in content

    template = tomllib.loads(
        (ROOT / "src" / "mcppaw_qdrant" / "config" / "template.toml").read_text(
            encoding="utf-8"
        )
    )
    example = tomllib.loads(
        (ROOT / "config" / "config.example.toml").read_text(encoding="utf-8")
    )
    assert _flatten(template) == _flatten(example)

    unchecked = _run(["config", "check", "--config", str(target), "--json"])
    assert unchecked.returncode == 2
    assert json.loads(unchecked.stdout)["ok"] is False


def test_config_export_redacted(tmp_path: Path) -> None:
    config_path = tmp_path / "full.toml"
    config_path.write_bytes((FIXTURES / "full.toml").read_bytes())
    output = tmp_path / "exported.toml"
    env = {
        "MCPPAW_TEST_QDRANT_KEY": "qdrant-fake-secret",
        "MCPPAW_TEST_EMBEDDING_KEY": "embedding-fake-secret",
    }
    result = _run(
        [
            "config",
            "export",
            "--redacted",
            "--config",
            str(config_path),
            "--output",
            str(output),
        ],
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    exported = output.read_text(encoding="utf-8")
    assert "<CONFIGURED_SECRET_REMOVED>" in exported
    assert "qdrant-fake-secret" not in exported
    assert "embedding-fake-secret" not in exported

    reloaded = _run(["config", "check", "--config", str(output), "--json"])
    assert reloaded.returncode == 0, reloaded.stderr
    report = json.loads(reloaded.stdout)
    assert report["ok"] is True
    assert report["warnings"]


def test_config_export_tightens_existing_parent(tmp_path: Path) -> None:
    config_path = tmp_path / "full.toml"
    config_path.write_bytes((FIXTURES / "full.toml").read_bytes())
    shared = tmp_path / "export-dir"
    shared.mkdir()
    os.chmod(shared, 0o755)
    output = shared / "exported.toml"
    env = {
        "MCPPAW_TEST_QDRANT_KEY": "qdrant-fake-secret",
        "MCPPAW_TEST_EMBEDDING_KEY": "embedding-fake-secret",
    }
    result = _run(
        [
            "config",
            "export",
            "--redacted",
            "--config",
            str(config_path),
            "--output",
            str(output),
        ],
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert stat.S_IMODE(shared.stat().st_mode) == 0o700


def test_config_init_permissions_and_force(tmp_path: Path) -> None:
    target = tmp_path / "cfg" / "config.toml"
    assert _run(["config", "init", "--path", str(target)]).returncode == 0
    assert stat.S_IMODE(target.stat().st_mode) == 0o600

    repeated = _run(["config", "init", "--path", str(target)])
    assert repeated.returncode == 2
    assert "已存在" in repeated.stderr

    forced = _run(["config", "init", "--path", str(target), "--force"])
    assert forced.returncode == 0
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_config_check_json_no_network(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in list(os.environ):
        if name.startswith("MCPPAW_"):
            monkeypatch.delenv(name)
    with mock.patch("socket.socket.connect", side_effect=AssertionError("network")):
        code = main(["config", "check", "--config", str(MINIMAL), "--json"])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True


def test_config_export_redacted_reloadable(tmp_path: Path) -> None:
    config_path = tmp_path / "full.toml"
    config_path.write_bytes((FIXTURES / "full.toml").read_bytes())
    output = tmp_path / "exported.toml"
    env = {
        "MCPPAW_TEST_QDRANT_KEY": "qdrant-fake-secret",
        "MCPPAW_TEST_EMBEDDING_KEY": "embedding-fake-secret",
    }
    assert (
        _run(
            [
                "config",
                "export",
                "--redacted",
                "--config",
                str(config_path),
                "--output",
                str(output),
            ],
            env=env,
        ).returncode
        == 0
    )
    reloaded = load_config(cli=CliOverrides(config_path=output), env={})
    original = load_config(cli=CliOverrides(config_path=config_path), env=env)
    assert reloaded.knowledge_base.name == original.knowledge_base.name
    assert reloaded.qdrant.url == original.qdrant.url
    assert reloaded.embedding.model == original.embedding.model
    assert reloaded.embedding.dim == original.embedding.dim
    assert [channel.name for channel in reloaded.channels] == [
        channel.name for channel in original.channels
    ]
    assert reloaded.instance.id == original.instance.id
    assert reloaded.qdrant.api_key is None
    assert reloaded.channels[0].api_key is None


def test_config_check_dim_zero_data_space_null() -> None:
    result = _run(["config", "check", "--config", str(MINIMAL), "--json"])
    assert result.returncode == 0
    report = json.loads(result.stdout)
    assert report["data_space_id"] is None
    assert any("dim" in warning["reason"] for warning in report["warnings"])
