"""Unit tests for configuration loading, merging, and two-phase construction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcppaw_qdrant import __version__
from mcppaw_qdrant.config.collection import resolve_collection
from mcppaw_qdrant.config.dataspace import (
    build_fingerprint_from_config,
    resolve_dataspace,
)
from mcppaw_qdrant.config.loader import (
    CliOverrides,
    export_redacted,
    load_config,
    load_config_detailed,
)
from mcppaw_qdrant.runtime.errors import ConfigError

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "configs"
MINIMAL = FIXTURES / "minimal.toml"


def _default_env() -> dict[str, str]:
    channels = [
        {
            "name": "embedding-primary",
            "base_url": "http://127.0.0.1:18080",
            "protocol": "openai_embeddings",
            "capabilities": ["embedding"],
            "embedding_model": "fake-embedding-model",
            "embedding_dim": 0,
        }
    ]
    return {
        "MCPPAW_KNOWLEDGE_BASE__NAME": "团队知识库",
        "MCPPAW_QDRANT__URL": "http://127.0.0.1:6333",
        "MCPPAW_CHANNELS": json.dumps(channels, ensure_ascii=False),
        "MCPPAW_EMBEDDING__CHANNEL": "embedding-primary",
        "MCPPAW_EMBEDDING__MODEL": "fake-embedding-model",
        "MCPPAW_EMBEDDING__DIM": "0",
    }


def test_precedence_cli_env_toml_default(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        MINIMAL.read_text(encoding="utf-8") + "\n[http]\nport = 8000\n",
        encoding="utf-8",
    )

    with_cli = load_config(
        cli=CliOverrides(config_path=path, set_values=("http.port=8002",)),
        env={"MCPPAW_HTTP__PORT": "8001"},
        cwd=tmp_path,
    )
    assert with_cli.http.port == 8002

    env_only = load_config(
        cli=CliOverrides(config_path=path),
        env={"MCPPAW_HTTP__PORT": "8001"},
        cwd=tmp_path,
    )
    assert env_only.http.port == 8001

    toml_only = load_config(
        cli=CliOverrides(config_path=path),
        env={},
        cwd=tmp_path,
    )
    assert toml_only.http.port == 8000

    path.write_text(MINIMAL.read_text(encoding="utf-8"), encoding="utf-8")
    default_only = load_config(cli=CliOverrides(config_path=path), env={}, cwd=tmp_path)
    assert default_only.http.port == 8787


def test_unknown_key_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config(
            cli=CliOverrides(config_path=FIXTURES / "invalid_unknown_key.toml"),
            env={},
        )
    message = excinfo.value.message
    assert "qdrant.unknown_key" in message
    assert "未知配置键" in message

    top_level_scalar = tmp_path / "top-level-scalar.toml"
    top_level_scalar.write_text(
        "unknown_setting = 1\n" + MINIMAL.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as scalar_error:
        load_config(cli=CliOverrides(config_path=top_level_scalar), env={})
    assert "unknown_setting" in scalar_error.value.message
    assert "未知顶层配置键/表" in scalar_error.value.message

    top_level_table = tmp_path / "top-level-table.toml"
    top_level_table.write_text(
        MINIMAL.read_text(encoding="utf-8") + "\n[embeddding]\nmodel = \"x\"\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as table_error:
        load_config(cli=CliOverrides(config_path=top_level_table), env={})
    assert "embeddding" in table_error.value.message
    assert "未知顶层配置键/表" in table_error.value.message


def test_validation_error_keeps_field_and_source(tmp_path: Path) -> None:
    invalid_collection = tmp_path / "invalid-collection.toml"
    invalid_collection.write_text(
        MINIMAL.read_text(encoding="utf-8").replace(
            'url = "http://127.0.0.1:6333"',
            'url = "http://127.0.0.1:6333"\ncollection = "bad name!"',
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as excinfo:
        load_config(cli=CliOverrides(config_path=invalid_collection), env={})
    message = excinfo.value.message
    assert "qdrant.collection（来源：toml）" in message
    assert "qdrant（来源" not in message

    with pytest.raises(ConfigError) as cli_error:
        load_config(
            cli=CliOverrides(
                config_path=MINIMAL,
                set_values=("http.port=abc",),
            ),
            env={},
        )
    assert "http.port（来源：cli）" in cli_error.value.message
    assert "不是合法整数" in cli_error.value.message


def test_chunk_alias_normalized_and_exported(tmp_path: Path) -> None:
    path = tmp_path / "aliases.toml"
    path.write_text(
        MINIMAL.read_text(encoding="utf-8")
        + "\n[chunk]\nsize = 800\noverlap = 100\n"
        "min_size = 100\nmax_size = 2000\n",
        encoding="utf-8",
    )
    config = load_config_detailed(
        cli=CliOverrides(config_path=path),
        env={},
        apply_permissions=False,
    ).config
    assert config.chunk.min_size == 100
    assert config.chunk.max_size == 2000

    output = tmp_path / "exported.toml"
    export_redacted(config=config, output=output)
    text = output.read_text(encoding="utf-8")
    assert "min = 100" in text
    assert "max = 2000" in text
    assert "min_size" not in text
    assert "max_size" not in text

    duplicate = tmp_path / "duplicate-alias.toml"
    duplicate.write_text(
        MINIMAL.read_text(encoding="utf-8")
        + "\n[chunk]\nmin = 100\nmin_size = 100\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as duplicate_error:
        load_config(cli=CliOverrides(config_path=duplicate), env={})
    assert "chunk.min" in duplicate_error.value.message
    assert "同时出现" in duplicate_error.value.message


def test_invalid_stdio_stdout_fixture_rejected() -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config(
            cli=CliOverrides(config_path=FIXTURES / "invalid_stdio_stdout.toml"),
            env={},
        )
    message = excinfo.value.message
    assert "log.destination" in message
    assert "stdout" in message


def test_error_summary_max_20_sorted(tmp_path: Path) -> None:
    extra = "\n".join(f"extra_{index:02d} = 1" for index in range(25))
    path = tmp_path / "many-errors.toml"
    path.write_text(
        MINIMAL.read_text(encoding="utf-8").replace(
            'url = "http://127.0.0.1:6333"',
            'url = "http://127.0.0.1:6333"\n' + extra,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as excinfo:
        load_config(cli=CliOverrides(config_path=path), env={})
    message = excinfo.value.message
    assert message.count("配置错误：") == 20
    assert "其余 5 条省略" in message
    assert "qdrant.extra_19" in message
    assert "qdrant.extra_20" not in message
    keys = [
        line.split("（来源")[0]
        for line in message.splitlines()
        if line.startswith("配置错误：")
    ]
    assert keys == sorted(keys)


def test_two_phase_appconfig_construction() -> None:
    loaded = load_config_detailed(
        cli=CliOverrides(config_path=MINIMAL),
        env={},
        apply_permissions=False,
    )
    config = loaded.config
    assert config.config_path == MINIMAL.resolve()
    assert config.config_sources
    assert len(config.instance_id) == 36
    assert config.instance_id == config.instance_id.lower()
    assert config.program_version == __version__
    assert {
        "config_path",
        "config_sources",
        "instance_id",
        "program_version",
    } <= config.model_fields_set
    assert config.qdrant.url == "http://127.0.0.1:6333"


def test_load_config_end_to_end_default_and_explicit(tmp_path: Path) -> None:
    explicit = load_config_detailed(
        cli=CliOverrides(config_path=MINIMAL),
        env={},
        cwd=tmp_path,
        apply_permissions=False,
    ).config
    assert explicit.knowledge_base.name == "团队知识库"
    assert explicit.qdrant.url == "http://127.0.0.1:6333"

    missing_default = tmp_path / "missing" / "config.toml"
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            "mcppaw_qdrant.config.loader.default_config_path",
            lambda: missing_default,
        )
        loaded = load_config_detailed(
            cli=CliOverrides(),
            env=_default_env(),
            cwd=tmp_path,
            apply_permissions=False,
        )
    finally:
        monkeypatch.undo()
    assert loaded.config.knowledge_base.name == "团队知识库"
    assert any("默认配置文件不存在" in warning.reason for warning in loaded.warnings)


def test_dim_zero_allowed() -> None:
    config = load_config_detailed(
        cli=CliOverrides(config_path=MINIMAL),
        env={},
        apply_permissions=False,
    ).config
    assert config.embedding.dim == 0
    collection = resolve_collection(
        knowledge_base_name=config.knowledge_base.name,
        override=config.qdrant.collection,
    )
    identity = resolve_dataspace(
        config=config,
        collection=collection,
        fingerprint=build_fingerprint_from_config(config),
    )
    assert identity.dim == 0
    assert identity.data_space_id is None


def test_explicit_path_missing_fails_and_default_missing_warns(
    tmp_path: Path,
) -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config(
            cli=CliOverrides(config_path=tmp_path / "missing.toml"),
            env={},
            cwd=tmp_path,
        )
    assert "配置文件不存在" in excinfo.value.message

    missing_default = tmp_path / "missing" / "config.toml"
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            "mcppaw_qdrant.config.loader.default_config_path",
            lambda: missing_default,
        )
        loaded = load_config_detailed(
            cli=CliOverrides(),
            env=_default_env(),
            cwd=tmp_path,
            apply_permissions=False,
        )
    finally:
        monkeypatch.undo()
    assert any(
        warning.key == "config_path" and "默认配置文件不存在" in warning.reason
        for warning in loaded.warnings
    )


def test_load_config_secret_placeholder_end_to_end() -> None:
    env = {
        "MCPPAW_TEST_QDRANT_KEY": "qdrant-fake",
        "MCPPAW_TEST_EMBEDDING_KEY": "embedding-fake",
    }
    config = load_config_detailed(
        cli=CliOverrides(config_path=FIXTURES / "full.toml"),
        env=env,
        apply_permissions=False,
    ).config
    assert config.qdrant.api_key is not None
    assert config.qdrant.api_key.get_secret_value() == "qdrant-fake"
    assert config.channels[0].api_key is not None
    assert config.channels[0].api_key.get_secret_value() == "embedding-fake"

    with pytest.raises(ConfigError) as excinfo:
        load_config(
            cli=CliOverrides(config_path=FIXTURES / "full.toml"),
            env={},
        )
    message = excinfo.value.message
    assert "MCPPAW_TEST_QDRANT_KEY" in message
    assert "MCPPAW_TEST_EMBEDDING_KEY" in message
