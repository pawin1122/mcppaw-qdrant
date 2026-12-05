"""Tests for URL normalization, data-space IDs, and instance IDs."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcppaw_qdrant.config.collection import resolve_collection
from mcppaw_qdrant.config.dataspace import (
    build_fingerprint_from_config,
    normalize_qdrant_url,
    resolve_dataspace,
    resolve_instance_id,
)
from mcppaw_qdrant.config.loader import CliOverrides, load_config_detailed
from mcppaw_qdrant.config.models import (
    AppConfig,
    Capability,
    ChannelConfig,
    ChannelProtocol,
    EmbeddingConfig,
    InstanceConfig,
    QdrantConfig,
)
from mcppaw_qdrant.domain.constants import TEXT_NORMALIZATION_ID
from mcppaw_qdrant.domain.enums import DistanceMetric
from mcppaw_qdrant.domain.fingerprints import (
    JSONValue,
    canonical_json,
    embedding_fingerprint_hash,
    sha256_hex,
)
from mcppaw_qdrant.domain.ids import instance_id_for

CONFIG_PATH = Path("/tmp/mcppaw-unit-test/config.toml")
COLLECTION = "mcppaw_kb_ec4fc4861953"
MODEL = "test-embedding-model"


def _app_config(
    *,
    url: str = "http://127.0.0.1:6333/",
    collection: str = "",
    distance: DistanceMetric = DistanceMetric.COSINE,
    dim: int = 1024,
    instance_id: str = "",
    embedding_channel: str = "embedding-main",
) -> AppConfig:
    """Build a real AppConfig shell for the pure dataspace functions.

    ``model_construct`` skips the AppConfig-level cross-field validator (owned
    by ``config.models``); every nested model is constructed and validated.
    """
    channel = ChannelConfig(
        name="embedding-main",
        base_url="http://127.0.0.1:11434/base",
        protocol=ChannelProtocol("openai_embeddings"),
        capabilities=frozenset({Capability("embedding")}),
        embedding_model=MODEL,
    )
    embedding = EmbeddingConfig(
        channel=embedding_channel,
        model=MODEL,
        dim=dim,
        revision="rev-1",
        quantization="q8",
        query_prefix="query: ",
        document_prefix="passage: ",
        max_length=512,
        normalize=True,
    )
    qdrant = QdrantConfig(url=url, collection=collection, distance=distance)
    return AppConfig.model_construct(
        instance=InstanceConfig(id=instance_id),
        qdrant=qdrant,
        channels=(channel,),
        embedding=embedding,
        config_path=CONFIG_PATH,
    )


def test_url_normalization() -> None:
    assert normalize_qdrant_url("HTTP://Qdrant.LOCAL:6333/") == "http://qdrant.local:6333"
    assert normalize_qdrant_url("http://127.0.0.1:80") == "http://127.0.0.1"
    assert normalize_qdrant_url("https://host:443/") == "https://host"
    assert normalize_qdrant_url("http://[::1]:6333/") == "http://[::1]:6333"
    assert normalize_qdrant_url("http://host") == "http://host"
    for url in (
        "HTTP://Qdrant.LOCAL:6333/",
        "http://127.0.0.1:80",
        "https://host:443/",
        "http://[::1]:6333/",
        "http://host:6333",
    ):
        normalized = normalize_qdrant_url(url)
        assert normalize_qdrant_url(normalized) == normalized
    for invalid in (
        "",
        "ftp://host",
        "host:6333",
        "http://user:pass@host",
        "http://@host",
        "http://host/path",
        "http://host/?query=1",
        "http://host#fragment",
        "http://",
        "http://host:70000",
        "http://host:not-a-port",
    ):
        with pytest.raises(ValueError):
            normalize_qdrant_url(invalid)


def test_data_space_id_stable() -> None:
    config = _app_config()
    fingerprint = build_fingerprint_from_config(config)
    first = resolve_dataspace(config=config, collection=COLLECTION, fingerprint=fingerprint)
    second = resolve_dataspace(
        config=_app_config(url="http://127.0.0.1:6333"),
        collection=COLLECTION,
        fingerprint=build_fingerprint_from_config(_app_config()),
    )
    assert first.data_space_id is not None
    assert first.data_space_id == second.data_space_id
    assert len(first.data_space_id) == 16
    assert set(first.data_space_id) <= frozenset("0123456789abcdef")
    assert first.endpoint == "http://127.0.0.1:6333"
    assert first.embedding_fingerprint_hash == embedding_fingerprint_hash(fingerprint)
    assert first.distance is DistanceMetric.COSINE
    assert first.vector_name == "dense"
    assert first.schema_version == 1
    assert first.dim == 1024
    canonical: dict[str, JSONValue] = {
        "endpoint": "http://127.0.0.1:6333",
        "collection": COLLECTION,
        "embedding_fingerprint_hash": embedding_fingerprint_hash(fingerprint),
        "distance": "Cosine",
        "vector_name": "dense",
        "schema_version": 1,
    }
    assert first.data_space_id == sha256_hex(canonical_json(canonical))[:16]

    other_collection = resolve_dataspace(
        config=config, collection="another_collection", fingerprint=fingerprint
    )
    assert other_collection.data_space_id != first.data_space_id
    other_dim = build_fingerprint_from_config(config, dim=768)
    assert (
        resolve_dataspace(config=config, collection=COLLECTION, fingerprint=other_dim).data_space_id
        != first.data_space_id
    )
    dot = resolve_dataspace(
        config=_app_config(distance=DistanceMetric.DOT),
        collection=COLLECTION,
        fingerprint=build_fingerprint_from_config(_app_config(distance=DistanceMetric.DOT)),
    )
    assert dot.data_space_id != first.data_space_id

    zero_dim = resolve_dataspace(
        config=_app_config(dim=0),
        collection=COLLECTION,
        fingerprint=build_fingerprint_from_config(_app_config(dim=0)),
    )
    assert zero_dim.data_space_id is None
    assert zero_dim.dim == 0


def test_instance_id_stable() -> None:
    first = resolve_instance_id(config=_app_config(), collection=COLLECTION, hostname="host-a")
    again = resolve_instance_id(config=_app_config(), collection=COLLECTION, hostname="host-a")
    assert first == again
    seed = f"{CONFIG_PATH.resolve()}|host-a|http://127.0.0.1:6333|{COLLECTION}"
    assert first == instance_id_for(seed)
    assert "host-a" not in first

    other_host = resolve_instance_id(
        config=_app_config(), collection=COLLECTION, hostname="host-b"
    )
    assert other_host != first
    other_collection = resolve_instance_id(
        config=_app_config(), collection="another_collection", hostname="host-a"
    )
    assert other_collection != first

    explicit = "01234567-89AB-CDEF-0123-456789ABCDEF"
    explicit_id = resolve_instance_id(
        config=_app_config(instance_id=explicit), collection=COLLECTION
    )
    assert explicit_id == explicit.lower()
    with pytest.raises(ValueError):
        resolve_instance_id(config=_app_config(instance_id="not-a-uuid"), collection=COLLECTION)


def test_build_fingerprint_from_config() -> None:
    config = _app_config()
    fingerprint = build_fingerprint_from_config(config)
    assert fingerprint.provider == "openai_embeddings"
    assert fingerprint.model == MODEL
    assert fingerprint.revision == "rev-1"
    assert fingerprint.quantization == "q8"
    assert fingerprint.dim == 1024
    assert fingerprint.normalize is True
    assert fingerprint.query_prefix == "query: "
    assert fingerprint.document_prefix == "passage: "
    assert fingerprint.max_length == 512
    assert fingerprint.text_normalization == TEXT_NORMALIZATION_ID

    probed = build_fingerprint_from_config(config, dim=768)
    assert probed.dim == 768
    assert fingerprint.dim == 1024
    with pytest.raises(ValueError):
        build_fingerprint_from_config(_app_config(embedding_channel="missing-channel"))


def test_dual_instance_data_space_and_instance_id() -> None:
    fixtures = Path(__file__).resolve().parents[2] / "fixtures" / "configs"
    config_a = load_config_detailed(
        cli=CliOverrides(config_path=fixtures / "dual_instance_a.toml"),
        env={},
        apply_permissions=False,
    ).config
    config_b = load_config_detailed(
        cli=CliOverrides(config_path=fixtures / "dual_instance_b.toml"),
        env={},
        apply_permissions=False,
    ).config

    collection_a = resolve_collection(
        knowledge_base_name=config_a.knowledge_base.name,
        override=config_a.qdrant.collection,
    )
    collection_b = resolve_collection(
        knowledge_base_name=config_b.knowledge_base.name,
        override=config_b.qdrant.collection,
    )
    assert collection_a == collection_b

    identity_a = resolve_dataspace(
        config=config_a,
        collection=collection_a,
        fingerprint=build_fingerprint_from_config(config_a),
    )
    identity_b = resolve_dataspace(
        config=config_b,
        collection=collection_b,
        fingerprint=build_fingerprint_from_config(config_b),
    )
    assert identity_a.data_space_id is not None
    assert identity_a.data_space_id == identity_b.data_space_id

    instance_a = resolve_instance_id(
        config=config_a,
        collection=collection_a,
        hostname="test-host",
    )
    instance_b = resolve_instance_id(
        config=config_b,
        collection=collection_b,
        hostname="test-host",
    )
    assert instance_a != instance_b
