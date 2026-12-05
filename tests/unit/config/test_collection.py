"""Tests for collection naming and knowledge-base hashes."""

from __future__ import annotations

import pytest

from mcppaw_qdrant.config.collection import (
    collection_slug,
    knowledge_base_name_hash,
    resolve_collection,
)

CHINESE_EXAMPLE = "mcppaw_kb_ec4fc4861953"
ASCII_EXAMPLE = "mcppaw_team-notes_f7f5e28529b4"
CHINESE_HASH = "18c105133766acf8e4803617d2b89f8ffa8d582b5a6a48d3f074835d3c739d49"
LOWER_HEX = frozenset("0123456789abcdef")


def test_collection_examples() -> None:
    assert resolve_collection(knowledge_base_name="会议知识库", override="") == CHINESE_EXAMPLE
    assert resolve_collection(knowledge_base_name="team-notes", override="") == ASCII_EXAMPLE
    # NFC + strip are applied before deriving.
    assert resolve_collection(knowledge_base_name="  team-notes  ", override="") == ASCII_EXAMPLE
    # Chinese names degrade to the "kb" slug and rely on the hash; uppercase
    # ASCII is not kept by the lowercase-only slug rule.
    assert collection_slug("会议知识库") == "kb"
    assert collection_slug("Docs") == "ocs"
    assert collection_slug("---") == "kb"
    assert collection_slug("a--b__c") == "a-b__c"
    # Truncate to 40 characters, then strip a trailing "-" created by truncation.
    assert collection_slug("a" * 100) == "a" * 40
    assert collection_slug("a" * 39 + " b") == "a" * 39
    # Prefix (7) + slug (<=40) + "_" + 12 hex = at most 60 characters.
    assert len(resolve_collection(knowledge_base_name="名" * 128, override="")) <= 60


def test_override_regex() -> None:
    assert (
        resolve_collection(
            knowledge_base_name="团队归档", override="custom_archive_2026"
        )
        == "custom_archive_2026"
    )
    assert resolve_collection(knowledge_base_name="团队归档", override="A1_-") == "A1_-"
    assert resolve_collection(knowledge_base_name="团队归档", override="a" + "b" * 254) == (
        "a" + "b" * 254
    )
    for invalid in (
        "-leading-dash",
        "_leading-underscore",
        "has space",
        "has/slash",
        "团队",
        "a" + "b" * 255,
        "x" * 256,
    ):
        with pytest.raises(ValueError):
            resolve_collection(knowledge_base_name="团队归档", override=invalid)


def test_name_hash() -> None:
    digest = knowledge_base_name_hash("会议知识库")
    assert digest == CHINESE_HASH
    assert len(digest) == 64
    assert set(digest) <= LOWER_HEX
    # Trimming and NFC normalization do not change the identity.
    assert knowledge_base_name_hash("  会议知识库  ") == digest
    assert knowledge_base_name_hash("é") == knowledge_base_name_hash("é")
    # Case matters: the hash is over the exact NFC-trimmed name.
    assert knowledge_base_name_hash("Docs") != knowledge_base_name_hash("docs")
