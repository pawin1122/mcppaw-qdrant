"""Tests for text normalization pure functions."""

from __future__ import annotations

import hashlib
import typing

import pytest

from mcppaw_qdrant.domain.ids import content_hash
from mcppaw_qdrant.domain.text import ascii_lower, nfc, nfc_trim, normalize_match

COMBINING_ACUTE = "́"
NFC_E_ACUTE = "é"
IDEOGRAPHIC_SPACE = "　"


def test_ascii_lower_only_ascii() -> None:
    assert ascii_lower("ABCDEFGHIJKLMNOPQRSTUVWXYZ") == "abcdefghijklmnopqrstuvwxyz"
    assert ascii_lower("AbC-123_") == "abc-123_"
    # Non-ASCII letters are untouched, unlike str.lower/casefold.
    assert ascii_lower("ÄÖÜÉİΣ") == (
        "ÄÖÜÉİΣ"
    )
    assert ascii_lower("École À PARIS") == "École À paris"
    assert ascii_lower("İ") != "İ".lower()


def test_nfc_trim() -> None:
    assert nfc("e" + COMBINING_ACUTE) == NFC_E_ACUTE
    assert nfc_trim(IDEOGRAPHIC_SPACE + " e" + COMBINING_ACUTE + " " + IDEOGRAPHIC_SPACE) == (
        NFC_E_ACUTE
    )
    assert nfc_trim(IDEOGRAPHIC_SPACE + "hello" + IDEOGRAPHIC_SPACE) == "hello"
    assert nfc_trim(" \t\n\r hello \t\n\r ") == "hello"
    assert nfc_trim(IDEOGRAPHIC_SPACE) == ""


def test_body_not_unicode_normalized() -> None:
    nfd_form = "e" + COMBINING_ACUTE
    assert nfd_form != NFC_E_ACUTE
    # Body text is hashed byte-for-byte: NFD and NFC forms must not collide.
    assert content_hash(nfd_form) != content_hash(NFC_E_ACUTE)
    assert content_hash(nfd_form) == hashlib.sha256(nfd_form.encode("utf-8")).hexdigest()
    assert content_hash(NFC_E_ACUTE) == hashlib.sha256(
        NFC_E_ACUTE.encode("utf-8")
    ).hexdigest()


def test_normalize_match() -> None:
    assert normalize_match(IDEOGRAPHIC_SPACE + "ÉCOLE" + IDEOGRAPHIC_SPACE) == (
        "École"
    )
    assert normalize_match("e" + COMBINING_ACUTE) == NFC_E_ACUTE


def test_text_functions_reject_non_str() -> None:
    for function in (nfc, nfc_trim, ascii_lower, normalize_match):
        with pytest.raises(ValueError):
            function(typing.cast(str, None))
