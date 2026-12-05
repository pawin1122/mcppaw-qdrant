"""Text normalization pure functions for the domain kernel.

Semantics are frozen by. Body text is never Unicode-normalized; the NFC
helpers exist for identity/match fields only. Non-``str`` arguments raise
``ValueError`` so callers never see ``TypeError`` from the domain layer.
"""

from __future__ import annotations

import unicodedata


def _require_str(value: str, function: str) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{function} expects str, got {type(value).__name__}")


def nfc(value: str) -> str:
    """Return *value* normalized to Unicode NFC."""

    _require_str(value, "nfc")
    return unicodedata.normalize("NFC", value)


def nfc_trim(value: str) -> str:
    """Return NFC-normalized *value* with Python default whitespace stripped.

    Python's default whitespace set includes the ideographic space U+3000.
    """

    _require_str(value, "nfc_trim")
    return nfc(value).strip()


def ascii_lower(value: str) -> str:
    """Lowercase only ASCII ``A``-``Z``; every other code point is unchanged.

    ``str.lower`` and ``str.casefold`` are forbidden here because they also
    transform non-ASCII characters.
    """

    _require_str(value, "ascii_lower")
    return "".join(
        chr(ord(char) + 32) if "A" <= char <= "Z" else char for char in value
    )


def normalize_match(value: str) -> str:
    """Normalize an identity/match field: trim, NFC-normalize, ASCII-lowercase."""

    _require_str(value, "normalize_match")
    return ascii_lower(nfc_trim(value))
