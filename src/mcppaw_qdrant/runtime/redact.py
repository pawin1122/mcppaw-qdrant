"""Secret and sensitive-data redaction.

Order is frozen: registered secrets -> Authorization headers -> Bearer tokens ->
common key prefixes -> URL userinfo -> LAN hosts -> home directories -> extra
patterns. Only the standard library is used.
"""

from __future__ import annotations

import ipaddress
import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

_LOGGER = logging.getLogger(__name__)

_AUTH_HEADER = re.compile(
    r"""(?ix)
    (?:
        (?P<key_quote>["'])(?P<quoted_key>proxy-authorization|authorization)
        (?P=key_quote)
      | \b(?P<bare_key>proxy-authorization|authorization)\b
    )
    \s*[:=]\s*
    (?:
        "(?P<double_value>(?:\\.|[^"\\\r\n])*)"
      | '(?P<single_value>(?:\\.|[^'\\\r\n])*)'
      | (?P<bare_value>[^\r\n]*)
    )
    """
)
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_KEY_PREFIX = re.compile(
    r"(?:"
    r"sk-[A-Za-z0-9_-]{8,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|AIza[0-9A-Za-z_-]{20,}"
    r"|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
    r")"
)
_USERINFO = re.compile(r"(?i)\b(https?://)([^/\s@]+)@")
_LAN_IPV4 = re.compile(
    r"\b(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r"|169\.254\.\d{1,3}\.\d{1,3}"
    r")(?::\d+)?\b"
)
_IPV6_BRACKETED = re.compile(r"\[([0-9A-Fa-f:.]+)\]")
_IPV6_TOKEN = re.compile(
    r"(?<![0-9A-Fa-f:.])(?=[0-9A-Fa-f:.]*:[0-9A-Fa-f:.]*:)[0-9A-Fa-f:.]+"
    r"(?![0-9A-Fa-f:.])"
)
_LOCAL_HOST = re.compile(
    r"(?i)\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:local|lan|internal)\b(?!\.\w)"
)
_HOME_DIR = re.compile(r"(?:/Users/[^/\s]+|/home/[^/\s]+)")

_REDACTED = "<redacted>"
_IPV6_LAN_NETWORKS = (
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)
_IPV6_LOOPBACK = ipaddress.ip_address("::1")
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_LINK_LOCAL_NETWORK = ipaddress.ip_network("169.254.0.0/16")
_AUTH_MAPPING_KEYS = frozenset({"authorization", "proxy-authorization"})


def _is_private_lan_ipv6(value: str) -> bool:
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    if not isinstance(address, ipaddress.IPv6Address):
        return False
    if address == _IPV6_LOOPBACK or any(
        address in network for network in _IPV6_LAN_NETWORKS
    ):
        return True
    mapped = address.ipv4_mapped
    return mapped is not None and (
        mapped.is_private
        or mapped in _CGNAT_NETWORK
        or mapped in _LINK_LOCAL_NETWORK
    )


def _redact_auth(match: re.Match[str]) -> str:
    full = match.group(0)
    offset = match.start(0)
    for group, quote in (("double_value", '"'), ("single_value", "'")):
        if match.group(group) is not None:
            return full[: match.start(group) - offset] + _REDACTED + quote
    return full[: match.start("bare_value") - offset] + _REDACTED


def _redact_userinfo(match: re.Match[str]) -> str:
    return f"{match.group(1)}{_REDACTED}@"


def _redact_bracketed_ipv6(match: re.Match[str]) -> str:
    return "[<lan-host>]" if _is_private_lan_ipv6(match.group(1)) else match.group(0)


def _redact_ipv6_token(match: re.Match[str]) -> str:
    return "<lan-host>" if _is_private_lan_ipv6(match.group(0)) else match.group(0)


class Redactor:
    """Redact secrets and sensitive identifiers from text and mappings."""

    def __init__(self, *, extra_patterns: Sequence[str] = ()) -> None:
        self._secrets: set[str] = set()
        self._extra = tuple(re.compile(pattern) for pattern in extra_patterns)

    def register_secret(self, value: str) -> None:
        """Register a secret for exact replacement.

        Values shorter than four characters are not registered; a warning is
        logged instead because replacement would corrupt ordinary text.
        """

        if len(value) < 4:
            _LOGGER.warning("secret too short to redact; not registered")
            return
        self._secrets.add(value)

    def redact_text(self, text: str) -> str:
        """Return *text* with all registered/sensitive patterns redacted."""

        redacted = text
        for secret in sorted(self._secrets, key=len, reverse=True):
            redacted = redacted.replace(secret, _REDACTED)
        redacted = _AUTH_HEADER.sub(_redact_auth, redacted)
        redacted = _BEARER.sub(f"Bearer {_REDACTED}", redacted)
        redacted = _KEY_PREFIX.sub(_REDACTED, redacted)
        redacted = _USERINFO.sub(_redact_userinfo, redacted)
        redacted = _IPV6_BRACKETED.sub(_redact_bracketed_ipv6, redacted)
        redacted = _IPV6_TOKEN.sub(_redact_ipv6_token, redacted)
        redacted = _LAN_IPV4.sub("<lan-host>", redacted)
        redacted = _LOCAL_HOST.sub("<lan-host>", redacted)
        redacted = _HOME_DIR.sub("~", redacted)
        for pattern in self._extra:
            redacted = pattern.sub(_REDACTED, redacted)
        return redacted

    def redact_mapping(self, value: dict[str, object]) -> dict[str, object]:
        """Return a recursively redacted copy of *value*."""

        return _redact_mapping(value, self)


def _redact_mapping(
    value: Mapping[Any, object],
    redactor: Redactor,
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, item in value.items():
        key_text = str(key)
        if key_text.strip().lower() in _AUTH_MAPPING_KEYS:
            result[key_text] = _REDACTED
        else:
            result[key_text] = _redact_value(item, redactor)
    return result


def _redact_value(value: object, redactor: Redactor) -> object:
    if isinstance(value, str):
        return redactor.redact_text(value)
    if isinstance(value, Mapping):
        return _redact_mapping(value, redactor)
    if isinstance(value, list):
        return [_redact_value(item, redactor) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item, redactor) for item in value)
    return value
