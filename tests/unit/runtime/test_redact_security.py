"""Security-focused redaction tests."""

from __future__ import annotations

import logging
import sys

from mcppaw_qdrant.runtime.logging import RedactionFilter
from mcppaw_qdrant.runtime.redact import Redactor

_SECRET = "test-secret-value"
_FAKE_GOOGLE = "AIza" + "0" * 20
_FAKE_GITHUB = "ghp_" + "0" * 20
_FAKE_SLACK = "xoxb-" + "0" * 12
_FAKE_JWT = ".".join(("eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxIn0", "c2lnbmF0dXJl"))


def test_redacts_authorization_bearer_and_key_shapes() -> None:
    redactor = Redactor()
    redactor.register_secret(_SECRET)
    text = (
        f"Authorization: Bearer {_SECRET}\n"
        f"Proxy-Authorization: Basic dXNlcjpwYXNz\n"
        f"keys {_FAKE_GOOGLE} {_FAKE_GITHUB} {_FAKE_SLACK} {_FAKE_JWT}"
    )
    redacted = redactor.redact_text(text)
    for value in (_SECRET, _FAKE_GOOGLE, _FAKE_GITHUB, _FAKE_SLACK, _FAKE_JWT):
        assert value not in redacted
    assert "dXNlcjpwYXNz" not in redacted
    assert "<redacted>" in redacted


def test_redacts_url_userinfo() -> None:
    redactor = Redactor()
    redacted = redactor.redact_text("endpoint=https://user:pw@example.com/mcp")
    assert "user:pw" not in redacted
    assert redacted == "endpoint=https://<redacted>@example.com/mcp"


def test_extra_patterns_and_nested_mapping() -> None:
    redactor = Redactor(extra_patterns=("CUSTOM-[0-9]+",))
    mapping = redactor.redact_mapping(
        {
            "url": "https://user:pw@example.com",
            "nested": {"token": "CUSTOM-42", "keep": 7},
        }
    )
    assert "user:pw" not in str(mapping)
    assert "CUSTOM-42" not in str(mapping)
    assert mapping["nested"] == {"token": "<redacted>", "keep": 7}


def test_redacts_private_ipv4_and_home_directories() -> None:
    redactor = Redactor()
    redacted = redactor.redact_text(
        "http://10.2.3.4:6333 http://192.168.50.10:6333 "
        "http://172.16.0.9:8080 /Users/user/x /home/user/y"
    )
    for value in ("10.2.3.4", "192.168.50.10", "172.16.0.9", "/Users/user", "/home/user"):
        assert value not in redacted
    assert redacted.count("<lan-host>") == 3
    assert "~/x" in redacted and "~/y" in redacted


def test_redacts_exception_text_and_traceback() -> None:
    secret = "test-secret-value"
    redactor = Redactor()
    redactor.register_secret(secret)
    record = logging.getLogger("test.redact").makeRecord(
        "test.redact",
        logging.ERROR,
        __file__,
        1,
        "boom",
        (),
        None,
    )
    try:
        raise RuntimeError(f"Authorization: Bearer {secret}")
    except RuntimeError:
        record.exc_info = sys.exc_info()
    RedactionFilter(redactor).filter(record)
    assert record.exc_text is not None
    assert secret not in record.exc_text
    assert "<redacted>" in record.exc_text


def test_redacts_private_ipv6_and_local_hostnames() -> None:
    redactor = Redactor()
    redacted = redactor.redact_text(
        "http://[fd00::1]:6333 http://[fe80::1]:6333 "
        "http://qdrant.local:6333 http://nas.lan:6333 http://svc.internal:6333 "
        "http://100.64.0.8:41641"
    )
    for value in (
        "fd00::1",
        "fe80::1",
        "qdrant.local",
        "nas.lan",
        "svc.internal",
        "100.64.0.8",
    ):
        assert value not in redacted
    assert redacted.count("<lan-host>") >= 6
