"""Unit tests for the redactor."""

from __future__ import annotations

import logging

import pytest

from mcppaw_qdrant.runtime.redact import Redactor


def test_registered_secret_replaced() -> None:
    redactor = Redactor()
    redactor.register_secret("super-secret-value")
    text = "before super-secret-value after"
    redacted = redactor.redact_text(text)
    assert "super-secret-value" not in redacted
    assert "<redacted>" in redacted

    mapping = redactor.redact_mapping(
        {"key": "super-secret-value", "nested": {"value": "super-secret-value"}}
    )
    assert mapping == {
        "key": "<redacted>",
        "nested": {"value": "<redacted>"},
    }


def test_authorization_bearer() -> None:
    redactor = Redactor()
    text = (
        "Authorization: Bearer abc.def.ghi\n"
        "Proxy-Authorization: Basic dXNlcjpwYXNz"
    )
    redacted = redactor.redact_text(text)
    assert "abc.def.ghi" not in redacted
    assert "dXNlcjpwYXNz" not in redacted
    assert "<redacted>" in redacted


def test_lan_host_and_home_path() -> None:
    redactor = Redactor()
    text = "http://10.0.0.1:6333 /Users/user/docs /home/user/notes"
    redacted = redactor.redact_text(text)
    assert "10.0.0.1" not in redacted
    assert "<lan-host>" in redacted
    assert "/Users/user" not in redacted
    assert "/home/user" not in redacted
    assert "~/docs" in redacted
    assert "~/notes" in redacted


def test_redacts_json_dict_and_mapping_authorization() -> None:
    redactor = Redactor()
    text = (
        '{"Authorization": "Basic dXNlcjpwYXNz", "keep": "ok"}\n'
        "{'authorization': 'Digest abc', 'keep': 1}\n"
        "Proxy-Authorization: Bearer proxy-token\n"
        '"Proxy-Authorization": "Basic proxy-secret", "x": 1'
    )
    redacted = redactor.redact_text(text)
    for secret in (
        "dXNlcjpwYXNz",
        "Digest abc",
        "proxy-token",
        "proxy-secret",
    ):
        assert secret not in redacted
    assert '"keep": "ok"' in redacted
    assert '"x": 1' in redacted
    assert redacted.count("<redacted>") >= 4

    mapping = redactor.redact_mapping(
        {
            "Authorization": "Basic dXNlcjpwYXNz",
            "nested": {
                "Proxy-Authorization": "Digest abc",
                "keep": "ok",
                "items": [{"authorization": "Bearer token"}],
            },
        }
    )
    assert mapping["Authorization"] == "<redacted>"
    assert mapping["nested"] == {
        "Proxy-Authorization": "<redacted>",
        "keep": "ok",
        "items": [{"authorization": "<redacted>"}],
    }


def test_does_not_redact_ordinary_authorization_text() -> None:
    redactor = Redactor()
    text = (
        '{"authorization_required": true, "message": "authorization header missing"} '
        "http://example.com/docs"
    )
    assert redactor.redact_text(text) == text


def test_redacts_link_local_ipv4_and_mapped_ipv6() -> None:
    redactor = Redactor()
    redacted = redactor.redact_text(
        "http://169.254.1.1:6333 http://[::ffff:169.254.1.1]:6333"
    )
    assert "169.254.1.1" not in redacted
    assert redacted.count("<lan-host>") == 2


def test_redacts_envelope_json_authorization() -> None:
    from mcppaw_qdrant.tools.envelope import compact_json

    redactor = Redactor()
    envelope = compact_json(
        {
            "ok": False,
            "error": {
                "code": "UPSTREAM_ERROR",
                "details": {
                    "Authorization": "Basic dXNlcjpwYXNz",
                    "url": "http://169.254.1.1:6333",
                },
            },
        }
    )
    redacted = redactor.redact_text(envelope)
    assert "dXNlcjpwYXNz" not in redacted
    assert "169.254.1.1" not in redacted
    assert '"code":"UPSTREAM_ERROR"' in redacted


def test_redacts_ipv6_cgnat_and_local_hostnames() -> None:
    redactor = Redactor()
    text = (
        "http://[fd00::1]:6333 http://[fe80::1]:6333 http://[::1]:6333 "
        "http://100.64.0.8:41641 http://QDrant.LOCAL:6333/path "
        "http://nas.lan:6333 http://svc.internal:6333"
    )
    redacted = redactor.redact_text(text)
    for value in (
        "fd00::1",
        "fe80::1",
        "::1",
        "100.64.0.8",
        "QDrant.LOCAL",
        "nas.lan",
        "svc.internal",
    ):
        assert value not in redacted
    assert redacted.count("<lan-host>") >= 7


def test_does_not_redact_public_addresses_or_hosts() -> None:
    redactor = Redactor()
    text = (
        "8.8.8.8 http://127.0.0.1:6333 http://example.com/path "
        "http://2001:4860:4860::8888 http://[2606:4700:4700::1111]:443 "
        "http://host.localdomain 100.63.255.255 100.128.0.1"
    )
    assert redactor.redact_text(text) == text


def test_short_secret_policy(caplog: pytest.LogCaptureFixture) -> None:
    redactor = Redactor()
    with caplog.at_level(logging.WARNING):
        redactor.register_secret("abc")
    assert redactor.redact_text("abc") == "abc"
    assert any("too short" in record.message for record in caplog.records)
