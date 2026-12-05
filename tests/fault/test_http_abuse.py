"""HTTP abuse cases beyond the contract security matrix.

Adds malformed JSON, wrong content type, unknown sessions, bad paths, and an
undeclared-length (chunked) oversized body. Every response must stay a clean
4xx without stack traces, and the session manager must still accept a valid
initialize afterwards.
"""

from __future__ import annotations

from tests.contract.test_http_security import (
    _BASE_HEADERS,
    _INITIALIZE,
    _client,
)

_MIB = 1024 * 1024


def _assert_no_internal_details(response: object) -> None:
    text = getattr(response, "text", "")
    assert "Traceback" not in text
    assert 'File "' not in text


def test_malformed_json_is_parse_error_without_stack_trace() -> None:
    with _client() as client:
        result = client.post(
            "/mcp",
            headers=_BASE_HEADERS,
            content=b'{"jsonrpc": "2.0", "method": ',
        )
    assert result.status_code == 400
    body = result.json()
    assert body["error"]["code"] == -32700
    _assert_no_internal_details(result)


def test_wrong_content_type_is_rejected() -> None:
    with _client() as client:
        result = client.post(
            "/mcp",
            headers={**_BASE_HEADERS, "Content-Type": "text/plain"},
            content=b"{}",
        )
    assert result.status_code == 400
    assert "Invalid Content-Type" in result.text
    _assert_no_internal_details(result)


def test_unknown_session_is_404_and_valid_initialize_still_works() -> None:
    with _client() as client:
        post = client.post(
            "/mcp",
            headers={**_BASE_HEADERS, "mcp-session-id": "missing-session"},
            json={},
        )
        delete = client.delete(
            "/mcp",
            headers={**_BASE_HEADERS, "mcp-session-id": "missing-session"},
        )
        initialize = client.post("/mcp", headers=_BASE_HEADERS, json=_INITIALIZE)
    assert post.status_code == 404
    assert delete.status_code == 404
    assert initialize.status_code == 200
    assert initialize.headers.get("mcp-session-id")
    assert post.json()["error"]["message"] == "Session not found"
    _assert_no_internal_details(post)
    _assert_no_internal_details(delete)


def test_missing_session_get_and_unknown_path_are_client_errors() -> None:
    with _client() as client:
        get = client.get("/mcp", headers=_BASE_HEADERS)
        unknown_path = client.post("/other", headers=_BASE_HEADERS, json={})
    assert get.status_code == 400
    assert unknown_path.status_code == 404
    assert unknown_path.text == "Not Found"
    _assert_no_internal_details(get)


def test_chunked_body_over_limit_is_413_without_content_length() -> None:
    chunks = iter([b"x" * (4 * _MIB)] * 7)
    with _client() as client:
        result = client.post(
            "/mcp",
            headers={**_BASE_HEADERS, "Transfer-Encoding": "chunked"},
            content=chunks,
        )
    assert "content-length" not in result.request.headers
    assert result.status_code == 413
    assert result.json()["code"] == "REQUEST_TOO_LARGE"
    _assert_no_internal_details(result)
