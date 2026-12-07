"""Security checks for the local browser arena HTTP surface."""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

import scripts.web_arena as web_arena
from agentwars.sdk_adapter import _redact_sensitive


@pytest.fixture
def arena_server(monkeypatch):
    calls = []
    monkeypatch.setattr(
        web_arena,
        "run_competition",
        lambda *args: calls.append(args) or {"ok": True},
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), web_arena.ArenaHandler)
    server.allow_remote = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls, server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _post(url: str, payload: bytes, **headers):
    request = Request(url + "/api/compete", data=payload, method="POST")
    request.add_header("Content-Type", "application/json")
    for key, value in headers.items():
        request.add_header(key.replace("_", "-"), value)
    try:
        with urlopen(request, timeout=2) as response:
            return response.status, json.loads(response.read())
    except HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_compete_rejects_invalid_json_and_out_of_range_values(arena_server):
    url, calls, _ = arena_server
    status, _ = _post(url, b"not-json")
    assert status == 400
    deeply_nested = b"[" * 5000 + b"0" + b"]" * 5000
    status, _ = _post(url, deeply_nested)
    assert status == 400
    status, _ = _post(url, b'{"game":"missing"}')
    assert status == 400
    status, _ = _post(url, b'{"rounds":999}')
    assert status == 400
    assert calls == []


def test_compete_rejects_cross_origin_and_oversized_body(arena_server):
    url, calls, _ = arena_server
    status, _ = _post(url, b"{}", Origin="http://attacker.invalid")
    assert status == 403
    status, _ = _post(url, b"{}", Origin="http://[::1")
    assert status == 403
    status, _ = _post(url, b" " * (web_arena._MAX_REQUEST_BYTES + 1))
    assert status == 413
    assert calls == []


def test_get_routes_reject_dns_rebinding_host_and_accept_ipv6_loopback(arena_server):
    url, _, _ = arena_server
    request = Request(url + "/api/status", headers={"Host": "attacker.invalid"})
    with pytest.raises(HTTPError) as exc_info:
        urlopen(request, timeout=2)
    assert exc_info.value.code == 403

    assert web_arena._request_host_allowed("[::1]:8765", allow_remote=False)
    assert not web_arena._request_host_allowed("localhost.attacker.invalid:8765", allow_remote=False)


def test_compete_accepts_bounded_json(arena_server):
    url, calls, _ = arena_server
    status, body = _post(url, b'{"game":"live5","rounds":1,"games":2}')
    assert status == 200 and body == {"ok": True}
    assert calls == [("live5", "sparring", 1, 2, 0.12)]


def test_remote_mode_requires_bearer_token_for_api_requests(arena_server):
    url, calls, server = arena_server
    token = "r" * 40
    server.allow_remote = True
    server.remote_token = token

    request = Request(url + "/api/status")
    with pytest.raises(HTTPError) as exc_info:
        urlopen(request, timeout=2)
    assert exc_info.value.code == 401

    request = Request(url + "/api/status", headers={"Authorization": f"Bearer {token}"})
    with urlopen(request, timeout=2) as response:
        assert response.status == 200

    status, _ = _post(url, b"{}")
    assert status == 401
    assert calls == []
    status, body = _post(url, b"{}", Authorization=f"Bearer {token}")
    assert status == 200 and body == {"ok": True}
    assert calls == [("live5", "sparring", 3, 4, 0.12)]


def test_sdk_payload_redaction_removes_nested_credentials():
    result = _redact_sensitive(
        {"board": [0, 1], "auth": {"api_token": "do-not-log", "mode": "test"}}
    )
    assert result == {
        "board": [0, 1],
        "auth": {"api_token": "<redacted>", "mode": "test"},
    }
