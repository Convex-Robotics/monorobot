"""``monorobot serve`` end to end: a real server on 127.0.0.1, real HTTP and WebSocket clients.

The catalog comes from a local HTTP server, never the internet.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import select
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from monorobot import switches
from monorobot.packaging.manifest import Author, Compat, Manifest, WeightEntry
from monorobot.paths import apps_root
from monorobot.serve import server as server_mod
from monorobot.serve.api import ApiError
from monorobot.serve.jobs import JobContext
from monorobot.serve.request import BinaryReply, Reply, Request, Route
from monorobot.serve.routes import all_routes
from monorobot.serve.runtime import READY_PREFIX, remove_state, state_path, write_state
from monorobot.serve.server import EngineServer
from monorobot.store.catalog import CATALOG_SCHEMA, default_cache_dir, load_catalog
from monorobot.store.errors import AuthError, NotFoundError, StoreOff
from scripts.serve_call import NOT_SIM_ONLY, sim_only
from tests.e2e.wsclient import WSClient
from tests.sandbox import sandboxed_env
from tests.unit.store_helpers import local_server, store_at  # noqa: F401 — fixture

pytestmark = pytest.mark.integration

DEV_ORIGIN = "http://localhost:1420"
APP_ORIGIN = "tauri://localhost"
SHA = "b" * 64
GH_TOKEN = "gho_" + "A" * 36
_DEFAULT = object()


def _version(handle: str, app: str, version: str, *, signed: bool = True, published: str = "2026-10-01") -> dict:
    base = f"https://github.com/{handle}/{app}/releases/download/v{version}/{app}-{version}"
    return {
        "mrbot_url": f"{base}.mrbot", "sha256": SHA, "size": 2048,
        "sig_url": f"{base}.mrbot.sig" if signed else None,
        "monorobot": ">=0.1.0", "published_at": f"{published}T00:00:00+00:00",
    }


def _catalog(*, extra: bool = False) -> dict:
    apps: dict[str, Any] = {
        "acme/pick": {
            "description": "Pick things up", "robots": ["hf_so101_follower"],
            "repo": "https://github.com/acme/pick", "latest": "0.2.0",
            "versions": {
                "0.1.0": _version("acme", "pick", "0.1.0", published="2026-09-01"),
                "0.2.0": _version("acme", "pick", "0.2.0"),
                "0.3.0-rc1": _version("acme", "pick", "0.3.0-rc1", published="2026-10-05"),
            },
        },
        "zed/stack": {
            "description": "Stack <b>blocks</b>", "robots": ["lynxmotion_al5d"],
            "repo": "https://github.com/zed/stack", "latest": "1.0.0",
            "versions": {"1.0.0": _version("zed", "stack", "1.0.0")},
        },
    }
    if extra:
        apps["zed/wave"] = {
            "description": "Wave hello", "robots": ["hf_so101_follower"],
            "repo": "https://github.com/zed/wave", "latest": "0.1.0",
            "versions": {"0.1.0": _version("zed", "wave", "0.1.0")},
        }
    return {"schema": CATALOG_SCHEMA, "updated": "", "apps": apps}


@pytest.fixture
def catalog_server(local_server, monkeypatch):  # noqa: F811
    (local_server.root / "catalog.json").write_text(json.dumps(_catalog()), encoding="utf-8")
    store_at(local_server, monkeypatch)
    return local_server


@pytest.fixture
def engine(catalog_server):
    server = EngineServer(origins=[APP_ORIGIN, DEV_ORIGIN], apps_poll_interval=0.05, ws_ping_interval=0.3)
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _call(
    server: EngineServer,
    method: str,
    path: str,
    *,
    token: Any = _DEFAULT,
    host: Any = _DEFAULT,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, http.client.HTTPMessage, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    try:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        if host is not None:
            conn.putheader("Host", server.host_header if host is _DEFAULT else host)
        if token is not None:
            conn.putheader("Authorization", f"Bearer {server.token if token is _DEFAULT else token}")
        for name, value in (headers or {}).items():
            conn.putheader(name, value)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, resp.headers, json.loads(raw) if raw else None
    finally:
        conn.close()


def _get(server: EngineServer, path: str, **kw: Any) -> Any:
    status, _, payload = _call(server, "GET", path, **kw)
    assert status == 200, payload
    return payload


def _raw(server: EngineServer, data: bytes) -> bytes:
    """Send bytes as they are and read until the server closes."""
    with socket.create_connection(("127.0.0.1", server.port), timeout=10) as sock:
        sock.sendall(data)
        chunks = []
        while chunk := sock.recv(65536):
            chunks.append(chunk)
    return b"".join(chunks)


def _status_of(response: bytes) -> int:
    return int(response.split(b" ", 2)[1])


def _body_of(response: bytes) -> Any:
    return json.loads(response.partition(b"\r\n\r\n")[2])


def _wait_for(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.02)


def test_listens_on_loopback_only_on_a_free_port(engine: EngineServer) -> None:
    host, port = engine.server_address[:2]
    assert host == "127.0.0.1"
    assert port == engine.port and port > 0
    assert engine.host_header == f"127.0.0.1:{port}"


def test_each_launch_gets_a_new_long_random_token(catalog_server) -> None:
    a, b = EngineServer(), EngineServer()
    try:
        assert a.token != b.token
        assert len(a.token) >= 43   # 32 random bytes
    finally:
        a.server_close()
        b.server_close()


@pytest.mark.parametrize("path", ["/v0/health", "/v0/catalog", "/v0/catalog/acme/pick", "/v0/apps", "/v0/nope", "/"])
def test_every_path_needs_the_token(engine: EngineServer, path: str) -> None:
    status, headers, payload = _call(engine, "GET", path, token=None)
    assert status == 401
    assert payload["error"]["code"] == "unauthorized"
    assert headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.parametrize("auth", [
    "Bearer wrong",
    "Bearer ",
    "Basic {token}",
    "{token}",
    "Bearer {token}x",
    "Bearer {short}",
])
def test_wrong_tokens_are_refused(engine: EngineServer, auth: str) -> None:
    value = auth.format(token=engine.token, short=engine.token[:-1])
    status, _, payload = _call(engine, "GET", "/v0/health", token=None, headers={"Authorization": value})
    assert status == 401
    assert payload["error"]["code"] == "unauthorized"


def test_the_token_is_never_taken_from_the_url(engine: EngineServer) -> None:
    status, _, _ = _call(engine, "GET", f"/v0/health?token={engine.token}", token=None)
    assert status == 401


def test_the_token_is_compared_in_constant_time(engine: EngineServer, monkeypatch) -> None:
    calls = []
    real = server_mod.hmac.compare_digest

    def spy(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(server_mod.hmac, "compare_digest", spy)
    assert _call(engine, "GET", "/v0/health")[0] == 200
    assert calls == [(engine.token.encode(), engine.token.encode())]


@pytest.mark.parametrize("host", [
    "localhost:{port}",
    "evil.example:{port}",        # DNS rebinding: the page's own name, resolved to 127.0.0.1
    "127.0.0.1",
    "127.0.0.1:1",
    "127.0.0.1:{port}.evil.example",
    "",
])
def test_host_must_be_the_loopback_address_and_port(engine: EngineServer, host: str) -> None:
    status, headers, payload = _call(engine, "GET", "/v0/health", host=host.format(port=engine.port))
    assert status == 403
    assert payload["error"]["code"] == "bad_host"
    assert "Access-Control-Allow-Origin" not in headers


def test_a_missing_or_doubled_host_is_refused(engine: EngineServer) -> None:
    status, _, payload = _call(engine, "GET", "/v0/health", host=None)
    assert (status, payload["error"]["code"]) == (403, "bad_host")
    doubled = (
        f"GET /v0/health HTTP/1.1\r\nHost: {engine.host_header}\r\nHost: evil.example\r\n"
        f"Authorization: Bearer {engine.token}\r\nConnection: close\r\n\r\n"
    ).encode()
    response = _raw(engine, doubled)
    assert _status_of(response) == 403
    assert _body_of(response)["error"]["code"] == "bad_host"


def test_absolute_request_targets_are_refused(engine: EngineServer) -> None:
    request = (
        f"GET http://{engine.host_header}/v0/health HTTP/1.1\r\nHost: {engine.host_header}\r\n"
        f"Authorization: Bearer {engine.token}\r\nConnection: close\r\n\r\n"
    ).encode()
    response = _raw(engine, request)
    assert _status_of(response) == 400


def test_the_app_and_passed_in_origins_are_allowed_and_echoed(engine: EngineServer) -> None:
    for origin in (APP_ORIGIN, DEV_ORIGIN):
        status, headers, _ = _call(engine, "GET", "/v0/health", headers={"Origin": origin})
        assert status == 200
        assert headers["Access-Control-Allow-Origin"] == origin
        assert "Origin" in headers["Vary"]
        assert "Access-Control-Allow-Credentials" not in headers


def test_the_echoed_origin_is_the_normal_form_never_the_raw_header(engine: EngineServer) -> None:
    status, headers, _ = _call(engine, "GET", "/v0/health", headers={"Origin": "TAURI://LocalHost/ "})
    assert status == 200
    assert headers["Access-Control-Allow-Origin"] == APP_ORIGIN


@pytest.mark.parametrize("origin", [
    "https://evil.example",
    "null",
    "http://localhost:1421",
    "http://127.0.0.1:1420",
    "tauri://localhost.evil.example",
    "",
    "*",
])
def test_other_origins_are_refused_even_with_the_token(engine: EngineServer, origin: str) -> None:
    status, headers, payload = _call(engine, "GET", "/v0/health", headers={"Origin": origin})
    assert status == 403
    assert payload["error"]["code"] == "bad_origin"
    assert "Access-Control-Allow-Origin" not in headers


def test_requests_without_an_origin_are_fine_and_get_no_cors_headers(engine: EngineServer) -> None:
    status, headers, _ = _call(engine, "GET", "/v0/health")
    assert status == 200
    assert "Access-Control-Allow-Origin" not in headers


def test_no_response_ever_carries_a_wildcard(engine: EngineServer) -> None:
    probes = [
        _call(engine, "GET", "/v0/health", headers={"Origin": APP_ORIGIN}),
        _call(engine, "GET", "/v0/health", token=None, headers={"Origin": APP_ORIGIN}),
        _call(engine, "GET", "/v0/nope", headers={"Origin": APP_ORIGIN}),
        _call(engine, "OPTIONS", "/v0/health", token=None,
              headers={"Origin": APP_ORIGIN, "Access-Control-Request-Method": "GET"}),
    ]
    for _, headers, _ in probes:
        assert headers.get("Access-Control-Allow-Origin") in (None, APP_ORIGIN)


def test_cors_preflight_from_the_app_needs_no_token(engine: EngineServer) -> None:
    status, headers, _ = _call(engine, "OPTIONS", "/v0/catalog", token=None, headers={
        "Origin": APP_ORIGIN,
        "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "authorization",
        "Access-Control-Request-Private-Network": "true",
    })
    assert status == 204
    assert headers["Access-Control-Allow-Origin"] == APP_ORIGIN
    assert headers["Access-Control-Allow-Methods"] == "GET, POST, PATCH, DELETE"
    assert "Authorization" in headers["Access-Control-Allow-Headers"]
    assert headers["Access-Control-Allow-Private-Network"] == "true"


def test_cors_preflight_from_elsewhere_is_refused(engine: EngineServer) -> None:
    status, headers, payload = _call(engine, "OPTIONS", "/v0/catalog", token=None, headers={
        "Origin": "https://evil.example", "Access-Control-Request-Method": "GET",
    })
    assert status == 403
    assert payload["error"]["code"] == "bad_origin"
    assert "Access-Control-Allow-Origin" not in headers
    status, _, payload = _call(engine, "OPTIONS", "/v0/catalog", token=None)
    assert status == 400


@pytest.mark.parametrize("path", [
    "/", "/index.html", "/README.md", "/v0", "/v0/", "/v0/health/", "/v0/../pyproject.toml",
    "/v0/%2e%2e/%2e%2e/pyproject.toml", "/v0/apps/../../../etc/passwd", "/v0/catalog/acme",
])
def test_no_files_and_no_other_paths_are_served(engine: EngineServer, path: str) -> None:
    status, headers, payload = _call(engine, "GET", path)
    assert status == 404
    assert payload["error"]["code"] == "not_found"
    assert headers["Content-Type"] == "application/json; charset=utf-8"


def test_wrong_methods_get_405_and_bodies_close_the_connection(engine: EngineServer) -> None:
    status, headers, payload = _call(engine, "POST", "/v0/health", body=b'{"x": 1}')
    assert status == 405
    assert payload["error"]["code"] == "method_not_allowed"
    assert headers.get("Connection") == "close"
    assert _call(engine, "DELETE", "/v0/apps")[0] == 405


@pytest.mark.parametrize("request_bytes, status", [
    (b"NONSENSE\r\n\r\n", 400),
    (b"GET /v0/health HTTP/2.0\r\n\r\n", 505),
    (b"GET /v0/health HTTP/1.1\r\nX: " + b"a" * 70000 + b"\r\n\r\n", 431),
    (b"HEAD /v0/health HTTP/1.1\r\n\r\n", 501),
])
def test_malformed_requests_get_a_json_error(engine: EngineServer, request_bytes: bytes, status: int) -> None:
    response = _raw(engine, request_bytes)
    assert _status_of(response) == status
    if not request_bytes.startswith(b"HEAD"):
        assert _body_of(response)["error"]["code"] == "bad_request"


def test_idle_connections_past_the_cap_are_closed_and_serve_keeps_answering(catalog_server) -> None:
    # The real cap is 256 or a quarter of the open-file limit; 4 keeps this test's own sockets few.
    server = EngineServer(max_connections=4)
    server.start()
    held: list[socket.socket] = []
    try:
        for _ in range(4):   # stall halfway through a request line, before any token check
            sock = socket.create_connection(("127.0.0.1", server.port), timeout=5)
            sock.sendall(b"GET /v0/hea")
            held.append(sock)
        _wait_for(lambda: server.open_connections == 4)
        request = (
            f"GET /v0/health HTTP/1.1\r\nHost: {server.host_header}\r\n"
            f"Authorization: Bearer {server.token}\r\n\r\n"
        )
        for _ in range(10):
            with socket.create_connection(("127.0.0.1", server.port), timeout=5) as extra:
                try:
                    extra.sendall(request.encode())
                    answer = extra.recv(1024)
                except (ConnectionResetError, BrokenPipeError):
                    answer = b""
                assert answer == b""   # closed at once, nothing served
        assert server.open_connections == 4
    finally:
        for sock in held:
            sock.close()
    try:
        _wait_for(lambda: server.open_connections == 0)
        assert _get(server, "/v0/health")["pid"] == os.getpid()
    finally:
        server.stop()


def test_refused_requests_do_not_flood_the_log(engine: EngineServer, caplog) -> None:
    caplog.set_level(logging.DEBUG, logger="monorobot.serve")
    for _ in range(25):
        status, _, _ = _call(engine, "GET", "/v0/health", headers={"Origin": "https://evil.example"})
        assert status == 403
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len([w for w in warnings if w.startswith("refused")]) == 1
    assert "bad_origin" in warnings[0]


def test_errors_have_the_documented_shape(engine: EngineServer) -> None:
    _, headers, payload = _call(engine, "GET", "/v0/catalog/acme/nothing")
    assert set(payload) == {"error"}
    assert set(payload["error"]) == {"code", "message", "detail"}
    assert headers["Cache-Control"] == "no-store"
    assert headers["X-Content-Type-Options"] == "nosniff"


def test_health_names_the_engine_api_and_home(engine: EngineServer) -> None:
    from monorobot import __version__

    payload = _get(engine, "/v0/health")
    assert payload["engine"] == "monorobot"
    assert payload["version"] == __version__
    assert payload["api"] == "v0"
    assert payload["home"] == os.environ["MONOROBOT_HOME"]
    assert payload["pid"] == os.getpid()
    assert payload["boot"] == engine.bus.boot


def _fake_uv(folder: Path, script: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "uv"
    path.write_text("#!/bin/sh\n" + script + "\n")
    path.chmod(0o755)
    return path


def test_health_says_which_os_engine_uv_and_capabilities(engine: EngineServer, tmp_path: Path, monkeypatch) -> None:
    import platform

    uv = _fake_uv(tmp_path / "bin", 'echo "uv 0.13.0 (3f2a9c1b7 2026-09-30)"')
    monkeypatch.setenv("MONOROBOT_UV", str(uv))
    monkeypatch.setenv("MONOROBOT_ENGINE_ID", "0.2.0-3f2a9c1b7e44")
    payload = _get(engine, "/v0/health")
    assert payload["engine_id"] == "0.2.0-3f2a9c1b7e44"
    assert payload["os"] == {"system": platform.system(), "machine": platform.machine(),
                             "release": platform.release()}
    assert payload["uv"] == {"path": str(uv), "version": "0.13.0"}
    assert payload["capabilities"][:2] == ["catalog", "apps"]
    assert {"jobs", "install", "envs", "account"} <= set(payload["capabilities"])
    assert payload["shell_key"] is False   # started without --shell-key-stdin
    assert list(payload)[:7] == ["engine", "version", "api", "home", "pid", "boot", "python"]


def test_health_without_the_variables(engine: EngineServer, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MONOROBOT_ENGINE_ID", raising=False)
    monkeypatch.delenv("MONOROBOT_UV", raising=False)
    empty = tmp_path / "empty-path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    payload = _get(engine, "/v0/health")
    assert payload["engine_id"] is None
    assert payload["uv"] is None   # the window greys out installs

    on_path = _fake_uv(tmp_path / "on-path", 'echo "uv 0.12.1"')
    monkeypatch.setenv("PATH", str(on_path.parent))
    assert _get(engine, "/v0/health")["uv"] == {"path": str(on_path), "version": "0.12.1"}


@pytest.mark.parametrize("value", ["", "a" * 65, "bad\nid", "tab\there"])
def test_health_ignores_an_engine_id_that_is_not_one_short_line(
    engine: EngineServer, monkeypatch, value: str,
) -> None:
    monkeypatch.setenv("MONOROBOT_ENGINE_ID", value)
    assert _get(engine, "/v0/health")["engine_id"] is None


@pytest.mark.parametrize("script", ['echo "not uv"', "exit 3", 'echo "uv 0.13.0"; kill -9 $$', ""])
def test_a_uv_that_does_not_answer_has_no_version(
    engine: EngineServer, tmp_path: Path, monkeypatch, script: str,
) -> None:
    uv = _fake_uv(tmp_path / "bin", script)
    monkeypatch.setenv("MONOROBOT_UV", str(uv))
    assert _get(engine, "/v0/health")["uv"] == {"path": str(uv), "version": None}
    missing = tmp_path / "nowhere" / "uv"
    monkeypatch.setenv("MONOROBOT_UV", str(missing))
    assert _get(engine, "/v0/health")["uv"] == {"path": str(missing), "version": None}


def test_a_hanging_uv_costs_one_short_timeout_then_is_remembered(tmp_path: Path, monkeypatch) -> None:
    from monorobot.serve import api

    monkeypatch.setattr(api, "UV_VERSION_TIMEOUT_S", 1.5)   # 2 s in serve; shorter here, with room for a busy machine
    calls = tmp_path / "calls"
    uv = _fake_uv(tmp_path / "bin", f'echo x >> "{calls}"; sleep 10')
    started = time.monotonic()
    assert api.uv_version(str(uv)) is None
    assert time.monotonic() - started < 5
    assert api.uv_version(str(uv)) is None
    assert calls.read_text() == "x\n"   # asked once for the life of the process

    fixed = _fake_uv(tmp_path / "bin2", f'echo x >> "{calls}"; echo "uv 0.13.0"')
    assert api.uv_version(str(fixed)) == "0.13.0"
    assert api.uv_version(str(fixed)) == "0.13.0"
    assert calls.read_text() == "x\nx\n"


def test_the_uv_version_probe_never_sees_serves_secrets(tmp_path: Path, monkeypatch) -> None:
    """Every child, the health probe's ``uv --version`` too, gets the allowlisted environment."""
    from monorobot.serve import api

    for name in ("GH_TOKEN", "GITHUB_TOKEN", "MONOROBOT_GITHUB_TOKEN", "HF_TOKEN", "RAS_SHELL_KEY"):
        monkeypatch.setenv(name, "secret-" + name)
    seen = tmp_path / "env"
    uv = _fake_uv(tmp_path / "bin", f'env > "{seen}"; echo "uv 0.13.0"')
    assert api.uv_version(str(uv)) == "0.13.0"
    env = seen.read_text()
    assert "secret-" not in env
    assert f"HOME={os.environ['HOME']}" in env.splitlines()   # the allowlist still goes through


def test_catalog_lists_every_app_with_its_latest_version(engine: EngineServer) -> None:
    payload = _get(engine, "/v0/catalog")
    assert payload["source"] == "network"
    assert isinstance(payload["fetched_at"], int)
    assert payload["count"] == 2
    pick, stack = payload["apps"]
    assert pick["id"] == "acme/pick"
    assert (pick["handle"], pick["name"]) == ("acme", "pick")
    assert pick["robots"] == ["hf_so101_follower"]
    assert pick["latest"]["version"] == "0.2.0"       # stable beats the newer release candidate
    assert pick["latest"]["signed"] is True
    assert pick["latest"]["signed_by"] == "acme"
    assert pick["latest"]["size"] == 2048
    assert "versions" not in pick
    assert stack["description"] == "Stack <b>blocks</b>"   # passed through as text, for the UI to escape


def test_catalog_answers_the_starter_pick(engine: EngineServer, catalog_server) -> None:
    data = _catalog(extra=True)
    data["apps"]["zed/wave"]["pick"] = "starter"
    data["apps"]["zed/stack"]["pick"] = "featured"   # unknown: read as null
    (catalog_server.root / "catalog.json").write_text(json.dumps(data), encoding="utf-8")

    picks = {a["id"]: a["pick"] for a in _get(engine, "/v0/catalog")["apps"]}
    assert picks == {"acme/pick": None, "zed/stack": None, "zed/wave": "starter"}
    assert _get(engine, "/v0/catalog/zed/wave")["app"]["pick"] == "starter"
    assert _get(engine, "/v0/catalog/zed/stack")["app"]["pick"] is None


def test_catalog_search_filters_by_text_and_robot(engine: EngineServer) -> None:
    assert [a["id"] for a in _get(engine, "/v0/catalog?q=stack")["apps"]] == ["zed/stack"]
    assert [a["id"] for a in _get(engine, "/v0/catalog?q=PICK%20things")["apps"]] == ["acme/pick"]
    assert [a["id"] for a in _get(engine, "/v0/catalog?robot=lynxmotion_al5d")["apps"]] == ["zed/stack"]
    nothing = _get(engine, "/v0/catalog?q=stack&robot=hf_so101_follower")
    assert (nothing["count"], nothing["apps"]) == (0, [])


def test_catalog_is_cached_like_the_cli_and_refreshes_on_request(engine: EngineServer, catalog_server) -> None:
    assert _get(engine, "/v0/catalog")["source"] == "network"
    assert _get(engine, "/v0/catalog")["source"] == "cache"
    assert len(catalog_server.requests_for("/v1/catalog")) == 1
    (catalog_server.root / "catalog.json").write_text(json.dumps(_catalog(extra=True)), encoding="utf-8")
    refreshed = _get(engine, "/v0/catalog?refresh=1")
    assert refreshed["source"] == "network"
    assert refreshed["count"] == 3
    assert len(catalog_server.requests_for("/v1/catalog")) == 2
    # The CLI reads the same cache file.
    cached = json.loads((Path(os.environ["MONOROBOT_HOME"]) / "cache" / "catalog.json").read_text())
    assert "zed/wave" in cached["apps"]


@pytest.mark.parametrize("query", ["refresh=maybe", "q=" + "x" * 201, "robot=" + "y" * 201])
def test_catalog_refuses_bad_queries(engine: EngineServer, query: str) -> None:
    status, _, payload = _call(engine, "GET", f"/v0/catalog?{query}")
    assert status == 400
    assert payload["error"]["code"] == "bad_request"


def test_catalog_app_has_every_version_newest_first(engine: EngineServer) -> None:
    payload = _get(engine, "/v0/catalog/acme/pick")
    app = payload["app"]
    assert payload["source"] in ("network", "cache")
    assert app["id"] == "acme/pick"
    assert [v["version"] for v in app["versions"]] == ["0.2.0", "0.1.0", "0.3.0-rc1"]
    first = app["versions"][0]
    assert first["mrbot_url"].endswith("/pick-0.2.0.mrbot")
    assert first["sig_url"].endswith("/pick-0.2.0.mrbot.sig")
    assert first["sha256"] == SHA
    assert first["published_at"].startswith("2026-10-01")
    # Handles are case-insensitive, like GitHub logins.
    assert _get(engine, "/v0/catalog/ACME/pick")["app"]["id"] == "acme/pick"


@pytest.mark.parametrize("path", ["/v0/catalog/acme/nothing", "/v0/catalog/acme/Bad%20Name", "/v0/catalog/-x-/pick"])
def test_catalog_app_not_found(engine: EngineServer, path: str) -> None:
    status, _, payload = _call(engine, "GET", path)
    assert status == 404
    assert payload["error"]["code"] == "not_found"
    assert payload["error"]["message"] == "This app is not in the store."


def test_catalog_offline_with_no_cache_says_offline(catalog_server, monkeypatch) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        closed = sock.getsockname()[1]
    monkeypatch.setenv("MONOROBOT_STORE_URL", f"http://127.0.0.1:{closed}")
    server = EngineServer()
    server.start()
    try:
        status, _, payload = _call(server, "GET", "/v0/catalog")
    finally:
        server.stop()
    assert status == 503
    assert payload["error"]["code"] == "offline"
    assert "cannot reach the catalog" in payload["error"]["detail"]


def test_a_store_without_a_catalog_says_store_unavailable(engine: EngineServer, catalog_server) -> None:
    (catalog_server.root / "catalog.json").unlink()
    status, _, payload = _call(engine, "GET", "/v0/catalog")
    assert status == 503
    assert payload["error"]["code"] == "store_unavailable"
    assert "HTTP 404" in payload["error"]["detail"]


def test_with_the_store_off_the_catalog_is_store_unavailable_saying_so(catalog_server, monkeypatch) -> None:
    monkeypatch.setenv("MONOROBOT_STORE_URL", "off")
    server = EngineServer()
    server.start()
    try:
        status, _, payload = _call(server, "GET", "/v0/catalog")
        again = _call(server, "GET", "/v0/catalog/acme/pick")
    finally:
        server.stop()
    assert (status, payload["error"]["code"]) == (503, "store_unavailable")
    assert payload["error"]["message"] == "The store is off on this computer."
    assert "MONOROBOT_STORE_URL=off" in payload["error"]["detail"]
    assert (again[0], again[2]["error"]["code"]) == (503, "store_unavailable")


def test_catalog_broken_upstream_says_store_unavailable(engine: EngineServer, catalog_server) -> None:
    (catalog_server.root / "catalog.json").write_text("{broken", encoding="utf-8")
    status, _, payload = _call(engine, "GET", "/v0/catalog")
    assert status == 503
    assert payload["error"]["code"] == "store_unavailable"
    assert payload["error"]["message"] == "The store can't be reached."


def test_catalog_says_how_it_was_read(engine: EngineServer, monkeypatch) -> None:
    monkeypatch.delenv("MONOROBOT_GITHUB_TOKEN", raising=False)
    payload = _get(engine, "/v0/catalog")
    assert (payload["access"], payload["private"]) == ("anonymous", False)
    pick = payload["apps"][0]
    assert pick["pick"] is None
    latest = pick["latest"]
    assert (latest["also_uses"], latest["notes"], latest["remix_of"], latest["private"], latest["media"]) == (
        None, "", "", False, None,
    )
    assert [a["id"] for a in _get(engine, "/v0/catalog?robot=sim_so101_follower")["apps"]] == ["acme/pick"]


def test_catalog_falls_back_to_the_stale_cache_with_its_age(engine: EngineServer, catalog_server) -> None:
    first = _get(engine, "/v0/catalog")
    catalog_server.stop()
    stale = _get(engine, "/v0/catalog?refresh=true")
    assert stale["source"] == "stale-cache"
    assert stale["fetched_at"] == first["fetched_at"]
    assert stale["count"] == 2


def test_maker_text_with_a_lone_surrogate_breaks_nothing(engine: EngineServer, catalog_server) -> None:
    # JSON allows "\ud800" and the catalog parser accepts it; UTF-8 can't encode it.
    data = _catalog()
    data["apps"]["evil/app"] = {
        "description": "\ud800", "robots": ["hf_so101_follower"],
        "repo": "https://github.com/evil/app", "latest": "0.1.0",
        "versions": {"0.1.0": _version("evil", "app", "0.1.0")},
    }
    (catalog_server.root / "catalog.json").write_text(json.dumps(data), encoding="utf-8")
    listing = _get(engine, "/v0/catalog")
    assert {a["id"]: a["description"] for a in listing["apps"]}["evil/app"] == "\ud800"
    assert _get(engine, "/v0/catalog/acme/pick")["app"]["id"] == "acme/pick"
    assert _get(engine, "/v0/catalog/evil/app")["app"]["description"] == "\ud800"
    assert [a["id"] for a in _get(engine, "/v0/catalog?q=things")["apps"]] == ["acme/pick"]

    folder = _install_folder("odd")
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["description"] = "\ud800"
    (folder / "manifest.json").write_text(json.dumps(manifest))
    apps = _get(engine, "/v0/apps")["apps"]
    assert [(a["name"], a["description"]) for a in apps] == [("odd", "\ud800")]


def test_an_oversized_catalog_is_store_unavailable(engine: EngineServer, monkeypatch) -> None:
    import functools

    from monorobot.store import catalog as catalog_mod

    monkeypatch.setattr(catalog_mod, "request", functools.partial(catalog_mod.request, max_bytes=100))
    status, _, payload = _call(engine, "GET", "/v0/catalog")
    assert status == 503
    assert payload["error"]["code"] == "store_unavailable"
    assert "exceeds 100 bytes" in payload["error"]["detail"]


class BlackHole:
    """A catalog host that accepts connections and never answers."""

    def __init__(self) -> None:
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.conns: list[socket.socket] = []
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.sock.getsockname()[1]}/v1/catalog"

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.conns.append(conn)

    def close(self) -> None:
        self.sock.close()
        for conn in self.conns:
            conn.close()


@pytest.fixture
def black_hole(monkeypatch):
    hole = BlackHole()
    monkeypatch.setenv("MONOROBOT_TEST_SEAMS", "1")
    monkeypatch.setenv("MONOROBOT_STORE_URL", hole.url.removesuffix("/v1/catalog"))
    switches.reset()
    try:
        yield hole
    finally:
        hole.close()


def _write_cache(url: str, *, age: float) -> None:
    cache = default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "catalog.json").write_text(json.dumps(_catalog()), encoding="utf-8")
    meta = {"url": url, "etag": "", "fetched_at": time.time() - age}
    (cache / "catalog.meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _timed_calls(server: EngineServer, path: str, n: int) -> list[tuple[float, int, Any]]:
    """``n`` concurrent GETs: (seconds taken, status, payload) for each."""
    results: list[Any] = [None] * n

    def run(i: int) -> None:
        started = time.monotonic()
        status, _, payload = _call(server, "GET", path)
        results[i] = (time.monotonic() - started, status, payload)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    return results


def test_a_hanging_store_never_holds_up_an_old_cached_copy(black_hole: BlackHole) -> None:
    _write_cache(black_hole.url, age=2 * 3600)
    server = EngineServer(catalog_timeout=1.0)
    server.start()
    try:
        results = _timed_calls(server, "/v0/catalog", 3)
        assert [(status, payload["source"]) for _, status, payload in results] == [(200, "stale-cache")] * 3
        assert max(took for took, _, _ in results) < 0.9   # answered from disk, not after the timeout
        _wait_for(lambda: server.catalog._flight is None)   # the one background refresh timed out
        assert len(black_hole.conns) == 1
        took, status, payload = _timed_calls(server, "/v0/catalog", 1)[0]
        assert (status, payload["source"]) == (200, "stale-cache") and took < 0.9
        time.sleep(0.2)
        assert len(black_hole.conns) == 1   # no new attempt for a minute after a failure
    finally:
        server.stop()


def test_a_hanging_store_with_nothing_cached_costs_one_timeout(black_hole: BlackHole) -> None:
    server = EngineServer(catalog_timeout=1.0)
    server.start()
    try:
        results = _timed_calls(server, "/v0/catalog", 3)
        assert [(status, payload["error"]["code"]) for _, status, payload in results] == [(503, "offline")] * 3
        assert max(took for took, _, _ in results) < 1.9   # one shared timeout, not one each
        assert len(black_hole.conns) == 1
        took, status, payload = _timed_calls(server, "/v0/catalog", 1)[0]
        assert (status, payload["error"]["code"]) == (503, "offline") and took < 0.9
        assert len(black_hole.conns) == 1
        status, _, _ = _call(server, "GET", "/v0/catalog?refresh=1")   # refresh always tries
        assert status == 503
        assert len(black_hole.conns) == 2
    finally:
        server.stop()


def test_an_old_copy_is_refreshed_in_the_background_and_the_ui_is_told(catalog_server) -> None:
    load_catalog()                     # cache what the store has ...
    meta_path = default_cache_dir() / "catalog.meta.json"
    meta = json.loads(meta_path.read_text())
    old = meta["fetched_at"] - 2 * 3600
    meta_path.write_text(json.dumps({**meta, "fetched_at": old}))   # ... two hours ago
    server = EngineServer()
    server.start()
    client = WSClient(server)
    try:
        client.recv_json()
        stale = _get(server, "/v0/catalog")
        assert stale["source"] == "stale-cache"
        assert stale["fetched_at"] == int(old * 1000)
        event = client.recv_until("catalog")
        # The store said the copy is still right (304): the UI should fetch again to drop its "old copy" note.
        assert event["data"]["source"] == "cache"
        assert event["data"]["fetched_at"] > stale["fetched_at"]
        fresh = _get(server, "/v0/catalog")
        assert fresh["source"] == "cache"
        assert fresh["fetched_at"] == event["data"]["fetched_at"]
    finally:
        client.close()
        server.stop()


class Probe:
    """Routes that show what a handler received, and answers of every kind."""

    def __init__(self) -> None:
        self.calls = 0
        self.release = threading.Event()

    def echo(self, _server: EngineServer, req: Request) -> Any:
        self.calls += 1
        return {"params": req.params, "query": req.query, "body": req.body}

    def accepted(self, _server: EngineServer, _req: Request) -> Any:
        return Reply(202, {"job": {"id": "j_probe"}})

    def chunks(self, _server: EngineServer, _req: Request) -> Any:
        def gen():
            yield b"one"
            yield b"two"
        return BinaryReply(200, "application/octet-stream", gen())

    def sized(self, _server: EngineServer, _req: Request) -> Any:
        return BinaryReply(200, "image/jpeg", iter([b"\xff\xd8", b"\xff\xd9"]), length=4,
                           headers=(("X-Frame", "1"),))

    def raw_bytes(self, _server: EngineServer, _req: Request) -> Any:
        return BinaryReply(200, "image/png", b"\x89PNG")

    def refused(self, _server: EngineServer, _req: Request) -> Any:
        def gen():
            raise ApiError(404, "no_camera", "No camera.", "none attached")
            yield b""   # a generator: nothing runs until the first chunk is asked for
        return BinaryReply(200, "application/octet-stream", gen())

    def hold(self, _server: EngineServer, _req: Request) -> Any:
        def gen():
            yield b"start"
            while not self.release.wait(0.05):
                yield b""   # like a camera between frames: nothing to send yet
        return BinaryReply(200, "multipart/x-mixed-replace; boundary=mrframe", gen())

    def start_job(self, server: EngineServer, req: Request) -> Any:
        def work(ctx: JobContext) -> dict[str, Any]:
            ctx.step("verify")
            ctx.log("checking the signature")
            ctx.confirm({"kind": "install_sheet", "reasons": ["first_install"], "sheet": {}})
            ctx.step("install")
            while not self.release.wait(0.02):
                ctx.check()
            return {"name": "pick", "version": "0.2.0", "path": "/x"}

        job = server.jobs.start("install", "acme/pick", work, steps=["verify", "install"], exclusive_key="app:pick")
        return Reply(202, {"job": job.to_dict()})

    def raises(self, server: EngineServer, req: Request) -> Any:
        """Raise what routes raise: engine exceptions, or a plain bug."""
        kind = req.params["kind"]
        if kind == "servetoken":
            raise RuntimeError(f"the shell sent {server.token} where a name goes")
        if kind == "apitoken":
            raise ApiError(400, "bad_request", "Bad request.", f"$.name: {server.token} is not a name")
        if kind == "storeoff":
            raise StoreOff("The store is off (MONOROBOT_STORE_URL=off). Unset it to use the Robot App Store.")
        if kind == "notfound":
            raise NotFoundError("acme/nothing is not in the catalog")
        if kind == "auth":
            raise AuthError(f"GitHub refused {GH_TOKEN}")
        raise RuntimeError(f"upstream said: Authorization token {GH_TOKEN}")

    def routes(self) -> list[Route]:
        echo = r"/v0/probe/echo/(?P<id>[A-Za-z0-9_-]{1,64})"
        return [
            Route("GET", r"/v0/probe/raises/(?P<kind>[a-z]+)", self.raises),
            Route("POST", r"/v0/probe/job", self.start_job),
            Route("GET", echo, self.echo),
            Route("POST", echo, self.echo),
            Route("PATCH", echo, self.echo),
            Route("DELETE", echo, self.echo),
            Route("POST", r"/v0/probe/accepted", self.accepted),
            Route("GET", r"/v0/probe/chunks", self.chunks),
            Route("GET", r"/v0/probe/sized", self.sized),
            Route("GET", r"/v0/probe/bytes", self.raw_bytes),
            Route("GET", r"/v0/probe/refused", self.refused),
            Route("GET", r"/v0/probe/hold", self.hold),
        ]


@pytest.fixture
def probe() -> Probe:
    return Probe()


@pytest.fixture
def probe_engine(catalog_server, probe: Probe):
    server = EngineServer(origins=[APP_ORIGIN, DEV_ORIGIN], routes=all_routes() + probe.routes())
    server.start()
    try:
        yield server
    finally:
        probe.release.set()
        server.stop()


def _json_call(server: EngineServer, method: str, path: str, body: bytes, **kw: Any):
    headers = {"Content-Type": "application/json", **kw.pop("headers", {})}
    return _call(server, method, path, body=body, headers=headers, **kw)


def _request_head(server: EngineServer, method: str, path: str, *extra: str, token: bool = True) -> bytes:
    lines = [f"{method} {path} HTTP/1.1", f"Host: {server.host_header}"]
    if token:
        lines.append(f"Authorization: Bearer {server.token}")
    lines.extend(extra)
    return ("\r\n".join(lines) + "\r\n\r\n").encode()


def _answer_without_sending_the_body(server: EngineServer, head: bytes) -> tuple[bytes, bool]:
    """Send only the head of a request that announces a body; return the answer and whether the server closed."""
    with socket.create_connection(("127.0.0.1", server.port), timeout=5) as sock:
        sock.sendall(head)
        chunks = []
        try:
            while chunk := sock.recv(65536):
                chunks.append(chunk)
        except TimeoutError:
            return b"".join(chunks), False
    return b"".join(chunks), True


@pytest.mark.parametrize("kind, status, code", [
    ("storeoff", 503, "store_unavailable"),
    ("notfound", 404, "not_found"),
    ("auth", 401, "auth_required"),
])
def test_engine_exceptions_from_a_route_answer_with_their_own_code(
    probe_engine: EngineServer, caplog, kind: str, status: int, code: str,
) -> None:
    caplog.set_level(logging.DEBUG, logger="monorobot.serve")
    got, headers, payload = _call(probe_engine, "GET", f"/v0/probe/raises/{kind}")
    assert (got, payload["error"]["code"]) == (status, code)
    assert payload["error"]["message"] and payload["error"]["detail"]
    assert GH_TOKEN not in json.dumps(payload)
    if status == 401:
        assert headers["WWW-Authenticate"] == "Bearer"
    # An error the table knows is an answer, not a bug: no traceback in the log.
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_a_route_that_fails_is_internal_with_no_token_in_the_answer_or_the_log(
    probe_engine: EngineServer, caplog,
) -> None:
    caplog.set_level(logging.DEBUG, logger="monorobot.serve")
    status, _, payload = _call(probe_engine, "GET", "/v0/probe/raises/bug")
    assert status == 500
    assert payload["error"]["code"] == "internal"
    assert payload["error"]["detail"] == "RuntimeError: upstream said: Authorization token [token]"
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "GET /v0/probe/raises/bug failed" in caplog.text
    assert "Traceback" in caplog.text and "[token]" in caplog.text
    assert GH_TOKEN not in caplog.text


def test_the_serve_token_never_reaches_a_detail_or_the_log(probe_engine: EngineServer, caplog) -> None:
    caplog.set_level(logging.DEBUG, logger="monorobot.serve")
    token = probe_engine.token
    status, _, payload = _call(probe_engine, "GET", "/v0/probe/raises/servetoken")
    assert (status, payload["error"]["code"]) == (500, "internal")
    assert payload["error"]["detail"] == "RuntimeError: the shell sent [token] where a name goes"
    status, _, payload = _call(probe_engine, "GET", "/v0/probe/raises/apitoken")
    assert (status, payload["error"]["detail"]) == (400, "$.name: [token] is not a name")
    logging.getLogger("monorobot.serve").warning("a log line with %s in it", token)
    assert "Traceback" in caplog.text and "the shell sent [token]" in caplog.text
    assert "a log line with [token] in it" in caplog.text
    assert token not in caplog.text


def test_a_json_body_reaches_the_handler(probe_engine: EngineServer) -> None:
    status, _, payload = _json_call(probe_engine, "POST", "/v0/probe/echo/r_1?x=2", b'{"accept": true, "n": [1]}')
    assert status == 200
    assert payload == {"params": {"id": "r_1"}, "query": {"x": "2"}, "body": {"accept": True, "n": [1]}}


def test_an_empty_or_missing_body_is_an_empty_object(probe_engine: EngineServer) -> None:
    status, _, payload = _call(probe_engine, "POST", "/v0/probe/echo/a", body=b"")   # Content-Length: 0
    assert (status, payload["body"]) == (200, {})
    status, _, payload = _call(probe_engine, "POST", "/v0/probe/echo/a")   # no Content-Length at all
    assert (status, payload["body"]) == (200, {})


def test_a_body_needs_the_json_content_type(probe_engine: EngineServer) -> None:
    status, _, payload = _call(probe_engine, "POST", "/v0/probe/echo/a", body=b"{}")
    assert status == 415
    assert payload["error"]["code"] == "bad_request"
    status, _, payload = _call(probe_engine, "POST", "/v0/probe/echo/a", body=b"{}",
                               headers={"Content-Type": "text/plain"})
    assert status == 415
    status, _, payload = _call(probe_engine, "POST", "/v0/probe/echo/a", body=b'{"a": "caf\xc3\xa9"}',
                               headers={"Content-Type": "application/json; charset=utf-8"})
    assert (status, payload["body"]) == (200, {"a": "café"})


@pytest.mark.parametrize("body, says", [
    (b'{"a": "\xff"}', "not UTF-8"),
    (b"[1, 2]", "must be a JSON object, not an array"),
    (b'"text"', "must be a JSON object, not a string"),
    (b"{not json", "not JSON"),
    (b"[" * 30000 + b"]" * 30000, "not JSON"),
])
def test_bodies_that_are_not_a_json_object_are_400(probe_engine: EngineServer, body: bytes, says: str) -> None:
    status, _, payload = _json_call(probe_engine, "POST", "/v0/probe/echo/a", body)
    assert status == 400
    assert payload["error"]["code"] == "bad_request"
    assert says in payload["error"]["detail"]


def test_an_oversized_body_is_refused_before_it_is_sent(probe_engine: EngineServer, probe: Probe) -> None:
    head = _request_head(probe_engine, "POST", "/v0/probe/echo/a",
                         "Content-Type: application/json", "Content-Length: 70000")
    answer, closed = _answer_without_sending_the_body(probe_engine, head)
    assert _status_of(answer) == 413
    assert _body_of(answer)["error"]["code"] == "too_large"
    assert closed
    assert probe.calls == 0


def test_a_chunked_body_is_411_and_closes(probe_engine: EngineServer, probe: Probe) -> None:
    head = _request_head(probe_engine, "POST", "/v0/probe/echo/a",
                         "Content-Type: application/json", "Transfer-Encoding: chunked")
    answer, closed = _answer_without_sending_the_body(probe_engine, head)
    assert _status_of(answer) == 411
    assert _body_of(answer)["error"]["code"] == "bad_request"
    assert closed
    assert probe.calls == 0


@pytest.mark.parametrize("extra, token, path, status", [
    (("Origin: https://evil.example",), True, "/v0/probe/echo/a", 403),
    ((), False, "/v0/probe/echo/a", 401),
    ((), True, "/v0/probe/nothing", 404),
    ((), True, "/v0/health", 405),
])
def test_refusals_come_before_any_body_byte_is_read(
    probe_engine: EngineServer, probe: Probe, extra: tuple[str, ...], token: bool, path: str, status: int,
) -> None:
    head = _request_head(probe_engine, "POST", path, *extra, "Content-Type: application/json",
                         "Content-Length: 10", token=token)
    answer, closed = _answer_without_sending_the_body(probe_engine, head)
    assert _status_of(answer) == status
    assert closed   # the unread body must never be parsed as the next request
    assert probe.calls == 0


def test_100_continue_is_sent_only_once_every_check_passed(probe_engine: EngineServer, probe: Probe) -> None:
    body = b'{"n": 3}'
    expect = ("Content-Type: application/json", f"Content-Length: {len(body)}", "Expect: 100-continue")
    with socket.create_connection(("127.0.0.1", probe_engine.port), timeout=5) as sock:
        sock.sendall(_request_head(probe_engine, "POST", "/v0/probe/echo/a", *expect, "Connection: close"))
        assert sock.recv(4096).startswith(b"HTTP/1.1 100 Continue\r\n\r\n")
        sock.sendall(body)
        answer = b""
        while chunk := sock.recv(65536):
            answer += chunk
    assert _status_of(answer) == 200
    assert _body_of(answer)["body"] == {"n": 3}

    refused, closed = _answer_without_sending_the_body(
        probe_engine, _request_head(probe_engine, "POST", "/v0/probe/echo/a", *expect, token=False))
    assert _status_of(refused) == 401   # no 100 Continue first
    assert closed
    assert probe.calls == 1


def test_delete_and_patch_take_a_body(probe_engine: EngineServer) -> None:
    for method in ("DELETE", "PATCH"):
        status, _, payload = _json_call(probe_engine, method, "/v0/probe/echo/b", b'{"keep": false}')
        assert (status, payload["body"]) == (200, {"keep": False})


def test_the_connection_stays_open_after_a_body_is_read(probe_engine: EngineServer) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", probe_engine.port, timeout=10)
    headers = {"Host": probe_engine.host_header, "Authorization": f"Bearer {probe_engine.token}"}
    as_json = {**headers, "Content-Type": "application/json"}
    try:
        conn.request("POST", "/v0/probe/echo/a", body=b'{"n": 1}', headers=as_json)
        first = conn.getresponse()
        assert (first.status, json.loads(first.read())["body"]) == (200, {"n": 1})
        assert first.headers.get("Connection") != "close"
        conn.request("POST", "/v0/probe/echo/a", body=b"{}", headers={**headers, "Content-Type": "text/plain"})
        second = conn.getresponse()
        assert second.status == 415   # read whole before it was judged, so the connection is still good
        second.read()
        conn.request("GET", "/v0/health", headers=headers)
        assert conn.getresponse().status == 200
    finally:
        conn.close()


def test_a_get_with_a_body_is_answered_then_closed(probe_engine: EngineServer) -> None:
    status, headers, payload = _json_call(probe_engine, "GET", "/v0/probe/echo/a", b'{"ignored": true}')
    assert (status, payload["body"]) == (200, {})
    assert headers.get("Connection") == "close"


def test_a_handler_can_answer_202(probe_engine: EngineServer) -> None:
    status, _, payload = _call(probe_engine, "POST", "/v0/probe/accepted")
    assert (status, payload) == (202, {"job": {"id": "j_probe"}})


def test_a_binary_stream_sends_each_chunk_then_closes(probe_engine: EngineServer) -> None:
    response = _raw(probe_engine, _request_head(probe_engine, "GET", "/v0/probe/chunks"))
    head, _, body = response.partition(b"\r\n\r\n")
    assert _status_of(response) == 200
    assert b"Content-Type: application/octet-stream" in head
    assert b"Connection: close" in head
    assert b"Content-Length" not in head
    assert b"Cache-Control: no-store" in head
    assert body == b"onetwo"


def test_binary_answers_with_a_length_keep_the_connection(probe_engine: EngineServer) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", probe_engine.port, timeout=10)
    headers = {"Host": probe_engine.host_header, "Authorization": f"Bearer {probe_engine.token}"}
    try:
        conn.request("GET", "/v0/probe/sized", headers=headers)
        resp = conn.getresponse()
        assert (resp.status, resp.headers["Content-Length"], resp.headers["X-Frame"]) == (200, "4", "1")
        assert resp.read() == b"\xff\xd8\xff\xd9"
        conn.request("GET", "/v0/probe/bytes", headers=headers)
        resp = conn.getresponse()
        assert (resp.headers["Content-Type"], resp.read()) == ("image/png", b"\x89PNG")
    finally:
        conn.close()


def test_a_stream_refused_before_its_first_byte_answers_json(probe_engine: EngineServer) -> None:
    status, _, payload = _call(probe_engine, "GET", "/v0/probe/refused")
    assert status == 404
    assert payload["error"]["code"] == "no_camera"
    assert probe_engine.open_binary_streams == 0


def _open_stream(server: EngineServer, path: str) -> socket.socket:
    sock = socket.create_connection(("127.0.0.1", server.port), timeout=10)
    sock.sendall(_request_head(server, "GET", path))
    buf = b""
    while not buf.endswith(b"start"):
        chunk = sock.recv(4096)
        assert chunk, buf
        buf += chunk
    assert _status_of(buf) == 200
    return sock


def test_a_fifth_binary_stream_is_busy(probe_engine: EngineServer, probe: Probe) -> None:
    held = [_open_stream(probe_engine, "/v0/probe/hold") for _ in range(4)]
    try:
        assert probe_engine.open_binary_streams == 4
        status, _, payload = _call(probe_engine, "GET", "/v0/probe/hold")
        assert status == 503
        assert payload["error"]["code"] == "busy"
        # A whole answer in bytes is not a stream and still goes out.
        whole = _raw(probe_engine, _request_head(probe_engine, "GET", "/v0/probe/bytes", "Connection: close"))
        assert _status_of(whole) == 200
    finally:
        probe.release.set()
        for sock in held:
            sock.close()
    _wait_for(lambda: probe_engine.open_binary_streams == 0)


def test_stopping_serve_ends_a_binary_stream(catalog_server, probe: Probe) -> None:
    server = EngineServer(routes=all_routes() + probe.routes())
    server.start()
    sock = _open_stream(server, "/v0/probe/hold")
    try:
        server.stop()
        assert server.open_binary_streams == 0
    finally:
        sock.close()


def test_serve_call_reads_serve_json_and_prints_the_answer(probe_engine: EngineServer, capsys) -> None:
    from scripts import serve_call

    write_state(probe_engine)
    assert serve_call.main(["get", "/v0/health"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("200\n")
    assert json.loads(out.partition("\n")[2])["pid"] == os.getpid()
    assert serve_call.main(["POST", "/v0/probe/echo/a", '{"n": 2}']) == 0
    assert json.loads(capsys.readouterr().out.partition("\n")[2])["body"] == {"n": 2}
    assert serve_call.main(["POST", "/v0/health"]) == 1   # 405


def test_serve_call_refuses_the_real_engine_home(tmp_path: Path, monkeypatch) -> None:
    import types

    from scripts import serve_call

    real = tmp_path / "real-user"
    (real / ".monorobot").mkdir(parents=True)
    monkeypatch.setattr(serve_call.pwd, "getpwuid", lambda uid: types.SimpleNamespace(pw_dir=str(real)))
    for engine_home in (real / ".monorobot", real / ".monorobot" / "x"):
        monkeypatch.setenv("MONOROBOT_HOME", str(engine_home))
        with pytest.raises(SystemExit, match="real"):
            serve_call.main(["GET", "/v0/health"])
    monkeypatch.delenv("MONOROBOT_HOME")
    with pytest.raises(SystemExit, match="set MONOROBOT_HOME"):
        serve_call.main(["GET", "/v0/health"])


def test_serve_call_takes_the_documented_scratch_home(tmp_path: Path, monkeypatch) -> None:
    from scripts import serve_call

    scratch = tmp_path / "eng-check" / "home"   # HOME moved too, MONOROBOT_HOME in it
    scratch.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(scratch))
    monkeypatch.setenv("MONOROBOT_HOME", str(scratch / ".monorobot"))
    with pytest.raises(SystemExit, match="no running serve found"):   # past the home check
        serve_call.main(["GET", "/v0/health"])


def test_preflight_lists_every_mounted_method(probe_engine: EngineServer) -> None:
    status, headers, _ = _call(probe_engine, "OPTIONS", "/v0/probe/echo/a", token=None, headers={
        "Origin": APP_ORIGIN, "Access-Control-Request-Method": "PATCH",
    })
    assert status == 204
    assert headers["Access-Control-Allow-Methods"] == "GET, POST, PATCH, DELETE"


def _wait_job(server: EngineServer, job_id: str, state: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        job = _get(server, f"/v0/jobs/{job_id}")["job"]
        if job["state"] == state:
            return job
        assert time.monotonic() < deadline, f"job is {job['state']}, not {state}"
        time.sleep(0.02)


def test_there_are_no_jobs_at_first(engine: EngineServer) -> None:
    assert _get(engine, "/v0/jobs?active=1") == {"jobs": []}
    assert _get(engine, "/v0/jobs") == {"jobs": []}


def test_a_job_runs_waits_for_a_confirmation_and_ends(probe_engine: EngineServer, probe: Probe) -> None:
    client = WSClient(probe_engine)
    try:
        client.recv_json()
        status, _, payload = _call(probe_engine, "POST", "/v0/probe/job")
        assert status == 202
        job_id = payload["job"]["id"]
        assert payload["job"]["kind"] == "install" and payload["job"]["target"] == "acme/pick"

        status, _, busy = _call(probe_engine, "POST", "/v0/probe/job")
        assert status == 409
        assert busy["error"]["code"] == "busy"
        assert busy["error"]["info"] == {"job_id": job_id}

        waiting = _wait_job(probe_engine, job_id, "needs_confirmation")
        assert (waiting["confirmation"]["id"], waiting["confirmation"]["kind"]) == ("1", "install_sheet")
        assert [j["id"] for j in _get(probe_engine, "/v0/jobs?active=1")["jobs"]] == [job_id]
        read = _get(probe_engine, f"/v0/jobs/{job_id}?log=1")
        assert read["log"] == ["checking the signature"]
        assert "log" not in _get(probe_engine, f"/v0/jobs/{job_id}")

        accept = b'{"accept": true, "confirmation_id": "1"}'
        status, _, answer = _json_call(probe_engine, "POST", f"/v0/jobs/{job_id}/confirm", accept)
        assert status == 200
        assert (answer["job"]["state"], answer["job"]["confirmation"]) == ("running", None)
        status, _, again = _json_call(probe_engine, "POST", f"/v0/jobs/{job_id}/confirm", accept)
        assert (status, again["error"]["code"]) == (409, "job_not_waiting")

        probe.release.set()
        done = _wait_job(probe_engine, job_id, "done")
        assert done["result"] == {"name": "pick", "version": "0.2.0", "path": "/x"}
        assert _get(probe_engine, "/v0/jobs?active=1") == {"jobs": []}
        status, _, finished = _call(probe_engine, "POST", f"/v0/jobs/{job_id}/cancel")
        assert (status, finished["error"]["code"]) == (409, "job_finished")

        states = []
        while not states or states[-1] != "done":
            event = client.recv_until("jobs")
            assert event["data"]["id"] == job_id
            assert isinstance(event["seq"], int)
            states.append(event["data"]["state"])
        assert states[0] == "queued"
        assert "needs_confirmation" in states
        assert states.index("needs_confirmation") < len(states) - 1
    finally:
        client.close()


def test_job_events_reach_only_streams_that_asked_for_jobs(probe_engine: EngineServer) -> None:
    jobs_only = WSClient(probe_engine, query="?topics=jobs")
    apps_only = WSClient(probe_engine, query="?topics=apps")
    try:
        jobs_only.recv_json()
        apps_only.recv_json()
        job_id = _call(probe_engine, "POST", "/v0/probe/job")[2]["job"]["id"]
        event = jobs_only.recv_json()
        assert (event["topic"], event["data"]["id"], event["data"]["state"]) == ("jobs", job_id, "queued")
        assert isinstance(event["seq"], int)
        _wait_job(probe_engine, job_id, "needs_confirmation")
        probe_engine.bus.publish("apps", {"event": "marker"})
        assert apps_only.recv_json()["data"] == {"event": "marker"}   # none of the job's events came first
    finally:
        jobs_only.close()
        apps_only.close()


@pytest.mark.parametrize("body, detail", [
    (b"{}", "$.accept: expected true or false"),
    (b'{"confirmation_id": "1"}', "$.accept: expected true or false"),
    (b'{"accept": true}', "$.confirmation_id: expected a string"),
    (b'{"accept": true, "confirmation_id": null}', "$.confirmation_id: expected a string"),
    (b'{"accept": true, "confirmation_id": 1}', "$.confirmation_id: expected a string"),
    (b'{"accept": true, "confirmation_id": "' + b"1" * 33 + b'"}', "$.confirmation_id: at most 32 characters"),
])
def test_a_confirm_body_needs_accept_and_the_id_to_accept(probe_engine: EngineServer, body: bytes, detail: str) -> None:
    job_id = _call(probe_engine, "POST", "/v0/probe/job")[2]["job"]["id"]
    _wait_job(probe_engine, job_id, "needs_confirmation")
    status, _, payload = _json_call(probe_engine, "POST", f"/v0/jobs/{job_id}/confirm", body)
    assert (status, payload["error"]["code"], payload["error"]["detail"]) == (400, "bad_request", detail)
    assert _get(probe_engine, f"/v0/jobs/{job_id}")["job"]["state"] == "needs_confirmation"


def test_an_answer_to_another_confirmation_is_409(probe_engine: EngineServer) -> None:
    job_id = _call(probe_engine, "POST", "/v0/probe/job")[2]["job"]["id"]
    _wait_job(probe_engine, job_id, "needs_confirmation")
    for body in (b'{"accept": true, "confirmation_id": "2"}', b'{"accept": false, "confirmation_id": "0"}'):
        status, _, payload = _json_call(probe_engine, "POST", f"/v0/jobs/{job_id}/confirm", body)
        assert (status, payload["error"]["code"]) == (409, "job_not_waiting")
    assert _get(probe_engine, f"/v0/jobs/{job_id}")["job"]["state"] == "needs_confirmation"


def test_refusing_the_confirmation_cancels_the_job(probe_engine: EngineServer) -> None:
    job_id = _call(probe_engine, "POST", "/v0/probe/job")[2]["job"]["id"]
    _wait_job(probe_engine, job_id, "needs_confirmation")
    status, _, payload = _json_call(probe_engine, "POST", f"/v0/jobs/{job_id}/confirm", b'{"accept": "no"}')
    assert (status, payload["error"]["detail"]) == (400, "$.accept: expected true or false")
    status, _, payload = _json_call(probe_engine, "POST", f"/v0/jobs/{job_id}/confirm", b'{"accept": false}')
    assert status == 200
    assert _wait_job(probe_engine, job_id, "cancelled")["error"] is None


def test_cancel_ends_a_running_job(probe_engine: EngineServer) -> None:
    job_id = _call(probe_engine, "POST", "/v0/probe/job")[2]["job"]["id"]
    _wait_job(probe_engine, job_id, "needs_confirmation")
    _json_call(probe_engine, "POST", f"/v0/jobs/{job_id}/confirm", b'{"accept": true, "confirmation_id": "1"}')
    status, _, payload = _call(probe_engine, "POST", f"/v0/jobs/{job_id}/cancel")   # no body at all
    assert status == 200
    assert payload["job"]["id"] == job_id
    _wait_job(probe_engine, job_id, "cancelled")
    assert _call(probe_engine, "POST", "/v0/probe/job")[0] == 202


@pytest.mark.parametrize("method, path, body", [
    ("GET", "/v0/jobs/j_nothing", None),
    ("POST", "/v0/jobs/j_nothing/confirm", b'{"accept": true, "confirmation_id": "1"}'),
    ("POST", "/v0/jobs/j_nothing/confirm", b'{"accept": false}'),
    ("POST", "/v0/jobs/j_nothing/cancel", None),
    ("GET", "/v0/jobs/a%20b", None),
])
def test_unknown_jobs_are_404(engine: EngineServer, method: str, path: str, body: bytes | None) -> None:
    if body is None:
        status, _, payload = _call(engine, method, path)
    else:
        status, _, payload = _json_call(engine, method, path, body)
    assert (status, payload["error"]["code"]) == (404, "not_found")


def test_stopping_serve_cancels_running_jobs(catalog_server, probe: Probe) -> None:
    server = EngineServer(routes=all_routes() + probe.routes())
    server.start()
    job_id = _call(server, "POST", "/v0/probe/job")[2]["job"]["id"]
    _wait_job(server, job_id, "needs_confirmation")
    server.stop()
    assert server.jobs.get(job_id).to_dict()["state"] == "cancelled"


def _install_folder(name: str, version: str = "0.1.0", *, files: bool = True, folder: str | None = None) -> Path:
    """An installed app folder, built aside and renamed into ``apps/`` in one step, as install does."""
    root = apps_root().parent / "staging" / (folder or name)
    root.mkdir(parents=True)
    Manifest(
        name=name, version=version, author=Author("acme"), description=f"{name} app",
        compat=Compat(robots=["hf_so101_follower"], monorobot=">=0.1.0"),
        weights=[WeightEntry(path="weights/a.pt", size=10, sha256=SHA)],
        created="2026-10-01T00:00:00Z",
    ).save(root / "manifest.json")
    if files:
        (root / "main.py").write_text("")
        (root / "robot.yaml").write_text("")
    apps_root().mkdir(parents=True, exist_ok=True)
    return root.rename(apps_root() / (folder or name))


def test_installed_apps_skips_backups_and_unfinished_installs(engine: EngineServer) -> None:
    _install_folder("pick", "0.2.0")
    _install_folder("pick", "0.1.0", folder="pick.backup")
    _install_folder("pick", "0.3.0", folder=".pick.x1y2.installing")
    (apps_root() / "notes.txt").write_text("not an app")

    payload = _get(engine, "/v0/apps")
    assert payload["root"] == str(apps_root())
    assert [a["name"] for a in payload["apps"]] == ["pick"]
    pick = payload["apps"][0]
    assert pick["ok"] is True and pick["problem"] == ""
    assert pick["version"] == "0.2.0"
    assert pick["backup_version"] == "0.1.0"
    assert pick["author"] == "acme"
    assert pick["robots"] == ["hf_so101_follower"]
    assert pick["weights"] == {"files": 1, "bytes": 10, "from_hugging_face": 0}
    assert pick["compat"] == {"python": "", "monorobot": ">=0.1.0"}
    assert pick["permissions"] == {"network": False, "filesystem_write": [], "gpu": "no"}
    assert pick["built_at"] == "2026-10-01T00:00:00Z"
    assert pick["path"] == str(apps_root() / "pick")


def test_installed_apps_flags_damaged_folders(engine: EngineServer) -> None:
    bad = apps_root() / "bad"
    bad.mkdir(parents=True)
    (bad / "manifest.json").write_text("{not json")
    (apps_root() / "bare").mkdir()
    _install_folder("nomain", files=False)

    apps = {a["name"]: a for a in _get(engine, "/v0/apps")["apps"]}
    assert set(apps) == {"bad", "bare", "nomain"}
    assert all(a["ok"] is False and a["problem"] for a in apps.values())
    assert "manifest.json" in apps["bad"]["problem"]
    assert "no manifest.json" in apps["bare"]["problem"]
    assert apps["nomain"]["problem"] == "main.py and robot.yaml are missing."
    assert apps["bad"]["version"] is None


def test_installed_apps_is_empty_before_anything_is_installed(engine: EngineServer) -> None:
    assert _get(engine, "/v0/apps")["apps"] == []


def test_events_start_with_hello_then_report_installed_app_changes(engine: EngineServer) -> None:
    client = WSClient(engine)
    try:
        assert client.status == 101
        assert "sec-websocket-protocol" not in client.headers
        hello = client.recv_json()
        assert hello["topic"] == "system"
        assert hello["data"] == {"event": "hello", "api": "v0", "boot": engine.bus.boot, "resync": False}
        assert set(hello) == {"topic", "seq", "ts", "data"}

        folder = _install_folder("wave")
        added = client.recv_until("apps")
        assert added["data"] == {"event": "changed", "added": ["wave"], "removed": [], "changed": []}
        assert added["seq"] > hello["seq"]

        # An update swaps the whole folder.
        folder.rename(folder.with_name("wave.backup"))
        _install_folder("wave", "0.2.0")
        changed = client.recv_until("apps")
        assert changed["data"]["changed"] == ["wave"]

        trash = apps_root().parent / "trash"
        trash.mkdir()
        folder.with_name("wave.backup").rename(trash / "wave.backup")
        folder.with_name("wave").rename(trash / "wave")
        removed = client.recv_until("apps")
        assert removed["data"] == {"event": "changed", "added": [], "removed": ["wave"], "changed": []}
    finally:
        client.close()


def test_events_take_the_token_as_a_subprotocol_for_browsers(engine: EngineServer) -> None:
    client = WSClient(engine, token=None, protocols=["monorobot.v0", f"bearer.{engine.token}"], origin=APP_ORIGIN)
    try:
        assert client.status == 101
        assert client.headers["sec-websocket-protocol"] == "monorobot.v0"   # the token is never echoed
        assert client.recv_json()["data"]["event"] == "hello"
    finally:
        client.close()


def test_events_refuse_a_wrong_or_missing_token(engine: EngineServer) -> None:
    for kwargs in ({"token": None}, {"token": "nope"},
                   {"token": None, "protocols": ["monorobot.v0", "bearer.nope"]}):
        client = WSClient(engine, **kwargs)
        assert client.status == 401, kwargs
        assert client.body["error"]["code"] == "unauthorized"


def test_the_subprotocol_token_only_works_for_events(engine: EngineServer) -> None:
    status, _, _ = _call(engine, "GET", "/v0/health", token=None,
                         headers={"Sec-WebSocket-Protocol": f"monorobot.v0, bearer.{engine.token}"})
    assert status == 401


def test_events_refuse_other_origins(engine: EngineServer) -> None:
    client = WSClient(engine, origin="https://evil.example")
    assert client.status == 403
    assert client.body["error"]["code"] == "bad_origin"


def test_events_need_a_websocket_upgrade(engine: EngineServer) -> None:
    status, _, payload = _call(engine, "GET", "/v0/events")
    assert status == 426
    assert payload["error"]["code"] == "upgrade_required"
    bad_version = WSClient(engine, version="8")
    assert bad_version.status == 400
    wrong_protocol = WSClient(engine, protocols=["chat"])
    assert wrong_protocol.status == 400


def test_events_replay_what_a_reconnecting_client_missed(engine: EngineServer) -> None:
    first = WSClient(engine)
    hello = first.recv_json()
    first.close()
    engine.bus.publish("catalog", {"n": 1})
    engine.bus.publish("catalog", {"n": 2})

    again = WSClient(engine, query=f"?boot={hello['data']['boot']}&since={hello['seq']}")
    try:
        again_hello = again.recv_json()
        assert again_hello["data"]["resync"] is False
        # hello's seq is where the stream starts; what follows is in order, after it, with no repeats.
        assert again_hello["seq"] == hello["seq"]
        replayed = [again.recv_json() for _ in range(2)]
        assert [m["data"]["n"] for m in replayed] == [1, 2]
        assert [m["seq"] for m in replayed] == [hello["seq"] + 1, hello["seq"] + 2]
    finally:
        again.close()

    other = WSClient(engine, query=f"?boot=0000&since={hello['seq']}")
    try:
        assert other.recv_json()["data"]["resync"] is True
    finally:
        other.close()
    assert WSClient(engine, query="?since=abc").status == 400


def test_events_deliver_only_the_topics_asked_for(engine: EngineServer) -> None:
    client = WSClient(engine, query="?topics=jobs,run/*")
    try:
        hello = client.recv_json()
        assert hello["topic"] == "system" and hello["data"]["event"] == "hello"   # with any filter
        engine.bus.publish("apps", {"n": 1})
        engine.bus.publish("jobs", {"n": 2})
        engine.bus.publish("run/r_1/telemetry", {"n": 3})
        engine.bus.publish("catalog", {"n": 4})
        engine.bus.publish("run/r_1/health", {"n": 5})
        got = [client.recv_json() for _ in range(3)]
        assert [(m["topic"], m["data"]["n"]) for m in got] == [
            ("jobs", 2), ("run/r_1/telemetry", 3), ("run/r_1/health", 5),
        ]
        assert got[1]["seq"] is None and got[2]["seq"] is None   # volatile: not numbered
        assert hello["seq"] < got[0]["seq"]
        engine.bus.publish("system", {"event": "test"})
        assert client.recv_json()["data"] == {"event": "test"}
    finally:
        client.close()


def test_events_without_topics_leave_out_the_run_streams(engine: EngineServer) -> None:
    for query in ("", "?topics="):
        client = WSClient(engine, query=query)
        try:
            client.recv_json()
            engine.bus.publish("run/r_1/log", {"lines": []})
            engine.bus.publish("run/r_1/health", {})
            engine.bus.publish("jobs", {"n": 1})
            message = client.recv_json()
            assert (message["topic"], message["data"]) == ("jobs", {"n": 1}), query
        finally:
            client.close()
    everything = WSClient(engine, query="?topics=*")
    try:
        everything.recv_json()
        engine.bus.publish("run/r_1/log", {"lines": []})
        message = everything.recv_json()
        assert (message["topic"], message["seq"]) == ("run/r_1/log", None)
    finally:
        everything.close()


@pytest.mark.parametrize("query", [
    "?topics=Jobs",
    "?topics=jobs,",
    "?topics=jobs%3F",
    "?topics=" + "a" * 65,
    "?topics=" + ",".join(f"t{i}" for i in range(33)),
])
def test_events_refuse_a_bad_topic_filter_before_the_upgrade(engine: EngineServer, query: str) -> None:
    client = WSClient(engine, query=query)
    assert client.status == 400
    assert client.body["error"]["code"] == "bad_request"
    assert "topics" in client.body["error"]["detail"]
    assert engine.open_streams == 0


def test_events_publish_catalog_changes(engine: EngineServer, catalog_server) -> None:
    _get(engine, "/v0/catalog")
    client = WSClient(engine)
    try:
        client.recv_json()
        (catalog_server.root / "catalog.json").write_text(json.dumps(_catalog(extra=True)), encoding="utf-8")
        _get(engine, "/v0/catalog?refresh=1")
        event = client.recv_until("catalog")
        assert event["data"]["event"] == "updated"
        assert event["data"]["count"] == 3
        assert event["data"]["source"] == "network"
    finally:
        client.close()


def test_events_ping_the_client_and_answer_its_pings(engine: EngineServer) -> None:
    client = WSClient(engine)
    try:
        client.recv_json()
        assert client.recv() == (0x9, b"")       # the server's keepalive ping
        client.send(0xA)                          # pong
        client.send(0x9, b"are you there")
        while True:
            opcode, payload = client.recv()
            if opcode == 0xA:
                assert payload == b"are you there"
                break
    finally:
        client.close()


def test_a_client_close_is_answered_and_frees_the_stream(engine: EngineServer) -> None:
    client = WSClient(engine)
    try:
        client.recv_json()
        assert engine.open_streams == 1
        client.send(0x8, struct.pack("!H", 1000))
        while True:
            opcode, payload = client.recv()
            if opcode == 0x8:
                assert struct.unpack("!H", payload[:2])[0] == 1000
                break
    finally:
        client.close()
    _wait_for(lambda: engine.open_streams == 0)


def test_unmasked_client_frames_close_with_a_protocol_error(engine: EngineServer) -> None:
    client = WSClient(engine)
    try:
        client.recv_json()
        client.send(0x1, b"hi", masked=False)
        while True:
            opcode, payload = client.recv()
            if opcode == 0x8:
                assert struct.unpack("!H", payload[:2])[0] == 1002
                break
    finally:
        client.close()


def test_event_streams_are_capped(engine: EngineServer, monkeypatch) -> None:
    monkeypatch.setattr(server_mod, "MAX_EVENT_STREAMS", 1)
    first = WSClient(engine)
    try:
        first.recv_json()
        second = WSClient(engine)
        assert second.status == 503
        assert second.body["error"]["code"] == "busy"
    finally:
        first.close()


def test_stopping_tells_clients_and_closes_their_streams(catalog_server) -> None:
    server = EngineServer(ws_ping_interval=5)
    server.start()
    client = WSClient(server)
    try:
        client.recv_json()
        server.stop()
        stopping = client.recv_json()
        assert (stopping["topic"], stopping["data"]) == ("system", {"event": "stopping"})
        opcode, payload = client.recv()
        assert opcode == 0x8
        assert struct.unpack("!H", payload[:2])[0] == 1001
    finally:
        client.close()
        server.server_close()


def test_serve_json_is_private_and_removed_only_by_its_owner(engine: EngineServer) -> None:
    path = write_state(engine)
    assert path == state_path()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    data = json.loads(path.read_text())
    assert data["port"] == engine.port
    assert data["token"] == engine.token
    assert data["url"] == engine.url
    remove_state(path, "another-serve")
    assert path.exists()
    remove_state(path, engine.token)
    assert not path.exists()


def _spawn(
    tmp_path: Path, child_home: Path, *args: str, stdin: int = subprocess.PIPE,
    store_url: str = "off",
) -> subprocess.Popen:
    """``monorobot serve`` as a process, with ``HOME=<child_home>`` and its ``.monorobot``."""
    seams = {} if store_url == "off" else {"MONOROBOT_TEST_SEAMS": "1"}    # a loopback store counts with them only
    env = sandboxed_env(child_home, NO_COLOR="1", MONOROBOT_STORE_URL=store_url, **seams)
    env.pop("SO101_PORT", None)
    env.pop("SO101_LEADER_PORT", None)
    log = (tmp_path / "serve.log").open("w")
    return subprocess.Popen(
        [sys.executable, "-c", "from monorobot.cli.main import app; app()", "serve", *args],
        stdin=stdin, stdout=subprocess.PIPE, stderr=log, env=env,
    )


def _child_state(child_home: Path) -> Path:
    """``serve.json`` of a serve started by ``_spawn``: in its own ``MONOROBOT_HOME``."""
    return child_home / ".monorobot" / "serve.json"


HARDWARE_ENV = "RAS_E2E_HARDWARE"   # set to 1 to let a serve that is not in sim-only mode run


def _ready(proc: subprocess.Popen, tmp_path: Path, timeout: float = 30.0) -> tuple[int, str]:
    """Port and token from serve's ready line; a serve not in sim-only mode is killed unless ``RAS_E2E_HARDWARE=1``."""
    assert proc.stdout is not None
    readable, _, _ = select.select([proc.stdout], [], [], timeout)
    assert readable, "no ready line: " + (tmp_path / "serve.log").read_text()
    line = proc.stdout.readline().decode()
    prefix, port, token = line.split()
    assert prefix == READY_PREFIX
    if os.environ.get(HARDWARE_ENV) != "1":
        try:
            health = _health(int(port), token)
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        if not sim_only(health):
            proc.kill()
            proc.wait()
            pytest.fail(f"{NOT_SIM_ONLY} (health: {json.dumps(health)[:300]})")
    return int(port), token


def _health(port: int, token: str) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/v0/health", headers={"Authorization": f"Bearer {token}"})
        resp = conn.getresponse()
        assert resp.status == 200
        return json.loads(resp.read())
    finally:
        conn.close()


def test_serve_prints_the_ready_line_and_exits_when_stdin_closes(tmp_path: Path, child_home: Path) -> None:
    proc = _spawn(tmp_path, child_home)
    try:
        port, token = _ready(proc, tmp_path)
        health = _health(port, token)
        assert health["pid"] == proc.pid
        assert health["home"] == str(child_home.resolve() / ".monorobot")
        state = _child_state(child_home)
        assert stat.S_IMODE(state.stat().st_mode) == 0o600
        assert json.loads(state.read_text())["token"] == token

        assert proc.stdin is not None
        proc.stdin.close()   # the desktop app quit or crashed
        assert proc.wait(timeout=10) == 0
        assert not state.exists()
        assert proc.stdout is not None and proc.stdout.read() == b""   # stdout carries only the ready line
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_a_client_with_the_token_lists_catalog_apps(tmp_path: Path, child_home: Path, catalog_server) -> None:
    proc = _spawn(tmp_path, child_home, store_url=catalog_server.url)
    try:
        port, token = _ready(proc, tmp_path)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/v0/catalog", headers={"Authorization": f"Bearer {token}"})
        resp = conn.getresponse()
        assert resp.status == 200
        payload = json.loads(resp.read())
        conn.close()
        assert [a["id"] for a in payload["apps"]] == ["acme/pick", "zed/stack"]
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        try:
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def test_serve_stops_cleanly_on_sigterm(tmp_path: Path, child_home: Path) -> None:
    proc = _spawn(tmp_path, child_home, "--allow-origin", DEV_ORIGIN)
    try:
        port, token = _ready(proc, tmp_path)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/v0/health", headers={"Authorization": f"Bearer {token}", "Origin": DEV_ORIGIN})
        assert conn.getresponse().status == 200
        conn.close()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0
        assert not _child_state(child_home).exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_serve_stops_on_sigterm_though_its_parent_blocked_it(tmp_path: Path, child_home: Path) -> None:
    """On Linux the desktop shell blocks SIGTERM, SIGINT and SIGHUP for itself, and its children inherit the block."""
    from tests.sandbox import signals_blocked

    with signals_blocked(signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        proc = _spawn(tmp_path, child_home, "--allow-origin", DEV_ORIGIN)
    try:
        _ready(proc, tmp_path)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_serve_keeps_running_on_a_non_blocking_stdin_pipe(tmp_path: Path, child_home: Path) -> None:
    # The parent may set O_NONBLOCK on the pipe it hands over; an empty pipe is not a closed one.
    r, w = os.pipe()
    os.set_blocking(r, False)
    try:
        proc = _spawn(tmp_path, child_home, stdin=r)
    finally:
        os.close(r)
    try:
        port, token = _ready(proc, tmp_path)
        time.sleep(1.0)
        assert proc.poll() is None, (tmp_path / "serve.log").read_text()
        assert _health(port, token)["pid"] == proc.pid
        os.close(w)
        w = -1
        assert proc.wait(timeout=10) == 0
    finally:
        if w >= 0:
            os.close(w)
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_serve_ignores_a_stdin_that_is_not_a_pipe(tmp_path: Path, child_home: Path) -> None:
    # /dev/null is at end of file from the start; it says nothing about a parent.
    proc = _spawn(tmp_path, child_home, stdin=subprocess.DEVNULL)
    try:
        port, token = _ready(proc, tmp_path)
        time.sleep(0.5)
        assert proc.poll() is None
        assert _health(port, token)["pid"] == proc.pid
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.parametrize("seams", [False, True])
def test_serve_says_which_test_switches_are_on(
    tmp_path: Path, child_home: Path, monkeypatch, seams: bool,
) -> None:
    # Every test runs with MONOROBOT_SIM_ONLY=1 (tests/conftest.py), and serve inherits it.
    monkeypatch.setenv("MONOROBOT_GITHUB_API_URL", "http://127.0.0.1:5001/api")
    if seams:
        monkeypatch.setenv("MONOROBOT_TEST_SEAMS", "1")
    proc = _spawn(tmp_path, child_home)
    try:
        port, token = _ready(proc, tmp_path)
        assert _health(port, token)["sim_only"] is True
        assert proc.stdin is not None
        proc.stdin.close()
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    log = (tmp_path / "serve.log").read_text()
    assert log.count("sim only: no serial port is opened") == 1
    if seams:
        assert log.count("test seams on: GitHub calls go to http://127.0.0.1:5001/api") == 1
        assert "ignoring" not in log
    else:
        assert "test seams on" not in log
        assert log.count("ignoring MONOROBOT_GITHUB_API_URL: it counts only with MONOROBOT_TEST_SEAMS=1") == 1


# A stand-in for a serve without the interlock: prints a ready line, then answers health with "sim_only": false.
_NOT_SIM_ONLY_SERVE = '''
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class Health(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"sim_only": False, "capabilities": ["catalog", "robots"]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

server = HTTPServer(("127.0.0.1", 0), Health)
print(sys.argv[1], server.server_address[1], "t" * 43, flush=True)
server.serve_forever()
'''


def test_a_serve_that_is_not_sim_only_is_stopped_before_the_first_step(
    tmp_path: Path, child_home: Path, monkeypatch,
) -> None:
    monkeypatch.delenv(HARDWARE_ENV, raising=False)
    (tmp_path / "serve.log").write_text("")
    proc = subprocess.Popen([sys.executable, "-c", _NOT_SIM_ONLY_SERVE, READY_PREFIX],
                            stdout=subprocess.PIPE, env=sandboxed_env(child_home))
    try:
        with pytest.raises(pytest.fail.Exception, match="serve is not in sim-only mode"):
            _ready(proc, tmp_path)
        assert proc.poll() is not None   # stopped, not left running
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.parametrize("origin, says", [
    ("*", "is not an origin"),
    ("null", "is not an origin"),
    ("https://example.org/path", "is not an origin"),
    ("https://example.org", "is not on this computer"),
    ("http://localhost.example.org:1420", "is not on this computer"),
])
def test_serve_refuses_origins_that_are_not_one_local_site(
    tmp_path: Path, child_home: Path, origin: str, says: str,
) -> None:
    proc = _spawn(tmp_path, child_home, "--allow-origin", origin)
    try:
        assert proc.wait(timeout=30) == 1
        assert proc.stdout is not None and proc.stdout.read() == b""
        assert says in (tmp_path / "serve.log").read_text()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.parametrize("origin, local", [
    ("tauri://localhost", True),
    ("http://localhost:1420", True),
    ("http://127.0.0.1:5173", True),
    ("https://LOCALHOST", True),
    ("TAURI://localhost/", True),
    ("http://tauri.localhost", True),
    ("tauri://example.org", False),
    ("http://localhost.example.org", False),
    ("http://192.168.1.10:1420", False),
    ("ftp://localhost", False),
])
def test_only_origins_on_this_computer_count_as_local(origin: str, local: bool) -> None:
    assert server_mod.is_local_origin(origin) is local
