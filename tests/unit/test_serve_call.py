"""``scripts/serve_call.py`` checks the sim-only interlock before every call, against a fake serve."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from monorobot.paths import monorobot_home
from scripts import serve_call

TOKEN = "t" * 43


class _FakeServe(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.health: dict[str, Any] = {}
        self.seen: list[tuple[str, str]] = []


class _Handler(BaseHTTPRequestHandler):
    server: _FakeServe

    def log_message(self, *_args: Any) -> None:
        pass

    def _answer(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        self.server.seen.append((self.command, self.path))
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            status, body = 401, {"error": {"code": "unauthorized"}}
        elif self.path == "/v0/health":
            status, body = 200, self.server.health
        else:
            status, body = 200, {"called": self.path}
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = _answer   # noqa: N815
    do_POST = _answer   # noqa: N815


@pytest.fixture
def fake_serve() -> Iterator[_FakeServe]:
    server = _FakeServe()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    home = monorobot_home()   # <tmp>/.monorobot, from the autouse fixture
    home.mkdir(parents=True, exist_ok=True)
    port = server.server_address[1]
    (home / "serve.json").write_text(json.dumps({"url": f"http://127.0.0.1:{port}", "port": port, "token": TOKEN}))
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


HEALTHS = {
    "sim_only": {"sim_only": True, "capabilities": ["catalog", "apps", "jobs", "robots", "sim"]},
    "before_robots": {"capabilities": ["catalog", "apps", "jobs"]},
    "no_capabilities": {"engine": "monorobot"},
    "robots_without_sim_only": {"capabilities": ["catalog", "apps", "jobs", "robots"]},
    "sim_only_false": {"sim_only": False, "capabilities": ["catalog", "apps", "jobs"]},
    "sim_only_not_a_bool": {"sim_only": "true", "capabilities": ["catalog"]},
}


@pytest.mark.parametrize("case", ["sim_only", "before_robots", "no_capabilities"])
def test_a_sim_only_serve_is_called(fake_serve: _FakeServe, capsys, case: str) -> None:
    fake_serve.health = HEALTHS[case]
    assert serve_call.main(["POST", "/v0/robots", '{"via": "sim"}']) == 0
    assert fake_serve.seen == [("GET", "/v0/health"), ("POST", "/v0/robots")]
    out = capsys.readouterr().out
    assert out.startswith("200\n") and json.loads(out.partition("\n")[2]) == {"called": "/v0/robots"}


@pytest.mark.parametrize("case", ["robots_without_sim_only", "sim_only_false", "sim_only_not_a_bool"])
def test_any_other_serve_is_refused_before_the_call(fake_serve: _FakeServe, capsys, case: str) -> None:
    fake_serve.health = HEALTHS[case]
    assert serve_call.main(["POST", "/v0/robots", '{"via": "sim"}']) == 2
    assert fake_serve.seen == [("GET", "/v0/health")]
    assert "serve is not in sim-only mode; set MONOROBOT_SIM_ONLY=1" in capsys.readouterr().err


def test_hardware_skips_the_check(fake_serve: _FakeServe) -> None:
    fake_serve.health = HEALTHS["robots_without_sim_only"]
    assert serve_call.main(["--hardware", "POST", "/v0/robots", '{"via": "usb"}']) == 0
    assert fake_serve.seen == [("POST", "/v0/robots")]


def test_a_health_that_fails_stops_the_call(fake_serve: _FakeServe, capsys) -> None:
    home = monorobot_home()
    data = json.loads((home / "serve.json").read_text())
    (home / "serve.json").write_text(json.dumps({**data, "token": "wrong"}))
    assert serve_call.main(["GET", "/v0/jobs"]) == 2
    assert fake_serve.seen == [("GET", "/v0/health")]
    err = capsys.readouterr().err
    assert "sim-only mode can't be checked" in err and "serve is not in sim-only mode" in err


def test_a_serve_that_does_not_answer_is_refused(capsys) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    home = monorobot_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "serve.json").write_text(json.dumps({"url": f"http://127.0.0.1:{port}", "port": port, "token": TOKEN}))
    assert serve_call.main(["GET", "/v0/jobs"]) == 2
    err = capsys.readouterr().err
    assert "GET /v0/health gave no answer" in err and "serve is not in sim-only mode" in err


@pytest.mark.parametrize("health, ok", [
    ({"sim_only": True}, True),
    ({"sim_only": True, "capabilities": ["robots"]}, True),
    ({"capabilities": []}, True),
    ({}, True),
    ({"capabilities": ["robots"]}, False),
    ({"capabilities": "robots"}, False),
    ({"sim_only": None}, False),
    ({"sim_only": False}, False),
    ([], False),
    (None, False),
])
def test_the_rule(health: Any, ok: bool) -> None:
    assert serve_call.sim_only(health) is ok


def test_the_script_says_how_to_run_it_safely() -> None:
    text = Path(serve_call.__file__).read_text()
    assert "export HOME=/private/tmp/eng-check/home\n" in text
    assert "export MONOROBOT_HOME=/private/tmp/eng-check/home/.monorobot\n" in text
    # The checkout's own Python: `uv run` would look for its cache under the moved HOME.
    assert "    .venv/bin/python scripts/serve_call.py GET /v0/health\n" in text
    assert "uv run python scripts/serve_call.py" not in text
