"""The account routes end to end: a real serve on 127.0.0.1, real HTTP and WebSocket clients.

GitHub is ``FakeGitHub`` and the browser sign-in is an injected device flow, so nothing leaves this computer.
"""

from __future__ import annotations

import http.client
import json
import logging
import select
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from monorobot.cancel import JobCancelled
from monorobot.paths import tilde
from monorobot.serve.deps import DeviceFlow, ServeDeps
from monorobot.serve.runtime import READY_PREFIX
from monorobot.serve.server import EngineServer
from monorobot.store import keys as store_keys
from monorobot.store.auth import (
    Credentials,
    DeviceCode,
    DeviceFlowDenied,
    DeviceFlowExpired,
    credentials_path,
    save_credentials,
)
from monorobot.store.catalog import CATALOG_FILENAME, CATALOG_SCHEMA, META_FILENAME, default_cache_dir
from monorobot.store.errors import AuthError, NetworkError
from tests.e2e.wsclient import WSClient
from tests.sandbox import sandboxed_env
from tests.unit.store_helpers import FakeGitHub, local_server, store_at  # noqa: F401 (fixture)

pytestmark = pytest.mark.integration

APP_ORIGIN = "tauri://localhost"
TOKEN = "gho_" + "L" * 36
SHELL_KEY = "k" * 43
BLOB = "AAAAC3NzaC1lZDI1NTE5AAAAIOv0bQ8r3w1lW8d0Yw0n4o6rjb3q1vTt2gqkqk3o9Hn1"
OTHER_BLOB = "AAAAC3NzaC1lZDI1NTE5AAAAIB9kYm9yb3RvbW9ub3JvYm90bW9ub3JvYm90bW9ubzEx"
START_MS = 1_791_800_000_000
FIVE_MINUTES_MS = 5 * 60 * 1000


class AccountGitHub(FakeGitHub):
    """FakeGitHub with a full user record, and a switch that makes GitHub refuse the token (401)."""

    reject = False

    def get_user(self) -> dict[str, Any]:
        self.calls.append("get_user")
        if self.reject:
            raise AuthError("GitHub rejected the token, run `monorobot login` again")
        return {"login": self.login, "name": "Wizard Bench", "avatar_url": "https://avatars.example/u/1"}


class FakeFlow:
    """The browser sign-in: ``start`` gives a code; ``poll`` answers on its third round, or fails, or waits."""

    def __init__(self) -> None:
        self.outcome = "token"        # "token" | "expired" | "denied" | "offline" | "wait" (until cancelled)
        self.offline_at_start = False
        self.started = 0
        self.rounds = 0
        self.slept: list[float] = []

    def start(self) -> DeviceCode:
        self.started += 1
        if self.offline_at_start:
            raise NetworkError("POST https://github.com/login/device/code: connection refused")
        return DeviceCode("dev-code", "ABCD-1234", "https://github.com/login/device", 5, 900)

    def poll(self, code: DeviceCode, *, sleep) -> str:
        assert code.device_code == "dev-code"
        while True:
            sleep(0.02)
            self.slept.append(0.02)
            self.rounds += 1
            if self.outcome == "wait" or self.rounds < 3:
                continue
            if self.outcome == "expired":
                raise DeviceFlowExpired("the one-time code expired before it was approved")
            if self.outcome == "denied":
                raise DeviceFlowDenied("the login was declined in the browser, nothing changed")
            if self.outcome == "offline":
                raise NetworkError("lost contact with GitHub during the browser login (timed out), try again")
            return TOKEN


@dataclass
class World:
    server: EngineServer
    github: AccountGitHub
    flow: FakeFlow
    clock: list[int]


def _engine(local_server, monkeypatch, *, shell_key: str | None = None) -> World:  # noqa: F811
    (local_server.root / "catalog.json").write_text(
        json.dumps({"schema": CATALOG_SCHEMA, "updated": "", "apps": {}}), encoding="utf-8",
    )
    store_at(local_server, monkeypatch)
    github = AccountGitHub(local_server, login="wizard")
    flow = FakeFlow()
    clock = [START_MS]
    tokens: list[str | None] = []

    def github_factory(token: str | None) -> AccountGitHub:
        tokens.append(token)
        return github

    deps = ServeDeps(
        clock_ms=lambda: clock[0], github_factory=github_factory,
        device_flow=DeviceFlow(start=flow.start, poll=flow.poll),
    )
    server = EngineServer(origins=[APP_ORIGIN], deps=deps, apps_poll_interval=0.05, ws_ping_interval=0.3,
                          shell_key=shell_key)
    github.tokens = tokens   # type: ignore[attr-defined]
    server.start()
    return World(server, github, flow, clock)


@pytest.fixture
def world(local_server, monkeypatch):  # noqa: F811
    w = _engine(local_server, monkeypatch)
    try:
        yield w
    finally:
        w.server.stop()


def _call(
    server: EngineServer, method: str, path: str, body: Any = None, *, headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    try:
        sent = {"Host": server.host_header, "Authorization": f"Bearer {server.token}", **(headers or {})}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            sent["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=sent)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, json.loads(raw) if raw else None
    finally:
        conn.close()


def _get(server: EngineServer, path: str) -> Any:
    status, payload = _call(server, "GET", path)
    assert status == 200, payload
    return payload


def _wait_job(server: EngineServer, job_id: str, state: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        job = _get(server, f"/v0/jobs/{job_id}")["job"]
        if job["state"] == state:
            return job
        assert time.monotonic() < deadline, f"job is {job['state']}, not {state}: {job}"
        time.sleep(0.02)


def _events_until(client: WSClient, done, timeout: float = 5.0) -> list[dict]:
    """Messages (``system`` left out) until ``done(message)``."""
    seen: list[dict] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        message = client.recv_json()
        if message["topic"] == "system":
            continue
        seen.append(message)
        if done(message):
            return seen
    raise AssertionError(f"not there within {timeout}s: {[m['topic'] for m in seen]}")


def _until_logged(caplog: pytest.LogCaptureFixture, text: str, timeout: float = 5.0) -> None:
    """Wait for a log message holding ``text``: serve logs a request's line after the answer's last byte."""
    deadline = time.monotonic() + timeout
    while not any(text in r.getMessage() for r in caplog.records):
        assert time.monotonic() < deadline, f"no log line with {text!r} within {timeout}s"
        time.sleep(0.01)


def _key_pair(blob: str = BLOB) -> Path:
    folder = store_keys.ssh_dir()
    folder.mkdir(parents=True, exist_ok=True)
    key = folder / "monorobot_ed25519"
    key.write_text("not a real key\n", encoding="utf-8")
    key.with_name("monorobot_ed25519.pub").write_text(f"ssh-ed25519 {blob} monorobot wizard\n", encoding="utf-8")
    return key


def _signed_in(world: World, *, key: Path | None = None, registered: bool = True, needs_upload: bool = False,
               managed: bool = True) -> None:
    save_credentials(Credentials(
        TOKEN, "wizard", "token", signing_key=key, signing_key_registered=registered,
        signing_key_managed=managed, signing_key_public=f"ssh-ed25519 {BLOB}" if key else "",
        signing_key_needs_upload=needs_upload,
    ))
    world.server.session.clear()


def test_signed_out_account_has_the_contract_shape(world: World) -> None:
    assert _get(world.server, "/v0/account") == {
        "signed_in": False, "login": "", "name": None, "avatar_url": None, "source": "", "expired": False,
        "publishing_key": None,
    }
    assert "account" in _get(world.server, "/v0/health")["capabilities"]


def test_signed_in_account_names_the_user_and_the_key(world: World) -> None:
    key = _key_pair()
    _signed_in(world, key=key)
    assert _get(world.server, "/v0/account?verify=0") == {
        "signed_in": True, "login": "wizard", "name": "Wizard Bench", "avatar_url": "https://avatars.example/u/1",
        "source": "token", "expired": False,
        "publishing_key": {"state": "ready", "path": tilde(key), "managed": True},
    }
    assert world.github.tokens == [TOKEN]   # type: ignore[attr-defined]


def test_github_is_asked_about_the_user_once_in_five_minutes(world: World) -> None:
    _signed_in(world)
    for _ in range(3):
        assert _get(world.server, "/v0/account")["login"] == "wizard"
    assert world.github.calls.count("get_user") == 1
    world.clock[0] += FIVE_MINUTES_MS - 1
    _get(world.server, "/v0/account")
    assert world.github.calls.count("get_user") == 1
    world.clock[0] += 2
    _get(world.server, "/v0/account")
    assert world.github.calls.count("get_user") == 2


def test_a_401_from_github_reads_as_expired(world: World) -> None:
    _signed_in(world)
    world.github.reject = True
    account = _get(world.server, "/v0/account")
    assert account["signed_in"] is True and account["expired"] is True and account["login"] == "wizard"
    assert world.server.session.token() is None   # serve acts signed out for a while
    status, payload = _call(world.server, "POST", "/v0/account/token", {})
    assert status == 401 and payload["error"]["code"] == "auth_required"


def test_publishing_key_states(world: World) -> None:
    def state() -> str:
        world.server.session.clear()
        return _get(world.server, "/v0/account")["publishing_key"]["state"]

    _signed_in(world)
    missing = _get(world.server, "/v0/account")["publishing_key"]
    assert missing == {"state": "missing", "path": tilde(store_keys.ssh_dir() / "monorobot_ed25519"),
                       "managed": False}

    key = _key_pair()
    _signed_in(world, key=key, registered=False)
    assert state() == "unregistered"
    _signed_in(world, key=key, registered=False, needs_upload=True)
    assert state() == "needs_upload"
    _signed_in(world, key=key)
    assert state() == "ready"
    key.unlink()
    assert state() == "missing"


def test_verify_checks_the_key_on_github(world: World) -> None:
    key = _key_pair()
    _signed_in(world, key=key, registered=False)
    world.github.keys["wizard"] = [f"ssh-ed25519 {BLOB} on github"]
    assert _get(world.server, "/v0/account?verify=1")["publishing_key"]["state"] == "ready"
    assert _get(world.server, "/v0/account?verify=0")["publishing_key"]["state"] == "unregistered"

    _signed_in(world, key=key, registered=True)
    world.github.keys["wizard"] = [f"ssh-ed25519 {OTHER_BLOB} another key"]
    assert _get(world.server, "/v0/account?verify=1")["publishing_key"]["state"] == "unregistered"


def test_sign_in_runs_a_login_job_then_says_so(world: World) -> None:
    client = WSClient(world.server, query="?topics=jobs,account,catalog")
    try:
        assert client.status == 101
        status, payload = _call(world.server, "POST", "/v0/account/login", {})
        assert status == 202, payload
        assert set(payload) == {"job", "device"}
        assert payload["device"] == {
            "user_code": "ABCD-1234", "verification_uri": "https://github.com/login/device",
            "expires_in": 900, "expires_at": START_MS + 900_000,
        }
        job = payload["job"]
        assert (job["kind"], job["target"], job["steps"]) == ("login", "", ["wait", "save"])

        done = _wait_job(world.server, job["id"], "done")
        assert done["result"] == {"login": "wizard"} and done["error"] is None
        assert world.flow.rounds == 3

        events = _events_until(client, lambda m: m["topic"] == "catalog" and m["data"].get("event") == "access")
        order = [
            next(i for i, m in enumerate(events) if m["topic"] == "jobs" and m["data"]["state"] == "done"),
            next(i for i, m in enumerate(events) if m["topic"] == "account"),
            len(events) - 1,
        ]
        assert order == sorted(order), [m["topic"] for m in events]
        assert next(m for m in events if m["topic"] == "account")["data"] == {
            "event": "changed", "signed_in": True, "login": "wizard",
        }
        assert events[-1]["data"] == {"event": "access", "access": "signed_in"}
    finally:
        client.close()

    saved = json.loads(credentials_path().read_text())
    assert saved["github_token"] == TOKEN and saved["login"] == "wizard"
    assert saved["signing_key"] is None   # no key at sign-in
    assert not store_keys.ssh_dir().exists()
    account = _get(world.server, "/v0/account")
    assert account["signed_in"] is True and account["login"] == "wizard"
    assert TOKEN not in json.dumps(_get(world.server, f"/v0/jobs/{job['id']}?log=1"))


@pytest.mark.parametrize(("outcome", "code"), [
    ("expired", "login_expired"), ("denied", "login_denied"), ("offline", "offline"),
])
def test_a_sign_in_that_fails_says_why(world: World, outcome: str, code: str) -> None:
    world.flow.outcome = outcome
    status, payload = _call(world.server, "POST", "/v0/account/login", {})
    assert status == 202
    failed = _wait_job(world.server, payload["job"]["id"], "failed")
    assert failed["error"]["code"] == code
    assert not credentials_path().exists()


def test_github_offline_before_the_code_is_503_and_starts_no_job(world: World) -> None:
    world.flow.offline_at_start = True
    status, payload = _call(world.server, "POST", "/v0/account/login", {})
    assert status == 503 and payload["error"]["code"] == "offline"
    assert _get(world.server, "/v0/jobs") == {"jobs": []}


def test_cancel_wakes_the_wait_and_ends_cancelled(world: World) -> None:
    world.flow.outcome = "wait"
    status, payload = _call(world.server, "POST", "/v0/account/login", {})
    assert status == 202
    job_id = payload["job"]["id"]
    deadline = time.monotonic() + 5
    while world.flow.rounds < 2:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    started = time.monotonic()
    status, _ = _call(world.server, "POST", f"/v0/jobs/{job_id}/cancel", {})
    assert status == 200
    _wait_job(world.server, job_id, "cancelled")
    assert time.monotonic() - started < 2.0
    assert not credentials_path().exists()


def test_a_second_sign_in_while_one_runs_is_busy(world: World) -> None:
    world.flow.outcome = "wait"
    _, first = _call(world.server, "POST", "/v0/account/login", {})
    status, payload = _call(world.server, "POST", "/v0/account/login", {})
    assert status == 409 and payload["error"]["code"] == "busy"
    assert payload["error"]["info"] == {"job_id": first["job"]["id"]}
    assert world.flow.started == 1   # GitHub was not asked for a second code
    _call(world.server, "POST", f"/v0/jobs/{first['job']['id']}/cancel", {})
    _wait_job(world.server, first["job"]["id"], "cancelled")
    status, _ = _call(world.server, "POST", "/v0/account/login", {})
    assert status == 202   # signing in again is allowed once the first one ended


def test_signing_in_again_switches_the_account(world: World) -> None:
    _signed_in(world)
    world.github.login = "other"
    status, payload = _call(world.server, "POST", "/v0/account/login", {})
    assert status == 202
    assert _wait_job(world.server, payload["job"]["id"], "done")["result"] == {"login": "other"}
    assert _get(world.server, "/v0/account")["login"] == "other"


def _token_copy() -> tuple[Path, Path]:
    cache = default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    catalog, meta = cache / CATALOG_FILENAME, cache / META_FILENAME
    catalog.write_text(json.dumps({"schema": CATALOG_SCHEMA, "updated": "", "apps": {}}), encoding="utf-8")
    meta.write_text(json.dumps({"url": "https://raw.githubusercontent.com/o/r/main/catalog.json",
                                "fetched_at": time.time(), "fetched_with_token": True, "token_id": "abc"}),
                    encoding="utf-8")
    return catalog, meta


def test_sign_out_removes_the_credentials_the_token_copy_and_the_managed_key(world: World) -> None:
    key = _key_pair()
    _signed_in(world, key=key)
    catalog, meta = _token_copy()
    client = WSClient(world.server, query="?topics=account,catalog")
    try:
        status, payload = _call(world.server, "POST", "/v0/account/logout", {"keep_key": False})
        assert status == 200
        assert payload == {"signed_in": False, "key_removed": True}
        events = _events_until(client, lambda m: m["topic"] == "catalog")
        assert [m["topic"] for m in events] == ["account", "catalog"]
        assert events[0]["data"] == {"event": "changed", "signed_in": False, "login": ""}
        assert events[1]["data"] == {"event": "access", "access": "anonymous"}
    finally:
        client.close()
    assert not credentials_path().exists()
    assert not catalog.exists() and not meta.exists()
    assert not key.exists() and not key.with_name("monorobot_ed25519.pub").exists()
    assert _get(world.server, "/v0/account")["signed_in"] is False


def test_sign_out_keeps_the_key_by_default(world: World) -> None:
    key = _key_pair()
    _signed_in(world, key=key)
    status, payload = _call(world.server, "POST", "/v0/account/logout", {})
    assert status == 200 and payload == {"signed_in": False, "key_removed": False}
    assert key.exists() and not credentials_path().exists()


def _sign_in_from_the_app(world: World) -> None:
    status, payload = _call(world.server, "POST", "/v0/account/login", {})
    assert status == 202, payload
    assert _wait_job(world.server, payload["job"]["id"], "done")["result"] == {"login": "wizard"}


def test_signing_in_after_a_sign_out_finds_the_key_it_kept(world: World) -> None:
    """A sign-out keeps the key, so signing in again is ready to publish, with nothing made or uploaded."""
    key = _key_pair()
    world.github.keys["wizard"] = [f"ssh-ed25519 {BLOB} monorobot wizard"]
    _signed_in(world, key=key)
    assert _call(world.server, "POST", "/v0/account/logout", {"keep_key": True})[0] == 200

    _sign_in_from_the_app(world)
    shown = tilde(key)
    assert _get(world.server, "/v0/account")["publishing_key"] == {"state": "ready", "path": shown, "managed": True}
    assert _get(world.server, "/v0/account?verify=1")["publishing_key"]["state"] == "ready"
    saved = json.loads(credentials_path().read_text())
    assert saved["signing_key_public"] == f"ssh-ed25519 {BLOB}"
    assert not [c for c in world.github.calls if c.startswith("add_ssh_signing_key")]
    assert key.read_text() == "not a real key\n"

    # So "Also remove my signing key from this Mac" can take it away afterwards.
    status, payload = _call(world.server, "POST", "/v0/account/logout", {"keep_key": False})
    assert status == 200 and payload == {"signed_in": False, "key_removed": True}
    assert not key.exists()


def test_signing_in_records_no_key_the_account_does_not_have(world: World) -> None:
    key = _key_pair()
    world.github.keys["wizard"] = [f"ssh-ed25519 {OTHER_BLOB} laptop"]   # another key, not this Mac's
    _sign_in_from_the_app(world)
    assert _get(world.server, "/v0/account")["publishing_key"] == {
        "state": "missing", "path": tilde(key), "managed": False}
    assert json.loads(credentials_path().read_text())["signing_key"] is None
    assert key.exists()


def test_sign_out_keeps_a_key_whose_public_half_changed(world: World) -> None:
    key = _key_pair(OTHER_BLOB)
    _signed_in(world, key=key)
    status, payload = _call(world.server, "POST", "/v0/account/logout", {"keep_key": False})
    assert status == 200 and payload == {"signed_in": False, "key_removed": False}
    assert key.exists()


def test_sign_out_refuses_a_bad_keep_key(world: World) -> None:
    status, payload = _call(world.server, "POST", "/v0/account/logout", {"keep_key": "no"})
    assert status == 400 and payload["error"]["detail"] == "$.keep_key: expected true or false"


def test_sign_out_waits_for_a_publish(world: World) -> None:
    _signed_in(world)
    release = threading.Event()

    def publishing(ctx) -> dict:
        while not release.wait(0.02):
            if ctx.cancelled.is_set():
                raise JobCancelled("cancelled")
        return {}

    job = world.server.jobs.start("publish", "/tmp/app", publishing, steps=["pack"])
    try:
        status, payload = _call(world.server, "POST", "/v0/account/logout", {})
        assert status == 409 and payload["error"]["code"] == "busy"
        assert payload["error"]["info"] == {"job_id": job.id}
        assert credentials_path().exists()
    finally:
        release.set()
    _wait_job(world.server, job.id, "done")
    status, _ = _call(world.server, "POST", "/v0/account/logout", {})
    assert status == 200


def test_the_token_route_refuses_any_origin(world: World) -> None:
    _signed_in(world)
    status, payload = _call(world.server, "POST", "/v0/account/token", {}, headers={"Origin": APP_ORIGIN})
    assert status == 403 and payload["error"]["code"] == "bad_origin"
    assert TOKEN not in json.dumps(payload)


def test_the_token_route_is_401_signed_out(world: World) -> None:
    status, payload = _call(world.server, "POST", "/v0/account/token", {})
    assert status == 401 and payload["error"]["code"] == "auth_required"


def test_the_token_route_hands_the_shell_the_token_and_never_logs_it(world: World, caplog) -> None:
    _signed_in(world)
    caplog.set_level(logging.DEBUG)
    status, payload = _call(world.server, "POST", "/v0/account/token", {})
    assert status == 200
    assert payload == {"login": "wizard", "token": TOKEN, "source": "token"}
    _until_logged(caplog, "POST /v0/account/token 200")   # the verbose request line
    assert TOKEN not in caplog.text   # read after the request's last line, so it covers the whole request


@pytest.fixture
def keyed(local_server, monkeypatch):  # noqa: F811
    w = _engine(local_server, monkeypatch, shell_key=SHELL_KEY)
    try:
        yield w
    finally:
        w.server.stop()


def test_with_a_shell_key_the_token_route_needs_it(keyed: World) -> None:
    _signed_in(keyed)
    assert _get(keyed.server, "/v0/health")["shell_key"] is True
    status, payload = _call(keyed.server, "POST", "/v0/account/token", {})
    assert status == 401 and payload["error"]["code"] == "unauthorized"
    status, payload = _call(keyed.server, "POST", "/v0/account/token", {}, headers={"X-Shell-Key": "x" * 43})
    assert status == 401 and payload["error"]["code"] == "unauthorized"
    status, payload = _call(keyed.server, "POST", "/v0/account/token", {}, headers={"X-Shell-Key": SHELL_KEY})
    assert status == 200 and payload["token"] == TOKEN
    # Other routes don't ask for it.
    assert _get(keyed.server, "/v0/account")["signed_in"] is True


def test_a_bad_shell_key_is_refused_at_start() -> None:
    with pytest.raises(ValueError, match="43 URL-safe"):
        EngineServer(shell_key="short")


def _spawn(tmp_path: Path, child_home: Path, *args: str) -> subprocess.Popen:
    env = sandboxed_env(child_home, NO_COLOR="1")
    log = (tmp_path / "serve.log").open("w")
    return subprocess.Popen(
        [sys.executable, "-c", "from monorobot.cli.main import app; app()", "serve", *args],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env,
    )


def _http(port: int, token: str, method: str, path: str, headers: dict[str, str] | None = None) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(method, path, body=b"{}" if method == "POST" else None,
                     headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                              **(headers or {})})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def test_serve_reads_the_shell_key_from_its_first_stdin_line(tmp_path: Path, child_home: Path) -> None:
    proc = _spawn(tmp_path, child_home, "--shell-key-stdin")
    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(SHELL_KEY.encode() + b"\n")
        proc.stdin.flush()
        readable, _, _ = select.select([proc.stdout], [], [], 30)
        assert readable, (tmp_path / "serve.log").read_text()
        prefix, port_text, token = proc.stdout.readline().decode().split()
        assert prefix == READY_PREFIX
        port = int(port_text)
        status, health = _http(port, token, "GET", "/v0/health")
        assert status == 200 and health["sim_only"] is True and health["shell_key"] is True
        state = (child_home / ".monorobot" / "serve.json").read_text()
        assert SHELL_KEY not in state
        status, payload = _http(port, token, "POST", "/v0/account/token")
        assert status == 401 and payload["error"]["code"] == "unauthorized"
        status, payload = _http(port, token, "POST", "/v0/account/token", {"X-Shell-Key": SHELL_KEY})
        assert status == 401 and payload["error"]["code"] == "auth_required"   # the key passed; signed out

        proc.stdin.close()   # stdin stays the lifeline after the key line
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert SHELL_KEY not in (tmp_path / "serve.log").read_text()


def test_serve_refuses_a_bad_shell_key_line(tmp_path: Path, child_home: Path) -> None:
    proc = _spawn(tmp_path, child_home, "--shell-key-stdin")
    try:
        out, _ = proc.communicate(b"not-a-key-secret-words\n", timeout=30)
        assert proc.returncode == 1
        assert READY_PREFIX.encode() not in out
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    log = (tmp_path / "serve.log").read_text()
    assert "43 URL-safe" in log and "not-a-key-secret-words" not in log
