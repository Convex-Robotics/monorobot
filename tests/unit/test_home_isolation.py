"""The test sandbox itself: no test, and no process a test starts, reaches the real home."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from monorobot.packaging.signing import default_key_path
from monorobot.paths import monorobot_home
from monorobot.store import keys
from tests.sandbox import real_home, sandboxed_env

REPO_ROOT = Path(__file__).resolve().parents[2]

PROBE_SERVE = """
import os, sys
from pathlib import Path
from monorobot.paths import monorobot_home
from monorobot.serve.request import Route
from monorobot.serve.routes import all_routes
from monorobot.serve.server import EngineServer

def where(_server, _req):
    return {"home": str(Path.home()), "env_home": os.environ.get("HOME"), "engine_home": str(monorobot_home())}

server = EngineServer(routes=all_routes() + [Route("GET", r"/v0/probe/home", where)])
server.start()
print(server.port, server.token, flush=True)
sys.stdin.read()
server.stop()
"""


def _under(path: Path, folder: Path) -> bool:
    path, folder = path.resolve(), folder.resolve()
    return path == folder or folder in path.parents


def test_keys_are_looked_for_and_made_in_the_tests_temp_folder(tmp_path: Path) -> None:
    assert keys.ssh_dir() == tmp_path / "home" / ".ssh"
    assert _under(keys.ssh_dir(), tmp_path)
    assert not _under(keys.ssh_dir(), real_home() / ".ssh")
    assert _under(monorobot_home(), tmp_path)
    assert _under(default_key_path(), tmp_path)


def test_no_github_token_or_signing_key_reaches_a_test() -> None:
    from monorobot.cli import login
    from monorobot.store import auth

    for var in ("MONOROBOT_GITHUB_TOKEN", "MONOROBOT_SIGNING_KEY", "GH_TOKEN", "GITHUB_TOKEN"):
        assert var not in os.environ
    assert auth.gh_cli_token() is None and login.gh_cli_token() is None


def test_the_child_home_is_created_in_the_temp_folder(child_home: Path, tmp_path: Path) -> None:
    assert child_home == tmp_path / "home" and child_home.is_dir()
    env = sandboxed_env(child_home, EXTRA="1")
    assert (env["HOME"], env["MONOROBOT_HOME"], env["EXTRA"]) == (
        str(child_home.resolve()), str(child_home.resolve() / ".monorobot"), "1",
    )


def test_the_real_home_is_never_handed_to_a_child() -> None:
    with pytest.raises(RuntimeError, match="real home"):
        sandboxed_env(real_home())


def test_a_serve_started_like_the_integration_tests_do_sees_only_the_temp_home(child_home: Path, tmp_path) -> None:
    proc = subprocess.Popen(
        [sys.executable, "-c", PROBE_SERVE], cwd=REPO_ROOT, env=sandboxed_env(child_home),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert proc.stdout is not None
        port, token = proc.stdout.readline().split()
        conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=10)
        try:
            conn.request("GET", "/v0/probe/home", headers={"Authorization": f"Bearer {token}"})
            resp = conn.getresponse()
            assert resp.status == 200
            seen = json.loads(resp.read())
        finally:
            conn.close()
    finally:
        assert proc.stdin is not None
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    for key in ("home", "env_home", "engine_home"):
        assert _under(Path(seen[key]), tmp_path), (key, seen[key])
    assert Path(seen["home"]) == child_home.resolve()
    assert Path(seen["engine_home"]) == child_home.resolve() / ".monorobot"
