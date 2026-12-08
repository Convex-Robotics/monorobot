"""``POST /v0/apps/{name}/remix`` over HTTP: a copy of an installed app in a folder of your own.

``MONOROBOT_HOME`` is ``~/.monorobot`` under the test's ``HOME``, so the engine-folder refusal is the real one.
"""

from __future__ import annotations

import http.client
import json
import threading
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import InstallOrigin, install_mrbot
from monorobot.packaging.install import read_manifest as manifest_of
from monorobot.paths import apps_root
from monorobot.serve.deps import ServeDeps
from monorobot.serve.server import EngineServer

pytestmark = pytest.mark.integration

STORE = InstallOrigin("store", owner="convex-robotics", signed_by="convex-robotics", via="app")
PYPROJECT = """\
[project]
name = "{name}"
version = "{version}"
description = "Move the leader arm and the follower copies it."
requires-python = ">=3.12"
dependencies = ["monorobot"]

[tool.monorobot]
publisher = "Convex-Robotics"
author = "convex-robotics"
license = "{license}"
"""


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path) -> Path:
    monkeypatch.setenv("HOME", str(child_home))
    monkeypatch.setenv("MONOROBOT_HOME", str(child_home / ".monorobot"))
    monkeypatch.setenv("MONOROBOT_STORE_URL", "off")   # never the real store
    return child_home.resolve()


@pytest.fixture
def engine(home: Path) -> Iterator[EngineServer]:
    server = EngineServer(deps=ServeDeps())
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _install(root: Path, name: str = "teleop", version: str = "0.1.0", *, license: str = "Apache-2.0") -> Path:
    project = init_project(name, parent=root / f"src-{name}-{version}")
    (project / "pyproject.toml").write_text(PYPROJECT.format(name=name, version=version, license=license),
                                            encoding="utf-8")
    path, _ = install_mrbot(build_mrbot(project), origin=STORE)
    return path


def _call(server: EngineServer, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=15)
    try:
        headers = {"Host": server.host_header, "Authorization": f"Bearer {server.token}"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def _refused(server: EngineServer, name: str, body: dict[str, Any]) -> tuple[int, str]:
    status, answer = _call(server, "POST", f"/v0/apps/{name}/remix", body)
    return status, answer["error"]["code"]


def test_health_lists_remix(engine: EngineServer) -> None:
    status, health = _call(engine, "GET", "/v0/health")
    assert status == 200 and "remix" in health["capabilities"]


def test_remix_copies_the_app_and_answers_where_it_is(engine: EngineServer, home: Path, tmp_path: Path) -> None:
    _install(tmp_path, version="0.2.0")
    robots = home / "robots"
    robots.mkdir()

    status, answer = _call(engine, "POST", "/v0/apps/teleop/remix", {"new_name": "teleop-mine", "folder": str(robots)})

    assert status == 200, answer
    assert answer == {"path": str(robots / "teleop-mine"), "remix_of": "convex-robotics/teleop@0.2.0",
                      "license_note": None}
    doc = tomllib.loads((robots / "teleop-mine" / "pyproject.toml").read_text())
    assert (doc["project"]["name"], doc["project"]["version"]) == ("teleop-mine", "0.1.0")
    assert doc["tool"]["monorobot"] == {"remix_of": "convex-robotics/teleop@0.2.0", "license": "Apache-2.0"}
    assert not (robots / "teleop-mine" / "manifest.json").exists()

    built = manifest_of(build_mrbot(robots / "teleop-mine"))
    assert (built.remix_of, built.author.handle) == ("convex-robotics/teleop@0.2.0", "")

    status, apps = _call(engine, "GET", "/v0/apps")
    assert [a["name"] for a in apps["apps"]] == ["teleop"]


def test_a_tilde_folder_that_isnt_there_yet_and_a_license_note(engine: EngineServer, home: Path,
                                                                tmp_path: Path) -> None:
    _install(tmp_path, license="GPL-3.0")

    status, answer = _call(engine, "POST", "/v0/apps/teleop/remix", {"new_name": "teleop-mine", "folder": "~/robots"})

    assert status == 200, answer
    assert answer["path"] == str(home / "robots" / "teleop-mine")
    assert answer["license_note"] == (
        "The license of teleop (GPL-3.0) may not allow changed copies. Check it before you share yours.")


def test_refusals(engine: EngineServer, home: Path, tmp_path: Path) -> None:
    installed = _install(tmp_path)
    robots = home / "robots"
    (robots / "taken").mkdir(parents=True)
    a_file = home / "a-file"
    a_file.write_text("x")
    ok = {"new_name": "teleop-mine", "folder": str(robots)}

    assert _refused(engine, "nope", ok) == (404, "not_installed")
    assert _refused(engine, "..", ok) == (404, "not_installed")
    for new_name in ("Teleop", "1teleop", "teleop mine", "a" * 65, ""):
        assert _refused(engine, "teleop", {**ok, "new_name": new_name}) == (400, "bad_name"), new_name
    for folder in (str(tmp_path / "outside"), "robots", "~", str(home / ".monorobot"), str(apps_root()),
                   str(installed), str(a_file), str(a_file / "below")):
        assert _refused(engine, "teleop", {**ok, "folder": folder}) == (400, "bad_folder"), folder
    assert _refused(engine, "teleop", {**ok, "new_name": "taken"}) == (409, "folder_exists")
    assert _refused(engine, "teleop", {"folder": str(robots)}) == (400, "bad_request")
    assert _refused(engine, "teleop", {"new_name": 3, "folder": str(robots)}) == (400, "bad_request")
    assert _refused(engine, "teleop", {"new_name": "teleop-mine"}) == (400, "bad_request")
    assert sorted(p.name for p in robots.iterdir()) == ["taken"]

    (installed / "pyproject.toml").unlink()
    status, answer = _call(engine, "POST", "/v0/apps/teleop/remix", ok)
    assert (status, answer["error"]["code"]) == (409, "app_broken")
    assert "pyproject.toml" in answer["error"]["detail"]


def test_not_while_a_job_changes_the_app(engine: EngineServer, home: Path, tmp_path: Path) -> None:
    _install(tmp_path)
    release = threading.Event()
    job = engine.jobs.start("update", "teleop", lambda ctx: {"waited": release.wait(10)}, steps=["install"],
                            exclusive_key="app:teleop")
    try:
        status, answer = _call(engine, "POST", "/v0/apps/teleop/remix",
                               {"new_name": "teleop-mine", "folder": str(home / "robots")})
        assert (status, answer["error"]["code"], answer["error"]["info"]) == (409, "busy", {"job_id": job.id})
        assert not (home / "robots").exists()
    finally:
        release.set()
