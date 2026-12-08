"""The publish check and the description routes end to end, against ``FakeGitHub``."""

from __future__ import annotations

import http.client
import json
import threading
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from monorobot.packaging.install import read_manifest
from monorobot.serve.deps import ServeDeps
from monorobot.serve.publish import CHECK_ORDER
from monorobot.serve.server import EngineServer
from monorobot.store import keys as store_keys
from monorobot.store import push as push_module
from monorobot.store.auth import Credentials, save_credentials
from monorobot.store.catalog import CATALOG_SCHEMA
from monorobot.store.errors import NetworkError, PushError
from monorobot.store.push import catalog_version_entry, push
from tests.e2e.wsclient import WSClient
from tests.unit.store_helpers import FakeGitHub, local_server, make_ed25519_key, requires_sshsig, store_at  # noqa: F401
from tests.unit.test_packaging_store_media import png_bytes

# Publishing signs with ssh-keygen -Y (OpenSSH 8.0 or newer).
pytestmark = [pytest.mark.integration, requires_sshsig]

APP_ORIGIN = "tauri://localhost"
TOKEN = "gho_" + "P" * 36
RESULT_KEYS = [
    "folder", "name", "version", "owner", "description", "robots", "also_uses", "devices", "permissions",
    "remix_of", "list_private", "package", "store", "signing", "existing", "checks", "ready",
]
MUTATIONS = (
    "create_repo", "create_org_repo", "create_release", "upload_asset", "publish_release", "delete_release",
    "set_repo_visibility", "add_topic", "add_ssh_signing_key",
)


@dataclass
class World:
    server: EngineServer
    github: FakeGitHub
    home: Path
    key: Path | None = None


@pytest.fixture
def world(local_server, child_home: Path, monkeypatch) -> World:  # noqa: F811
    monkeypatch.setenv("HOME", str(child_home))   # folders must be in the user's home (body_path)
    (local_server.root / "catalog.json").write_text(
        json.dumps({"schema": CATALOG_SCHEMA, "updated": "", "apps": {}}), encoding="utf-8",
    )
    store_at(local_server, monkeypatch)
    github = FakeGitHub(local_server, login="wizard")
    server = EngineServer(origins=[APP_ORIGIN], deps=ServeDeps(github_factory=lambda _token: github),
                          apps_poll_interval=0.05)
    server.start()
    try:
        yield World(server, github, child_home)
    finally:
        server.stop()


def _call(server: EngineServer, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    try:
        headers = {"Host": server.host_header, "Authorization": f"Bearer {server.token}"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, json.loads(raw) if raw else None
    finally:
        conn.close()


def _wait_job(server: EngineServer, job_id: str, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        status, payload = _call(server, "GET", f"/v0/jobs/{job_id}")
        assert status == 200, payload
        job = payload["job"]
        if job["state"] in ("done", "failed", "cancelled"):
            return job
        assert time.monotonic() < deadline, f"job still {job['state']}: {job}"
        time.sleep(0.02)


def _start_check(world: World, folder: Path | str, **body: Any) -> dict:
    status, payload = _call(world.server, "POST", "/v0/publish/check", {"folder": str(folder), **body})
    assert status == 202, payload
    return payload["job"]


def _check(world: World, folder: Path | str, **body: Any) -> dict:
    """Run a publish check to its end; its ``PublishCheck``."""
    body.setdefault("online", True)
    return _result(world, _start_check(world, folder, **body)["id"])


def _result(world: World, job_id: str) -> dict:
    """The ``PublishCheck`` of a check job, once it ends ``done``, checked for its shape."""
    job = _wait_job(world.server, job_id)
    assert job["state"] == "done", job
    result = job["result"]
    assert list(result) == RESULT_KEYS
    ids = [c["id"] for c in result["checks"]]
    assert ids == sorted(ids, key=CHECK_ORDER.index), ids
    for check in result["checks"]:
        assert set(check) == {"id", "state", "code", "message", "fix"}
        assert check["state"] in ("ok", "warn", "fail", "skipped")
        for text in (check["message"], check["fix"] or ""):
            assert "—" not in text and "\n" not in text and len(text) <= 500
    return result


def _by_id(result: dict) -> dict[str, dict]:
    return {c["id"]: c for c in result["checks"]}


def _states(result: dict) -> dict[str, tuple[str, str | None]]:
    return {c["id"]: (c["state"], c["code"]) for c in result["checks"]}


def _sign_in(world: World, *, key: bool = True, registered: bool = True, on_github: bool = True) -> None:
    key_path: Path | None = None
    public = ""
    if key:
        folder = store_keys.ssh_dir()
        folder.mkdir(parents=True, exist_ok=True)
        if world.key is None:
            world.key, _line = make_ed25519_key(folder, "monorobot_ed25519")
        key_path = world.key
        public = (folder / "monorobot_ed25519.pub").read_text().strip()
        world.github.keys["wizard"] = [public] if on_github else []
    save_credentials(Credentials(
        TOKEN, "wizard", "token", signing_key=key_path, signing_key_registered=registered,
        signing_key_managed=key, signing_key_public=" ".join(public.split()[:2]),
    ))
    world.server.session.clear()


def _app(
    world: World,
    name: str = "desk-lamp",
    *,
    version: str = "0.1.0",
    description: str | None = "Points a lamp where you work.",
    dependencies: tuple[str, ...] = ('"monorobot"',),
    tool: str = "",
    robot_yaml: str | None = None,
) -> Path:
    folder = world.home / "robots" / name
    folder.mkdir(parents=True)
    lines = ["[project]", f'name = "{name}"', f'version = "{version}"']
    if description is not None:
        lines.append(f'description = "{description}"')
    lines += ['requires-python = ">=3.12"', f"dependencies = [{', '.join(dependencies)}]", "", tool]
    (folder / "pyproject.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "robot.yaml").write_text(robot_yaml if robot_yaml is not None else (
        "rate_hz: 30\nrobot:\n  type: sim_so101_follower\n  isolate: true\ndevices: []\n"
    ), encoding="utf-8")
    (folder / "main.py").write_text(
        "from monorobot.sdk import App\n\n\nclass Lamp(App):\n    def loop(self):\n        pass\n", encoding="utf-8",
    )
    return folder


def _mutations(github: FakeGitHub) -> list[str]:
    return [c for c in github.calls if c.startswith(MUTATIONS)]


def test_a_clean_app_passes_every_check(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    job = _start_check(world, folder)
    assert (job["kind"], job["target"], job["steps"]) == (
        "publish_check", str(folder), ["build", "manifest", "key", "robots", "online"],
    )
    result = _result(world, job["id"])
    assert _states(result) == {
        "files": ("ok", None), "name_version": ("ok", None), "robots": ("ok", None), "declared": ("ok", None),
        "dependencies": ("ok", None), "built": ("ok", None), "signed": ("ok", None),
        "description": ("ok", None), "online": ("ok", None),
    }
    assert result["ready"] is True
    package = result.pop("package")
    assert package["file"] == "desk-lamp-0.1.0.mrbot" and package["size"] > 0 and package["files"] == 4
    result.pop("checks")
    assert result == {
        "folder": str(folder), "name": "desk-lamp", "version": "0.1.0", "owner": "wizard",
        "description": "Points a lamp where you work.", "robots": ["sim_so101_follower"], "also_uses": [],
        "devices": {"required": [], "optional": []},
        "permissions": {"network": False, "filesystem_write": [], "gpu": "no"}, "remix_of": "",
        "list_private": False, "store": {"icon": None, "screenshots": []},
        "signing": {"state": "ready", "login": "wizard"},
        "existing": {"published": False, "private": False, "listed": False, "latest_version": None},
        "ready": True,
    }
    # The maker's folder is untouched, and the dry run created nothing on GitHub.
    assert sorted(p.name for p in folder.iterdir()) == ["main.py", "pyproject.toml", "robot.yaml"]
    assert _mutations(world.github) == []
    assert ("wizard", "desk-lamp") not in world.github.repos


def test_checks_show_as_they_resolve(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    client = WSClient(world.server, query="?topics=jobs")
    try:
        assert client.status == 101
        job_id = _start_check(world, folder, online=True)["id"]
        seen: list[dict] = []
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            message = client.recv_json()
            if message["topic"] != "jobs" or message["data"]["id"] != job_id:
                continue
            seen.append(message["data"])
            if message["data"]["state"] == "done":
                break
    finally:
        client.close()
    assert seen[-1]["state"] == "done" and seen[-1]["result"]["ready"] is True
    running = [j for j in seen if j["state"] == "running" and j["result"] is not None]
    counts = [len(j["result"]["checks"]) for j in running]
    assert counts == sorted(counts) and counts[0] == 1 and counts[-1] == len(seen[-1]["result"]["checks"])
    for j in running:
        assert j["result"]["ready"] is False
        ids = [c["id"] for c in j["result"]["checks"]]
        assert ids == sorted(ids, key=CHECK_ORDER.index)
    # The first check shown is `files`, while the job is still in its `build` step.
    assert running[0]["step"] == "build" and running[0]["result"]["checks"][0]["id"] == "files"


def test_a_folder_given_with_a_tilde(world: World) -> None:
    _sign_in(world)
    _app(world)
    result = _check(world, "~/robots/desk-lamp")
    assert result["folder"] == str(world.home / "robots" / "desk-lamp") and result["ready"] is True


def test_missing_files(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    (folder / "main.py").unlink()
    (folder / "robot.yaml").unlink()
    result = _check(world, folder)
    files = _by_id(result)["files"]
    assert (files["state"], files["code"]) == ("fail", "missing_files")
    assert files["message"] == "Missing robot.yaml, main.py"
    assert files["fix"] == "pyproject.toml, robot.yaml and main.py must be in the folder."
    assert _by_id(result)["built"]["state"] == "skipped"
    assert _by_id(result)["online"]["state"] == "skipped"
    assert result["package"] is None and result["ready"] is False

    nowhere = _check(world, world.home / "robots" / "not-there")
    assert _by_id(nowhere)["files"]["message"] == "Missing pyproject.toml, robot.yaml, main.py"
    assert {c["id"]: c["state"] for c in nowhere["checks"]} == {
        "files": "fail", "name_version": "skipped", "robots": "skipped", "declared": "skipped",
        "dependencies": "skipped", "built": "skipped", "signed": "skipped", "description": "skipped",
        "online": "skipped",
    }


def test_a_bad_name(world: World) -> None:
    _sign_in(world)
    folder = _app(world, "lamp")
    py = folder / "pyproject.toml"
    py.write_text(py.read_text().replace('name = "lamp"', 'name = "Desk Lamp"'))
    result = _check(world, folder)
    assert _states(result)["name_version"] == ("fail", "bad_name")
    assert _states(result)["built"] == ("fail", "build_failed")
    assert result["name"] == "Desk Lamp" and result["ready"] is False


@pytest.mark.parametrize("version", ["1..0", "0.1.", "x" * 65])
def test_a_bad_version(world: World, version: str) -> None:
    _sign_in(world)
    folder = _app(world, version=version)
    result = _check(world, folder)
    check = _by_id(result)["name_version"]
    assert (check["state"], check["code"]) == ("fail", "bad_version")
    assert check["fix"] == "Set [project] version in pyproject.toml to a version like 0.1.0."
    assert result["ready"] is False


def test_an_unknown_robot_warns_and_never_blocks(world: World) -> None:
    _sign_in(world)
    folder = _app(world, tool='[tool.monorobot]\nrobots = ["future_bot"]\n', robot_yaml=(
        "robot:\n  type: sim_so101_follower\nalso_uses:\n  - {name: leader, type: other_future_bot}\ndevices: []\n"
    ))
    result = _check(world, folder)
    robots, also = _by_id(result)["robots"], _by_id(result)["also_uses"]
    assert (robots["state"], robots["code"]) == ("warn", "unknown_robot")
    assert robots["message"] == "Not a robot type this engine knows: future_bot"
    assert (also["state"], also["code"]) == ("warn", "unknown_robot")
    assert result["robots"] == ["sim_so101_follower", "future_bot"]
    assert result["also_uses"] == [{"name": "leader", "type": "other_future_bot", "required": True}]
    assert result["ready"] is True


def test_a_second_robot_it_knows(world: World) -> None:
    _sign_in(world)
    folder = _app(world, robot_yaml=(
        "robot:\n  type: sim_so101_follower\nalso_uses:\n  - {name: leader, type: sim_so101_leader}\n"
        "devices:\n  - {name: wrist, type: camera, required: false}\n"
    ))
    result = _check(world, folder)
    assert _states(result)["also_uses"] == ("ok", None)
    assert result["devices"] == {"required": [], "optional": ["camera"]}
    assert _by_id(result)["declared"]["message"] == "Asks for camera (optional)"


def test_a_build_failure(world: World) -> None:
    _sign_in(world)
    folder = _app(world, robot_yaml="rate_hz: 30\nrobot: {}\n")
    result = _check(world, folder)
    built = _by_id(result)["built"]
    assert (built["state"], built["code"]) == ("fail", "build_failed")
    assert built["message"] == "Packing desk-lamp failed" and "`robot.type:` is required" in built["fix"]
    assert _states(result)["declared"] == ("skipped", None)
    assert _states(result)["signed"] == ("skipped", None)
    assert _states(result)["online"] == ("skipped", None)
    assert result["ready"] is False


@pytest.mark.parametrize("robot_yaml, fix", [
    ("rate_hz: 30\nrobot: sim_so101_follower\n",
     "`robot:` must be a mapping with `type:`, like robot: {type: sim_so101_follower} (got str)"),
    ("rate_hz: 30\nrobot:\n  type: 5\n", "`robot.type:` must be a robot type, like type: hf_so101_follower (got int)"),
])
def test_a_robot_yaml_of_the_wrong_shape_fails_built(world: World, robot_yaml: str, fix: str) -> None:
    _sign_in(world)
    folder = _app(world, robot_yaml=robot_yaml)
    for online in (True, False):
        result = _check(world, folder, online=online)          # `_check` asserts the job ended `done`
        built = _by_id(result)["built"]
        assert (built["state"], built["code"], built["message"]) == ("fail", "build_failed", "Packing desk-lamp failed")
        assert built["fix"] == f"{folder / 'robot.yaml'}: {fix}"
        assert _states(result)["robots"] == ("skipped", None)
        assert result["package"] is None and result["ready"] is False
    assert _mutations(world.github) == []


def test_an_error_build_did_not_foresee_still_ends_the_check_done(world: World, monkeypatch) -> None:
    """Reading or packing the folder raising something other than a build error fails ``built``, never the job."""
    from monorobot.serve import publish as publish_module

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise AttributeError("'str' object has no attribute 'get'")

    monkeypatch.setattr(publish_module, "_read_robot_yaml", broken)
    monkeypatch.setattr(publish_module, "build_mrbot", broken)
    _sign_in(world)
    folder = _app(world)
    result = _check(world, folder)
    built = _by_id(result)["built"]
    assert (built["state"], built["code"]) == ("fail", "build_failed")
    assert built["fix"] == "The engine could not pack it: AttributeError: 'str' object has no attribute 'get'"
    assert _states(result)["robots"] == ("skipped", None)
    assert result["ready"] is False


def test_a_modules_folder_that_links_outside_the_app_never_packs(world: World, tmp_path: Path) -> None:
    _sign_in(world)
    secrets = tmp_path / "not-the-app" / ".ssh"          # a stand-in for ~/.ssh, in the test's folder
    secrets.mkdir(parents=True)
    (secrets / "id_ed25519").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nnot a real key\n")
    folder = _app(world)
    (folder / "modules").symlink_to(secrets, target_is_directory=True)
    result = _check(world, folder)
    built = _by_id(result)["built"]
    assert (built["state"], built["code"]) == ("fail", "build_failed"), built
    assert "modules/ is a symlink" in built["fix"]
    assert result["package"] is None and result["ready"] is False
    assert _states(result)["online"] == ("skipped", None)
    assert _mutations(world.github) == []


def test_files_that_look_like_secrets_stay_out_of_the_package(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    (folder / "modules").mkdir()
    (folder / "modules" / "helpers.py").write_text("SPEED = 1\n", encoding="utf-8")
    (folder / "modules" / ".env").write_text("OPENAI_API_KEY=sk-not-a-real-key\n", encoding="utf-8")
    (folder / "modules" / "id_ed25519").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nnot a real key\n")
    job = _start_check(world, folder)
    result = _result(world, job["id"])
    assert _states(result)["built"] == ("ok", None) and result["ready"] is True
    assert result["package"]["files"] == 5     # manifest.json, the three files and modules/helpers.py
    status, payload = _call(world.server, "GET", f"/v0/jobs/{job['id']}?log=1")
    assert status == 200
    for rel in ("modules/.env", "modules/id_ed25519"):
        assert f"warning: left out {rel}, which looks like a secret (a key, a password or an .env file)." in (
            payload["log"]
        )


HF_STAND_IN = "hf_" + ("StandIn0" * 5)[:34]      # shaped like a Hugging Face token; not a real one
SERVICE_ACCOUNT_KEY = '{"private_key": "-----BEGIN PRIVATE KEY-----\\nnot a real key\\n-----END PRIVATE KEY-----\\n"}\n'


def test_files_that_hold_a_token_or_a_key_stay_out_of_the_package(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    (folder / "modules").mkdir()
    (folder / "modules" / "helpers.py").write_text("SPEED = 1\n", encoding="utf-8")
    (folder / "modules" / "credentials.json").write_text(f'{{"token": "{HF_STAND_IN}"}}\n', encoding="utf-8")
    (folder / "modules" / "service-account.json").write_text(SERVICE_ACCOUNT_KEY, encoding="utf-8")
    job = _start_check(world, folder)
    result = _result(world, job["id"])
    assert _states(result)["built"] == ("ok", None) and result["ready"] is True
    assert result["package"]["files"] == 5     # manifest.json, the three files and modules/helpers.py
    status, payload = _call(world.server, "GET", f"/v0/jobs/{job['id']}?log=1")
    assert status == 200
    for rel in ("modules/credentials.json", "modules/service-account.json"):
        assert f"warning: left out {rel}, which looks like a secret (a key, a password or an .env file)." in (
            payload["log"]
        )
    assert HF_STAND_IN not in payload["log"]


def test_a_token_in_main_py_fails_built(world: World) -> None:
    """main.py is always packed, so a token in it fails ``built``, naming the file and its line."""
    _sign_in(world)
    folder = _app(world)
    main = folder / "main.py"
    text = main.read_text(encoding="utf-8")
    main.write_text(text + f'\nHF_TOKEN = "{HF_STAND_IN}"\n', encoding="utf-8")
    line = text.count("\n") + 2
    for online in (True, False):
        result = _check(world, folder, online=online)
        built = _by_id(result)["built"]
        assert (built["state"], built["code"], built["message"]) == ("fail", "build_failed", "Packing desk-lamp failed")
        assert built["fix"] == (f"main.py line {line} holds what looks like a Hugging Face token, and a package may "
                                "be published. Take it out of main.py, then build again.")
        assert HF_STAND_IN not in json.dumps(result)
        assert result["package"] is None and result["ready"] is False
    assert _mutations(world.github) == []


def test_no_description_warns_then_saving_one_fixes_it(world: World) -> None:
    _sign_in(world)
    folder = _app(world, description=None)
    result = _check(world, folder)
    check = _by_id(result)["description"]
    assert (check["state"], check["code"], check["fix"]) == ("warn", "no_description", "Add a description.")
    assert result["description"] == "" and result["ready"] is True   # a warn never blocks

    text = 'Turns a "desk" lamp toward you. Déjà vu.'
    status, payload = _call(world.server, "POST", "/v0/publish/description",
                            {"folder": str(folder), "description": text})
    assert status == 200 and payload == {"saved": True, "path": str(folder / "pyproject.toml")}
    data = tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["tool"]["monorobot"]["description"] == text

    again = _check(world, folder)
    assert _states(again)["description"] == ("ok", None) and again["description"] == text


def test_dependencies(world: World) -> None:
    _sign_in(world)
    pinned = _app(world, "pinned", dependencies=('"monorobot[camera]"', '"numpy==2.1.0"', '"pyyaml===6.0.2"'))
    assert _states(_check(world, pinned))["dependencies"] == ("ok", None)

    loose = _app(world, "loose", dependencies=('"numpy>=1.26"', '"pyyaml"', '"rich==13.*"', '"attrs==23.2.0"'))
    check = _by_id(_check(world, loose))["dependencies"]
    assert (check["state"], check["code"]) == ("warn", "unpinned_dependency")
    assert check["message"] == "Not pinned to one version: numpy, pyyaml, rich"
    assert check["fix"] == "Pin them with == in pyproject.toml."

    linked = _app(world, "linked", dependencies=('"lamp-driver @ https://example.com/lamp-1.0-py3-none-any.whl"',))
    result = _check(world, linked)
    assert _states(result)["dependencies"] == ("fail", "bad_dependency")
    assert result["ready"] is False


def test_a_remix(world: World) -> None:
    _sign_in(world)
    good = _app(world, "lamp-mine", tool='[tool.monorobot]\nremix_of = "convex-robotics/desk-lamp@0.3.0"\n')
    result = _check(world, good)
    assert _states(result)["remix"] == ("ok", None) and result["remix_of"] == "convex-robotics/desk-lamp@0.3.0"

    bad = _app(world, "lamp-bad", tool='[tool.monorobot]\nremix_of = "not a ref"\n')
    result = _check(world, bad)
    assert _states(result)["remix"] == ("fail", "build_failed")
    assert _states(result)["built"] == ("fail", "build_failed")

    plain = _check(world, _app(world, "lamp-plain"))
    assert "remix" not in _by_id(plain)


def test_store_images(world: World) -> None:
    _sign_in(world)
    folder = _app(world, tool=(
        '[tool.monorobot.store]\nicon = "store/icon.png"\n'
        'screenshots = ["store/one.png", "store/photo.jpg", "store/two.png"]\n'
    ))
    (folder / "store").mkdir()
    for name in ("icon.png", "one.png", "two.png"):
        (folder / "store" / name).write_bytes(png_bytes())
    (folder / "store" / "photo.jpg").write_bytes(b"\xff\xd8\xff\xe0 not a png")
    result = _check(world, folder)
    check = _by_id(result)["store"]
    assert (check["state"], check["code"]) == ("warn", "bad_store_image")
    assert "store/photo.jpg is not a PNG" in check["message"]
    assert check["fix"] == "Use a PNG of 2 MB or less, and at most 5 screenshots."
    assert result["store"] == {"icon": "store/icon.png", "screenshots": ["store/one.png", "store/two.png"]}
    assert result["ready"] is True

    (folder / "store" / "photo.jpg").unlink()
    py = folder / "pyproject.toml"
    py.write_text(py.read_text().replace('"store/photo.jpg", ', ""))
    assert _states(_check(world, folder))["store"] == ("ok", None)
    assert "store" not in _by_id(_check(world, _app(world, "no-store")))


def test_no_signing_key(world: World) -> None:
    _sign_in(world, key=False)
    folder = _app(world)
    result = _check(world, folder)
    signed = _by_id(result)["signed"]
    assert (signed["state"], signed["code"], signed["fix"]) == ("fail", "key_missing", "Set up publishing.")
    assert result["signing"] == {"state": "missing", "login": "wizard"}
    assert _states(result)["online"] == ("ok", None)   # the dry run still ran, unsigned
    assert result["ready"] is False


def test_a_key_github_does_not_have(world: World) -> None:
    _sign_in(world, on_github=False)
    result = _check(world, _app(world))
    assert _states(result)["signed"] == ("ok", None)
    online = _by_id(result)["online"]
    assert (online["state"], online["code"], online["fix"]) == ("fail", "key_missing", "Set up publishing.")
    assert result["ready"] is False


def test_signed_out(world: World) -> None:
    result = _check(world, _app(world))
    assert _states(result)["signed"] == ("skipped", "auth_required")
    assert _states(result)["online"] == ("fail", "auth_required")
    assert result["signing"] == {"state": "missing", "login": ""}
    assert result["owner"] == "" and result["existing"] is None and result["ready"] is False
    assert _states(result)["built"] == ("ok", None)   # the checks that need no sign-in still ran


def test_offline(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    result = _check(world, folder, online=False)
    assert _states(result)["online"] == ("skipped", "offline")
    assert result["existing"] is None and result["ready"] is False

    def no_network() -> dict:
        raise NetworkError("GET https://api.github.com/user: connection refused")

    world.github.get_user = no_network   # type: ignore[method-assign]
    result = _check(world, folder, online=True)
    assert _states(result)["online"] == ("skipped", "offline") and result["ready"] is False


def test_already_published(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    push(folder, gh=world.github, key_path=world.key, visibility="private", sleep=lambda _s: None)
    result = _check(world, folder)
    online = _by_id(result)["online"]
    assert (online["state"], online["code"]) == ("fail", "already_published")
    assert online["fix"] == "Raise the version in pyproject.toml to publish your changes."
    assert result["existing"] == {"published": True, "private": True, "listed": False, "latest_version": "0.1.0"}
    assert result["ready"] is False

    py = folder / "pyproject.toml"
    py.write_text(py.read_text().replace('version = "0.1.0"', 'version = "0.2.0"'))
    newer = _check(world, folder)
    assert _states(newer)["online"] == ("ok", None) and newer["ready"] is True
    assert newer["existing"]["latest_version"] == "0.1.0"


def test_a_private_app_an_older_engine_listed(world: World, local_server) -> None:  # noqa: F811
    _sign_in(world)
    folder = _app(world)
    result = push(folder, gh=world.github, key_path=world.key, visibility="private", sleep=lambda _s: None)
    assert result.listed is False
    entry = catalog_version_entry(
        read_manifest(folder / "dist" / f"{result.name}-0.1.0.mrbot"), mrbot_url=result.mrbot_url,
        sig_url=result.sig_url, sha256=result.sha256, size=result.size, signed_by="wizard", private=True,
    )
    (local_server.root / "catalog.json").write_text(json.dumps({"schema": CATALOG_SCHEMA, "updated": "", "apps": {
        f"wizard/{result.name}": {"description": "", "robots": [], "repo": result.repo_url, "latest": "0.1.0",
                                  "versions": {"0.1.0": entry}}}}), encoding="utf-8")

    py = folder / "pyproject.toml"
    py.write_text(py.read_text().replace('version = "0.1.0"', 'version = "0.2.0"'))
    check = _check(world, folder, visibility="private")
    assert check["list_private"] is False and check["ready"] is True
    assert check["existing"] == {"published": True, "private": True, "listed": True, "latest_version": "0.1.0"}


def test_a_private_listing_is_refused_before_the_check(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    status, payload = _call(world.server, "POST", "/v0/publish/check",
                            {"folder": str(folder), "visibility": "private", "list_private": True})
    assert (status, payload["error"]["code"]) == (409, "store_is_public")
    # What the wizard sends: a private app, not listed, is fine.
    assert _check(world, folder, visibility="private", list_private=False)["ready"] is True
    assert _mutations(world.github) == []


def test_a_repo_that_is_public_or_private_already(world: World) -> None:
    """The app was made public, and its next version is checked as the wizard's default "Private" sends it."""
    _sign_in(world)
    folder = _app(world)
    world.github.add_repo("wizard", "desk-lamp", private=False)
    result = _check(world, folder, visibility="private")
    online = _by_id(result)["online"]
    assert (online["state"], online["code"]) == ("fail", "visibility_mismatch"), online
    assert online["fix"] == "It is public on GitHub now. Publish it as public."
    assert "already public" in online["message"]
    assert result["existing"] == {"published": False, "private": False, "listed": False, "latest_version": None}
    assert result["ready"] is False
    assert _check(world, folder, visibility="public")["ready"] is True

    world.github.repos[("wizard", "desk-lamp")]["private"] = True
    online = _by_id(_check(world, folder, visibility="public"))["online"]
    assert (online["state"], online["code"]) == ("fail", "visibility_mismatch"), online
    assert online["fix"] == "It is private on GitHub. Make it public from your account first, or publish it privately."
    assert _mutations(world.github) == []


def test_a_repo_with_no_commits(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    world.github.add_empty_repo("wizard", "desk-lamp")   # made by hand on GitHub, public, with no commit
    online = _by_id(_check(world, folder, visibility="public"))["online"]
    assert (online["state"], online["code"]) == ("fail", "repo_not_ready"), online
    assert online["fix"] == (
        "Its repository on GitHub has no commits. Add a README to it there, or delete it, then publish.")
    assert _mutations(world.github) == []


def test_an_org_app_the_account_cannot_publish_to(world: World) -> None:
    _sign_in(world)
    world.github.add_org("acme", members=["wizard"])
    world.github.add_repo("acme", "desk-lamp", push=False)
    folder = _app(world, tool='[tool.monorobot]\npublisher = "acme"\n')
    result = _check(world, folder)
    assert result["owner"] == "acme"
    assert _states(result)["online"] == ("fail", "forbidden")
    assert result["existing"] == {"published": False, "private": False, "listed": False, "latest_version": None}


def test_an_org_app(world: World) -> None:
    _sign_in(world)
    world.github.add_org("acme", members=["wizard"])
    result = _check(world, _app(world, tool='[tool.monorobot]\npublisher = "acme"\n'))
    assert result["owner"] == "acme" and result["ready"] is True
    assert result["signing"] == {"state": "ready", "login": "wizard"}


def test_private_weights(world: World, monkeypatch) -> None:
    _sign_in(world)
    folder = _app(world)

    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise PushError("wizard/desk-lamp is public, but weights/model.pt comes from acme/lamp — nobody else could "
                        "install the app.\nMake it public.", reason="weights_private")

    monkeypatch.setattr(push_module, "_weights_for_audience", refuse)
    result = _check(world, folder, visibility="public")
    online = _by_id(result)["online"]
    assert (online["state"], online["code"]) == ("fail", "weights_private")
    assert "—" not in online["message"] and "\n" not in online["message"]

    def warn(*_args: Any, warnings: list[str], **_kwargs: Any) -> None:
        warnings.append("weights/model.pt comes from acme/lamp, which is private on Hugging Face")

    monkeypatch.setattr(push_module, "_weights_for_audience", warn)
    result = _check(world, folder, visibility="private")
    assert _states(result)["online"] == ("warn", "weights_private") and result["ready"] is True


def test_bad_folders(world: World, tmp_path: Path) -> None:
    from monorobot.paths import monorobot_home

    for folder in ["robots/desk-lamp", "/etc", str(tmp_path / "outside"), "~", "~other/robots"]:
        status, payload = _call(world.server, "POST", "/v0/publish/check", {"folder": folder})
        assert status == 400 and payload["error"]["code"] == "bad_folder", (folder, payload)
    # Inside the engine's own folder, when that is in the home.
    engine = monorobot_home()
    if world.home in engine.parents:
        status, payload = _call(world.server, "POST", "/v0/publish/check", {"folder": str(engine / "apps")})
        assert status == 400 and payload["error"]["code"] == "bad_folder"
    status, payload = _call(world.server, "POST", "/v0/publish/check", {"folder": 3})
    assert status == 400 and payload["error"]["code"] == "bad_request"
    status, payload = _call(world.server, "POST", "/v0/publish/check",
                            {"folder": str(world.home / "x"), "visibility": "secret"})
    assert status == 400 and payload["error"]["detail"] == "$.visibility: expected one of private, public"
    status, payload = _call(world.server, "POST", "/v0/publish/check",
                            {"folder": str(world.home / "x"), "list_private": "yes"})
    assert status == 400 and payload["error"]["code"] == "bad_request"


def test_one_check_per_folder_at_a_time(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    entered, release = threading.Event(), threading.Event()
    real_get_user = world.github.get_user

    def slow_user() -> dict:
        entered.set()
        release.wait(10)
        return real_get_user()

    world.github.get_user = slow_user   # type: ignore[method-assign]
    first = _start_check(world, folder)
    try:
        assert entered.wait(10)
        status, payload = _call(world.server, "POST", "/v0/publish/check", {"folder": str(folder)})
        assert status == 409 and payload["error"]["code"] == "busy"
        assert payload["error"]["info"] == {"job_id": first["id"]}
        # Signing out waits for it too: it publishes with this sign-in.
        status, payload = _call(world.server, "POST", "/v0/account/logout", {})
        assert status == 409 and payload["error"]["code"] == "busy"
    finally:
        release.set()
    assert _wait_job(world.server, first["id"])["state"] == "done"


def test_a_cancelled_check_has_no_result(world: World) -> None:
    _sign_in(world)
    folder = _app(world)
    entered, release = threading.Event(), threading.Event()
    real_get_user = world.github.get_user

    def slow_user() -> dict:
        entered.set()
        release.wait(10)
        return real_get_user()

    world.github.get_user = slow_user   # type: ignore[method-assign]
    job = _start_check(world, folder)
    assert entered.wait(10)
    running = _call(world.server, "GET", f"/v0/jobs/{job['id']}")[1]["job"]
    assert running["state"] == "running" and running["result"]["ready"] is False
    status, _payload = _call(world.server, "POST", f"/v0/jobs/{job['id']}/cancel", {})
    release.set()
    assert status == 200
    ended = _wait_job(world.server, job["id"])
    assert ended["state"] == "cancelled" and ended["result"] is None


def test_description_refusals(world: World, tmp_path: Path) -> None:
    folder = _app(world)
    original = (folder / "pyproject.toml").read_text()
    status, payload = _call(world.server, "POST", "/v0/publish/description",
                            {"folder": str(folder), "description": "x" * 301})
    assert status == 400 and payload["error"]["code"] == "bad_request"
    assert payload["error"]["detail"] == "$.description: at most 300 characters"
    status, payload = _call(world.server, "POST", "/v0/publish/description", {"folder": str(folder)})
    assert status == 400 and payload["error"]["code"] == "bad_request"
    status, payload = _call(world.server, "POST", "/v0/publish/description",
                            {"folder": str(tmp_path / "elsewhere"), "description": "x"})
    assert status == 400 and payload["error"]["code"] == "bad_folder"
    empty = world.home / "robots" / "empty"
    empty.mkdir()
    status, payload = _call(world.server, "POST", "/v0/publish/description",
                            {"folder": str(empty), "description": "x"})
    assert status == 400 and payload["error"]["code"] == "bad_folder"
    assert (folder / "pyproject.toml").read_text() == original

    status, payload = _call(world.server, "POST", "/v0/publish/description",
                            {"folder": "~/robots/desk-lamp", "description": "  Three hundred at most.  "})
    assert status == 200 and payload["path"] == str(folder / "pyproject.toml")
    data = tomllib.loads((folder / "pyproject.toml").read_text())
    assert data["tool"]["monorobot"]["description"] == "Three hundred at most."
    assert data["project"]["description"] == "Points a lamp where you work."


# --- publishing for an organization ---


@pytest.fixture
def store(switch_env):
    from tests.unit.store_api_fake import FakeStore

    fake = FakeStore().start()
    switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_STORE_URL=fake.url)
    try:
        yield fake
    finally:
        fake.stop()


def test_the_check_takes_an_owner_and_builds_for_it(world: World, store) -> None:
    _sign_in(world)
    world.github.add_org("acme", members=["wizard"])
    result = _check(world, _app(world), owner="acme")
    assert result["owner"] == "acme" and result["ready"] is True
    assert "org" not in _by_id(result)   # the store holds no organization acme: GitHub's rule only


def test_the_owner_wins_over_the_configured_publisher(world: World) -> None:
    _sign_in(world)
    world.github.add_org("acme", members=["wizard"])
    world.github.add_org("beta", members=["wizard"])
    result = _check(world, _app(world, tool='[tool.monorobot]\npublisher = "beta"\n'), owner="acme")
    assert result["owner"] == "acme"


@pytest.mark.parametrize("owner", ["not a handle", "-acme", "a" * 40, 7])
def test_a_bad_owner_is_refused_before_the_check(world: World, owner: Any) -> None:
    _sign_in(world)
    status, payload = _call(world.server, "POST", "/v0/publish/check", {"folder": str(_app(world)), "owner": owner})
    assert status == 400 and payload["error"]["code"] == "bad_request"


@pytest.mark.parametrize(("case", "line"), [
    ("get_200_member", ("ok", None)),
    ("get_200_admin", ("ok", None)),
    ("get_200_pending_as_member", ("ok", None)),
    ("get_200_not_member", ("fail", "not_org_member")),
    ("get_200_suspended_as_member", ("fail", "org_suspended")),
])
def test_the_org_line_says_what_the_store_will_take(
    world: World, store: Any, case: str, line: tuple[str, str | None],
) -> None:
    _sign_in(world)
    world.github.add_org("acme-owner", members=["wizard"])
    store.orgs["get"] = case
    result = _check(world, _app(world), owner="acme-owner", visibility="public")
    org = _by_id(result)["org"]
    assert (org["state"], org["code"]) == line
    assert result["ready"] is (line[0] == "ok")
    assert _states(result)["online"] == ("ok", None)   # the dry run itself passed: only the org line blocks
    if case == "get_200_not_member":
        assert org["message"] == "You're not a member of @acme-owner in the store"
        assert org["fix"] == "Ask to join @acme-owner in Robot App Store."
    if case == "get_200_admin":
        assert org["message"] == "You're an admin of @acme-owner in the store"
    assert [s.path for s in store.org_calls()] == ["/v1/orgs/acme-owner"]
    assert _mutations(world.github) == []


def test_no_org_line_for_an_org_the_store_doesnt_hold_or_your_own_account(world: World, store: Any) -> None:
    _sign_in(world)
    world.github.add_org("acme-owner", members=["wizard"])
    result = _check(world, _app(world), owner="acme-owner", visibility="public")
    assert "org" not in _by_id(result) and result["ready"] is True
    result = _check(world, _app(world, "own-lamp"), visibility="public")
    assert "org" not in _by_id(result)
    assert [s.path for s in store.org_calls()] == ["/v1/orgs/acme-owner"]


def test_an_org_line_warns_when_the_store_cant_be_asked(world: World, store: Any) -> None:
    _sign_in(world)
    world.github.add_org("acme-owner", members=["wizard"])
    store.orgs["get"] = (503, {}, None)
    result = _check(world, _app(world), owner="acme-owner", visibility="public")
    assert _states(result)["org"] == ("warn", "store_unavailable") and result["ready"] is True


def test_a_private_app_has_no_org_line(world: World, store: Any) -> None:
    _sign_in(world)
    world.github.add_org("acme-owner", members=["wizard"])
    store.orgs["get"] = "get_200_not_member"
    result = _check(world, _app(world), owner="acme-owner", visibility="private")
    assert "org" not in _by_id(result) and store.org_calls() == []


def test_health_lists_publish_owner(world: World) -> None:
    status, payload = _call(world.server, "GET", "/v0/health")
    assert status == 200 and {"publish", "publish_owner"} <= set(payload["capabilities"])
