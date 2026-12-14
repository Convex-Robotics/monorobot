"""Sign-in, the token for the shell, the install sheet, installs and app environments, against a real serve.

The fake uv builds every environment, except in ``test_real_env`` (``--e2e-real-uv``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest

from monorobot.packaging import envs
from tests.e2e.fake_uv import REQUIREMENTS_FILE
from tests.e2e.fakegh import DEVICE_USER_CODE
from tests.e2e.harness import FINISHED, LEAK_TOKENS, Engine, FakeGHProcess, Harness, now_ms

WAVE = "convex-robotics/wave-hello"
TOKEN_NAMES = ("MONOROBOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN")
INSTALL_STEPS = ["resolve", "download", "verify", "install", "python"]
DIGEST_FIELDS = ("also_uses", "devices", "permissions", "robots", "weights_download")


@pytest.fixture(autouse=True)
def _fresh_store(fakegh: FakeGHProcess) -> None:
    fakegh.reset()


def _job_events(stream, job_id: str) -> list[dict[str, Any]]:
    return [m["data"] for m in stream.messages if m.get("topic") == "jobs" and m["data"].get("id") == job_id]


def _steps(events: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for event in events:
        if event["step"] and (not seen or seen[-1] != event["step"]):
            seen.append(event["step"])
    return seen


def _wait_finished_event(stream, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
    return stream.wait("jobs", lambda m: m["data"].get("id") == job_id and m["data"]["state"] in FINISHED,
                       timeout=timeout)["data"]


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, timeout=300, check=False, stdin=subprocess.DEVNULL)


def _env_folder(eng: Engine, name: str) -> Path:
    active = json.loads((eng.home / "envs" / name / "active.json").read_text())["active"]
    return eng.home / "envs" / name / active


def _engine_extras(lines: list[str]) -> set[str]:
    """The monorobot extras an env's requirements ask for.

    A checkout installed in its own ``--no-deps`` step names each extra by its constraint file
    (``-r .../constraints-<extra>.txt``) instead of ``monorobot[...]``.
    """
    found: set[str] = set()
    for line in lines:
        bracket = re.match(r"^(?:monorobot|-e \S+?)\[([^\]]+)\]", line)
        if bracket:
            found.update(e.strip() for e in bracket.group(1).split(","))
        included = re.match(r"^-r \S*constraints-([a-z0-9_]+)\.txt$", line)
        if included and included.group(1) != "base":
            found.add(included.group(1))
    return found


def _wheels_only(argv: list[str]) -> bool:
    """No package code runs at install: ``--no-build``.

    The exceptions (``envs.BUILD_EXCEPTIONS``) would get ``--only-binary :all:`` with ``--no-binary`` for each
    hash-pinned package. There are none since lerobot 0.7 dropped the Feetech servo SDK (source only).
    """
    if "--no-build" in argv:
        return True
    if "--only-binary" not in argv or argv[argv.index("--only-binary") + 1] != ":all:":
        return False
    no_binary = {argv[i + 1] for i, arg in enumerate(argv) if arg == "--no-binary"}
    allowed = {package for packages in envs.BUILD_EXCEPTIONS.values() for package in packages}
    assert allowed == set(), f"the engine builds packages from source: {sorted(allowed)}"
    return bool(no_binary) and no_binary <= allowed


@pytest.mark.requires("account", "catalog")
def test_sign_in_saves_the_token_and_announces_it(engine, fakegh: FakeGHProcess) -> None:
    eng = engine()
    assert eng.get("/v0/catalog").body["access"] == "anonymous"     # the store's catalog is public
    assert eng.get("/v0/account").body["signed_in"] is False
    stream = eng.events(["jobs", "account", "catalog"])

    answer = eng.post("/v0/account/login", {})
    assert answer.status == 202, answer
    device, job = answer.body["device"], answer.body["job"]
    assert device["user_code"] == DEVICE_USER_CODE
    assert device["verification_uri"] == f"{fakegh.base('web')}/login/device"
    assert device["expires_in"] == 900 and device["expires_at"] > now_ms()
    assert (job["kind"], job["steps"]) == ("login", ["wait", "save"])

    done = eng.wait_job(job["id"], states=FINISHED)
    assert done["state"] == "done" and done["result"] == {"login": "e2e-maker"}, done
    finished = _wait_finished_event(stream, job["id"])
    assert finished["state"] == "done" and _steps(_job_events(stream, job["id"])) == ["wait", "save"]
    signed_in = stream.wait("account", lambda m: m["data"]["signed_in"] is True)
    access = stream.wait("catalog", lambda m: m["data"].get("event") == "access")
    assert signed_in["data"] == {"event": "changed", "signed_in": True, "login": "e2e-maker"}
    assert access["data"]["access"] == "signed_in" and access["seq"] > signed_in["seq"]

    account = eng.get("/v0/account").body
    assert (account["signed_in"], account["login"], account["source"], account["expired"]) == (
        True, "e2e-maker", "token", False)
    credentials = eng.home / "credentials.json"
    assert stat.S_IMODE(credentials.stat().st_mode) == 0o600
    assert json.loads(credentials.read_text())["login"] == "e2e-maker"
    catalog = eng.get("/v0/catalog")
    assert catalog.status == 200 and catalog.body["access"] == "anonymous", catalog   # read without the token

    for mode, code in (("deny", "login_denied"), ("expire", "login_expired")):
        fakegh.control("device", {"mode": mode})
        failed = eng.wait_job(eng.post("/v0/account/login", {}).body["job"]["id"], states=FINISHED)
        assert failed["state"] == "failed" and failed["error"]["code"] == code, failed
        assert eng.get("/v0/account").body["signed_in"] is True

    out = eng.post("/v0/account/logout", {})
    assert out.status == 200 and out.body == {"signed_in": False, "key_removed": False}, out
    stream.wait("account", lambda m: m["data"]["signed_in"] is False)
    assert not credentials.exists()
    again = eng.get("/v0/catalog")
    assert again.status == 200 and again.body["access"] == "anonymous", again


@pytest.mark.requires("account")
def test_the_token_goes_only_to_a_caller_with_no_origin(engine, e2e: Harness) -> None:
    eng = engine(signed_in="e2e-maker")
    token = e2e.token_for("e2e-maker")
    for origin in ("tauri://localhost", "http://localhost:1420"):    # allowed or not, a page never gets it
        answer = eng.request("POST", "/v0/account/token", body=b"{}",
                             headers={"Content-Type": "application/json", "Origin": origin})
        assert answer.status == 403 and answer.error["code"] == "bad_origin", answer
        assert token not in json.dumps(answer.body)
    answer = eng.post("/v0/account/token", {})
    assert answer.status == 200 and answer.body == {"login": "e2e-maker", "token": token, "source": "token"}
    eng.restart(signed_in=None)
    answer = eng.post("/v0/account/token", {})
    assert answer.status == 401 and answer.error["code"] == "auth_required", answer


@pytest.mark.requires("install")
def test_the_install_sheet_says_what_an_app_uses(engine, fakegh: FakeGHProcess) -> None:
    eng = engine(signed_in="e2e-maker")
    teleop = eng.preview("convex-robotics/teleop")
    assert (teleop["app"], teleop["version"], teleop["source"], teleop["listed"]) == (
        "convex-robotics/teleop", "0.1.0", "catalog", True)
    assert teleop["also_uses"] == [{"name": "leader", "type": "hf_so101_leader", "required": True}]
    assert teleop["confirm"] == {"required": True, "reasons": ["first_install"]}
    assert re.fullmatch(r"[0-9a-f]{64}", teleop["digest"])
    canonical = json.dumps({k: teleop[k] for k in DIGEST_FIELDS}, sort_keys=True, separators=(",", ":"))
    assert teleop["digest"] == hashlib.sha256(canonical.encode()).hexdigest()
    assert teleop["needs_engine"] is False and teleop["installed"] is None and teleop["target"] is None
    assert teleop["driver"]["family"] == "hf_so101"

    since = now_ms()
    legacy = eng.preview("convex-robotics/legacy")
    assert legacy["source"] == "manifest" and legacy["listed"] is True
    assert legacy["permissions"] == {"network": False, "filesystem_write": [], "gpu": "no"}
    assert legacy["also_uses"] == [] and re.fullmatch(r"[0-9a-f]{64}", legacy["digest"])
    cdn = [c for c in fakegh.calls(since) if c["area"] == "cdn"]
    assert [c["range"] for c in cdn] == ["bytes=0-65535"], cdn

    assert eng.preview("convex-robotics/needs-newer")["needs_engine"] is True
    unknown = eng.get("/v0/catalog/convex-robotics/no-such-app/preview")
    assert unknown.status == 404 and unknown.error["code"] == "not_found", unknown


@pytest.mark.requires("install", "envs")
def test_an_app_shared_with_you_installs_from_its_repo(engine, fakegh: FakeGHProcess) -> None:
    """A private app another maker shared, which the catalog doesn't list, installs by its ref."""
    eng = engine(signed_in="e2e-maker")
    since = now_ms()
    sheet = eng.preview("other-maker/secret-arm")
    assert (sheet["app"], sheet["listed"], sheet["source"]) == ("other-maker/secret-arm", False, "manifest")
    assert re.fullmatch(r"[0-9a-f]{64}", sheet["digest"])
    cdn = [c for c in fakegh.calls(since) if c["area"] == "cdn"]
    assert [c["range"] for c in cdn] == ["bytes=0-65535"], cdn

    done = eng.install("other-maker/secret-arm")
    assert done["state"] == "done", done
    assert done["result"]["key"] == "other-maker/secret-arm"
    app = eng.apps()["secret-arm"]
    assert (app["key"], app["origin"]["source"], app["origin"]["owner"]) == (
        "other-maker/secret-arm", "store", "other-maker")
    assert app["env"]["state"] == "ready"


@pytest.mark.requires("install", "envs")
def test_an_install_runs_its_steps_and_sets_up_the_apps_environment(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    assert {name: eng.environment()[name] for name in LEAK_TOKENS} == LEAK_TOKENS   # serve has them on purpose
    stream = eng.events(["jobs", "apps"])
    sheet = eng.preview(WAVE)
    job = eng.install(WAVE, wait=False)
    assert (job["kind"], job["target"], job["steps"]) == ("install", WAVE, INSTALL_STEPS)

    done = eng.wait_job(job["id"], states=FINISHED)
    assert done["state"] == "done", done
    path = eng.home / "apps" / "wave-hello"
    assert done["result"] == {"name": "wave-hello", "key": WAVE, "version": "0.1.0", "path": str(path), "left_out": []}
    _wait_finished_event(stream, job["id"])
    events = _job_events(stream, job["id"])
    assert _steps(events) == INSTALL_STEPS
    assert not any(e["state"] == "needs_confirmation" for e in events)   # the window accepted this very sheet
    download = [e["progress"] for e in events if e["step"] == "download" and e["progress"]["unit"] == "bytes"]
    assert download, events
    assert all(p["total"] == sheet["size"] and 0 < p["done"] <= p["total"] for p in download), download
    assert all(a["done"] <= b["done"] for a, b in zip(download, download[1:], strict=False)), download
    stream.wait("apps", lambda m: m["data"].get("event") == "changed" and "wave-hello" in m["data"]["added"])

    app = eng.apps()["wave-hello"]
    assert app["key"] == WAVE and app["version"] == "0.1.0"
    assert (app["origin"]["source"], app["origin"]["owner"], app["origin"]["via"]) == ("store", "convex-robotics",
                                                                                       "app")
    assert app["env"]["state"] == "ready" and app["env"]["error"] is None
    assert (eng.home / ".installed-once").exists()

    env_dir = _env_folder(eng, "wave-hello")
    assert app["env"]["key"] == env_dir.name
    stamp = json.loads((env_dir / envs.STAMP_FILE).read_text())
    assert "hf_so101" in stamp["extras"] and "camera" in stamp["extras"]
    assert "hf_so101" in _engine_extras((env_dir / REQUIREMENTS_FILE).read_text().splitlines())
    calls = eng.fake_uv_calls()
    installs = [c["argv"] for c in calls if c["argv"][:2] == ["pip", "install"] and "-r" in c["argv"]]
    assert installs, calls
    for argv in installs:
        assert _wheels_only(argv), argv
        constraint_files = {Path(argv[i + 1]).name for i, arg in enumerate(argv) if arg == "-c"}
        assert constraint_files >= {f"constraints-{x}.txt" for x in ("base", *stamp["extras"])}, argv
    for call in calls:
        leaked = sorted(set(TOKEN_NAMES) & set(call["env"]))
        assert not leaked, f"uv got {leaked} for {call['argv']}"


@pytest.mark.requires("install")
def test_after_the_first_install_only_what_needs_asking_asks(engine, fakegh: FakeGHProcess) -> None:
    eng = engine(signed_in="e2e-maker")
    assert eng.install(WAVE)["state"] == "done"
    assert (eng.home / ".installed-once").exists()

    # Replay declares nothing to ask about: no `accepted`, and it never pauses.
    stream = eng.events(["jobs"])
    replay = eng.install("convex-robotics/replay", accept_sheet=False)
    assert replay["state"] == "done", replay
    _wait_finished_event(stream, replay["id"])
    assert not any(e["state"] == "needs_confirmation" for e in _job_events(stream, replay["id"]))

    sheet = eng.preview("convex-robotics/net-gpu")
    assert sheet["confirm"] == {"required": True, "reasons": ["network", "gpu"]}
    for accept in (False, True):
        since = now_ms()
        waiting = eng.install("convex-robotics/net-gpu", accept_sheet=False)
        assert waiting["state"] == "needs_confirmation", waiting
        confirmation = waiting["confirmation"]
        assert (confirmation["kind"], confirmation["reasons"]) == ("install_sheet", ["network", "gpu"])
        assert confirmation["sheet"]["digest"] == sheet["digest"]
        assert not [c for c in fakegh.calls(since) if c["area"] == "cdn"]
        eng.confirm(waiting["id"], accept=accept)
        ended = eng.wait_job(waiting["id"], states=FINISHED)
        if accept:
            assert ended["state"] == "done", ended
            assert eng.apps()["net-gpu"]["env"]["state"] == "ready"
        else:
            assert ended["state"] == "cancelled", ended
            assert not (eng.home / "apps" / "net-gpu").exists()
            assert not (eng.home / "envs" / "net-gpu").exists()


@pytest.mark.requires("install", "envs")
def test_a_failed_environment_build_keeps_the_one_that_worked(engine, e2e: Harness) -> None:
    eng = engine(signed_in="e2e-maker")
    assert eng.install(WAVE)["state"] == "done"
    ready = eng.apps()["wave-hello"]["env"]
    setup = eng.wait_job(eng.start_job("POST", "/v0/apps/wave-hello/env")["id"], states=FINISHED)
    assert setup["state"] == "done", setup
    assert setup["result"] == {"name": "wave-hello", "key": WAVE, "env_key": ready["key"], "left_out": []}

    # Another Python makes another env key, so the env reads stale and Set up builds; uv fails.
    other_python = e2e.root / "bin" / f"python-{eng.n}"
    other_python.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.realpath(e2e.env_python()), other_python)
    eng.restart(env={"FAKE_UV_FAIL": "build", "MONOROBOT_PYTHON": str(other_python)})
    assert eng.apps()["wave-hello"]["env"]["state"] == "stale"
    failed = eng.wait_job(eng.start_job("POST", "/v0/apps/wave-hello/env")["id"], states=FINISHED)
    assert failed["state"] == "failed" and failed["error"]["code"] == "env_failed", failed
    assert failed["error"]["info"]["reason"] == "other"
    env = eng.apps()["wave-hello"]["env"]
    assert env["state"] == "failed" and env["error"]["code"] == "env_failed" and env["key"] != ready["key"]
    pointer = json.loads((eng.home / "envs" / "wave-hello" / "active.json").read_text())
    assert pointer["active"] == ready["key"]
    assert (eng.home / "envs" / "wave-hello" / ready["key"] / envs.STAMP_FILE).is_file()
    assert not (eng.home / "envs" / "wave-hello" / env["key"]).exists()


@pytest.mark.requires("install", "envs")
def test_real_env(engine, e2e: Harness, fakegh: FakeGHProcess) -> None:
    """Wave hello with the real uv, its packages from the index behind fakegh's proxy; then rebuilt offline.

    On a bundled engine (``--e2e-bundled``) the uv is the bundled one, fakegh's proxy tunnels to
    nothing, and every package comes from the wheels beside the engine's own.
    """
    if not e2e.options.real_uv:
        pytest.skip("the real uv lane runs with --e2e-real-uv")
    no_drivers = {"MONOROBOT_ENV_NO_ROBOT_EXTRAS": "1"}       # no robot driver download here
    escapes_before = len(fakegh.escapes())
    eng = engine(signed_in="e2e-maker", env=no_drivers)
    done = eng.install(WAVE)
    assert done["state"] == "done", done
    python = _env_folder(eng, "wave-hello") / "bin" / "python"
    assert not (python.parent.parent / REQUIREMENTS_FILE).exists()        # the real uv built it
    if e2e.bundled is not None:
        stamp = json.loads((python.parent.parent / envs.STAMP_FILE).read_text())
        assert (stamp["engine_source"], stamp["engine_id"]) == ("wheel", e2e.bundled.engine_id), stamp
        assert fakegh.proxy()["hosts"] == [], fakegh.proxy()
        assert fakegh.escapes()[escapes_before:] == [], "the bundled engine's env reached for the package index"
    imported = _run([str(python), "-c", "import monorobot"])
    assert imported.returncode == 0, imported.stderr
    listed = _run([eng.uv_path, "pip", "list", "--python", str(python), "--format", "json", "--offline"])
    names = [p["name"].lower() for p in json.loads(listed.stdout)]
    assert len([n for n in names if n.startswith("opencv")]) <= 1, names

    # Offline: the package index refused too; a new env key, built from the uv cache alone.
    fakegh.proxy(allow=False)
    tunnels, escapes = len(fakegh.proxy()["allowed"]), len(fakegh.escapes())
    other_python = e2e.root / "bin" / f"python-real-{eng.n}"
    other_python.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.realpath(e2e.env_python()), other_python)
    eng.restart(env={**no_drivers, "MONOROBOT_PYTHON": str(other_python)})
    assert eng.apps()["wave-hello"]["env"]["state"] == "stale"
    rebuilt = eng.wait_job(eng.start_job("POST", "/v0/apps/wave-hello/env")["id"], states=FINISHED, timeout=600)
    assert rebuilt["state"] == "done", rebuilt
    assert len(fakegh.proxy()["allowed"]) == tunnels and len(fakegh.escapes()) == escapes

