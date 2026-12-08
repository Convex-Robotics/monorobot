"""Installs that must fail, a name clash, a changed package, cancel and resume, offline, update,
rollback, a running app, an app from a file, and uninstall, against a real serve."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from monorobot.packaging.install import app_running
from tests.e2e.harness import FINISHED, Engine, FakeGHProcess, Harness, now_ms

WAVE = "convex-robotics/wave-hello"
# Slow enough that a cancel lands mid-download (the engine reports progress once per 1 MB read),
# fast enough that the test takes seconds.
THROTTLE_BYTES_PER_S = 512 * 1024
RESUME_RE = re.compile(r"^bytes=([1-9][0-9]*)-$")


@pytest.fixture(autouse=True)
def _fresh_store(fakegh: FakeGHProcess) -> None:
    fakegh.reset()


def _left_behind(eng: Engine, name: str) -> list[str]:
    """What an install that ended without installing must not leave: the app, a half install, an env."""
    apps = eng.home / "apps"
    found: list[str] = []
    if apps.is_dir():
        found = [p.name for p in apps.iterdir() if p.name == name or p.name.startswith(f".{name}.")]
    if (eng.home / "envs" / name).exists():
        found.append(f"envs/{name}")
    return found


def _failed_install(eng: Engine, ref: str) -> dict[str, Any]:
    """Install ``ref`` with the sheet accepted, as the window does; the error (refused at once, or the job's)."""
    sheet = eng.preview(ref)
    answer = eng.post("/v0/apps/install", {"ref": ref, "accepted": sheet["digest"]})
    if answer.status != 202:
        return {"status": answer.status, "step": None, **answer.error}
    job = eng.wait_job(answer.body["job"]["id"], states=FINISHED)
    assert job["state"] == "failed", job
    return {"status": None, "step": job["step"], **job["error"]}


def _updated_wave_hello(eng: Engine, fakegh: FakeGHProcess) -> None:
    assert eng.install(WAVE, version="0.1.0")["state"] == "done"
    fakegh.control("publish", {"key": WAVE, "version": "0.2.0"})
    assert eng.get("/v0/apps/updates?refresh=1").status == 200
    job = eng.start_job("POST", "/v0/apps/wave-hello/update", {"accepted": eng.preview(WAVE)["digest"]})
    assert eng.wait_job(job["id"], states=FINISHED)["state"] == "done"
    assert (eng.home / "apps" / "wave-hello.backup").is_dir()


@pytest.mark.requires("install")
@pytest.mark.parametrize(("app", "code"), [
    ("unsigned", "not_signed"),
    ("signer-changed", "signer_changed"),
    ("tampered", "damaged_download"),
    ("needs-newer", "needs_update"),
])
def test_an_install_that_must_fail_fails_and_leaves_nothing(engine, app: str, code: str) -> None:
    eng = engine(signed_in="e2e-maker")
    error = _failed_install(eng, f"convex-robotics/{app}")
    assert error["code"] == code, error
    if code == "needs_update":                       # refused before the job, or at its first step
        assert error["status"] == 409 or error["step"] == "resolve", error
    assert _left_behind(eng, app) == []
    assert app not in eng.apps()


@pytest.mark.requires("install")
def test_another_makers_app_of_the_same_name_is_a_clash_until_replace(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    assert eng.install(WAVE)["state"] == "done"
    other = "other-maker/wave-hello"
    sheet = eng.preview(other)
    assert sheet["installed"] == {"name": "wave-hello", "version": "0.1.0", "same_app": False}

    clash = eng.post("/v0/apps/install", {"ref": other, "accepted": sheet["digest"]})
    assert clash.status == 409 and clash.error["code"] == "name_clash", clash
    assert clash.error["info"] == {"name": "wave-hello", "installed_owner": "convex-robotics",
                                   "incoming_owner": "other-maker"}
    assert eng.apps()["wave-hello"]["key"] == WAVE

    replaced = eng.install(other, replace=True)
    assert replaced["state"] == "done" and replaced["result"]["key"] == other, replaced
    app = eng.apps()["wave-hello"]
    assert app["key"] == other and app["origin"]["owner"] == "other-maker"


@pytest.mark.requires("install")
def test_a_package_that_asks_for_more_than_its_listing_asks_again(engine, fakegh: FakeGHProcess) -> None:
    eng = engine(signed_in="e2e-maker")
    listed = eng.preview("convex-robotics/perm-drift")
    assert listed["permissions"]["network"] is False
    since = now_ms()
    waiting = eng.install("convex-robotics/perm-drift")
    assert waiting["state"] == "needs_confirmation" and waiting["step"] == "verify", waiting
    confirmation = waiting["confirmation"]
    assert (confirmation["kind"], confirmation["reasons"]) == ("install_sheet", ["permissions_changed"])
    assert confirmation["sheet"]["permissions"]["network"] is True
    assert confirmation["sheet"]["digest"] != listed["digest"]
    assert [c for c in fakegh.calls(since) if c["area"] == "cdn"], "it asks after the download, not before"
    assert not (eng.home / "apps" / "perm-drift").exists()

    eng.confirm(waiting["id"])
    done = eng.wait_job(waiting["id"], states=FINISHED)
    assert done["state"] == "done", done
    assert eng.apps()["perm-drift"]["permissions"]["network"] is True


@pytest.mark.requires("install")
def test_a_cancelled_download_leaves_nothing_and_the_next_install_resumes_it(engine, fakegh: FakeGHProcess) -> None:
    eng = engine(signed_in="e2e-maker")
    size = eng.preview("convex-robotics/bulky")["size"]
    fakegh.control("throttle", {"bytes_per_s": THROTTLE_BYTES_PER_S})
    job = eng.install("convex-robotics/bulky", wait=False)
    eng.wait_job(job["id"], states={"running", *FINISHED}, timeout=60,
                 where=lambda j: j["state"] != "running" or (j["step"] == "download" and j["progress"]["done"] > 0))
    cancel = eng.post(f"/v0/jobs/{job['id']}/cancel", {})
    assert cancel.status == 200, cancel
    ended = eng.wait_job(job["id"], states=FINISHED)
    assert ended["state"] == "cancelled", ended
    assert ended["progress"]["done"] < size
    assert _left_behind(eng, "bulky") == []

    fakegh.control("throttle", {"bytes_per_s": 0})
    since = now_ms()
    done = eng.install("convex-robotics/bulky")
    assert done["state"] == "done", done
    ranges = [c["range"] for c in fakegh.calls(since) if c["area"] == "cdn" and c["range"]]
    resumed = [int(m.group(1)) for r in ranges if (m := RESUME_RE.match(r))]
    assert resumed and 0 < resumed[0] < size, ranges


@pytest.mark.requires("install")
def test_offline_an_install_fails_as_offline(engine, fakegh: FakeGHProcess) -> None:
    eng = engine(signed_in="e2e-maker")
    sheet = eng.preview(WAVE)                         # the catalog is read while online
    fakegh.control("offline", {"on": True})
    try:
        answer = eng.post("/v0/apps/install", {"ref": WAVE, "accepted": sheet["digest"]})
        if answer.status == 202:
            ended = eng.wait_job(answer.body["job"]["id"], states=FINISHED)
            assert ended["state"] == "failed" and ended["error"]["code"] == "offline", ended
        else:
            assert answer.status == 503 and answer.error["code"] == "offline", answer
    finally:
        fakegh.control("offline", {"on": False})
    assert _left_behind(eng, "wave-hello") == []


@pytest.mark.requires("install")
def test_update_keeps_one_backup_and_rollback_goes_both_ways(engine, fakegh: FakeGHProcess) -> None:
    eng = engine(signed_in="e2e-maker")
    assert eng.install(WAVE, version="0.1.0")["state"] == "done"
    assert eng.get("/v0/apps/updates?refresh=1").body["updates"] == []

    fakegh.control("publish", {"key": WAVE, "version": "0.2.0"})
    found = eng.get("/v0/apps/updates?refresh=1").body["updates"]
    assert [(u["name"], u["key"], u["installed"], u["latest"]["version"]) for u in found] == [
        ("wave-hello", WAVE, "0.1.0", "0.2.0")]
    assert found[0]["notes"] == "Waves both ways." and found[0]["needs_engine"] is False

    first_env = eng.apps()["wave-hello"]["env"]["key"]
    job = eng.start_job("POST", "/v0/apps/wave-hello/update", {"accepted": eng.preview(WAVE)["digest"]})
    assert (job["kind"], job["target"]) == ("update", "wave-hello")
    done = eng.wait_job(job["id"], states=FINISHED)
    assert done["state"] == "done" and done["result"]["version"] == "0.2.0", done
    app = eng.apps()["wave-hello"]
    assert (app["version"], app["backup_version"], app["whats_new"]) == ("0.2.0", "0.1.0", "Waves both ways.")
    assert app["env"]["state"] == "ready" and app["env"]["key"] != first_env
    assert sorted(p.name for p in (eng.home / "apps").iterdir() if p.name.endswith(".backup")) == [
        "wave-hello.backup"]

    again = eng.post("/v0/apps/wave-hello/update", {"accepted": None})
    assert again.status == 409 and again.error["code"] == "up_to_date", again

    for version, backup in (("0.1.0", "0.2.0"), ("0.2.0", "0.1.0")):
        job = eng.start_job("POST", "/v0/apps/wave-hello/rollback", {})
        assert (job["kind"], job["steps"]) == ("rollback", ["swap", "python"])
        done = eng.wait_job(job["id"], states=FINISHED)
        assert done["state"] == "done", done
        assert done["result"] == {"name": "wave-hello", "key": WAVE, "version": version}
        app = eng.apps()["wave-hello"]
        assert (app["version"], app["backup_version"], app["env"]["state"]) == (version, backup, "ready")
    assert eng.apps()["wave-hello"]["env"]["key"] != first_env


@pytest.mark.requires("install")
def test_a_running_app_is_not_updated_rolled_back_or_uninstalled(engine, fakegh: FakeGHProcess) -> None:
    eng = engine(signed_in="e2e-maker")
    assert eng.install(WAVE, version="0.1.0")["state"] == "done"
    fakegh.control("publish", {"key": WAVE, "version": "0.2.0"})
    with app_running("wave-hello", apps_root=eng.home / "apps"):     # what `monorobot start` holds
        assert eng.apps()["wave-hello"]["running"] is True
        assert eng.get("/v0/apps/updates?refresh=1").body["updates"][0]["running"] is True
        update = eng.post("/v0/apps/wave-hello/update", {"accepted": None})
        assert update.status == 409 and update.error["code"] == "app_running", update
        assert update.error["info"] == {"name": "wave-hello"}
    job = eng.start_job("POST", "/v0/apps/wave-hello/update", {"accepted": None})
    assert eng.wait_job(job["id"], states=FINISHED)["state"] == "done"

    with app_running("wave-hello", apps_root=eng.home / "apps"):
        for answer in (eng.post("/v0/apps/wave-hello/rollback", {}), eng.delete("/v0/apps/wave-hello", {}),
                       eng.post("/v0/apps/wave-hello/update", {"accepted": None})):
            assert answer.status == 409 and answer.error["code"] == "app_running", answer
            assert answer.error["info"] == {"name": "wave-hello"}
    app = eng.apps()["wave-hello"]
    assert (app["running"], app["version"], app["backup_version"]) == (False, "0.2.0", "0.1.0")


@pytest.mark.requires("install")
def test_an_app_installed_from_a_file_is_not_updated_by_the_store(engine, e2e: Harness, tmp_path: Path) -> None:
    eng = engine(signed_in="e2e-maker")
    released = Path(e2e.store.state) / "repos" / "convex-robotics" / "wave-hello" / "releases" / "v0.1.0" / "assets"
    package = tmp_path / "wave-hello-0.1.0.mrbot"
    shutil.copyfile(released / package.name, package)

    installed = eng.cli("install", str(package))
    assert installed.returncode == 0, installed.stdout + installed.stderr
    app = eng.apps()["wave-hello"]
    assert (app["origin"]["source"], app["origin"]["via"], app["key"]) == ("file", "cli", None)
    update = eng.post("/v0/apps/wave-hello/update", {"accepted": None})
    assert update.status == 409 and update.error["code"] == "not_from_store", update


@pytest.mark.requires("install")
def test_uninstall_removes_the_app_its_backup_and_env_and_keeps_its_data(engine, fakegh: FakeGHProcess) -> None:
    eng = engine(signed_in="e2e-maker")
    _updated_wave_hello(eng, fakegh)
    data = eng.home / "data" / "wave-hello"
    data.mkdir(parents=True)
    (data / "kept.txt").write_text("the app's own data\n")
    assert eng.apps()["wave-hello"]["data_dir"] == str(data)

    job = eng.start_job("DELETE", "/v0/apps/wave-hello", {})
    assert (job["kind"], job["target"], job["steps"]) == ("uninstall", "wave-hello", ["remove"])
    done = eng.wait_job(job["id"], states=FINISHED)
    assert done["state"] == "done", done
    assert done["result"] == {"name": "wave-hello", "key": WAVE, "version": "0.2.0", "data_kept": True}
    assert "wave-hello" not in eng.apps()
    assert not (eng.home / "apps" / "wave-hello").exists()
    assert not (eng.home / "apps" / "wave-hello.backup").exists()
    assert not (eng.home / "envs" / "wave-hello").exists()
    assert (data / "kept.txt").read_text() == "the app's own data\n"
    gone = eng.delete("/v0/apps/wave-hello", {})
    assert gone.status == 404 and gone.error["code"] == "not_installed", gone
