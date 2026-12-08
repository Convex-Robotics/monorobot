"""The store with no GitHub account, against a real serve.

Serve is signed out throughout, sim-only, and reaches nothing but fakegh: no call carries a token. The store's
catalog and Wave hello are public; Teleop stays a private listing.
"""

from __future__ import annotations

import json
import stat
from typing import Any

import pytest

from tests.e2e.harness import FINISHED, Engine, FakeGHProcess, Harness, note, now_ms

WAVE = "convex-robotics/wave-hello"
TELEOP = "convex-robotics/teleop"
SIGNER = "e2e-maker"                  # who signs every convex-robotics fixture
FOLLOWER = "sim_so101_follower"
APP_PRIVATE = "This app is private. Only people its maker invited on GitHub can install it."
KEY_LOOKUPS = (f"/web/{SIGNER}.keys", f"/api/users/{SIGNER}/ssh_signing_keys")


@pytest.fixture(autouse=True)
def _after_s0(fakegh: FakeGHProcess) -> None:
    """Wave hello public and listed so, as on the real store."""
    fakegh.reset()
    made = fakegh.control("make-public", {"key": WAVE})["made_public"]
    assert made["versions"] == ["0.1.0"] and made["staged"] == ["0.2.0"], made


@pytest.fixture(autouse=True)
def _warm(e2e: Harness) -> None:
    """Python's byte-code caches for the simulated arm's driver, so the first run starts in time."""
    e2e.warm_sim()


def _done(eng: Engine, method: str, path: str, payload: Any = None) -> dict[str, Any]:
    job = eng.wait_job(eng.start_job(method, path, payload)["id"], states=FINISHED)
    assert job["state"] == "done", job
    return job


def _key_lookups(fakegh: FakeGHProcess, since: int) -> list[int]:
    return [c["status"] for c in fakegh.calls(since)
            if f"/{c['area']}{c['path']}".split("?", 1)[0] in KEY_LOOKUPS]


@pytest.mark.requires("catalog", "install", "runs", "sim")
def test_signed_out_a_public_app_installs_runs_updates_and_uninstalls_and_a_private_one_is_refused(
    engine, fakegh: FakeGHProcess,
) -> None:
    since = now_ms()
    eng = engine(signed_in=None)
    assert eng.get("/v0/account").body["signed_in"] is False

    answer = eng.get("/v0/catalog")
    assert answer.status == 200, answer
    assert (answer.body["access"], answer.body["private"]) == ("anonymous", False), answer.body
    apps = {app["id"]: app for app in answer.body["apps"]}
    assert apps[WAVE]["latest"]["private"] is False and apps[TELEOP]["latest"]["private"] is True

    # A private listing: the sheet says so, and the install is refused before any job or download.
    teleop = eng.preview(TELEOP)
    assert (teleop["listed"], teleop["private"]) == (True, True), teleop
    refused = eng.post("/v0/apps/install", {"ref": TELEOP, "accepted": teleop["digest"]})
    assert (refused.status, refused.error.get("code"), refused.error.get("message")) == (
        403, "app_private", APP_PRIVATE), refused
    assert [j for j in eng.get("/v0/jobs").body["jobs"] if j["target"] == TELEOP] == []
    downloads = [c for c in fakegh.calls(since) if "/teleop/releases/" in c["path"] or c["area"] == "cdn"]
    assert downloads == [], downloads

    # A public app: previewed, installed with the sheet accepted, its signer's keys kept for when GitHub is busy.
    sheet = eng.preview(WAVE)
    assert (sheet["version"], sheet["listed"], sheet["private"]) == ("0.1.0", True, False), sheet
    job = eng.install(WAVE)
    assert job["state"] == "done", job
    assert eng.apps()["wave-hello"]["env"]["state"] == "ready"
    copy = eng.home / "cache" / "signer-keys" / f"{SIGNER}.json"
    kept = json.loads(copy.read_text(encoding="utf-8"))
    assert kept["login"] == SIGNER and kept["keys"], kept
    assert stat.S_IMODE(copy.stat().st_mode) == 0o600
    assert _key_lookups(fakegh, since) == [200, 200]

    answer = eng.post("/v0/robots", {"via": "sim", "type": FOLLOWER})
    assert answer.status == 200, answer
    follower = answer.body["robot"]["id"]
    run = eng.start_run("wave-hello", follower)
    ended = eng.wait_run(run["id"])
    assert (ended["state"], ended["exit_code"], ended["after"]) == ("exited", 0, "resting"), (
        ended, eng.run_log(run["id"]))

    # The update, while GitHub limits every key lookup: GitHub is asked first, then the copy checks 0.2.0.
    fakegh.control("publish", {"key": WAVE, "version": "0.2.0"})
    answer = eng.get("/v0/apps/updates?refresh=1")
    assert answer.status == 200, answer
    assert [(u["name"], u["latest"]["version"]) for u in answer.body["updates"]] == [("wave-hello", "0.2.0")]
    busy = now_ms()
    for prefix in KEY_LOOKUPS:
        fakegh.control("ratelimit", {"prefix": prefix, "count": -1})
    try:
        job = _done(eng, "POST", "/v0/apps/wave-hello/update", {"accepted": eng.preview(WAVE)["digest"]})
    finally:
        for prefix in KEY_LOOKUPS:
            fakegh.control("ratelimit", {"prefix": prefix, "count": 0})
    assert job["result"]["version"] == "0.2.0", job
    assert _key_lookups(fakegh, busy) == [403], "GitHub is asked first; its rate limit stops at the keys page"
    assert eng.apps()["wave-hello"]["version"] == "0.2.0"

    # Uninstall keeps the data folder; the copy stays too (the keys are public).
    job = _done(eng, "DELETE", "/v0/apps/wave-hello", {})
    assert job["result"]["name"] == "wave-hello", job
    assert "wave-hello" not in eng.apps() and copy.is_file()

    calls = fakegh.calls(since)
    assert calls and all(c["auth"] is None for c in calls), [c for c in calls if c["auth"] is not None][:3]
    note(f"signed-out stage: {len(calls)} calls to fakegh, none with a token")
