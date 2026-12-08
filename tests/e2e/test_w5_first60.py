"""Robot drivers, the starter pick, and clips with their refusals, against a real serve.

Every serve runs with ``MONOROBOT_SIM_ONLY=1``, a synthetic camera, the fake uv and the fake encoder,
so nothing is downloaded and no serial port or camera is ever opened.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.harness import CLIPS_DIR_OPTION, FINISHED, Engine, Harness, Response

FOLLOWER = "sim_so101_follower"
LEADER = "sim_so101_leader"
FAMILY = "hf_so101"                      # the SO-101's driver: lerobot
DRIVER_KEYS = ["family", "state", "size_hint", "built_at", "job_id"]
DRIVER_JOB_TIMEOUT_S = 120.0
CLIP_SECONDS = 5
CLIP_AFTER_S = 6.0                       # the run's camera has filled more than CLIP_SECONDS of pictures by then
JPEG_MAGIC = b"\xff\xd8\xff"
NOTICE = "OpenH264 Video Codec provided by Cisco Systems, Inc."
_CONSTRAINT_RE = re.compile(r"^-r\s+\S*constraints-(?P<extra>[a-z0-9_]+)\.txt$")
_ENGINE_LINE_RE = re.compile(r"^(?:monorobot|-e\s+\S+?)\[(?P<extras>[^\]]*)\]")


@pytest.fixture(autouse=True)
def _warm(e2e: Harness) -> None:
    """Python's byte-code caches for the simulated arm's driver, so a first run times like any other."""
    e2e.warm_sim()


def _refused(answer: Response, status: int, code: str) -> dict[str, Any]:
    assert (answer.status, answer.error.get("code")) == (status, code), answer
    return answer.error


def _add_sim(eng: Engine, type_slug: str) -> str:
    answer = eng.post("/v0/robots", {"via": "sim", "type": type_slug})
    assert answer.status == 200, answer
    return str(answer.body["robot"]["id"])


def _robot(eng: Engine, robot_id: str) -> dict[str, Any]:
    answer = eng.get(f"/v0/robots/{robot_id}")
    assert answer.status == 200, answer
    return dict(answer.body)


def _drivers(eng: Engine) -> dict[str, dict[str, Any]]:
    answer = eng.get("/v0/drivers")
    assert answer.status == 200, answer
    drivers = answer.body["drivers"]
    assert all(list(d) == DRIVER_KEYS for d in drivers), drivers
    return {d["family"]: d for d in drivers}


def _install(eng: Engine, *names: str) -> None:
    for name in names:
        job = eng.install(f"convex-robotics/{name}")
        assert job["state"] == "done", job


def _running(eng: Engine, run_id: str) -> dict[str, Any]:
    run = eng.wait_run(run_id, states={"running"}, timeout=45.0)
    assert run["state"] == "running", (run, eng.run_log(run_id))
    return run


def _stop(eng: Engine, run_id: str) -> dict[str, Any]:
    answer = eng.post(f"/v0/runs/{run_id}/stop", {"source": "esc"})
    assert answer.status == 200, answer
    run = eng.wait_run(run_id, timeout=30.0)
    assert run["state"] == "stopped", (run, eng.run_log(run_id))
    return run


def _no_driver_setup(eng: Engine, *robot_ids: str) -> None:
    """A simulated arm is never ``needs_setup`` for a driver: its own driver installs nothing."""
    for robot_id in robot_ids:
        robot = _robot(eng, robot_id)["robot"]
        assert (robot["state"], robot["setup"]) == ("ready", None), robot


def _engine_extras(requirements: str) -> set[str]:
    """The monorobot extras an environment's requirements file installs.

    From a wheel or the package index the file names ``monorobot[<extras>]``. From a checkout (the
    harness's engine, ``MONOROBOT_ENGINE_SOURCE``) monorobot is installed on its own, with no
    dependencies, and the file holds each extra's constraint file instead
    (``-r .../constraints-<extra>.txt``), which pins exactly what that extra installs.
    """
    extras: set[str] = set()
    for raw in requirements.splitlines():
        line = raw.strip()
        if found := _ENGINE_LINE_RE.match(line):
            extras |= {extra.strip() for extra in found.group("extras").split(",") if extra.strip()}
        elif found := _CONSTRAINT_RE.match(line):
            extras.add(found.group("extra"))
    return extras - {"base"}


def _env_of(argv: list[str]) -> Path | None:
    """The env a uv command's ``--python <env>/bin/python`` names."""
    if "--python" not in argv:
        return None
    return Path(argv[argv.index("--python") + 1]).parent.parent


def _driver_events(stream, family: str) -> list[dict[str, Any]]:
    return [m["data"]["driver"] for m in list(stream.messages)
            if m.get("topic") == "drivers" and m["data"]["driver"]["family"] == family]


def _fake_uv_only(e2e: Harness) -> None:
    if e2e.options.real_uv:
        pytest.skip("the driver stages run with the fake uv (the real uv would download the robot driver)")


@pytest.mark.requires("drivers", "catalog", "sim")
def test_the_so101_driver_is_prepared_once_in_its_own_environment_and_the_sheet_follows(engine, e2e: Harness) -> None:
    _fake_uv_only(e2e)
    eng = engine(signed_in="e2e-maker", env={"FAKE_UV_DELAY_S": "2"})   # a build long enough to ask twice
    stream = eng.events(["drivers", "jobs"])

    # Every family whose driver installs something, and nothing else: not the simulated pair, not the AL5D.
    types = eng.get("/v0/robot-types").body["types"]
    with_driver = list(dict.fromkeys(t["family"] for t in types if t["extra"]))
    without = {t["family"] for t in types if not t["extra"]}
    assert {"sim_so101", "lynxmotion_al5d"} <= without
    drivers = _drivers(eng)
    assert list(drivers) == with_driver and not set(drivers) & without, drivers
    so101 = drivers[FAMILY]
    assert (so101["state"], so101["built_at"], so101["job_id"]) == ("missing", None, None), so101
    assert isinstance(so101["size_hint"], int) and so101["size_hint"] > 0, so101

    sheet = eng.preview("convex-robotics/teleop")
    assert sheet["driver"] == {"family": FAMILY, "state": "missing", "size_hint": so101["size_hint"]}, sheet
    follower, leader = _add_sim(eng, FOLLOWER), _add_sim(eng, LEADER)
    _no_driver_setup(eng, follower, leader)

    job = eng.start_job("POST", f"/v0/drivers/{FAMILY}/prepare", {})
    assert (job["kind"], job["target"], job["steps"]) == ("driver", FAMILY, ["python"]), job
    error = _refused(eng.post(f"/v0/drivers/{FAMILY}/prepare", {}), 409, "busy")
    assert error["info"]["job_id"] == job["id"], error
    building = _drivers(eng)[FAMILY]
    assert (building["state"], building["job_id"]) == ("building", job["id"]), building
    done = eng.wait_job(job["id"], states=FINISHED, timeout=DRIVER_JOB_TIMEOUT_S)
    assert done["state"] == "done", done
    assert done["result"]["family"] == FAMILY and re.fullmatch(r"[0-9a-f]{12}", done["result"]["env_key"]), done
    key = done["result"]["env_key"]
    ready = stream.wait("drivers", lambda m: m["data"]["driver"]["family"] == FAMILY
                        and m["data"]["driver"]["state"] == "ready" and m["data"]["driver"]["job_id"] is None,
                        timeout=10.0)
    assert ready["data"]["event"] == "changed" and isinstance(ready["data"]["driver"]["built_at"], int), ready
    states = [d["state"] for d in _driver_events(stream, FAMILY)]
    assert states[0] == "building" and set(states) == {"building", "ready"}, states
    assert _drivers(eng)[FAMILY] == ready["data"]["driver"]

    # Built once, in envs/.drivers/hf_so101/<key>/: one requirements install, with the SO-101 extra.
    folder = eng.home / "envs" / ".drivers" / FAMILY
    env = folder / key
    installs = [c["argv"] for c in eng.fake_uv_calls()
                if c["argv"][:2] == ["pip", "install"] and _env_of(c["argv"]) == env]
    with_requirements = [argv for argv in installs if "-r" in argv]
    assert len(with_requirements) == 1, installs
    assert Path(with_requirements[0][with_requirements[0].index("-r") + 1]) == env / ".requirements.txt"
    assert FAMILY in _engine_extras((env / ".requirements.txt").read_text(encoding="utf-8"))
    stamp = json.loads((env / ".monorobot-env.json").read_text(encoding="utf-8"))
    assert (stamp["app"], stamp["extras"]) == ("", [FAMILY]), stamp
    assert json.loads((folder / "active.json").read_text(encoding="utf-8"))["active"] == key
    pip_envs = {_env_of(c["argv"]) for c in eng.fake_uv_calls() if c["argv"][:1] == ["pip"]}
    assert pip_envs == {env}, pip_envs                     # nothing else was built: no app, no second env

    assert eng.preview("convex-robotics/teleop")["driver"]["state"] == "ready"
    _no_driver_setup(eng, follower, leader)

    # Ready: prepare answers the driver, with no job. A family this engine doesn't know, or whose
    # driver installs nothing, is not found.
    answer = eng.post(f"/v0/drivers/{FAMILY}/prepare", {})
    assert answer.status == 200 and answer.body == {"driver": _drivers(eng)[FAMILY]}, answer
    assert [j["id"] for j in eng.get("/v0/jobs").body["jobs"] if j["kind"] == "driver"] == [job["id"]]
    _refused(eng.post("/v0/drivers/nope/prepare", {}), 404, "not_found")
    _refused(eng.post("/v0/drivers/sim_so101/prepare", {}), 404, "not_found")


@pytest.mark.requires("drivers")
def test_a_driver_that_cant_be_downloaded_fails_offline(engine, e2e: Harness) -> None:
    _fake_uv_only(e2e)
    eng = engine(env={"FAKE_UV_FAIL": "network"})
    stream = eng.events(["drivers"])
    job = eng.start_job("POST", f"/v0/drivers/{FAMILY}/prepare", {})
    failed = eng.wait_job(job["id"], states=FINISHED, timeout=DRIVER_JOB_TIMEOUT_S)
    assert (failed["state"], failed["error"]["code"]) == ("failed", "offline"), failed
    driver = _drivers(eng)[FAMILY]
    assert (driver["state"], driver["built_at"], driver["job_id"]) == ("failed", None, None), driver
    stream.wait("drivers", lambda m: m["data"]["driver"] == driver, timeout=10.0)
    folder = eng.home / "envs" / ".drivers" / FAMILY
    assert not (folder / "active.json").exists()
    assert not list(folder.glob("*/.monorobot-env.json")), "a failed build left an environment behind"


@pytest.mark.requires("catalog")
def test_wave_hello_is_the_one_starter_pick_and_only_a_known_pick_shows(engine, fakegh) -> None:
    eng = engine(signed_in="e2e-maker")
    answer = eng.get("/v0/catalog")
    assert answer.status == 200, answer
    picks = {app["id"]: app["pick"] for app in answer.body["apps"]}
    assert picks.pop("convex-robotics/wave-hello") == "starter"
    assert picks and set(picks.values()) == {None}, picks
    assert eng.get("/v0/catalog/convex-robotics/wave-hello").body["app"]["pick"] == "starter"

    # A pick this engine doesn't know shows as none. The new description proves the catalog was read again.
    fakegh.control("catalog-patch", {"key": "convex-robotics/sway", "set": {"pick": "gold",
                                                                             "description": "Sways in gold."}})
    sway = _catalog_app(eng, "convex-robotics/sway", refresh=True)
    assert (sway["description"], sway["pick"]) == ("Sways in gold.", None), sway
    assert eng.get("/v0/catalog/convex-robotics/sway").body["app"]["pick"] is None

    # The field is read as the catalog writes it: a maintainer's starter pick on Sway shows.
    fakegh.control("catalog-patch", {"key": "convex-robotics/sway", "set": {"pick": "starter"}})
    assert _catalog_app(eng, "convex-robotics/sway", refresh=True)["pick"] == "starter"
    fakegh.control("catalog-patch", {"key": "convex-robotics/sway", "set": {"pick": None}})
    assert _catalog_app(eng, "convex-robotics/sway", refresh=True)["pick"] is None


def _catalog_app(eng: Engine, key: str, *, refresh: bool = False) -> dict[str, Any]:
    answer = eng.get("/v0/catalog" + ("?refresh=1" if refresh else ""))
    assert answer.status == 200, answer
    assert answer.body["source"] == "network", answer.body["source"]
    return next(app for app in answer.body["apps"] if app["id"] == key)


@pytest.mark.requires("clips", "runs", "cameras", "sim")
def test_a_clip_of_the_last_seconds_is_saved_served_marked_posted_and_deleted(engine, e2e: Harness) -> None:
    eng = engine(signed_in="e2e-maker", env={"MONOROBOT_FAKE_CAMERAS": "1"})
    _install(eng, "wave-when-seen")
    follower = _add_sim(eng, FOLLOWER)
    answer = eng.patch(f"/v0/robots/{follower}", {"cameras": [{"name": "wrist", "index": 0, "unique_id": None}]})
    assert answer.status == 200, answer
    stream = eng.events(["clips"])
    run = eng.start_run("wave-when-seen", follower)
    assert run["cameras"] == [{"name": "wrist", "index": 0, "role": "front"}], run
    running = _running(eng, run["id"])
    time.sleep(max(0.0, running["running_at"] / 1000 + CLIP_AFTER_S - time.time()))

    answer = eng.post(f"/v0/runs/{run['id']}/clip", {"seconds": CLIP_SECONDS, "camera": None})
    assert answer.status == 202, answer
    job = answer.body["job"]
    assert (job["kind"], job["target"], job["steps"]) == ("clip", run["id"], ["collect", "encode"]), job
    done = eng.wait_job(job["id"], states=FINISHED, timeout=60.0)
    assert done["state"] == "done", done
    clip = done["result"]["clip"]
    assert re.fullmatch(r"c_[A-Za-z0-9_-]{12}", clip["id"]), clip
    assert {k: clip[k] for k in ("app", "key", "version", "robot_id", "robot_type", "camera", "posted")} == {
        "app": "wave-when-seen", "key": "convex-robotics/wave-when-seen", "version": "0.1.0",
        "robot_id": follower, "robot_type": FOLLOWER, "camera": "wrist", "posted": None}, clip
    assert (clip["run_id"], clip["kind"], clip["speed"]) == (run["id"], "last", 1), clip
    assert 3000 <= clip["duration_ms"] <= CLIP_SECONDS * 1000 + 100, clip
    assert (clip["width"], clip["height"]) == (640, 480) and clip["size_bytes"] > 0, clip
    added = stream.wait("clips", lambda m: m["data"]["event"] == "added", timeout=10.0)
    assert added["data"]["clip"] == clip, added

    listed = eng.get("/v0/clips")
    assert listed.status == 200 and listed.body["clips"][0] == clip, listed
    assert eng.get(f"/v0/clips/{clip['id']}").body == {"clip": clip}

    # The video's first 100 bytes, as the shell's media scheme asks; the poster is a JPEG.
    video = eng.request("GET", f"/v0/clips/{clip['id']}/video.mp4", headers={"Range": "bytes=0-99"})
    assert video.status == 206 and isinstance(video.body, bytes) and len(video.body) == 100, video.status
    assert video.body[4:8] == b"ftyp" and video.headers["content-type"] == "video/mp4"
    assert video.headers["content-range"] == f"bytes 0-99/{clip['size_bytes']}"
    poster = eng.request("GET", f"/v0/clips/{clip['id']}/poster.jpg")
    assert poster.status == 200 and isinstance(poster.body, bytes) and poster.body.startswith(JPEG_MAGIC)

    # The video is in this serve's clips folder and nowhere else under the temp root. The run is recorded too:
    # its recording is under ~/.monorobot/recordings, never in the clips folder, and isn't a clip.
    folder = eng.clips_dir if e2e.serve_has_option(CLIPS_DIR_OPTION) else eng.home / "clips"
    recordings = eng.home / "recordings"
    (saved,) = sorted(p for p in e2e.root.rglob("*.mp4") if recordings not in p.parents)
    assert saved.parent == folder and saved.name.startswith("Wave when seen "), saved
    if "recordings" in eng.get("/v0/health").body["capabilities"]:
        listed_runs = [r["run_id"] for r in eng.get("/v0/recordings").body["recordings"]]
        assert run["id"] in listed_runs, listed_runs
        assert (recordings / run["id"] / "init.mp4").is_file()
        assert not any(folder in p.parents for p in recordings.rglob("*"))
    data = saved.read_bytes()
    assert (len(data), hashlib.sha256(data).hexdigest()) == (clip["size_bytes"], clip["sha256"])

    posted = {"server_clip_id": "clp_e2e", "at": 1}
    answer = eng.patch(f"/v0/clips/{clip['id']}", {"posted": posted})
    assert answer.status == 200 and answer.body["clip"] == {**clip, "posted": posted}, answer
    assert eng.get(f"/v0/clips/{clip['id']}").body["clip"]["posted"] == posted
    stream.wait("clips", lambda m: m["data"]["event"] == "changed" and m["data"]["clip"]["posted"] == posted)
    answer = eng.patch(f"/v0/clips/{clip['id']}", {"posted": None})
    assert answer.status == 200 and answer.body["clip"] == clip, answer
    assert _robot(eng, follower)["history"]["clips"] == 1

    poster_file = eng.home / "clips" / "posters" / f"{clip['id']}.jpg"
    assert poster_file.is_file()
    answer = eng.delete(f"/v0/clips/{clip['id']}", {})
    assert answer.status == 200 and answer.body == {"removed": clip["id"]}, answer
    removed = stream.wait("clips", lambda m: m["data"]["event"] == "removed", timeout=10.0)
    assert removed["data"]["clip"]["id"] == clip["id"]
    assert not saved.exists() and not poster_file.exists()
    index = json.loads((eng.home / "clips" / "index.json").read_text(encoding="utf-8"))
    assert [entry["id"] for entry in index["clips"]] == []
    _refused(eng.get(f"/v0/clips/{clip['id']}"), 404, "not_found")
    assert eng.get("/v0/clips").body == {"clips": []}
    assert _robot(eng, follower)["history"]["clips"] == 0

    _stop(eng, run["id"])
    _refused(eng.post(f"/v0/runs/{run['id']}/clip", {"seconds": CLIP_SECONDS}), 409, "run_not_active")


@pytest.mark.requires("clips", "runs", "sim")
def test_a_clip_is_refused_without_a_camera_after_the_run_or_for_a_length_out_of_range(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    _install(eng, "sway")
    follower = _add_sim(eng, FOLLOWER)
    run = eng.start_run("sway", follower)
    _running(eng, run["id"])

    _refused(eng.post(f"/v0/runs/{run['id']}/clip", {"seconds": 10, "camera": None}), 409, "no_camera")
    for seconds in (4, 31):
        _refused(eng.post(f"/v0/runs/{run['id']}/clip", {"seconds": seconds, "camera": None}), 400, "bad_request")
    _refused(eng.post("/v0/runs/r_000000000000/clip", {}), 404, "not_found")
    _stop(eng, run["id"])
    _refused(eng.post(f"/v0/runs/{run['id']}/clip", {"seconds": 10, "camera": None}), 409, "run_not_active")
    assert [j for j in eng.get("/v0/jobs").body["jobs"] if j["kind"] == "clip"] == []
    assert eng.get("/v0/clips").body == {"clips": []}


@pytest.mark.requires("video", "clips", "runs", "cameras", "sim")
def test_the_video_codecs_switch_takes_clips_away_and_back(engine) -> None:
    """With the codec off, health leaves ``clips`` out, a ``video`` event says so, and a clip is refused with
    ``reason`` ``off``. The codec here is the fake encoder: nothing is downloaded."""
    eng = engine(signed_in="e2e-maker", env={"MONOROBOT_FAKE_CAMERAS": "1"})
    video = eng.get("/v0/video")
    assert video.status == 200 and video.body == {"record_runs": True, "codec": {
        "name": "OpenH264", "version": "fake", "state": "ready", "notice": NOTICE}}, video
    _install(eng, "wave-when-seen")
    follower = _add_sim(eng, FOLLOWER)
    answer = eng.patch(f"/v0/robots/{follower}", {"cameras": [{"name": "wrist", "index": 0, "unique_id": None}]})
    assert answer.status == 200, answer
    stream = eng.events(["video"])
    run = eng.start_run("wave-when-seen", follower)
    _running(eng, run["id"])

    off = eng.patch("/v0/video", {"codec_enabled": False})
    assert off.status == 200 and off.body["codec"]["state"] == "off", off
    changed = stream.wait("video", lambda m: m["data"]["video"]["codec"]["state"] == "off", timeout=10.0)
    assert changed["data"] == {"event": "changed", "video": off.body}
    assert "clips" not in eng.get("/v0/health").body["capabilities"]
    refused = eng.post(f"/v0/runs/{run['id']}/clip", {"seconds": CLIP_SECONDS, "camera": None})
    assert (refused.status, refused.error.get("code"), refused.error.get("info")) == (
        503, "clips_unavailable", {"reason": "off"}), refused
    _refused(eng.post("/v0/video/codec", {}), 503, "clips_unavailable")

    on = eng.patch("/v0/video", {"codec_enabled": True})
    assert on.status == 200 and on.body["codec"]["state"] == "ready", on
    assert "clips" in eng.get("/v0/health").body["capabilities"]
    _stop(eng, run["id"])
