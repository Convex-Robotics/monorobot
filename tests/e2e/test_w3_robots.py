"""End-to-end tests for robots, calibration, ports, cameras and the sim-only interlock.

Every serve here runs with ``MONOROBOT_SIM_ONLY=1``, so no test reaches a serial port, a networked robot or a camera.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import stat
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.harness import FINISHED, Engine, EventStream

FOLLOWER = "sim_so101_follower"
LEADER = "sim_so101_leader"
CAL_STEPS = ["connect", "middle", "range", "rest", "save"]
SO101_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SIM_ONLY = "sim only"
ROBOT_KEYS = [
    "id", "type", "name", "via", "port", "host", "net_port", "usb", "calibration", "cameras", "role_source",
    "detection", "added_at", "last_seen_at", "connected", "runnable", "state", "state_since", "kept", "run_id",
    "job_id", "setup", "hold_unknown", "at_rest", "devices",
]
CAMERA_KEYS = [
    "index", "name", "model_id", "unique_id", "vid", "pid", "kind", "view", "width", "height", "fps", "picture",
    "present", "usb_only", "in_use_by", "attached_to",
]
TYPES: dict[str, tuple[str, str, str, str, list[str], str, str]] = {
    "hf_so101_follower": ("SO-101 follower", "SO-101", "arm", "auto", ["usb"], "holds", "usb"),
    "hf_so101_leader": ("SO-101 leader", "SO-101", "arm", "auto", ["usb"], "released", "usb"),
    "sim_so101_follower": ("Simulated SO-101 follower", "SO-101", "arm", "by_hand", ["sim"], "holds", "sim"),
    "sim_so101_leader": ("Simulated SO-101 leader", "SO-101", "arm", "by_hand", ["sim"], "released", "sim"),
    "lynxmotion_al5d": ("AL5D arm", "AL5D", "arm", "by_hand", ["usb"], "stops", "usb"),
    "irobot_create2": ("Create 2", "Create 2", "base", "by_hand", ["usb"], "stops", "usb"),
    "i2rt_yam_pro_follower": ("YAM Pro", "YAM Pro", "arm", "no", [], "holds", "can"),
    "i2rt_yam_pro_leader": ("YAM Pro leader", "YAM Pro", "arm", "no", [], "released", "can"),
    "unitree_go2": ("Go2 EDU", "Go2", "dog", "by_hand", ["address"], "stops", "network"),
    "softbank_pepper": ("Pepper", "Pepper", "humanoid", "by_hand", ["address"], "stops", "network"),
}
GRIPPERS = {"hf_so101_follower", "sim_so101_follower", "lynxmotion_al5d", "i2rt_yam_pro_follower", "softbank_pepper"}
STANDS_IN_FOR = {FOLLOWER: "hf_so101_follower", LEADER: "hf_so101_leader"}
SEEDED_AT = 1_791_800_000_000
USB_SERIAL = "E2E0000001"
USB_ID = f"usb-{USB_SERIAL}"
NET_ID = "net-front-desk-local"


def _wait_for(probe: Callable[[], Any], *, timeout: float = 10.0, what: str = "the condition") -> Any:
    deadline = time.monotonic() + timeout
    while True:
        value = probe()
        if value:
            return value
        if time.monotonic() >= deadline:
            raise AssertionError(f"{what} did not happen within {timeout}s")
        time.sleep(0.05)


def _robot_event(stream: EventStream, event: str, robot_id: str,
                 where: Callable[[dict[str, Any]], bool] | None = None, timeout: float = 10.0) -> dict[str, Any]:
    def match(message: dict[str, Any]) -> bool:
        data = message["data"]
        return (data.get("event") == event and data["robot"]["id"] == robot_id
                and (where is None or where(data["robot"])))

    return dict(stream.wait("robots", match, timeout=timeout)["data"]["robot"])


def _job_events(stream: EventStream, job_id: str) -> list[dict[str, Any]]:
    return [m["data"] for m in list(stream.messages) if m.get("topic") == "jobs" and m["data"].get("id") == job_id]


def _steps(events: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for event in events:
        if event["step"] and (not seen or seen[-1] != event["step"]):
            seen.append(event["step"])
    return seen


def _add_sim(eng: Engine, type_slug: str, **body: Any) -> dict[str, Any]:
    answer = eng.post("/v0/robots", {"via": "sim", "type": type_slug, **body})
    assert answer.status == 200, answer
    assert answer.body["probe"] is None
    return dict(answer.body["robot"])


def _robot(eng: Engine, robot_id: str) -> dict[str, Any]:
    answer = eng.get(f"/v0/robots/{robot_id}")
    assert answer.status == 200, answer
    return dict(answer.body["robot"])


def _refused(answer: Any, status: int, code: str) -> dict[str, Any]:
    assert (answer.status, answer.error.get("code")) == (status, code), answer
    return answer.error


def _sim_only_refusal(answer: Any) -> None:
    error = _refused(answer, 409, "robot_not_runnable")
    assert error["detail"] == SIM_ONLY, error


def _stored(eng: Engine) -> dict[str, Any]:
    return json.loads((eng.home / "robots.json").read_text(encoding="utf-8"))


def _stored_ids(eng: Engine) -> list[str]:
    path = eng.home / "robots.json"
    return [r["id"] for r in _stored(eng)["robots"]] if path.exists() else []


def _sim_file(eng: Engine, robot_id: str) -> Path:
    return eng.home / "sim" / f"{robot_id}.json"


def _active_jobs(eng: Engine) -> list[dict[str, Any]]:
    answer = eng.get("/v0/jobs?active=1")
    assert answer.status == 200, answer
    return list(answer.body["jobs"])


def _waiting_on(eng: Engine, job_id: str, step: str) -> dict[str, Any]:
    job = eng.wait_job(job_id, where=lambda j: j["state"] in FINISHED
                       or (j.get("confirmation") or {}).get("step") == step)
    assert job["state"] == "needs_confirmation" and job["step"] == step, job
    return job


def _range_updates(stream: EventStream, job_id: str) -> list[dict[str, Any]]:
    return [
        e["confirmation"] for e in _job_events(stream, job_id)
        if e["state"] == "needs_confirmation" and (e.get("confirmation") or {}).get("step") == "range"
        and (e["confirmation"].get("live") or {}).get("joints")
    ]


def _widened(updates: list[dict[str, Any]]) -> bool:
    if len(updates) < 2:
        return False
    first = {j["name"]: j for j in updates[0]["live"]["joints"]}
    for later in updates[1:]:
        for joint in later["live"]["joints"]:
            before = first.get(joint["name"])
            if before is not None and joint["min"] < before["min"] and joint["max"] > before["max"]:
                return True
    return False


def _calibrate_to_the_end(eng: Engine, stream: EventStream, robot_id: str) -> dict[str, Any]:
    job = eng.start_job("POST", f"/v0/robots/{robot_id}/calibrate")
    assert (job["kind"], job["target"], job["steps"]) == ("calibrate", robot_id, CAL_STEPS), job

    middle = _waiting_on(eng, job["id"], "middle")
    assert middle["confirmation"] == {"id": "1", "kind": "calibrate_step", "step": "middle", "live": None}
    robot = _robot(eng, robot_id)
    assert (robot["state"], robot["job_id"]) == ("calibrating", job["id"]), robot
    eng.confirm(job["id"])

    _waiting_on(eng, job["id"], "range")

    def widened() -> list[dict[str, Any]] | None:
        updates = _range_updates(stream, job["id"])
        return updates if _widened(updates) else None

    updates = _wait_for(widened, what="two live range updates whose min and max change")
    assert {u["id"] for u in updates} == {"2"}, updates
    assert {u["kind"] for u in updates} == {"calibrate_step"}
    names = [j["name"] for j in updates[-1]["live"]["joints"]]
    assert set(SO101_JOINTS) <= set(names), names
    for joint in updates[-1]["live"]["joints"]:
        assert joint["min"] <= joint["pos"] <= joint["max"], joint
    eng.confirm(job["id"])

    rest = _waiting_on(eng, job["id"], "rest")
    assert rest["confirmation"] == {"id": "3", "kind": "calibrate_step", "step": "rest", "live": None}
    eng.confirm(job["id"])
    return eng.wait_job(job["id"], states=FINISHED)


def _write_robots(eng: Engine, robots: list[dict[str, Any]]) -> None:
    path = eng.home / "robots.json"
    data = json.dumps({"schema": "monorobot-robots/1", "robots": robots}).encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(data)


def _seeded_robots(eng: Engine) -> list[dict[str, Any]]:
    """The port is a missing path under the temp root, so nothing here can reach a real serial device."""
    port = str(eng.harness.root / "no-such-port" / f"cu.usbmodem{USB_SERIAL}1")
    common = {"cameras": [], "rest_pose_deg": None, "state": "rest", "state_since": SEEDED_AT, "kept": False,
              "added_at": SEEDED_AT, "last_seen_at": SEEDED_AT}
    return [
        {"id": USB_ID, "type": "hf_so101_follower", "name": "Lefty", "via": "usb",
         "usb": {"serial_number": USB_SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"},
         "port": port, "host": None, "net_port": None, "calibration_id": USB_ID,
         "role_source": "probe", "detection": None, **common},
        {"id": NET_ID, "type": "softbank_pepper", "name": "Front desk", "via": "address", "usb": None,
         "port": None, "host": "front-desk.local", "net_port": None, "calibration_id": NET_ID,
         "role_source": "type", "detection": None, **common},
    ]


@pytest.mark.requires("robots")
def test_robot_types_have_the_names_people_read(engine) -> None:
    eng = engine()
    answer = eng.get("/v0/robot-types")
    assert answer.status == 200, answer
    types = {t["slug"]: t for t in answer.body["types"]}
    assert set(TYPES) <= set(types)
    # The Go2 is the only preview: it has never run on a real robot.
    assert all(t["preview"] is (s == "unitree_go2") for s, t in types.items() if s in TYPES)
    on_mac, on_linux = platform.system() == "Darwin", platform.system() == "Linux"
    for slug, (name, model, kind, macos, add_by_hand, stop_effect, connect) in TYPES.items():
        got = types[slug]
        assert (got["name"], got["model"], got["kind"], got["macos"], got["add_by_hand"], got["stop_effect"],
                got["connect"]) == (name, model, kind, macos, add_by_hand, stop_effect, connect), got
        assert not any(other in got["name"] for other in TYPES), got["name"]
        assert got["linux"] == macos, got
        assert got["works_on_this_os"] is (macos != "no" if on_mac or on_linux else False), got
        assert got["kind"] in got["capabilities"]
        assert ("gripper" in got["capabilities"]) is (slug in GRIPPERS), got
        if slug in STANDS_IN_FOR:
            assert (got["simulated"], got["stands_in_for"], got["extra"], got["usb_ids"], got["maker"]) == (
                True, STANDS_IN_FOR[slug], "", [], None), got
        else:
            assert (got["simulated"], got["stands_in_for"]) == (False, None), got
            assert isinstance(got["maker"], str) and got["maker"], got
        if got["model"] == "SO-101":
            assert got["joints"] == SO101_JOINTS
    assert types["softbank_pepper"]["default_net_port"] == 9559


@pytest.mark.requires("robots", "sim")
def test_the_simulated_pair_is_added_by_hand(engine) -> None:
    eng = engine()
    assert eng.get("/v0/robots").body["robots"] == []
    names = {t["slug"]: t["name"] for t in eng.get("/v0/robot-types").body["types"]}
    stream = eng.events(["robots"])

    follower = _add_sim(eng, FOLLOWER, name=None)
    assert list(follower) == ROBOT_KEYS
    assert (follower["id"], follower["type"], follower["via"]) == ("sim-follower-1", FOLLOWER, "sim")
    assert follower["name"] == names["hf_so101_follower"]
    assert (follower["usb"], follower["port"], follower["host"], follower["net_port"]) == (None, None, None, None)
    assert (follower["connected"], follower["runnable"], follower["state"]) == (True, True, "ready"), follower
    assert follower["calibration"] == {"id": "sim-follower-1", "state": "default", "at": None}
    assert (follower["role_source"], follower["detection"], follower["kept"]) == ("type", None, False)
    assert (follower["run_id"], follower["job_id"], follower["setup"], follower["cameras"]) == (None, None, None, [])
    assert _robot_event(stream, "found", "sim-follower-1") == follower

    leader = _add_sim(eng, LEADER)
    assert (leader["id"], leader["type"], leader["name"]) == ("sim-leader-1", LEADER, names["hf_so101_leader"])
    assert (leader["connected"], leader["state"]) == (True, "ready"), leader
    _robot_event(stream, "found", "sim-leader-1")

    second = _add_sim(eng, FOLLOWER, name="Righty")
    assert (second["id"], second["name"]) == ("sim-follower-2", "Righty")

    listed = eng.get("/v0/robots")
    assert listed.status == 200 and isinstance(listed.body["scanned_at"], int), listed
    assert [r["id"] for r in listed.body["robots"]] == ["sim-follower-1", "sim-leader-1", "sim-follower-2"]
    detail = eng.get("/v0/robots/sim-follower-1")
    assert detail.status == 200 and detail.body["robot"]["id"] == "sim-follower-1", detail
    assert detail.body["history"]["first_seen_at"] == follower["added_at"]
    for robot_id in ("sim-follower-1", "sim-leader-1", "sim-follower-2"):
        state = json.loads(_sim_file(eng, robot_id).read_text(encoding="utf-8"))
        assert (state["schema"], state["connected"], state["calibrated_at"]) == ("monorobot-sim/1", True, None)

    _refused(eng.post("/v0/robots", {"via": "sim", "type": "hf_so101_follower"}), 400, "bad_request")
    _refused(eng.post("/v0/robots", {"via": "sim", "type": "no_such_robot"}), 400, "bad_request")
    _refused(eng.get("/v0/robots/sim-follower-9"), 404, "robot_unknown")


@pytest.mark.requires("robots", "sim")
def test_a_rename_is_saved_and_survives_a_restart(engine) -> None:
    eng = engine()
    _add_sim(eng, FOLLOWER)
    stream = eng.events(["robots"])

    renamed = eng.patch("/v0/robots/sim-follower-1", {"name": "  Lefty  "})
    assert renamed.status == 200 and renamed.body["robot"]["name"] == "Lefty", renamed
    assert _robot_event(stream, "changed", "sim-follower-1", lambda r: r["name"] == "Lefty")["name"] == "Lefty"

    path = eng.home / "robots.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    saved = _stored(eng)
    assert saved["schema"] == "monorobot-robots/1"
    (entry,) = saved["robots"]
    assert (entry["id"], entry["name"], entry["type"], entry["via"]) == ("sim-follower-1", "Lefty", FOLLOWER, "sim")
    assert (entry["usb"], entry["port"], entry["host"]) == (None, None, None)
    assert entry["state"] in ("rest", "holding")

    eng.restart()
    robot = _robot(eng, "sim-follower-1")
    assert (robot["name"], robot["connected"], robot["state"]) == ("Lefty", True, "ready"), robot
    assert stat.S_IMODE(path.stat().st_mode) == 0o600

    forty = "y" * 40
    assert eng.patch("/v0/robots/sim-follower-1", {"name": forty}).body["robot"]["name"] == forty
    for bad in ("y" * 41, "Left\x07y", "Left\ny", "   ", ""):
        _refused(eng.patch("/v0/robots/sim-follower-1", {"name": bad}), 400, "bad_request")
    assert _robot(eng, "sim-follower-1")["name"] == forty
    _refused(eng.patch("/v0/robots/sim-follower-9", {"name": "Lefty"}), 404, "robot_unknown")


@pytest.mark.requires("robots", "sim")
def test_a_simulated_unplug_makes_the_arm_offline_until_it_is_plugged_back(engine) -> None:
    eng = engine()
    _add_sim(eng, FOLLOWER)
    stream = eng.events(["robots"])

    unplugged = eng.post("/v0/robots/sim-follower-1/simulate", {"event": "unplug"})
    assert unplugged.status == 200, unplugged
    robot = unplugged.body["robot"]
    assert (robot["connected"], robot["state"]) == (False, "offline"), robot
    lost = _robot_event(stream, "lost", "sim-follower-1")
    assert (lost["connected"], lost["state"]) == (False, "offline")
    assert json.loads(_sim_file(eng, "sim-follower-1").read_text(encoding="utf-8"))["connected"] is False
    assert _robot(eng, "sim-follower-1")["state"] == "offline"

    again = eng.post("/v0/robots/sim-follower-1/simulate", {"event": "unplug"})
    assert again.status == 200 and again.body["robot"]["state"] == "offline", again

    plugged = eng.post("/v0/robots/sim-follower-1/simulate", {"event": "plug"})
    assert plugged.status == 200, plugged
    assert (plugged.body["robot"]["connected"], plugged.body["robot"]["state"]) == (True, "ready")
    _robot_event(stream, "found", "sim-follower-1", lambda r: r["connected"] is True)
    assert _robot(eng, "sim-follower-1")["state"] == "ready"

    _refused(eng.post("/v0/robots/sim-follower-1/simulate", {"event": "shake"}), 400, "bad_request")
    _refused(eng.post("/v0/robots/sim-follower-9/simulate", {"event": "unplug"}), 404, "robot_unknown")


@pytest.mark.requires("robots", "sim")
def test_a_simulated_arm_is_calibrated_step_by_step(engine) -> None:
    eng = engine()
    _add_sim(eng, FOLLOWER)
    stream = eng.events(["jobs", "robots"])

    job = _calibrate_to_the_end(eng, stream, "sim-follower-1")
    assert job["state"] == "done", job
    calibrated_at = job["result"]["calibrated_at"]
    assert job["result"] == {"robot_id": "sim-follower-1", "calibrated_at": calibrated_at}
    assert isinstance(calibrated_at, int) and calibrated_at > 0
    assert _steps(_job_events(stream, job["id"])) == CAL_STEPS

    robot = _robot(eng, "sim-follower-1")
    assert robot["calibration"] == {"id": "sim-follower-1", "state": "calibrated", "at": calibrated_at}
    assert (robot["state"], robot["job_id"]) == ("ready", None), robot
    _robot_event(stream, "changed", "sim-follower-1", lambda r: r["calibration"]["state"] == "calibrated")
    (entry,) = _stored(eng)["robots"]
    pose = entry["rest_pose_deg"]
    assert isinstance(pose, list) and len(pose) == 5 and all(isinstance(v, (int, float)) for v in pose), entry
    assert json.loads(_sim_file(eng, "sim-follower-1").read_text(encoding="utf-8"))["calibrated_at"] == calibrated_at


@pytest.mark.requires("robots", "sim")
def test_a_calibration_that_does_not_finish_keeps_the_old_one(engine) -> None:
    eng = engine()
    _add_sim(eng, FOLLOWER)
    _add_sim(eng, FOLLOWER)
    stream = eng.events(["jobs", "robots"])
    calibrated_at = _calibrate_to_the_end(eng, stream, "sim-follower-1")["result"]["calibrated_at"]
    before = _robot(eng, "sim-follower-1")["calibration"]
    assert before == {"id": "sim-follower-1", "state": "calibrated", "at": calibrated_at}

    job = eng.start_job("POST", "/v0/robots/sim-follower-1/calibrate")
    _refused(eng.post("/v0/robots/sim-follower-1/calibrate", {}), 409, "robot_in_use")
    _waiting_on(eng, job["id"], "middle")
    eng.confirm(job["id"])
    _waiting_on(eng, job["id"], "range")
    assert eng.post(f"/v0/jobs/{job['id']}/cancel", {}).status == 200
    assert eng.wait_job(job["id"], states=FINISHED)["state"] == "cancelled"
    robot = _robot(eng, "sim-follower-1")
    assert (robot["calibration"], robot["state"]) == (before, "ready"), robot
    assert json.loads(_sim_file(eng, "sim-follower-1").read_text(encoding="utf-8"))["calibrated_at"] == calibrated_at

    job = eng.start_job("POST", "/v0/robots/sim-follower-2/calibrate")
    _waiting_on(eng, job["id"], "middle")
    eng.confirm(job["id"], accept=False)
    assert eng.wait_job(job["id"], states=FINISHED)["state"] == "cancelled"
    assert _robot(eng, "sim-follower-2")["calibration"]["state"] == "default"


@pytest.mark.requires("robots", "sim")
def test_an_unplugged_arm_is_not_calibrated(engine) -> None:
    eng = engine()
    _add_sim(eng, FOLLOWER)

    job = eng.start_job("POST", "/v0/robots/sim-follower-1/calibrate")
    _waiting_on(eng, job["id"], "middle")
    assert eng.post("/v0/robots/sim-follower-1/simulate", {"event": "unplug"}).status == 200
    eng.confirm(job["id"])
    failed = eng.wait_job(job["id"], states=FINISHED)
    assert (failed["state"], failed["error"]["code"]) == ("failed", "robot_offline"), failed
    assert _robot(eng, "sim-follower-1")["calibration"]["state"] == "default"

    error = _refused(eng.post("/v0/robots/sim-follower-1/calibrate", {}), 409, "robot_offline")
    assert error["info"] == {"robot_id": "sim-follower-1"}, error
    assert _active_jobs(eng) == []
    _refused(eng.post("/v0/robots/sim-follower-9/calibrate", {}), 404, "robot_unknown")


@pytest.mark.requires("robots", "sim")
def test_a_forgotten_robot_leaves_robots_json(engine) -> None:
    eng = engine()
    _add_sim(eng, FOLLOWER)
    _add_sim(eng, FOLLOWER)
    assert _stored_ids(eng) == ["sim-follower-1", "sim-follower-2"]
    stream = eng.events(["robots"])

    answer = eng.delete("/v0/robots/sim-follower-1", {})
    assert (answer.status, answer.body) == (200, {"removed": "sim-follower-1"}), answer
    assert _robot_event(stream, "removed", "sim-follower-1")["id"] == "sim-follower-1"
    assert _stored_ids(eng) == ["sim-follower-2"]
    assert not _sim_file(eng, "sim-follower-1").exists()
    _refused(eng.get("/v0/robots/sim-follower-1"), 404, "robot_unknown")
    _refused(eng.delete("/v0/robots/sim-follower-1", {}), 404, "robot_unknown")

    eng.restart()
    assert [r["id"] for r in eng.get("/v0/robots").body["robots"]] == ["sim-follower-2"]
    # A new robot takes the smallest free number.
    assert _add_sim(eng, FOLLOWER)["id"] == "sim-follower-1"


@pytest.mark.requires("robots", "cameras")
def test_ports_and_cameras_answer_and_a_camera_scan_finishes(engine) -> None:
    eng = engine(env={"MONOROBOT_FAKE_CAMERAS": "1"})
    ports = eng.get("/v0/ports")
    assert ports.status == 200 and isinstance(ports.body["ports"], list), ports

    started = time.monotonic()
    cameras = eng.get("/v0/cameras")
    took = time.monotonic() - started
    assert cameras.status == 200, cameras
    assert took < 1.0, f"GET /v0/cameras took {took:.2f}s"
    assert set(cameras.body) == {"cameras", "scanned_at", "names_only", "none_listed", "restart_needed"}

    job = eng.start_job("POST", "/v0/cameras/scan")
    assert (job["kind"], job["steps"]) == ("cameras_scan", ["scan"]), job
    done = eng.wait_job(job["id"], states=FINISHED)
    assert done["state"] == "done", done
    count = done["result"]["count"]
    assert count == 1, done
    after = eng.get("/v0/cameras").body
    assert after["names_only"] is False and len(after["cameras"]) == count, after
    for camera in after["cameras"]:
        assert list(camera) == CAMERA_KEYS
        assert isinstance(camera["index"], int) and camera["picture"] in ("color", "gray"), camera
        assert camera["present"] is True and camera["view"] is None, camera


@pytest.mark.requires("catalog", "sim")
def test_the_catalog_for_a_simulated_arm_lists_the_apps_for_the_arm_it_stands_in_for(engine) -> None:
    eng = engine(signed_in="e2e-maker")
    every = eng.get("/v0/catalog")
    assert every.status == 200, every

    def keys(robot: str) -> set[str]:
        answer = eng.get(f"/v0/catalog?robot={robot}")
        assert answer.status == 200, answer
        assert answer.body["count"] == len(answer.body["apps"])
        return {app["id"] for app in answer.body["apps"]}

    for simulated, real in STANDS_IN_FOR.items():
        expected = {app["id"] for app in every.body["apps"] if real in app["robots"]}
        assert keys(simulated) == expected == keys(real), simulated
    follower_apps = keys(FOLLOWER)
    assert {"convex-robotics/wave-hello", "convex-robotics/teleop", "convex-robotics/replay"} <= follower_apps
    assert keys("lynxmotion_al5d") == {"convex-robotics/replay"}


@pytest.mark.requires("robots")
def test_robots_outside_the_simulated_pair_are_refused_before_anything_is_reached(engine) -> None:
    """A local listening socket proves no address was reached.

    ``tests/integration/test_serve_robots.py`` checks these requests without the interlock.
    """
    eng = engine()
    missing = str(eng.harness.root / "no-such-port" / "cu.usbmodemE2E0000002")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as closed:
        closed.bind(("127.0.0.1", 0))
        closed_port = closed.getsockname()[1]
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        listening_port = listener.getsockname()[1]
        for body in (
            {"via": "robot_computer", "host": "127.0.0.1"},
            {"via": "address", "host": "not an address!", "type": "softbank_pepper"},
            {"via": "address", "host": "127.0.0.1", "net_port": closed_port, "type": "softbank_pepper"},
            {"via": "address", "host": "127.0.0.1", "net_port": listening_port, "type": "softbank_pepper"},
            {"via": "usb", "port": missing, "type": "hf_so101_follower"},
            {"via": "usb", "port": missing, "type": "hf_so101_follower", "force": True},
        ):
            _sim_only_refusal(eng.post("/v0/robots", body))
        _sim_only_refusal(eng.post("/v0/robots/probe", {"port": missing}))
        _sim_only_refusal(eng.post("/v0/robots/probe", {"port": missing, "type": "hf_so101_follower"}))
        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.accept()
    _refused(eng.post("/v0/robots", {"via": "teleport"}), 400, "bad_request")
    assert eng.get("/v0/robots").body["robots"] == []
    assert _stored_ids(eng) == []
    assert not Path(missing).parent.exists()


@pytest.mark.requires("robots", "cameras", "sim")
def test_the_sim_only_interlock_keeps_serve_to_the_simulated_pair(engine) -> None:
    eng = engine(env={"MONOROBOT_FAKE_CAMERAS": "0"})
    health = eng.health()
    assert health["sim_only"] is True
    assert {"robots", "cameras", "sim"} <= set(health["capabilities"])
    assert eng.get("/v0/ports").body == {"ports": []}
    missing = str(eng.harness.root / "no-such-port" / "cu.usbmodemE2E0000003")
    _sim_only_refusal(eng.post("/v0/robots", {"via": "usb", "port": missing, "type": "hf_so101_follower"}))

    eng.stop()
    _write_robots(eng, _seeded_robots(eng))
    eng.start()
    robots = {r["id"]: r for r in eng.get("/v0/robots").body["robots"]}
    for robot_id in (USB_ID, NET_ID):
        robot = robots[robot_id]
        assert (robot["connected"], robot["runnable"], robot["state"]) == (False, False, "offline"), robot
    # The interlock answers first, even for a robot whose type has no calibration.
    for robot_id in (USB_ID, NET_ID):
        _sim_only_refusal(eng.post(f"/v0/robots/{robot_id}/calibrate", {}))
    _refused(eng.post(f"/v0/robots/{USB_ID}/simulate", {"event": "unplug"}), 409, "not_simulated")
    assert _active_jobs(eng) == []

    scan = eng.wait_job(eng.start_job("POST", "/v0/robots/scan")["id"], states=FINISHED)
    assert (scan["state"], scan["result"]) == ("done", {"found": [], "lost": [], "changed": []}), scan

    follower = _add_sim(eng, FOLLOWER)
    assert (follower["connected"], follower["runnable"], follower["state"]) == (True, True, "ready")

    assert eng.get("/v0/cameras").body["cameras"] == []
    none = eng.wait_job(eng.start_job("POST", "/v0/cameras/scan")["id"], states=FINISHED)
    assert (none["state"], none["result"]) == ("done", {"count": 0}), none
    assert eng.get("/v0/cameras").body["cameras"] == []

    eng.restart(env={"MONOROBOT_FAKE_CAMERAS": "1"})
    assert eng.health()["sim_only"] is True
    (named,) = eng.get("/v0/cameras").body["cameras"]
    assert named["name"] == "Test camera 1" and named["kind"] == "usb", named
    one = eng.wait_job(eng.start_job("POST", "/v0/cameras/scan")["id"], states=FINISHED)
    assert (one["state"], one["result"]) == ("done", {"count": 1}), one
    (camera,) = eng.get("/v0/cameras").body["cameras"]
    assert (camera["name"], camera["kind"], camera["vid"], camera["pid"]) == ("Test camera 1", "usb", None, None)
    assert (camera["width"], camera["height"], camera["fps"], camera["picture"]) == (640, 480, 30, "color"), camera
