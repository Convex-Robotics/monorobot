"""A robot whose motors can't be reached is stored ``hold_unknown``, never "holding"."""

from __future__ import annotations

import json
import logging
import stat
import sys
import time
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.detect.feetech import PING, READ
from monorobot.detect.store import RobotStore, StoredRobot
from monorobot.packaging import envs
from monorobot.serve.deps import ServeDeps
from monorobot.serve.robots import RobotActivity
from monorobot.serve.run_plan import MAIN, RunRobot
from monorobot.serve.runs import after_end, stored_after
from monorobot.serve.server import EngineServer
from tests.integration.stop_helpers import (
    add_sim,
    call,
    ended,
    error,
    install,
    ok,
    robot,
    run_log,
    running,
    serving,
    sim_state,
    start,
    use_fake_uv,
    use_home,
    wait_for_line,
)
from tests.unit.fake_uv import FakeUv
from tests.unit.feetech_fakes import follower
from tests.unit.usb_fakes import FakeComports, FakeProber, past_the_interlock

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and pipes"),
]

START = 1_791_800_000_000
CONFIRM = {"confirm": True, "how": "lowered_by_hand"}
FAST_S = 3.0          # Lower and release against silent motors ends within this (the helper's start included)


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env) -> FakeUv:
    return use_fake_uv(tmp_path, monkeypatch, switch_env)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path, fake_uv: FakeUv) -> Path:
    return use_home(tmp_path, monkeypatch, child_home)


def _stored(robot_id: str) -> StoredRobot:
    stored = RobotStore().get(robot_id)
    assert stored is not None
    return stored


def _power(server: EngineServer, robot_id: str, on: bool) -> dict[str, Any]:
    return ok(server, "POST", f"/v0/robots/{robot_id}/simulate", {"event": "power_on" if on else "power_off"})["robot"]


def _park_ended(server: EngineServer, robot_id: str, timeout: float = 20.0) -> tuple[dict[str, Any], float]:
    status, answer = call(server, "POST", f"/v0/robots/{robot_id}/park", {})
    assert status == 202, answer
    began = time.monotonic()
    while True:
        job = ok(server, "GET", f"/v0/jobs/{answer['job']['id']}")["job"]
        if job["state"] in ("done", "failed", "cancelled"):
            return job, time.monotonic() - began
        assert time.monotonic() - began < timeout, job
        time.sleep(0.02)


def _cut_mid_run(server: EngineServer, tmp_path: Path) -> tuple[str, dict[str, Any]]:
    """Sweeps runs on a simulated follower; its motors' power is cut mid-move. Returns the arm and the ended run."""
    install(tmp_path, "sweeps")
    arm = add_sim(server)[0]
    run = start(server, "sweeps", arm)
    assert running(server, run["id"])["state"] == "running", run_log(run["id"])
    wait_for_line(run["id"], "sweep 1 ")
    cut = _power(server, arm, False)
    assert (cut["state"], cut["connected"]) == ("running", True)       # its USB cable is still in
    return arm, ended(server, run["id"])


def _run_robot(role: str = MAIN, stop_effect: str = "holds") -> RunRobot:
    return RunRobot(
        role=role, robot_id=f"sim-{role}-1", name=role, type="sim_so101_follower", app_type="sim_so101_follower",
        via="sim", port=None, kwargs={"on_exit": "rest"}, connect_mode="configure", stop_effect=stop_effect,
    )


@pytest.mark.parametrize("state", ["failed", "stopped", "exited"])
def test_a_driver_that_says_unreachable_leaves_its_robot_hold_unknown(state: str) -> None:
    arm, leader = _run_robot(), _run_robot("leader", "released")
    ends = {"main": "unreachable", "leader": "release"}
    assert after_end(arm, state, spawned=True, ran=True, ends=ends) == "hold_unknown"
    assert stored_after([arm, leader], state, spawned=True, ran=True, ends=ends) == {
        "sim-main-1": "hold_unknown", "sim-leader-1": "rest"}


@pytest.mark.timeout(180)
def test_a_power_cut_during_a_run_ends_hold_unknown_and_released_by_hand_lets_forget_work(
    tmp_path: Path, home: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    with serving() as server:
        arm, done = _cut_mid_run(server, tmp_path)
        log = run_log(done["id"])
        assert (done["state"], done["after"]) == ("failed", "hold_unknown"), log
        assert "There is no status packet" in log
        assert "Holding its position, torque on" not in log
        assert "Its motors don't answer, so whether it holds can't be told: support the arm." in log
        found = robot(server, arm)
        why = {"reason": "motors_unreachable", "run_id": done["id"], "job_id": None}
        assert (found["state"], found["hold_unknown"], found["connected"]) == ("hold_unknown", why, True)
        assert (_stored(arm).state, _stored(arm).hold_unknown) == ("hold_unknown", why)
        assert (sim_state(arm)["torque"], sim_state(arm)["held"]) == ("off", False)    # nothing holds a dead motor

        status, err = error(server, "POST", f"/v0/robots/{arm}/keep-holding", {})
        assert (status, err["code"]) == (409, "not_holding")
        status, err = error(server, "DELETE", f"/v0/robots/{arm}")
        assert (status, err["code"], err["info"]) == (409, "robot_hold_unknown", {"robot_id": arm})
        assert "can't reach SO-101 follower's motors" in err["message"]
        status, err = error(server, "POST", f"/v0/robots/{arm}/calibrate", {})
        assert (status, err["code"]) == (409, "robot_hold_unknown")

        job, took = _park_ended(server, arm)
        assert (job["state"], job["error"]["code"], job["error"]["info"]) == (
            "failed", "motors_unreachable", {"robot_id": arm}), job
        assert "Check its power supply and its cable." in job["error"]["message"]
        assert took < FAST_S, took
        after_park = robot(server, arm)
        assert after_park["state"] == "hold_unknown"
        assert after_park["hold_unknown"] == {"reason": "motors_unreachable", "run_id": None, "job_id": job["id"]}

        status, err = error(server, "POST", f"/v0/robots/{arm}/released-by-hand", {})
        assert (status, err["code"]) == (400, "bad_request")
        status, err = error(server, "POST", f"/v0/robots/{arm}/released-by-hand", {"confirm": False})
        assert (status, err["code"]) == (400, "bad_request")
        status, err = error(server, "POST", f"/v0/robots/{arm}/released-by-hand", {"confirm": True, "how": "magic"})
        assert (status, err["code"]) == (400, "bad_request")
        joints = sim_state(arm)["joints_deg"]
        with caplog.at_level(logging.WARNING, logger="monorobot.serve"):
            released = ok(server, "POST", f"/v0/robots/{arm}/released-by-hand", CONFIRM)["robot"]
        assert (released["state"], released["hold_unknown"], released["kept"]) == ("ready", None, False)
        assert (_stored(arm).state, _stored(arm).hold_unknown) == ("rest", None)
        assert sim_state(arm)["joints_deg"] == joints
        said = [r.getMessage() for r in caplog.records if "released" in r.getMessage() or "confirmed" in r.getMessage()]
        assert any(f"robot {arm}" in m and "confirmed in Robot App Store that it is lowered by hand" in m
                   and "nothing was sent to the arm" in m for m in said), said
        status, err = error(server, "POST", f"/v0/robots/{arm}/released-by-hand", CONFIRM)
        assert (status, err["code"]) == (409, "not_holding")

        assert ok(server, "DELETE", f"/v0/robots/{arm}") == {"removed": arm}


@pytest.mark.timeout(180)
def test_the_next_run_on_silent_motors_leaves_it_hold_unknown_then_power_back_lets_it_be_lowered(
    tmp_path: Path, home: Path,
) -> None:
    """A run with the power still off can't connect ("Missing motor IDs") and leaves the robot hold_unknown."""
    with serving() as server:
        arm, first = _cut_mid_run(server, tmp_path)
        assert first["after"] == "hold_unknown", run_log(first["id"])
        again = ended(server, start(server, "sweeps", arm)["id"])
        log = run_log(again["id"])
        assert (again["state"], again["connect_mode"], again["after"]) == ("failed", "attach", "hold_unknown"), log
        assert "Missing motor IDs" in log
        assert robot(server, arm)["hold_unknown"] == {"reason": "motors_unreachable", "run_id": first["id"],
                                                      "job_id": None}

        # Its power back, the motors answer: released by hand is refused, Lower and release is the way.
        _power(server, arm, True)
        status, err = error(server, "POST", f"/v0/robots/{arm}/released-by-hand", CONFIRM)
        assert (status, err["code"], err["info"]) == (409, "motors_answer", {"robot_id": arm})
        assert "use Lower and release" in err["message"]
        job, _ = _park_ended(server, arm)
        assert job["state"] == "done", job
        assert (robot(server, arm)["state"], _stored(arm).state) == ("ready", "rest")


@pytest.mark.timeout(180)
def test_released_by_hand_is_refused_while_a_run_uses_the_robot(tmp_path: Path, home: Path) -> None:
    install(tmp_path, "sweeps")
    with serving() as server:
        arm = add_sim(server)[0]
        run = start(server, "sweeps", arm)
        assert running(server, run["id"])["state"] == "running", run_log(run["id"])
        _power(server, arm, False)                       # even with its motors silent: the run has it
        status, err = error(server, "POST", f"/v0/robots/{arm}/released-by-hand", CONFIRM)
        assert (status, err["code"], err["info"]["run_id"]) == (409, "robot_in_use", run["id"])
        ended(server, run["id"])


@pytest.mark.timeout(60)
def test_released_by_hand_refusals(home: Path) -> None:
    with serving() as server:
        resting, holding, unplugged = add_sim(server, count=3)
        status, err = error(server, "POST", "/v0/robots/sim-follower-9/released-by-hand", CONFIRM)
        assert (status, err["code"]) == (404, "robot_unknown")
        status, err = error(server, "POST", f"/v0/robots/{resting}/released-by-hand", CONFIRM)
        assert (status, err["code"]) == (409, "not_holding")
        for arm in (holding, unplugged):
            server.robots.store.update(arm, state="holding", state_since=START)
        status, err = error(server, "POST", f"/v0/robots/{holding}/released-by-hand", CONFIRM)
        assert (status, err["code"]) == (409, "motors_answer")
        assert _stored(holding).state == "holding"
        ok(server, "POST", f"/v0/robots/{unplugged}/simulate", {"event": "unplug"})
        status, err = error(server, "POST", f"/v0/robots/{unplugged}/released-by-hand", CONFIRM)
        assert (status, err["code"], err["info"]) == (409, "robot_offline", {"robot_id": unplugged})
        # A holding arm whose power is cut (as when serve wasn't watching): released by hand, "power_off".
        _power(server, holding, False)
        assert robot(server, holding)["state"] == "holding"
        cleared = ok(server, "POST", f"/v0/robots/{holding}/released-by-hand", {"confirm": True, "how": "power_off"})
        assert cleared["robot"]["state"] == "ready"
        # A real arm under the interlock: refused before anything is opened.
        RobotStore().put(StoredRobot(id="usb-5B3D050214", type="hf_so101_follower", name="Lefty", via="usb",
                                     port="/dev/cu.not-opened", state="hold_unknown"))
    with serving() as server:
        status, err = error(server, "POST", "/v0/robots/usb-5B3D050214/released-by-hand", CONFIRM)
        assert (status, err["code"], err["detail"]) == (409, "robot_not_runnable", "sim only")


SERIAL = "5B3D050214"
USB_ID = f"usb-{SERIAL}"

_HELPER = '''#!{python}
import json, sys
MODE = {mode!r}
def say(event):
    print(json.dumps(event), flush=True)
if MODE == "old":       # a helper from before motors_unreachable: lerobot's words in its log, connect_failed
    print("SO-101 connect failed: FeetechMotorsBus motor check failed on port '/dev/x':", file=sys.stderr, flush=True)
    print("Missing motor IDs:", file=sys.stderr, flush=True)
    print("  - 1 (expected model: 777)", file=sys.stderr, flush=True)
    say({{"event": "error", "code": "connect_failed", "message": "could not take over hf_so101_follower"}})
else:
    say({{"event": "error", "code": "motors_unreachable",
         "message": "motors 1, 2, 3, 4, 5, 6 on /dev/x don't answer: check the arm's power supply and its cable"}})
sys.exit(1)
'''


class World:
    def __init__(self, folder: Path) -> None:
        self.comports = FakeComports(folder)
        self.prober = FakeProber()
        self.python: Path | None = None

    def deps(self) -> ServeDeps:
        return ServeDeps(
            clock_ms=lambda: START, comports=self.comports, open_serial=self.prober.open_serial,
            driver_python=lambda family: self.python, camera_names=lambda fresh=False: [],
            camera_scan=lambda **_: [], driver_env=lambda family: envs.AppEnv("ready", key="0" * 12, built_at=START),
        )


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path) -> World:
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    monkeypatch.setenv("HOME", str(child_home))
    folder = tmp_path / "dev"
    folder.mkdir()
    return World(folder)


@pytest.fixture
def real_arm(world: World, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[EngineServer, str]]:
    """Serve with an SO-101 follower plugged in, stored hold_unknown: the robot logic past the interlock."""
    past_the_interlock(monkeypatch)
    monkeypatch.setattr("monorobot.serve.server.switches",
                        types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False))
    device = world.comports.plug("cu.usbmodem5B3D0502141", serial=SERIAL).device
    world.prober.boards[device] = {}                     # the board answers; no motor does (the supply is off)
    RobotStore().put(StoredRobot(
        id=USB_ID, type="hf_so101_follower", name="Lefty", via="usb", port=device, role_source="probe",
        usb={"serial_number": SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"},
        state="hold_unknown", state_since=START, added_at=START, last_seen_at=START,
        hold_unknown={"reason": "motors_unreachable", "run_id": "r_0123456789ab", "job_id": None},
    ))
    server = EngineServer(deps=world.deps())
    server.start()
    try:
        server.robots.set_connected(USB_ID, True)
        server.robots.refresh(USB_ID)
        yield server, device
    finally:
        server.stop()


def test_a_real_arm_whose_motors_dont_answer_is_released_by_hand_after_a_read_only_check(
    world: World, real_arm: tuple[EngineServer, str],
) -> None:
    server, device = real_arm
    assert robot(server, USB_ID)["state"] == "hold_unknown"
    status, err = error(server, "DELETE", f"/v0/robots/{USB_ID}")
    assert (status, err["code"]) == (409, "robot_hold_unknown")
    released = ok(server, "POST", f"/v0/robots/{USB_ID}/released-by-hand", CONFIRM)["robot"]
    assert (released["state"], released["hold_unknown"]) == ("ready", None)
    assert world.prober.calls == {device: 1}
    asked = {request.instruction for port in world.prober.ports for request in port.requests}
    assert asked and asked <= {PING, READ}                       # read only: nothing written to any motor
    assert ok(server, "DELETE", f"/v0/robots/{USB_ID}") == {"removed": USB_ID}


def test_a_real_arm_whose_motors_answer_is_not_released_by_hand(
    world: World, real_arm: tuple[EngineServer, str],
) -> None:
    server, device = real_arm
    world.prober.boards[device] = follower()
    status, err = error(server, "POST", f"/v0/robots/{USB_ID}/released-by-hand", CONFIRM)
    assert (status, err["code"], err["info"]) == (409, "motors_answer", {"robot_id": USB_ID})
    assert _stored(USB_ID).state == "hold_unknown"
    # A run or a job on it comes first.
    runs = types.SimpleNamespace(activity={USB_ID: RobotActivity(state="running", run_id="r_0123456789ac")})
    runs.robot_activity = lambda robot_id: runs.activity.get(robot_id)
    real_runs = server.runs
    server.runs = runs  # type: ignore[assignment]
    try:
        status, err = error(server, "POST", f"/v0/robots/{USB_ID}/released-by-hand", CONFIRM)
        assert (status, err["code"]) == (409, "robot_in_use")
    finally:
        server.runs = real_runs


@pytest.mark.timeout(60)
@pytest.mark.parametrize("mode", ["new", "old"])
def test_lower_and_release_on_silent_motors_fails_fast_with_motors_unreachable(
    mode: str, world: World, real_arm: tuple[EngineServer, str], tmp_path: Path,
) -> None:
    server, _ = real_arm
    server.robots.store.update(USB_ID, state="holding", state_since=START)
    helper = tmp_path / f"fake-python-{mode}"
    helper.write_text(_HELPER.format(python=sys.executable, mode=mode))
    helper.chmod(helper.stat().st_mode | stat.S_IXUSR)
    world.python = helper
    job, took = _park_ended(server, USB_ID)
    assert (job["state"], job["error"]["code"], job["error"]["info"]) == (
        "failed", "motors_unreachable", {"robot_id": USB_ID}), json.dumps(job)
    assert took < FAST_S, took
    found = robot(server, USB_ID)
    assert (found["state"], found["hold_unknown"]) == (
        "hold_unknown", {"reason": "motors_unreachable", "run_id": None, "job_id": job["id"]})


def test_a_usb_arm_with_no_port_saved_is_refused_as_offline_not_counted_silent(
    world: World, real_arm: tuple[EngineServer, str],
) -> None:
    server, _ = real_arm
    server.robots.store.update(USB_ID, port=None)                # connected, but nothing says where to ask
    assert robot(server, USB_ID)["connected"] is True
    status, err = error(server, "POST", f"/v0/robots/{USB_ID}/released-by-hand", CONFIRM)
    assert (status, err["code"], err["info"]) == (409, "robot_offline", {"robot_id": USB_ID})
    assert err["message"] == "Lefty is offline. Plug it in so Robot App Store can check its motors."
    assert _stored(USB_ID).state == "hold_unknown"
    assert world.prober.calls == {}


RIGHT_SERIAL = "5A7A017927"
SET_ID = f"usb-set-{SERIAL}"


@pytest.fixture
def held_set(world: World, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[EngineServer, str, str]]:
    """Serve with a follower set plugged in, stored holding, both arms' supplies off."""
    past_the_interlock(monkeypatch)
    monkeypatch.setattr("monorobot.serve.server.switches",
                        types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False))
    left = world.comports.plug("cu.usbmodem5B3D0502141", serial=SERIAL, location="20-1.2").device
    right = world.comports.plug("cu.usbmodem5A7A0179271", serial=RIGHT_SERIAL, location="20-1.3").device
    world.prober.boards[left] = {}
    world.prober.boards[right] = {}
    RobotStore().put(StoredRobot(
        id=SET_ID, type="hf_so101_bimanual", name="Pair", via="usb", role_source="type",
        devices=[
            {"setting": "left_port", "port": left, "calibration_id": USB_ID,
             "usb": {"serial_number": SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"}},
            {"setting": "right_port", "port": right, "calibration_id": f"usb-{RIGHT_SERIAL}",
             "usb": {"serial_number": RIGHT_SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.3"}},
        ],
        state="holding", state_since=START, added_at=START, last_seen_at=START,
    ))
    server = EngineServer(deps=world.deps())
    server.start()
    try:
        server.robots.set_connected(SET_ID, True)
        server.robots.refresh(SET_ID)
        yield server, left, right
    finally:
        server.stop()


def test_a_set_whose_arms_are_both_silent_is_put_down_after_asking_each(
    world: World, held_set: tuple[EngineServer, str, str], caplog: pytest.LogCaptureFixture,
) -> None:
    server, left, right = held_set
    with caplog.at_level(logging.WARNING, logger="monorobot.serve"):
        released = ok(server, "POST", f"/v0/robots/{SET_ID}/released-by-hand", CONFIRM)["robot"]
    assert released["state"] == "ready"
    assert world.prober.calls == {left: 1, right: 1}
    asked = {request.instruction for port in world.prober.ports for request in port.requests}
    assert asked and asked <= {PING, READ}
    assert "left arm: no_answer" in caplog.text and "right arm: no_answer" in caplog.text


@pytest.mark.parametrize("answering", ["left", "right"])
def test_a_set_with_either_arm_answering_is_refused_and_names_that_arm(
    answering: str, world: World, held_set: tuple[EngineServer, str, str],
) -> None:
    server, left, right = held_set
    world.prober.boards[left if answering == "left" else right] = follower()
    status, err = error(server, "POST", f"/v0/robots/{SET_ID}/released-by-hand", CONFIRM)
    assert (status, err["code"], err["info"]) == (
        409, "motors_answer", {"robot_id": SET_ID, "setting": f"{answering}_port"})
    assert err["message"] == (
        f"Pair's {answering} arm still has power. Switch it off first, then press I've put it down.")
    assert _stored(SET_ID).state == "holding"


def test_a_set_with_a_board_gone_is_refused_offline_and_names_the_arm(
    world: World, held_set: tuple[EngineServer, str, str],
) -> None:
    server, _left, _right = held_set
    server.robots.set_connected(SET_ID, False, "right_port")
    server.robots.refresh(SET_ID)
    status, err = error(server, "POST", f"/v0/robots/{SET_ID}/released-by-hand", CONFIRM)
    assert (status, err["code"], err["info"]) == (409, "robot_offline", {"robot_id": SET_ID, "setting": "right_port"})
    # Listed but its port gone from the stored entry: still refused, never counted silent.
    server.robots.set_connected(SET_ID, True)
    server.robots.store.update(SET_ID, devices=[
        {**d, "port": None} if d["setting"] == "left_port" else d for d in _stored(SET_ID).devices])
    status, err = error(server, "POST", f"/v0/robots/{SET_ID}/released-by-hand", CONFIRM)
    assert (status, err["code"], err["info"]) == (409, "robot_offline", {"robot_id": SET_ID, "setting": "left_port"})
    assert world.prober.calls == {}
    assert _stored(SET_ID).state == "holding"
