"""``monorobot robot park``, run on the simulated follower and on two toy arms that lower themselves: no serial
port is opened."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from monorobot.hal import park as park_module
from monorobot.hal.adapters.hf_so101.follower import REST_POSE_DEG, rest_target
from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter
from monorobot.hal.park import EXIT_STOPPED, park
from tests.sandbox import sandboxed_env

from .usb_fakes import past_the_interlock

pytestmark = pytest.mark.timeout(60)

REPO_ROOT = Path(__file__).resolve().parents[2]
ROBOT_ID = "sim-follower-1"
WORK_POSE_DEG = [10.0, -40.0, 20.0, 20.0, 5.0]


def _state(state_dir: Path) -> dict:
    return json.loads((state_dir / f"{ROBOT_ID}.json").read_text())


def _hold_at(state_dir: Path, pose_deg: list[float]) -> None:
    arm = SimSO101FollowerAdapter(ROBOT_ID, state_dir=state_dir, time_scale=50.0, on_exit="hold")
    assert arm.connect()
    assert arm.move_joints(list(np.radians(pose_deg)))
    assert np.allclose(np.degrees(arm.get_joint_positions()), pose_deg, atol=1e-6)
    arm.disconnect()
    state = _state(state_dir)
    assert (state["torque"], state["held"]) == ("on", True)


@pytest.fixture
def held(tmp_path) -> Path:
    state_dir = tmp_path / "sim"
    _hold_at(state_dir, WORK_POSE_DEG)
    return state_dir


class Events(list):
    def names(self) -> list[str]:
        return [event["event"] for event in self]


@pytest.fixture
def stdin():
    read_fd, write_fd = os.pipe()
    reader = os.fdopen(read_fd, "rb", buffering=0)
    yield {"read": reader, "write": write_fd}
    try:
        os.close(write_fd)
    except OSError:
        pass
    reader.close()


def _park(stdin, state_dir: Path, *, time_scale: float = 20.0, robot_type: str = "sim_so101_follower",
          **kwargs) -> tuple[int, Events]:
    events = Events()
    settings = {"state_dir": str(state_dir), "time_scale": time_scale, **kwargs.pop("kwargs", {})}
    code = park(robot_type, robot_id=ROBOT_ID, kwargs=settings, emit=events.append, stdin=stdin["read"],
                exit_now=None, **kwargs)
    return code, events


def test_a_holding_arm_folds_to_rest_and_is_released(held, stdin) -> None:
    code, events = _park(stdin, held)
    assert code == 0
    assert events.names() == ["connected", "lowering", "released"]
    state = _state(held)
    assert (state["torque"], state["held"]) == ("off", False)
    expected = rest_target(np.array(WORK_POSE_DEG), None)
    assert np.allclose(state["joints_deg"], expected, atol=0.01)
    assert state["joints_deg"][1] == pytest.approx(REST_POSE_DEG["shoulder_lift"], abs=0.01)


def _record_goal_leads(monkeypatch) -> list[float]:
    from monorobot.hal.adapters.sim_so101._arm import SimArm

    leads: list[float] = []
    set_goal = SimArm.set_goal

    def recording(self, joints_deg, gripper=None, **kwargs):
        set_goal(self, joints_deg, gripper, **kwargs)
        leads.append(float(np.max(np.abs(self.goal - self.q))))

    monkeypatch.setattr(SimArm, "set_goal", recording)
    return leads


def test_the_fold_sets_no_goal_more_than_10_degrees_from_the_arm(held, stdin, monkeypatch) -> None:
    from monorobot.hal.pacing import MAX_LEAD_DEG

    leads = _record_goal_leads(monkeypatch)
    code, events = _park(stdin, held)
    assert code == 0 and events.names()[-1] == "released"
    assert len(leads) > 10 and max(leads) <= MAX_LEAD_DEG + 1e-9


def test_a_blocked_arm_is_not_released_but_holds(held, stdin, monkeypatch) -> None:
    from monorobot.hal.adapters.sim_so101._arm import SimArm

    leads = _record_goal_leads(monkeypatch)
    monkeypatch.setattr(SimArm, "step", lambda self, sim_dt: None)
    code, events = _park(stdin, held)
    assert code == 1
    assert events.names() == ["connected", "lowering", "error"] and events[-1]["code"] == "holding"
    state = _state(held)
    assert (state["torque"], state["held"]) == ("on", True)
    assert np.allclose(state["joints_deg"], WORK_POSE_DEG, atol=0.01)
    assert max(leads) <= 10.0 + 1e-9


def test_the_rest_pose_given_is_the_one_it_folds_to(held, stdin) -> None:
    pose = [0.0, -95.0, 90.0, -90.0, 0.0]
    code, events = _park(stdin, held, rest_pose_deg=pose)
    assert code == 0 and events.names()[-1] == "released"
    assert np.allclose(_state(held)["joints_deg"], pose, atol=0.01)


def test_closing_stdin_mid_fold_stops_the_arm_where_it_is_holding(held, stdin) -> None:
    result: dict = {}
    lowering = threading.Event()
    events = Events()

    def emit(event: dict) -> None:
        events.append(event)
        if event["event"] == "lowering":
            lowering.set()

    def run() -> None:
        result["code"] = park("sim_so101_follower", robot_id=ROBOT_ID, emit=emit, stdin=stdin["read"],
                              kwargs={"state_dir": str(held), "time_scale": 1.0}, exit_now=None)

    thread = threading.Thread(target=run)
    thread.start()
    assert lowering.wait(10)
    time.sleep(0.4)                       # the fold is under way (several seconds at 30 deg/s)
    os.close(stdin["write"])
    thread.join(timeout=10)

    assert result["code"] == EXIT_STOPPED
    assert events.names() == ["connected", "lowering", "stopped"]
    state = _state(held)
    assert (state["torque"], state["held"]) == ("on", True)
    rest = rest_target(np.array(WORK_POSE_DEG), None)
    assert not np.allclose(state["joints_deg"], rest, atol=1.0)
    assert not np.allclose(state["joints_deg"], WORK_POSE_DEG, atol=1.0)
    time.sleep(0.3)
    assert _state(held)["joints_deg"] == state["joints_deg"]


def test_an_arm_already_at_rest_is_released(tmp_path, stdin) -> None:
    state_dir = tmp_path / "sim"
    _hold_at(state_dir, list(rest_target(np.zeros(5), None)))
    code, events = _park(stdin, state_dir)
    assert code == 0 and events.names() == ["connected", "lowering", "released"]
    assert _state(state_dir)["torque"] == "off"


def test_an_unplugged_arm_is_not_taken_over(held, stdin) -> None:
    from monorobot.hal.adapters.sim_so101._state import update_state

    update_state(held / f"{ROBOT_ID}.json", {"connected": False})
    code, events = _park(stdin, held)
    assert code == 1
    assert events == [{"event": "error", "code": "connect_failed", "message": events[0]["message"]}]
    assert _state(held)["torque"] == "on"


def test_an_arm_that_cant_fold_says_it_holds(monkeypatch, stdin) -> None:
    class StuckArm:
        SIMULATED = True

        def __init__(self, robot_id: str, *, connect_mode: str = "configure", on_exit: str = "rest") -> None:
            assert (connect_mode, on_exit) == ("attach", "rest")
            self.exit_effect = None

        def connect(self) -> bool:
            return True

        def emergency_stop(self) -> None:
            pass

        def disconnect(self) -> None:
            self.exit_effect = "hold"

    monkeypatch.setattr("monorobot.hal.registry.get_adapter_class", lambda name: StuckArm)
    monkeypatch.setattr("monorobot.hal.registry.load_adapter", lambda name, isolate, **kw: StuckArm(**kw))
    events = Events()
    code = park("stuck_arm", robot_id=ROBOT_ID, emit=events.append, stdin=stdin["read"], exit_now=None)
    assert code == 1
    assert events.names() == ["connected", "lowering", "error"] and events[-1]["code"] == "holding"


def _no_port_opened(monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("no serial port may be opened")

    monkeypatch.setattr("monorobot.detect.serial_open.open_quiet", refuse)


def _refusal(stdin, robot_type: str, **kwargs) -> dict:
    events = Events()
    code = park(robot_type, robot_id=ROBOT_ID, emit=events.append, stdin=stdin["read"], exit_now=None, **kwargs)
    assert code == 1 and len(events) == 1 and events[0]["event"] == "error"
    return events[0]


def test_a_real_arm_is_refused_under_the_interlock(monkeypatch, stdin) -> None:
    _no_port_opened(monkeypatch)
    error = _refusal(stdin, "hf_so101_follower", port="/dev/cu.not-opened")
    assert error["code"] == "sim_only" and "MONOROBOT_SIM_ONLY=1" in error["message"]


@pytest.mark.parametrize(("robot_type", "words"), [
    ("no_such_robot", "unknown robot type"),
    ("lynxmotion_al5d", "can't take over a holding arm"),
])
def test_a_type_that_cant_be_parked_is_refused(monkeypatch, stdin, robot_type, words) -> None:
    _no_port_opened(monkeypatch)
    error = _refusal(stdin, robot_type)
    assert error["code"] == "bad_request" and words in error["message"]


SET_WORDS = ("hf_so101_bimanual is a two-arm set, lowered one arm at a time: park each arm as hf_so101_follower with "
             "its own port and calibration id, or lower the set from the app")


@pytest.mark.parametrize("port", [None, "/dev/cu.not-opened"])
def test_a_two_arm_set_is_refused_with_how_to_lower_it(monkeypatch, stdin, port) -> None:
    """The follower set's row has a Lower, but not this command's: serve lowers it one arm after the other. The
    refusal comes before the driver's class is even looked up, so a Python that can't import the SO-101's driver
    still gets the set's words, not "can't be loaded here"."""
    _no_port_opened(monkeypatch)
    built, looked_up = [], []
    monkeypatch.setattr("monorobot.hal.registry.load_adapter", lambda *a, **kw: built.append(kw))

    def cant_be_imported(name: str) -> type:
        looked_up.append(name)
        raise ImportError("No module named 'lerobot'")

    monkeypatch.setattr("monorobot.hal.registry.get_adapter_class", cant_be_imported)
    error = _refusal(stdin, "hf_so101_bimanual", port=port)
    assert (error["code"], error["message"]) == ("bad_request", SET_WORDS)
    assert (built, looked_up) == ([], [])


def test_the_sets_lowered_one_arm_at_a_time_are_the_ones_serve_lowers_so() -> None:
    from monorobot.detect.types import ROBOT_TYPES
    from monorobot.serve.robots import SET_ARM_TYPES
    from tests.unit.test_lower_rows import LOWERED_ONE_ARM_AT_A_TIME

    assert set(park_module.ONE_ARM_AT_A_TIME) == set(LOWERED_ONE_ARM_AT_A_TIME)
    assert park_module.ONE_ARM_AT_A_TIME == {
        slug: arm for slug, arm in SET_ARM_TYPES.items() if ROBOT_TYPES[slug].lower is not None}
    for arm in park_module.ONE_ARM_AT_A_TIME.values():
        assert ROBOT_TYPES[arm].lower == "release"


def test_park_help_says_how_a_two_arm_set_is_lowered() -> None:
    from typer.testing import CliRunner

    from monorobot.cli.main import app as cli_app

    result = CliRunner().invoke(cli_app, ["robot", "park", "--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0
    # Typer 0.29 may wrap a help line at a hyphen ("two-" then "arm"): join such a break back.
    text = re.sub(r"(\w)- (\w)", r"\1-\2", " ".join(result.output.split()))
    assert ("A two-arm set (hf_so101_bimanual) is lowered one arm at a time: park each arm as hf_so101_follower "
            "with its own --port and its own calibration id as --robot-id, or lower the set from the app.") in text
    assert "for a two-arm set, each arm's own type" in text
    assert "any arm whose type has a Lower" in text and "its own driver" in text


@pytest.mark.parametrize("name", ["on_exit", "connect_mode", "robot_id"])
def test_settings_park_sets_itself_are_refused(stdin, tmp_path, name) -> None:
    error = _refusal(stdin, "sim_so101_follower", kwargs={"state_dir": str(tmp_path), name: "hold"})
    assert error["code"] == "bad_request" and name in error["message"]


def test_a_real_arm_needs_its_port(monkeypatch, stdin) -> None:
    past_the_interlock(monkeypatch, "monorobot.hal.park")
    _no_port_opened(monkeypatch)
    error = _refusal(stdin, "hf_so101_follower")
    assert error["code"] == "bad_request" and "--port" in error["message"]


@pytest.mark.parametrize(("raised", "code"), [("busy", "port_busy"), ("gone", "port_gone"), ("other", "port_busy")])
def test_a_port_that_cant_be_opened_is_named(monkeypatch, stdin, raised, code) -> None:
    from monorobot.detect.serial_open import PortBusy, PortError, PortGone

    past_the_interlock(monkeypatch, "monorobot.hal.park")
    port = "/dev/cu.not-opened"
    errors = {"busy": PortBusy(port, "Another program is using it."), "gone": PortGone(port, "It is not there."),
              "other": PortError(port, "permission denied")}

    def fail(*args, **kwargs):
        raise errors[raised]

    monkeypatch.setattr("monorobot.detect.serial_open.open_quiet", fail)
    built = []
    monkeypatch.setattr("monorobot.hal.registry.load_adapter", lambda *a, **kw: built.append(kw))
    error = _refusal(stdin, "hf_so101_follower", port=port)
    assert error["code"] == code
    assert built == []


def test_park_is_listed_with_its_events_and_codes() -> None:
    assert park_module.EVENTS == ("connected", "lowering", "released", "lowered", "stopped", "error")
    assert {"sim_only", "port_busy", "holding", "partly_released"} <= set(park_module.ERROR_CODES)


def test_the_simulated_followers_events_are_todays_to_the_byte(held, stdin) -> None:
    seen: list[dict] = []
    real = park_module._settings

    def recording(*args, **kwargs):
        settings = real(*args, **kwargs)
        seen.append(dict(settings))
        return settings

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(park_module, "_settings", recording)
        code, events = _park(stdin, held)
    assert code == 0
    assert list(events) == [{"event": "connected"}, {"event": "lowering"}, {"event": "released"}]
    assert seen == [{"robot_id": ROBOT_ID, "connect_mode": "attach", "on_exit": "rest", "state_dir": str(held),
                     "time_scale": 20.0}]


@pytest.fixture
def toys(monkeypatch):
    """The two toy rows and classes, past the interlock, with every way to open a port refused and recorded."""
    import types

    import serial

    from monorobot.detect import serial_open, so101
    from tests.robots import lower_toys

    lower_toys.install(monkeypatch)
    monkeypatch.setattr("monorobot.hal.registry._check_sim_only", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(park_module, "switches", types.SimpleNamespace(sim_only=lambda: False,
                                                                       SIM_ONLY_ENV="MONOROBOT_SIM_ONLY"))
    world = types.SimpleNamespace(opened=[], asked=[], busy=None, toys=lower_toys)

    def opener(name):
        def refuse(*args, **kwargs):
            world.opened.append(name)
            raise AssertionError(f"{name} may not be called")
        return refuse

    monkeypatch.setattr(serial_open, "open_quiet", opener("open_quiet"))
    monkeypatch.setattr(serial_open, "_open_port", opener("_open_port"))
    monkeypatch.setattr(so101, "probe", opener("probe"))
    monkeypatch.setattr(serial, "Serial", opener("serial.Serial"))

    def held_by_another(port):
        world.asked.append(port)
        return world.busy

    monkeypatch.setattr(serial_open, "held_by_another", held_by_another)
    return world


def _lower(stdin, slug: str, **kwargs) -> tuple[int, Events]:
    from tests.robots.lower_toys import SETTINGS

    events = Events()
    settings = dict(SETTINGS[slug])
    port = settings.pop("port", None)
    settings.update(kwargs.pop("kwargs", {}))
    kwargs.setdefault("port", port)
    code = park(slug, robot_id="toy-1", kwargs=settings, emit=events.append, stdin=stdin["read"], exit_now=None,
                **kwargs)
    return code, events


def test_a_release_arm_is_lowered_by_its_driver_then_released(toys, stdin) -> None:
    from tests.robots.lower_toys import RELEASE, REST, toy_bench

    code, events = _lower(stdin, RELEASE)
    assert code == 0
    assert list(events) == [{"event": "connected"}, {"event": "lowering", "most_s": 5.0}, {"event": "released"}]
    arm = toy_bench()
    assert np.allclose(arm.joints, REST) and arm.motors == [False, False, False]
    assert toys.asked == ["/dev/cu.toyarm"] and toys.opened == []


def test_a_hold_arm_is_lowered_and_its_controller_keeps_holding_it(toys, stdin) -> None:
    from tests.robots.lower_toys import HOLD, REST, toy_bench

    code, events = _lower(stdin, HOLD)
    assert code == 0
    assert events.names() == ["connected", "lowering", "lowered"]
    arm = toy_bench()
    assert np.allclose(arm.joints, REST) and arm.motors == [True, True, True]
    assert toys.asked == [] and toys.opened == []                    # no port: an arm added by its address


def test_the_second_path_gives_the_driver_no_setting_of_the_fold(toys, stdin, monkeypatch) -> None:
    from monorobot.hal import registry
    from tests.robots.lower_toys import RELEASE

    built: list[dict] = []
    load = registry.load_adapter

    def recording(name, isolate, **kwargs):
        built.append(dict(kwargs))
        return load(name, isolate=isolate, **kwargs)

    monkeypatch.setattr(registry, "load_adapter", recording)
    code, _events = _lower(stdin, RELEASE, kwargs={"bench": "default"})
    assert code == 0
    assert built == [{"port": "/dev/cu.toyarm", "bench": "default"}]


def test_a_stop_mid_lower_leaves_the_arm_holding_where_it_stopped(toys, stdin) -> None:
    from tests.robots.lower_toys import RELEASE, REST, TARGET, toy_bench

    arm = toy_bench()
    arm.tick_s = 0.05                                       # about 1.5 s to rest
    result: dict = {}
    events = Events()
    lowering = threading.Event()

    def emit(event: dict) -> None:
        events.append(event)
        if event["event"] == "lowering":
            lowering.set()

    def run() -> None:
        result["code"] = park(RELEASE, robot_id="toy-1", port="/dev/cu.toyarm", emit=emit, stdin=stdin["read"],
                              exit_now=None)

    thread = threading.Thread(target=run)
    thread.start()
    assert lowering.wait(10)
    arm.recorder.wait_for(lambda sent: sent.moves, timeout=5)
    time.sleep(0.2)
    os.close(stdin["write"])
    thread.join(timeout=10)
    assert result["code"] == EXIT_STOPPED
    assert events.names() == ["connected", "lowering", "stopped"]
    assert arm.motors == [True, True, True]
    assert not np.allclose(arm.joints, REST, atol=0.05) and not np.allclose(arm.joints, TARGET, atol=0.05)
    mark = arm.recorder.mark()
    time.sleep(0.2)
    arm.recorder.assert_still_since(mark)


def _stop_when(monkeypatch) -> threading.Event:
    """Set once the toy has had its emergency_stop(): the Stop has reached the driver."""
    from tests.robots.lower_toys import ToyReleaseArm

    reached = threading.Event()
    stop = ToyReleaseArm.emergency_stop

    def stop_and_say(self) -> None:
        stop(self)
        reached.set()

    monkeypatch.setattr(ToyReleaseArm, "emergency_stop", stop_and_say)
    return reached


def _assert_never_moved(code: int, events: Events) -> None:
    from tests.robots.lower_toys import TARGET, toy_bench

    arm = toy_bench()
    assert code == EXIT_STOPPED
    assert events.names() == ["connected", "lowering", "stopped"]
    assert arm.recorder.motion_since(0) == [], "the arm moved after the Stop"
    assert np.allclose(arm.joints, TARGET) and arm.motors == [True, True, True]


def test_a_stop_as_the_lower_is_announced_moves_nothing(toys, stdin, monkeypatch) -> None:
    """Serve may close stdin just as it reads the lowering event: the arm then never moves, and stays held."""
    from tests.robots.lower_toys import RELEASE

    reached = _stop_when(monkeypatch)
    events = Events()

    def emit(event: dict) -> None:
        events.append(event)
        if event["event"] == "lowering":
            os.close(stdin["write"])
            assert reached.wait(5)

    code = park(RELEASE, robot_id="toy-1", port="/dev/cu.toyarm", emit=emit, stdin=stdin["read"], exit_now=None)
    _assert_never_moved(code, events)


def test_a_stop_as_the_driver_begins_its_lower_moves_nothing(toys, stdin, monkeypatch) -> None:
    """Past the helper's last look, the Stop still reaches the driver, which latches it and moves nothing."""
    from tests.robots.lower_toys import RELEASE, ToyReleaseArm

    reached = _stop_when(monkeypatch)
    lower = ToyReleaseArm.lower_to_rest

    def stop_first(self) -> bool:
        os.close(stdin["write"])
        assert reached.wait(5)
        return lower(self)

    monkeypatch.setattr(ToyReleaseArm, "lower_to_rest", stop_first)
    code, events = _lower(stdin, RELEASE)
    _assert_never_moved(code, events)


def test_a_blocked_path_moves_nothing_and_says_why(toys, stdin) -> None:
    from monorobot.hal.rest_path import WORDS_START_OUTSIDE
    from tests.robots.lower_toys import RELEASE, toy_bench

    arm = toy_bench()
    arm.hold_at([2.5, 0.0, 0.0])                           # outside its limits
    code, events = _lower(stdin, RELEASE)
    assert code == 1
    assert events.names() == ["connected", "lowering", "error"]
    assert (events[-1]["code"], events[-1]["message"]) == ("holding", WORDS_START_OUTSIDE)
    assert arm.recorder.sent == [] and arm.motors == [True, True, True]


def test_a_servo_that_stays_on_is_partly_released(toys, stdin) -> None:
    from tests.robots.lower_toys import RELEASE, toy_bench

    toy_bench().stuck = 1
    code, events = _lower(stdin, RELEASE)
    assert code == 1
    assert events[-1] == {"event": "error", "code": "partly_released", "message": "some of its motors stayed on"}
    assert toy_bench().motors == [False, True, False]


@pytest.mark.parametrize(("when", "names"), [
    ("connect", ["error"]),
    ("lower", ["connected", "lowering", "error"]),
])
def test_motors_that_dont_answer_are_named(toys, stdin, when, names) -> None:
    from tests.robots.lower_toys import RELEASE, toy_bench

    toy_bench().silent = when
    code, events = _lower(stdin, RELEASE)
    assert code == 1
    assert events.names() == names and events[-1]["code"] == "motors_unreachable"
    assert toy_bench().motors == [True, True, True]


def test_an_exception_from_the_lower_stops_the_arm_and_fails(toys, stdin) -> None:
    from tests.robots.lower_toys import HOLD, toy_bench

    arm = toy_bench()
    arm.raises = "the toy broke"
    code, events = _lower(stdin, HOLD)
    assert code == 1
    assert events.names() == ["connected", "lowering", "error"]
    assert events[-1]["code"] == "failed" and "the toy broke" in events[-1]["message"]
    assert [sent.what for sent in arm.recorder.sent] == ["hold_here"] and arm.motors == [True, True, True]


def test_a_port_another_program_holds_is_named_without_opening_it(toys, stdin) -> None:
    from monorobot.detect.serial_open import PortBusy
    from tests.robots.lower_toys import RELEASE, toy_bench

    toys.busy = PortBusy("/dev/cu.toyarm", "Another program is using /dev/cu.toyarm.")
    code, events = _lower(stdin, RELEASE)
    assert code == 1
    assert events == [{"event": "error", "code": "port_busy",
                       "message": "Another program is using /dev/cu.toyarm. Quit it, then try again."}]
    assert toys.opened == [] and toy_bench().recorder.sent == []


def test_a_rest_pose_is_refused_on_the_second_path(toys, stdin) -> None:
    from tests.robots.lower_toys import RELEASE

    code, events = _lower(stdin, RELEASE, rest_pose_deg=[0.0, -90.0, 90.0])
    assert code == 1 and events.names() == ["error"]
    assert events[0]["code"] == "bad_request" and "this arm's rest pose is its driver's" in events[0]["message"]


@pytest.mark.parametrize("name", ["on_exit", "connect_mode", "robot_id", "rest_pose_deg"])
def test_the_second_path_refuses_the_fold_settings_too(toys, stdin, name) -> None:
    from tests.robots.lower_toys import HOLD

    code, events = _lower(stdin, HOLD, kwargs={name: "x"})
    assert code == 1 and events[0]["code"] == "bad_request" and name in events[0]["message"]


def test_a_usb_arm_on_the_second_path_needs_its_port(toys, stdin) -> None:
    from tests.robots.lower_toys import RELEASE

    code, events = _lower(stdin, RELEASE, port=None)
    assert code == 1 and events[0]["code"] == "bad_request" and "--port" in events[0]["message"]


@pytest.mark.parametrize("change", [{"LOWER": None}, {"LOWER": "drop"}, {"HOLD_NEEDS_THE_PROCESS": True}])
def test_a_class_without_a_lower_of_its_own_is_refused(toys, stdin, change) -> None:
    from tests.robots.lower_toys import RELEASE, ToyReleaseArm

    with pytest.MonkeyPatch.context() as patch:
        for name, value in change.items():
            patch.setattr(ToyReleaseArm, name, value)
        code, events = _lower(stdin, RELEASE)
    assert code == 1 and events[0]["code"] == "bad_request"
    assert "can't take over a holding arm" in events[0]["message"]


REFUSED = "Another program is connected to the arm. Close it, then try again."
NOT_SAID = "said by the driver, but not as the reason of this error"


def test_the_drivers_reason_for_not_lowering_is_in_lower_words_too(toys, stdin) -> None:
    from monorobot.hal.rest_path import WORDS_START_OUTSIDE
    from tests.robots.lower_toys import RELEASE, toy_bench

    toy_bench().hold_at([2.5, 0.0, 0.0])                   # outside its limits: its driver says so and moves nothing
    code, events = _lower(stdin, RELEASE)
    assert code == 1
    assert events[-1] == {"event": "error", "code": "holding", "message": WORDS_START_OUTSIDE,
                          "lower_words": WORDS_START_OUTSIDE}


@pytest.mark.parametrize("words", [None, "", "   ", 7])
def test_a_lower_that_fails_with_no_reason_from_its_driver_gets_the_helpers_words_and_no_key(
    toys, stdin, monkeypatch, words,
) -> None:
    from tests.robots.lower_toys import RELEASE, ToyReleaseArm

    def gives_up(self) -> bool:
        self.lower_words = words
        return False

    monkeypatch.setattr(ToyReleaseArm, "lower_to_rest", gives_up)
    code, events = _lower(stdin, RELEASE)
    assert code == 1
    assert events[-1] == {"event": "error", "code": "holding", "message": park_module.HOLDING_WORDS}


def test_a_driver_that_says_why_it_could_not_connect_is_passed_on(toys, stdin, monkeypatch) -> None:
    from tests.robots.lower_toys import HOLD, ToyHoldArm, toy_bench

    def refused(self) -> bool:
        self.lower_words = f"  {REFUSED}\n"
        return False

    monkeypatch.setattr(ToyHoldArm, "_do_connect", refused)
    code, events = _lower(stdin, HOLD)
    assert code == 1
    assert list(events) == [{"event": "error", "code": "connect_failed", "message": REFUSED, "lower_words": REFUSED}]
    assert toy_bench().recorder.sent == []


def test_a_failed_connect_with_no_reason_from_its_driver_keeps_the_helpers_words(toys, stdin, monkeypatch) -> None:
    from tests.robots.lower_toys import HOLD, ToyHoldArm

    monkeypatch.setattr(ToyHoldArm, "_do_connect", lambda self: False)
    code, events = _lower(stdin, HOLD)
    assert code == 1
    assert list(events) == [{"event": "error", "code": "connect_failed",
                             "message": "could not take over toy_lower_hold toy-1; the log says why"}]


def _connect_raises(monkeypatch, toys) -> str:
    from tests.robots.lower_toys import ToyReleaseArm

    def breaks(self) -> bool:
        self.lower_words = NOT_SAID
        raise RuntimeError("the link broke")

    monkeypatch.setattr(ToyReleaseArm, "_do_connect", breaks)
    return "connect_failed"


def _lower_raises(monkeypatch, toys) -> str:
    from tests.robots.lower_toys import ToyReleaseArm

    def breaks(self) -> bool:
        self.lower_words = NOT_SAID
        raise RuntimeError("the toy broke")

    monkeypatch.setattr(ToyReleaseArm, "lower_to_rest", breaks)
    return "failed"


def _silent_mid_lower(monkeypatch, toys) -> str:
    toys.toys.toy_bench().silent = "lower"                 # its driver says "its motors stopped answering"
    return "motors_unreachable"


def _partly_released(monkeypatch, toys) -> str:
    toys.toys.toy_bench().stuck = 1                        # its driver says "some of its motors stayed on"
    return "partly_released"


def _port_held(monkeypatch, toys) -> str:
    from monorobot.detect.serial_open import PortBusy

    toys.busy = PortBusy("/dev/cu.toyarm", "Another program is using /dev/cu.toyarm.")
    return "port_busy"


@pytest.mark.parametrize("fail", [_connect_raises, _lower_raises, _silent_mid_lower, _partly_released, _port_held])
def test_no_other_error_carries_lower_words_whatever_the_driver_set(toys, stdin, monkeypatch, fail) -> None:
    """Only an arm that was not lowered and holds as it was, for a reason its driver gave, gets the key: never an
    exception's text, the helper's own words, or the words of an arm that may no longer hold."""
    from tests.robots.lower_toys import RELEASE

    expected = fail(monkeypatch, toys)
    code, events = _lower(stdin, RELEASE)
    assert code == 1
    assert (events[-1]["event"], events[-1]["code"]) == ("error", expected)
    assert all("lower_words" not in event for event in events)
    assert NOT_SAID not in json.dumps(list(events))


PARTLY_ON = "Some servos have torque on and some do not: support the arm, then switch its power off and on."


def test_a_connect_refused_for_its_motors_passes_the_drivers_sentence_on(toys, stdin, monkeypatch) -> None:
    """Some motors on and some off: the driver refuses the arm, and its sentence replaces the helper's words."""
    from tests.robots.lower_toys import RELEASE, ToyReleaseArm, toy_bench

    def partly_on(self) -> bool:
        self.lower_words, self.motors_unreachable = PARTLY_ON, True
        return False

    monkeypatch.setattr(ToyReleaseArm, "_do_connect", partly_on)
    code, events = _lower(stdin, RELEASE)
    assert code == 1
    assert list(events) == [{"event": "error", "code": "motors_unreachable", "message": PARTLY_ON,
                             "lower_words": PARTLY_ON}]
    assert toy_bench().recorder.sent == []


def test_a_connect_refused_for_its_motors_with_no_sentence_keeps_the_helpers_words(toys, stdin) -> None:
    from tests.robots.lower_toys import RELEASE, toy_bench

    toy_bench().silent = "connect"                         # its driver sets no words
    code, events = _lower(stdin, RELEASE)
    assert code == 1
    assert list(events) == [{"event": "error", "code": "motors_unreachable",
                             "message": "the motors of toy_lower_release toy-1 don't answer: check the arm's power "
                                        "supply and its cable"}]


def test_a_stop_and_a_fold_that_holds_carry_no_lower_words(toys, stdin, monkeypatch) -> None:
    from tests.robots.lower_toys import RELEASE, ToyReleaseArm

    class StuckArm:
        """A driver of the fold path that has ``lower_words`` all the same: that path never reads them."""

        SIMULATED = True
        lower_words = NOT_SAID

        def __init__(self, robot_id: str, *, connect_mode: str = "configure", on_exit: str = "rest") -> None:
            self.exit_effect = None

        def connect(self) -> bool:
            return True

        def emergency_stop(self) -> None:
            pass

        def disconnect(self) -> None:
            self.exit_effect = "hold"

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("monorobot.hal.registry.get_adapter_class", lambda name: StuckArm)
        patch.setattr("monorobot.hal.registry.load_adapter", lambda name, isolate, **kw: StuckArm(**kw))
        events = Events()
        code = park("stuck_arm", robot_id=ROBOT_ID, emit=events.append, stdin=stdin["read"], exit_now=None)
    assert code == 1
    assert events[-1] == {"event": "error", "code": "holding", "message": park_module.HOLDING_WORDS}

    # A Stop as the driver begins its lower: it returns False with its stopped words, and the helper says stopped.
    reached = _stop_when(monkeypatch)
    lower = ToyReleaseArm.lower_to_rest

    def stop_first(self) -> bool:
        os.close(stdin["write"])
        assert reached.wait(5)
        return lower(self)

    monkeypatch.setattr(ToyReleaseArm, "lower_to_rest", stop_first)
    code, events = _lower(stdin, RELEASE)
    assert code == EXIT_STOPPED
    assert list(events) == [{"event": "connected"}, {"event": "lowering", "most_s": 5.0}, {"event": "stopped"}]


MADE_UP = "made_up_arm"


def _use(monkeypatch, arm):
    """Make ``park`` take ``arm`` as the driver of the type ``MADE_UP``: a class of this file, never a real robot."""
    monkeypatch.setattr("monorobot.hal.registry.get_adapter_class", lambda name: type(arm))
    monkeypatch.setattr("monorobot.hal.registry.load_adapter", lambda name, isolate, **settings: arm)
    return arm


def _park_made_up(stdin) -> tuple[int, Events]:
    events = Events()
    code = park(MADE_UP, robot_id="toy-1", emit=events.append, stdin=stdin["read"], exit_now=None)
    return code, events


def _stop_by(how: str, stdin) -> Callable[[], None]:
    """What a person does to stop the helper: serve closes its stdin, a terminal sends Ctrl+C or a ``kill``."""
    if how == "stdin":
        return lambda: os.close(stdin["write"])
    if how == "kill":
        return lambda: signal.raise_signal(signal.SIGTERM)
    return lambda: signal.raise_signal(signal.SIGINT)


class _ConnectingArm:
    """A toy arm its own driver lowers, whose connect waits for a controller that does not answer: ``ends`` says how
    that connect ends. A stop while it waits ends the wait at once, as a real driver's does."""

    SIMULATED = True
    LOWER = "hold"
    HOLD_NEEDS_THE_PROCESS = False
    LOWER_MOST_S = 5.0
    STOPPED = "A stop came while connecting."
    NO_ANSWER = "Its controller does not answer. Check its cable, then try again."

    def __init__(self) -> None:
        self.ends = "false"
        self.wait_s = 10.0
        self.on_connect: Callable[[], None] = lambda: None
        self.stops_while_connecting = 0
        self.stops_once_connected = 0
        self.lowers = 0
        self.connected = False
        self.lower_words: str | None = None
        self.motors_unreachable = False
        self._stop = threading.Event()

    def connect(self) -> bool:
        self.on_connect()
        stopped = self._stop.wait(self.wait_s)
        if self.ends == "connects":
            self.connected = True
            return True
        if self.ends == "raises":
            raise RuntimeError("a stop came while connecting" if stopped else "the controller did not answer")
        if self.ends == "words":
            self.lower_words = self.STOPPED if stopped else self.NO_ANSWER
        if self.ends == "silent":
            self.motors_unreachable = True
        return False

    def emergency_stop(self) -> None:
        if self.connected:
            self.stops_once_connected += 1
        else:
            self.stops_while_connecting += 1
        self._stop.set()

    def lower_to_rest(self) -> bool:
        self.lowers += 1
        return True

    def disconnect(self) -> None:
        self.connected = False


@pytest.mark.parametrize("how", ["stdin", "ctrl_c"])
@pytest.mark.parametrize("ends", ["false", "words", "raises"])
def test_a_stop_while_the_driver_connects_is_a_stop_not_a_failed_connect(monkeypatch, stdin, ends, how) -> None:
    """The person who pressed Stop is not told the arm could not be reached: one event, ``stopped``, and exit 70,
    whatever the driver's connect made of the stop (False, False with its own words, an exception)."""
    arm = _use(monkeypatch, _ConnectingArm())
    arm.ends = ends
    arm.on_connect = _stop_by(how, stdin)
    code, events = _park_made_up(stdin)
    assert code == EXIT_STOPPED
    assert list(events) == [{"event": "stopped"}]
    assert (arm.stops_while_connecting, arm.stops_once_connected, arm.lowers) == (1, 0, 0)


@pytest.mark.parametrize("how", ["stdin", "ctrl_c"])
def test_the_terminal_says_a_stop_before_the_take_over_did_not_lower_the_arm(monkeypatch, stdin, capsys,
                                                                             how) -> None:
    """In a terminal, a stop while the driver still connects, whose connect then fails, does not say the arm holds
    with its torque on: nothing took the arm over, and nothing says how it is (it may be off, or out of reach)."""
    from monorobot.cli.robot import _park_printer

    arm = _use(monkeypatch, _ConnectingArm())
    arm.ends = "raises"
    arm.on_connect = _stop_by(how, stdin)
    code = park(MADE_UP, robot_id="toy-1", emit=_park_printer(MADE_UP, "toy-1"), stdin=stdin["read"],
                exit_now=None)
    assert code == EXIT_STOPPED
    printed = capsys.readouterr()
    assert printed.err == "warning: stopped before the arm was taken over, so it was not lowered\n"
    assert printed.out == "" and "torque" not in printed.err


def test_the_terminal_says_a_stop_after_the_take_over_holds_the_arm(capsys) -> None:
    from monorobot.cli.robot import _park_printer

    emit = _park_printer(MADE_UP, "toy-1")
    for event in ({"event": "connected"}, {"event": "lowering", "most_s": 5.0}, {"event": "stopped"}):
        emit(event)
    printed = capsys.readouterr()
    assert printed.out == (f"Took over {MADE_UP} toy-1: it holds as it was.\n"
                           "Lowering it to rest, slowly. Press Ctrl+C to stop it where it is.\n")
    assert printed.err == "warning: stopped: the arm holds where it is, torque on\n"
    emit({"event": "stopped"})
    assert capsys.readouterr().err == "warning: stopped: the arm holds where it is, torque on\n"


def test_the_terminal_says_a_limp_arm_stopped_before_its_motors_came_on_lies_as_it_was(capsys) -> None:
    """The helper's ``stopped`` with ``engaged: false``: nothing turned the arm's motors on, so the terminal never
    says it holds with torque on."""
    from monorobot.cli.robot import _park_printer

    emit = _park_printer(MADE_UP, "toy-1")
    for event in ({"event": "connected"}, {"event": "stopped", "engaged": False}):
        emit(event)
    printed = capsys.readouterr()
    assert printed.err == "warning: stopped before its motors came on: it lies as it was, motors off\n"
    assert "torque on" not in printed.err and "holds" not in printed.err


SILENT = {"event": "error", "code": "motors_unreachable",
          "message": f"the motors of {MADE_UP} toy-1 don't answer: check the arm's power supply and its cable"}


@pytest.mark.parametrize("how", ["stdin", "ctrl_c"])
def test_motors_found_silent_are_still_said_after_a_stop(monkeypatch, stdin, how) -> None:
    """An arm whose motors don't answer may not hold, and ``stopped`` would not say so."""
    arm = _use(monkeypatch, _ConnectingArm())
    arm.ends = "silent"
    arm.on_connect = _stop_by(how, stdin)
    code, events = _park_made_up(stdin)
    assert code == 1
    assert list(events) == [SILENT]
    assert (arm.stops_while_connecting, arm.lowers) == (1, 0)


@pytest.mark.parametrize(("ends", "error"), [
    ("false", {"event": "error", "code": "connect_failed",
               "message": f"could not take over {MADE_UP} toy-1; the log says why"}),
    ("words", {"event": "error", "code": "connect_failed", "message": _ConnectingArm.NO_ANSWER,
               "lower_words": _ConnectingArm.NO_ANSWER}),
    ("raises", {"event": "error", "code": "connect_failed", "message": "RuntimeError: the controller did not answer"}),
    ("silent", SILENT),
])
def test_a_connect_that_fails_with_no_stop_is_still_a_failed_connect(monkeypatch, stdin, ends, error) -> None:
    arm = _use(monkeypatch, _ConnectingArm())
    arm.ends, arm.wait_s = ends, 0.0
    code, events = _park_made_up(stdin)
    assert code == 1
    assert list(events) == [error]
    assert (arm.stops_while_connecting, arm.stops_once_connected, arm.lowers) == (0, 0, 0)


@pytest.mark.parametrize("how", ["stdin", "ctrl_c"])
def test_a_stop_while_a_connect_that_succeeds_is_sent_again_once_connected_and_nothing_moves(
    monkeypatch, stdin, how,
) -> None:
    arm = _use(monkeypatch, _ConnectingArm())
    arm.ends = "connects"
    arm.on_connect = _stop_by(how, stdin)
    code, events = _park_made_up(stdin)
    assert code == EXIT_STOPPED
    assert list(events) == [{"event": "connected"}, {"event": "stopped"}]
    assert (arm.stops_while_connecting, arm.stops_once_connected, arm.lowers) == (1, 1, 0)


class _OneAtATimeArm:
    """A toy arm whose driver sends one thing at a time, as a driver that talks to a controller does: a move holds
    ``_send`` until the arm has answered it, and the stop needs ``_send`` too. ``in_send`` runs inside a move, while
    the lock is held."""

    SIMULATED = True
    LOWER = "hold"
    HOLD_NEEDS_THE_PROCESS = False
    LOWER_MOST_S = 5.0
    MOVES = 3
    # How long the arm takes over one move. A stop ends the wait at once.
    MOVE_S = 1.0
    # How long the stop waits for the lock. A real driver waits for ever; the toy gives up so a wrong thread fails fast.
    GIVE_UP_S = 1.0

    def __init__(self) -> None:
        self._send = threading.Lock()
        self._stopped = False
        self._move_ended = threading.Event()
        self.sent: list[str] = []
        self.stopped_on_the_main_thread: list[bool] = []
        self.in_send: Callable[[int], None] = lambda move: None
        self.lower_words: str | None = None

    def connect(self) -> bool:
        return True

    def disconnect(self) -> None:
        self.sent.append("close")

    def emergency_stop(self) -> None:
        self.stopped_on_the_main_thread.append(threading.current_thread() is threading.main_thread())
        if not self._send.acquire(timeout=self.GIVE_UP_S):
            self.sent.append("stop not sent")
            return
        try:
            self._stopped = True
            self.sent.append("stop")
        finally:
            self._send.release()
        self._move_ended.set()

    def lower_to_rest(self) -> bool:
        for move in range(self.MOVES):
            with self._send:
                if self._stopped:
                    break
                self.sent.append("move")
                self.in_send(move)                      # the arm has yet to answer: the lock is held
            self._move_ended.wait(self.MOVE_S)          # the move itself, the lock free: a stop ends the wait
        if self._stopped:
            self.lower_words = "It was stopped, so it holds where it is."
            return False
        return True


@pytest.mark.parametrize("how", ["ctrl_c", "kill", "stdin"])
def test_a_stop_inside_a_lower_that_holds_the_lock_the_stop_needs_still_stops_the_arm(monkeypatch, stdin, how) -> None:
    """A stop run on the thread inside ``lower_to_rest()`` would wait for ever on the lock ``emergency_stop()`` needs.
    On a thread of its own it gets the lock as soon as the send under way is answered."""
    arm = _use(monkeypatch, _OneAtATimeArm())
    stop = _stop_by(how, stdin)
    arm.in_send = lambda move: stop() if move == 0 else None
    code, events = _park_made_up(stdin)
    assert code == EXIT_STOPPED
    assert events.names() == ["connected", "lowering", "stopped"]
    assert arm.sent == ["move", "stop", "close"], "the stop reached the arm, and nothing moved it after"
    assert arm.stopped_on_the_main_thread == [False]


class _BusArm:
    """A toy arm on a serial bus, in the shape of the arms with smart servos: every packet takes the bus lock, which
    is re-entrant, and the servo maker's SDK refuses a packet while another is under way (its port is in use). The
    arm is blocked on its way down, so it pushes for as long as its goal is not where it is. ``in_read`` runs inside
    a read, while the port is in use."""

    SIMULATED = True
    LOWER = "release"
    HOLD_NEEDS_THE_PROCESS = False
    LOWER_MOST_S = 5.0
    HERE, REST = 0.5, 0.0
    # How long the lower waits for the arm at its rest pose, where it never gets.
    ARRIVE_S = 5.0

    def __init__(self) -> None:
        self._bus = threading.RLock()
        self._in_use = False
        self._stops = 0
        self.open = False
        self.present, self.goal = self.HERE, self.HERE
        self.reads = 0
        self.refused = 0
        self.holds_not_written = 0
        self.in_read: Callable[[int], None] = lambda count: None
        self.lower_words: str | None = None

    def _packet(self, work: Callable[[], float]) -> float:
        with self._bus:
            if not self.open:
                raise RuntimeError("the port is closed")
            if self._in_use:
                self.refused += 1
                raise RuntimeError("the port is in use")
            self._in_use = True
            try:
                return work()
            finally:
                self._in_use = False

    def _read(self) -> float:
        def work() -> float:
            self.reads += 1
            self.in_read(self.reads)
            return self.present

        return self._packet(work)

    def _write_goal(self, goal: float) -> None:
        def work() -> float:
            self.goal = goal
            return goal

        self._packet(work)

    def connect(self) -> bool:
        self.open = True
        return True

    def disconnect(self) -> None:
        with self._bus:
            self.open = False

    def emergency_stop(self) -> None:
        self._stops += 1                                # counted first: the lower's next look sees it
        try:
            with self._bus:
                self._write_goal(self._read())          # the hold: its goal where it is
        except RuntimeError:
            self.holds_not_written += 1                 # a real driver logs it: each servo keeps its last goal

    def lower_to_rest(self) -> bool:
        stops = self._stops
        self._write_goal(self.REST)
        deadline = time.monotonic() + self.ARRIVE_S
        while self._stops == stops and time.monotonic() < deadline:
            if abs(self._read() - self.REST) < 0.01:
                return True
            time.sleep(0.005)
        if self._stops == stops:
            self._write_goal(self._read())              # not there in time: it holds where it is
            self.lower_words = "It couldn't reach its rest pose in time, so it holds where it is."
        else:
            self.lower_words = "It was stopped, so it holds where it is."
        return False


@pytest.mark.parametrize("how", ["ctrl_c", "kill", "stdin"])
def test_a_stop_inside_a_bus_packet_of_the_lower_still_writes_the_hold(monkeypatch, stdin, how) -> None:
    """The lock is re-entrant, so a stop run on the thread inside a read of ``lower_to_rest()`` has its packets
    refused and writes no hold. On a thread of its own it waits for the read, writes its hold, then closes."""
    arm = _use(monkeypatch, _BusArm())
    stop = _stop_by(how, stdin)
    arm.in_read = lambda count: stop() if count == 3 else None
    code, events = _park_made_up(stdin)
    assert code == EXIT_STOPPED
    assert events.names() == ["connected", "lowering", "stopped"]
    assert (arm.refused, arm.holds_not_written) == (0, 0)
    assert arm.goal == arm.present == _BusArm.HERE, "a blocked arm must not go on pushing toward its rest pose"
    assert arm.open is False


class _SlowStopArm:
    """A toy arm that takes a moment to answer its stop. ``log`` is what its driver did, in order."""

    SIMULATED = True
    LOWER = "hold"
    HOLD_NEEDS_THE_PROCESS = False
    LOWER_MOST_S = 5.0
    STOP_S = 0.3

    def __init__(self) -> None:
        self.log: list[str] = []
        self._stop = threading.Event()
        self.in_lower: Callable[[], None] = lambda: None
        self.lower_words: str | None = None

    def connect(self) -> bool:
        return True

    def disconnect(self) -> None:
        self.log.append("close")

    def emergency_stop(self) -> None:
        self.log.append("stop begins")
        self._stop.set()
        time.sleep(self.STOP_S)                         # the arm's answer to the stop
        self.log.append("stop ends")

    def lower_to_rest(self) -> bool:
        self.in_lower()
        self._stop.wait(10.0)                           # the move: a stop ends it at once
        self.lower_words = "It was stopped, so it holds where it is."
        return False


@pytest.mark.parametrize("how", ["stdin", "ctrl_c", "kill"])
def test_the_driver_is_closed_only_once_a_stop_under_way_has_ended(monkeypatch, stdin, how) -> None:
    """The lower returns as soon as the stop has begun. The helper waits for the stop's own call to return before it
    closes the driver and says ``stopped``: the process never ends in the middle of a stop."""
    arm = _use(monkeypatch, _SlowStopArm())
    arm.in_lower = _stop_by(how, stdin)
    events = Events()

    def emit(event: dict) -> None:
        if event["event"] == "stopped":
            arm.log.append("stopped is said")
        events.append(event)

    code = park(MADE_UP, robot_id="toy-1", emit=emit, stdin=stdin["read"], exit_now=None)
    assert code == EXIT_STOPPED
    assert events.names() == ["connected", "lowering", "stopped"]
    assert arm.log == ["stop begins", "stop ends", "close", "stopped is said"]


class _SlowStopFoldArm:
    """The same on the fold path: a driver that takes the arm over (it takes ``connect_mode``) and folds it in its
    ``disconnect()``, which a stop ends at once. Its stop ends only after the fold has (or 2 s later, when the fold
    can't end while it runs), and a moment after that."""

    SIMULATED = True
    STOP_S = 0.2

    def __init__(self, robot_id: str = "toy-1", *, connect_mode: str = "configure", on_exit: str = "rest") -> None:
        self.log: list[str] = []
        self._stop = threading.Event()
        self._fold_ended = threading.Event()
        self.in_fold: Callable[[], None] = lambda: None
        self.exit_effect: str | None = None

    def connect(self) -> bool:
        return True

    def emergency_stop(self) -> None:
        self.log.append("stop begins")
        self._stop.set()
        self._fold_ended.wait(2.0)
        time.sleep(self.STOP_S)                         # the arm's answer to the stop
        self.log.append("stop ends")

    def disconnect(self) -> None:
        self.in_fold()
        self._stop.wait(10.0)                           # the fold: a stop ends it at once, and the arm holds
        self.exit_effect = "hold"
        self.log.append("fold ends")
        self._fold_ended.set()


@pytest.mark.parametrize("how", ["stdin", "ctrl_c", "kill"])
def test_a_stop_mid_fold_has_ended_before_stopped_is_said(monkeypatch, stdin, how) -> None:
    """A stop during the fold runs beside it, never inside it, and ``stopped`` waits for the stop's own call."""
    arm = _use(monkeypatch, _SlowStopFoldArm())
    arm.in_fold = _stop_by(how, stdin)
    events = Events()

    def emit(event: dict) -> None:
        if event["event"] == "stopped":
            arm.log.append("stopped is said")
        events.append(event)

    code = park(MADE_UP, robot_id="toy-1", emit=emit, stdin=stdin["read"], exit_now=None)
    assert code == EXIT_STOPPED
    assert events.names() == ["connected", "lowering", "stopped"]
    assert arm.log == ["stop begins", "fold ends", "stop ends", "stopped is said"]


@pytest.mark.parametrize("how", ["stdin", "ctrl_c"])
def test_a_stop_that_came_while_connecting_has_ended_before_stopped_is_said(monkeypatch, stdin, how) -> None:
    """The connect gives up as soon as the stop has begun; ``stopped`` waits for the stop's own call to return."""
    log: list[str] = []

    class SlowToStop(_ConnectingArm):
        def emergency_stop(self) -> None:
            log.append("stop begins")
            super().emergency_stop()
            time.sleep(0.3)                             # the arm's answer to the stop
            log.append("stop ends")

    arm = _use(monkeypatch, SlowToStop())
    arm.on_connect = _stop_by(how, stdin)
    events = Events()

    def emit(event: dict) -> None:
        log.append(f"{event['event']} is said")
        events.append(event)

    code = park(MADE_UP, robot_id="toy-1", emit=emit, stdin=stdin["read"], exit_now=None)
    assert code == EXIT_STOPPED
    assert log == ["stop begins", "stop ends", "stopped is said"]


def test_a_kill_after_serves_stop_is_nothing_more(monkeypatch, stdin) -> None:
    """Serve closes stdin first, and sends SIGTERM only EXIT_TIMEOUT_S later, while the helper may still be ending its
    stop. That second stop sends nothing: the driver is stopped once, and the helper still says ``stopped`` and
    exits 70 once the first stop's own call has returned."""
    arm = _use(monkeypatch, _SlowStopArm())
    close = _stop_by("stdin", stdin)
    kill = _stop_by("kill", stdin)

    def stop_twice() -> None:
        close()
        time.sleep(0.1)                                 # the first stop is under way: the arm has yet to answer it
        kill()

    arm.in_lower = stop_twice
    code, events = _park_made_up(stdin)
    assert code == EXIT_STOPPED
    assert events.names() == ["connected", "lowering", "stopped"]
    assert arm.log == ["stop begins", "stop ends", "close"]


class _QuickArm:
    """A toy arm whose Lower ends at once; ``during`` is each signal's handler while it lowers."""

    SIMULATED = True
    LOWER = "release"
    HOLD_NEEDS_THE_PROCESS = False
    LOWER_MOST_S = 5.0

    def __init__(self) -> None:
        self.during: dict[int, object] = {}
        self.lower_words: str | None = None

    def connect(self) -> bool:
        return True

    def lower_to_rest(self) -> bool:
        self.during = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
        return True

    def emergency_stop(self) -> None:
        pass

    def disconnect(self) -> None:
        pass


def test_park_stops_on_ctrl_c_and_sigterm_while_it_runs_then_puts_back_the_handlers_it_found(
        monkeypatch, stdin) -> None:
    before = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    arm = _use(monkeypatch, _QuickArm())
    code, events = _park_made_up(stdin)
    assert (code, events.names()) == (0, ["connected", "lowering", "released"])
    assert all(arm.during[number] is not before[number] for number in before)
    assert {number: signal.getsignal(number) for number in before} == before
    assert park_module.STOP_SIGNALS == {signal.SIGINT: "interrupted", signal.SIGTERM: "terminated"}


class _AtRestThenStoppedArm:
    """A toy arm whose lower gets it to its rest pose (released, or held there by its controller), and a stop that
    comes just as that lower returns True."""

    SIMULATED = True
    LOWER = "release"
    HOLD_NEEDS_THE_PROCESS = False
    LOWER_MOST_S = 5.0

    def __init__(self) -> None:
        self.stops = 0
        self.lower_words: str | None = None
        self.in_lower: Callable[[], None] = lambda: None

    def connect(self) -> bool:
        return True

    def lower_to_rest(self) -> bool:
        self.in_lower()
        time.sleep(0.1)                                 # the stop's thread has begun
        return True

    def emergency_stop(self) -> None:
        self.stops += 1                                 # an arm at rest: nothing moves

    def disconnect(self) -> None:
        pass


@pytest.mark.parametrize("how", ["stdin", "ctrl_c"])
@pytest.mark.parametrize(("lower", "said"), [("release", "released"), ("hold", "lowered")])
def test_a_stop_once_the_arm_is_at_rest_leaves_it_said_as_its_lower_left_it(monkeypatch, stdin, how, lower,
                                                                            said) -> None:
    """The lower had the arm at its rest pose before the stop came, so the stop moved nothing: the helper says
    ``released`` (motors off) or ``lowered`` (its controller holds it there), not ``stopped``."""
    arm = _use(monkeypatch, type("ToyArm", (_AtRestThenStoppedArm,), {"LOWER": lower})())
    arm.in_lower = _stop_by(how, stdin)
    code, events = _park_made_up(stdin)
    assert (code, events.names()) == (0, ["connected", "lowering", said])
    assert arm.stops == 1


def test_ctrl_c_just_before_the_lower_never_starts_it(monkeypatch, stdin) -> None:
    """The Ctrl+C handler only starts the stop's thread, and that thread may be slow to begin. The helper counts
    the stop as come from the handler on: it waits for it, and the lower is never asked for."""
    arm = _use(monkeypatch, _ConnectingArm())
    arm.ends, arm.wait_s = "connects", 0.0
    real_stop = park_module._Stopper.stop

    def slow_to_begin(self, reason: str) -> None:
        time.sleep(0.2)
        real_stop(self, reason)

    monkeypatch.setattr(park_module._Stopper, "stop", slow_to_begin)
    events = Events()

    def emit(event: dict) -> None:
        events.append(event)
        if event["event"] == "connected":
            signal.raise_signal(signal.SIGINT)

    code = park(MADE_UP, robot_id="toy-1", emit=emit, stdin=stdin["read"], exit_now=None)
    assert code == EXIT_STOPPED
    assert list(events) == [{"event": "connected"}, {"event": "stopped"}]
    assert (arm.lowers, arm.stops_once_connected) == (0, 1)


def test_ctrl_c_mid_fold_stops_the_simulated_follower_where_it_is_holding(held, stdin, monkeypatch) -> None:
    """The fold path (the SO-101 family) runs the stop on its own thread too: the arm stops where it is, holding."""
    from monorobot.hal.adapters.sim_so101._arm import SimArm

    set_goal = SimArm.set_goal
    goals = []

    def interrupting(self, joints_deg, gripper=None, **kwargs):
        set_goal(self, joints_deg, gripper, **kwargs)
        goals.append(1)
        if len(goals) == 10:                            # ten goals into the fold: well under way, far from rest
            signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(SimArm, "set_goal", interrupting)
    code, events = _park(stdin, held, time_scale=1.0)
    assert code == EXIT_STOPPED
    assert events.names() == ["connected", "lowering", "stopped"]
    state = _state(held)
    assert (state["torque"], state["held"]) == ("on", True)
    assert not np.allclose(state["joints_deg"], rest_target(np.array(WORK_POSE_DEG), None), atol=1.0)
    time.sleep(0.3)
    assert _state(held)["joints_deg"] == state["joints_deg"]


def _command(state_dir: Path, time_scale: float) -> list[str]:
    return [
        sys.executable, "-m", "monorobot", "robot", "park", "sim_so101_follower", "--robot-id", ROBOT_ID,
        "--kwarg", f"state_dir={state_dir}", "--kwarg", f"time_scale={time_scale}", "--json",
    ]


def test_a_kill_mid_fold_exits_70_holding(held, child_home) -> None:
    """``kill`` (SIGTERM) on a terminal park stops the arm where it is, holding, as Ctrl+C does."""
    child = subprocess.Popen(
        _command(held, 1.0), env=sandboxed_env(child_home), cwd=REPO_ROOT,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    assert child.stdout is not None and child.stdin is not None
    events = []
    for line in child.stdout:
        events.append(json.loads(line)["event"])
        if events[-1] == "lowering":
            break
    time.sleep(0.5)
    child.send_signal(signal.SIGTERM)
    events += [json.loads(line)["event"] for line in child.stdout]
    assert child.wait(timeout=15) == EXIT_STOPPED
    child.stdin.close()
    assert events == ["connected", "lowering", "stopped"]
    state = _state(held)
    assert (state["torque"], state["held"]) == ("on", True)
    assert not np.allclose(state["joints_deg"], rest_target(np.array(WORK_POSE_DEG), None), atol=1.0)
    time.sleep(0.3)
    assert _state(held)["joints_deg"] == state["joints_deg"]


def test_json_events_come_in_order_and_alone_on_stdout(held, child_home) -> None:
    # Closing stdin is a stop, so it stays open until the last event is out.
    child = subprocess.Popen(
        _command(held, 20.0), env=sandboxed_env(child_home), cwd=REPO_ROOT,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert child.stdout is not None and child.stdin is not None and child.stderr is not None
    events = []
    for line in child.stdout:
        events.append(json.loads(line))
        if events[-1]["event"] in ("released", "stopped", "error"):
            break
    child.stdin.close()
    assert child.wait(timeout=30) == 0
    assert child.stdout.read() == ""
    logs = child.stderr.read()
    assert [event["event"] for event in events] == ["connected", "lowering", "released"]
    assert "connected (id=sim-follower-1, connect_mode=attach)" in logs
    assert _state(held)["torque"] == "off"


def test_closing_stdin_mid_fold_exits_70_holding(held, child_home) -> None:
    child = subprocess.Popen(
        _command(held, 1.0), env=sandboxed_env(child_home), cwd=REPO_ROOT,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    assert child.stdout is not None and child.stdin is not None
    events = []
    for line in child.stdout:
        events.append(json.loads(line)["event"])
        if events[-1] == "lowering":
            break
    time.sleep(0.5)
    child.stdin.close()
    events += [json.loads(line)["event"] for line in child.stdout]
    assert child.wait(timeout=15) == EXIT_STOPPED
    assert events == ["connected", "lowering", "stopped"]
    state = _state(held)
    assert (state["torque"], state["held"]) == ("on", True)
    assert not np.allclose(state["joints_deg"], rest_target(np.array(WORK_POSE_DEG), None), atol=1.0)
    time.sleep(0.3)
    assert _state(held)["joints_deg"] == state["joints_deg"]
