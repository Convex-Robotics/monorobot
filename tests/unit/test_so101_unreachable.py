"""An SO-101 whose motors stop answering can't say it holds.

A hold the bus couldn't confirm (the freeze or the fold failed on it) gets one more read at the end; with no answer
the driver says ``unreachable``. A connect whose motors don't answer says so (``motors_unreachable``).
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pytest

from monorobot.detect import so101
from monorobot.hal import park as park_module
from monorobot.hal import proxy
from monorobot.hal.adapters.hf_so101.follower import SO101FollowerAdapter, motors_silent
from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter
from monorobot.hal.adapters.sim_so101._state import read_state, state_path, update_state
from monorobot.hal.park import park
from monorobot.sdk import app as sdk_app

from .test_so101_follower_adapter import (  # noqa: F401 — fixtures
    fake_lerobot,
    instant_moves,
    no_hf_cache_variables,
)
from .test_so101_on_exit import clock, follower  # noqa: F401 — fixtures
from .usb_fakes import past_the_interlock

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


@pytest.fixture
def make(request):
    """``make(**kwargs)``: a connected follower on fake servos, and what lerobot did (``test_so101_on_exit``)."""
    return request.getfixturevalue("follower")


@pytest.fixture
def lerobot(request):
    """The fake lerobot follower (``test_so101_follower_adapter.fake_lerobot``)."""
    return request.getfixturevalue("fake_lerobot")[1]

NO_PACKET = ("Failed to sync read 'Present_Position' from motor IDs [1, 2, 3, 4, 5, 6] after 3 tries. "
             "motor 1: Operation timed out")
MISSING = ("SerialMotorsBus motor check failed on port '/dev/null':\n\nMissing motor IDs:\n  - 1 (expected model: "
           "777)\n  - 2 (expected model: 777)")


def _cut_the_power(arm: SO101FollowerAdapter) -> list[str]:
    """Every read and write on the follower's bus fails as with its supply off. Returns the registers read since."""
    lerobot = arm._follower
    reads: list[str] = []

    def dead(*args, **kwargs):
        reads.append(args[0] if args else "?")
        raise ConnectionError(NO_PACKET)

    lerobot.get_observation.side_effect = dead
    lerobot.send_action.side_effect = dead
    lerobot.bus.sync_read.side_effect = dead
    return reads


def test_a_latched_follower_whose_motors_dont_answer_says_unreachable_not_hold(make, caplog) -> None:
    arm, servos, events = make()
    reads = _cut_the_power(arm)
    with caplog.at_level(logging.WARNING):
        arm._stop_and_latch()                 # the app failed: the SDK latches it; the freeze can't read the arm
        arm.disconnect()
    assert arm.exit_effect == "unreachable"
    assert "Torque_Enable" in reads           # one more read at the end, before the port closed
    assert events[-1] == ("disconnect", False)          # the port closes; no torque write is tried
    assert "SO-101 emergency_stop failed" in caplog.text
    assert "its motors don't answer" in caplog.text and "Support the arm" in caplog.text


def test_a_freeze_that_failed_once_while_the_motors_still_answer_holds(make) -> None:
    """A glitch the stop's freeze ran into, then the motors answer again: the arm holds, and says so."""
    arm, servos, events = make()
    lerobot = arm._follower
    real_read = lerobot.get_observation.side_effect
    calls = {"n": 0}

    def once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError(NO_PACKET)
        return real_read(*args, **kwargs)

    lerobot.get_observation.side_effect = once
    arm._stop_and_latch()
    arm.disconnect()
    assert arm.exit_effect == "hold"


def test_a_healthy_latch_holds_with_no_extra_read(make) -> None:
    arm, servos, events = make()
    arm._stop_and_latch()
    torque_reads = []
    sync_read = arm._follower.bus.sync_read.side_effect

    def counting(name, *args, **kwargs):
        torque_reads.append(name)
        return sync_read(name, *args, **kwargs)

    arm._follower.bus.sync_read.side_effect = counting
    arm.disconnect()
    assert arm.exit_effect == "hold"
    assert "Torque_Enable" not in torque_reads


def test_a_fold_that_fails_on_a_dead_bus_says_unreachable(make, caplog) -> None:
    """``on_exit="rest"`` with the supply cut mid-app: the fold's first read fails, and the end read too."""
    arm, servos, events = make()
    _cut_the_power(arm)
    with caplog.at_level(logging.WARNING):
        arm.disconnect()
    assert arm.exit_effect == "unreachable"
    assert "the move to rest failed" in caplog.text


def test_a_connect_whose_motors_dont_answer_says_so(lerobot) -> None:
    lerobot.bus.connect.side_effect = RuntimeError(MISSING)
    arm = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    assert arm.connect() is False
    assert arm.motors_unreachable is True

    lerobot.bus.connect.side_effect = OSError("[Errno 2] could not open port /dev/null")
    other = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
    assert other.connect() is False
    assert other.motors_unreachable is False


def test_motors_silent_reads_the_causes_too() -> None:
    try:
        try:
            raise ConnectionError(NO_PACKET)
        except ConnectionError as inner:
            raise RuntimeError("SO-101 connect failed") from inner
    except RuntimeError as outer:
        assert motors_silent(outer) is True
    assert motors_silent(RuntimeError(MISSING)) is True
    assert motors_silent(OSError("Resource busy")) is False
    # rustypot's "Timeout error" is a write or flush that failed: the port went away, the motors were not silent.
    assert motors_silent(ConnectionError(
        "Failed to write 'Goal_Position' on id_=1 with '2048' after 1 tries. Timeout error")) is False


def test_the_proxy_and_the_sdk_pass_unreachable_on() -> None:
    assert "unreachable" in proxy.EXIT_EFFECTS
    assert "unreachable" in sdk_app.EXIT_EFFECTS


ROBOT_ID = "sim-follower-1"


def _wait(check, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_a_simulated_power_cut_fails_every_call_and_the_arm_cant_say_it_holds(tmp_path) -> None:
    folder = tmp_path / "sim"
    arm = SimSO101FollowerAdapter(ROBOT_ID, state_dir=folder, time_scale=20.0)
    assert arm.connect()
    assert arm.move_joints(list(np.radians([10.0, -40.0, 20.0, 20.0, 5.0])))
    update_state(state_path(ROBOT_ID, folder), {"powered": False})
    _wait(lambda: arm._arm.unpowered)
    with pytest.raises(ConnectionError, match="Operation timed out"):
        arm.send_teleop_action([0.1] * 5, 0.5)
    with pytest.raises(ConnectionError):
        arm.get_joint_positions()
    arm._stop_and_latch()                                # can't freeze it: nothing answers
    arm.disconnect()
    assert arm.exit_effect == "unreachable"
    state = read_state(state_path(ROBOT_ID, folder))
    assert (state["torque"], state["held"], state["powered"]) == ("off", False, False)   # nothing holds it

    again = SimSO101FollowerAdapter(ROBOT_ID, state_dir=folder, time_scale=20.0, connect_mode="attach")
    assert again.connect() is False                      # "Missing motor IDs"
    assert again.motors_unreachable is True

    update_state(state_path(ROBOT_ID, folder), {"powered": True})
    back = SimSO101FollowerAdapter(ROBOT_ID, state_dir=folder, time_scale=20.0, on_exit="release")
    assert back.connect() is True and back.motors_unreachable is False
    back.disconnect()
    assert back.exit_effect == "release"


def test_a_simulated_power_cut_with_on_exit_release_says_nothing(tmp_path) -> None:
    """Its torque-off write gets no answer either: as on the real arm, it says nothing (serve: may hold)."""
    folder = tmp_path / "sim"
    arm = SimSO101FollowerAdapter(ROBOT_ID, state_dir=folder, time_scale=20.0, on_exit="release")
    assert arm.connect()
    update_state(state_path(ROBOT_ID, folder), {"powered": False})
    _wait(lambda: arm._arm.unpowered)
    arm.disconnect()
    assert arm.exit_effect is None


def test_the_park_helper_names_a_simulated_arm_whose_motors_dont_answer(tmp_path) -> None:
    folder = tmp_path / "sim"
    update_state(state_path(ROBOT_ID, folder), {"type": "sim_so101_follower", "joints_deg": [10.0, -40.0, 20.0,
                                                20.0, 5.0], "torque": "off", "held": False, "powered": False})
    events: list[dict] = []
    began = time.monotonic()
    code = park("sim_so101_follower", robot_id=ROBOT_ID, kwargs={"state_dir": str(folder), "time_scale": 20.0},
                emit=events.append, stdin=open("/dev/null", "rb"), exit_now=None)    # noqa: SIM115
    assert code == 1
    assert [e["event"] for e in events] == ["error"] and events[0]["code"] == "motors_unreachable"
    assert "power supply" in events[0]["message"]
    assert time.monotonic() - began < 2.0


@pytest.mark.parametrize(("answered", "missing"), [([], (1, 2, 3, 4, 5, 6)), (["some"], (6,))])
def test_the_park_helper_asks_a_real_arms_motors_before_it_loads_the_driver(
    monkeypatch, answered, missing,
) -> None:
    past_the_interlock(monkeypatch, "monorobot.hal.park")
    asked: list[str] = []

    def probe(port, **kwargs):
        asked.append(port)
        reason = "incomplete" if answered else "no_answer"
        return so101.ProbeResult(port=port, family=so101.FAMILY, ok=False, reason=reason, missing=missing)

    monkeypatch.setattr(so101, "probe", probe)
    built: list[dict] = []
    monkeypatch.setattr("monorobot.hal.registry.load_adapter", lambda *a, **kw: built.append(kw))
    events: list[dict] = []
    code = park("hf_so101_follower", robot_id="usb-5B3D050214", port="/dev/cu.not-opened", emit=events.append,
                stdin=open("/dev/null", "rb"), exit_now=None)                                       # noqa: SIM115
    assert code == 1 and asked == ["/dev/cu.not-opened"]
    assert events == [{"event": "error", "code": "motors_unreachable", "message": events[0]["message"]}]
    assert f"motors {', '.join(map(str, missing))} on /dev/cu.not-opened don't answer" in events[0]["message"]
    assert built == []                                   # the driver was never loaded, let alone connected


def test_the_park_helper_goes_on_when_every_motor_answers(monkeypatch) -> None:
    past_the_interlock(monkeypatch, "monorobot.hal.park")
    monkeypatch.setattr(so101, "probe", lambda port, **kw: so101.ProbeResult(port=port, family=so101.FAMILY, ok=True))

    class Silent:
        SIMULATED = False
        motors_unreachable = True        # its connect() then found no motor after all (lerobot's own check)

        def __init__(self, **kwargs) -> None:
            pass

        def connect(self) -> bool:
            return False

    monkeypatch.setattr("monorobot.hal.registry.load_adapter", lambda name, isolate, **kw: Silent(**kw))
    events: list[dict] = []
    code = park("hf_so101_follower", robot_id="usb-5B3D050214", port="/dev/cu.not-opened", emit=events.append,
                stdin=open("/dev/null", "rb"), exit_now=None)                                       # noqa: SIM115
    assert code == 1 and events[0]["code"] == "motors_unreachable"
    assert "motors_unreachable" in park_module.ERROR_CODES
