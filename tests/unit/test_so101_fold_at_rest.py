"""A fold turns torque off only with every arm joint measured at rest (``REST_REACHED_TOL_DEG``).

Further than that from rest on any arm joint, the arm holds where it is with torque on and says "hold". Fake servos
on a fake clock move toward their goal at a set speed and stop at an obstacle.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from monorobot.hal.adapters.hf_so101 import follower as follower_module
from monorobot.hal.adapters.hf_so101.follower import (
    ARM_MOTOR_NAMES,
    GRIPPER_MOTOR_NAME,
    REST_POSE_DEG,
    REST_POSE_RANGE,
    SO101FollowerAdapter,
)
from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter
from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter, SimSO101LeaderAdapter
from monorobot.hal.base import TorqueMode
from monorobot.hal.pacing import MAX_LEAD_DEG

from .test_so101_follower_adapter import (  # noqa: F401 — fixtures
    fake_lerobot,
    instant_moves,
    no_hf_cache_variables,
)
from .test_so101_leader_adapter import fake_leader  # noqa: F401 — fixture

TOL = follower_module.REST_REACHED_TOL_DEG
LIFT = ARM_MOTOR_NAMES.index("shoulder_lift")
REST_DEG = np.array(
    [0.0, REST_POSE_DEG["shoulder_lift"], REST_POSE_DEG["elbow_flex"], REST_POSE_DEG["wrist_flex"], 0.0],
)
GRIPPER = 40.0
CALIBRATION = json.loads(
    (Path(follower_module.__file__).parent / "calibrations" / "follower_default.json").read_text()
)


def _units_a_degree(name: str) -> float:
    """lerobot's -100..100 units in one degree of ``name``, with the packaged calibration's range."""
    entry = CALIBRATION[name]
    return 200.0 * 4095 / (360.0 * (entry["range_max"] - entry["range_min"]))


class _Servos:
    """The six servos on the fake clock (lerobot units). Each arm joint moves toward its goal at ``speed`` degrees a
    second (0: blocked) and stops where it meets an obstacle (``floor``, ``ceiling``: lerobot units by joint index),
    as a joint pressed against something does. ``leads``: how far each goal was from the arm, in degrees."""

    def __init__(self, clock, start, per_degree=None) -> None:
        self.clock = clock
        self.at = clock.now
        self.pos = np.array(start, dtype=float)
        self.goal = self.pos.copy()
        self.gripper = GRIPPER
        self.per_degree = np.ones(5) if per_degree is None else np.asarray(per_degree, dtype=float)
        self.speed = 180.0
        self.floor: dict[int, float] = {}
        self.ceiling: dict[int, float] = {}
        self.leads: list[float] = []

    def _advance(self) -> None:
        dt, self.at = max(0.0, self.clock.now - self.at), self.clock.now
        step = self.speed * self.per_degree * dt
        delta = self.goal - self.pos
        moved = np.where(np.abs(delta) <= step, self.goal, self.pos + np.sign(delta) * step)
        for joint, lowest in self.floor.items():
            if moved[joint] < lowest:
                moved[joint] = min(self.pos[joint], lowest)
        for joint, highest in self.ceiling.items():
            if moved[joint] > highest:
                moved[joint] = max(self.pos[joint], highest)
        self.pos = moved

    def present(self) -> dict[str, float]:
        self._advance()
        reply = {name: float(v) for name, v in zip(ARM_MOTOR_NAMES, self.pos)}
        reply[GRIPPER_MOTOR_NAME] = self.gripper
        return reply

    def read(self) -> dict[str, float]:
        return {f"{name}.pos": value for name, value in self.present().items()}

    def write(self, action: dict[str, float]) -> None:
        self._advance()
        self.goal = np.array([action[f"{name}.pos"] for name in ARM_MOTOR_NAMES], dtype=float)
        self.gripper = action[f"{GRIPPER_MOTOR_NAME}.pos"]
        self.leads.append(float(np.max(np.abs(self.goal - self.pos) / self.per_degree)))

    def from_rest_deg(self, rest) -> float:
        """The worst arm joint's distance from ``rest`` (lerobot units), in degrees."""
        return float(np.max(np.abs(self.pos - np.asarray(rest)) / self.per_degree))


@pytest.fixture
def clock(request):
    return request.getfixturevalue("instant_moves")


@pytest.fixture
def follower(request, clock):
    """``make(start, connect=True, **kwargs)``: a follower on ``_Servos`` at ``start`` (lerobot units), and the
    torque lerobot's disconnect was told to leave (``events``: ``("disconnect", torque_off)``)."""
    _, lerobot_follower = request.getfixturevalue("fake_lerobot")

    def make(start, connect: bool = True, **kwargs):
        events: list = []
        per_degree = None
        if not kwargs.get("use_degrees", True):
            per_degree = [_units_a_degree(name) for name in ARM_MOTOR_NAMES]
            lerobot_follower.bus.calibration = {
                name: SimpleNamespace(range_min=entry["range_min"], range_max=entry["range_max"])
                for name, entry in CALIBRATION.items()
            }
        servos = _Servos(clock, start, per_degree)
        lerobot_follower.get_observation.side_effect = servos.read
        lerobot_follower.registers["present"] = servos.present
        lerobot_follower.send_action.side_effect = servos.write

        def disconnect():
            events.append(("disconnect", lerobot_follower.config.disable_torque_on_disconnect))
            lerobot_follower.is_connected = False

        lerobot_follower.disconnect.side_effect = disconnect
        arm = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False, **kwargs)
        if connect:
            assert arm.connect() is True
        return arm, servos, events

    return make


def _start(gap_deg: float) -> list[float]:
    """A pose ``gap_deg`` from rest on shoulder_lift, elbow_flex and wrist_flex (degrees)."""
    return [0.0, REST_DEG[1] + gap_deg, REST_DEG[2] - gap_deg, REST_DEG[3] + gap_deg, 0.0]


def _assert_holds(arm, servos, events) -> None:
    assert arm.exit_effect == "hold"
    assert events[-1] == ("disconnect", False)                    # torque stays on
    np.testing.assert_allclose(servos.goal, servos.pos)           # held where it is, no longer pushing on


def test_the_tolerance_is_a_few_degrees_past_the_servos_sag_and_well_inside_a_goals_lead():
    """3 degrees: over the 1-2 degrees the servos sag under the arm (the settle step's cap is twice that), so a
    folded arm passes even if the settle step left its sag; far under the 10 degrees a goal may lead the arm."""
    assert TOL == 3.0
    assert TOL < follower_module._MOVE_SETTLE_MAX_CORRECTION_DEG < MAX_LEAD_DEG


@pytest.mark.parametrize(("measured", "expected"), [
    (REST_DEG, True),
    (REST_DEG + [0.0, TOL, -TOL, TOL, 0.0], True),
    (REST_DEG + [0.0, 0.0, 0.0, 0.0, TOL + 0.01], False),     # every arm joint counts, not only the folded ones
    (REST_DEG + [0.0, 8.0, 0.0, 0.0, 0.0], False),
    (REST_DEG + [0.0, math.nan, 0.0, 0.0, 0.0], False),       # a reading that isn't a number is not rest
], ids=["at-rest", "at-the-tolerance", "pan-just-past", "8-short", "nan"])
def test_at_rest_measures_every_arm_joint(measured, expected, caplog):
    with caplog.at_level(logging.WARNING):
        assert follower_module.at_rest(REST_DEG, measured, "SO101") is expected
    assert ("degrees from its rest pose" in caplog.text) is (not expected)


def test_a_fold_blocked_8_degrees_short_of_rest_holds(follower, caplog):
    """shoulder_lift meets an obstacle 8 degrees short of rest: every goal is within 10 degrees of it, none is cut,
    and the settle step runs out its corrections."""
    arm, servos, events = follower([0.0, -80.0, 80.0, -80.0, 0.0])
    servos.floor[LIFT] = REST_DEG[LIFT] + 8.0

    with caplog.at_level(logging.WARNING):
        arm.disconnect()

    _assert_holds(arm, servos, events)
    assert servos.from_rest_deg(REST_DEG) == pytest.approx(8.0)
    assert max(servos.leads) <= MAX_LEAD_DEG + 1e-9
    assert "8.0 degrees from its rest pose (shoulder_lift)" in caplog.text
    assert "emergency stop" not in caplog.text


def test_a_fold_that_never_moves_9_degrees_from_rest_holds(follower):
    arm, servos, events = follower([0.0, -89.0, 85.0, -85.0, 0.0])
    servos.speed = 0.0

    arm.disconnect()

    _assert_holds(arm, servos, events)
    assert max(servos.leads) <= MAX_LEAD_DEG + 1e-9


@pytest.mark.parametrize(("gap", "speed"), [(15, 3.0), (15, 6.0), (30, 8.0)])
def test_a_slow_arm_the_fold_leaves_short_of_rest_holds(follower, gap, speed):
    """A slow arm (overloaded, low on voltage): the fold's last goal goes out whole, the settle step ends, and the
    arm is still 3.5 to 7.5 degrees from rest."""
    arm, servos, events = follower(_start(gap))
    servos.speed = speed

    arm.disconnect()

    _assert_holds(arm, servos, events)
    assert servos.from_rest_deg(REST_DEG) > TOL


@pytest.mark.parametrize(("gap", "speed"), [
    (15, 1.0), (15, 3.0), (15, 6.0), (15, 12.0), (30, 8.0), (30, 20.0), (60, 25.0), (60, 28.0), (100, 30.0),
    (138, 45.0), (138, 180.0),
])
def test_torque_goes_off_only_with_every_joint_within_the_tolerance(follower, gap, speed):
    arm, servos, events = follower(_start(gap))
    servos.speed = speed

    arm.disconnect()

    assert max(servos.leads, default=0.0) <= MAX_LEAD_DEG + 1e-9
    if events[-1] == ("disconnect", True):
        assert arm.exit_effect == "rest"
        assert servos.from_rest_deg(REST_DEG) <= TOL
    else:
        _assert_holds(arm, servos, events)


@pytest.mark.parametrize(("short", "effect"), [(TOL - 0.5, "rest"), (TOL + 0.5, "hold")])
def test_an_arm_stopped_within_the_tolerance_still_rests(follower, short, effect):
    """On an arm whose stop is a little short of the rest pose (a calibration a few degrees off) the fold still
    ends at rest, within the tolerance; a little further, it holds."""
    arm, servos, events = follower(_start(40))
    servos.floor[LIFT] = REST_DEG[LIFT] + short

    arm.disconnect()

    assert arm.exit_effect == effect
    assert events[-1] == ("disconnect", effect == "rest")


def test_with_use_degrees_false_the_tolerance_is_in_degrees_too(follower):
    """lerobot's -100..100 units: 8 degrees short of rest is 8 degrees' worth of the joint's units."""
    rest = np.array([0.0, REST_POSE_RANGE["shoulder_lift"], REST_POSE_RANGE["elbow_flex"],
                     REST_POSE_RANGE["wrist_flex"], 0.0])
    per_degree = np.array([_units_a_degree(name) for name in ARM_MOTOR_NAMES])
    arm, servos, events = follower(list(rest + [0.0, 20.0, -20.0, 20.0, 0.0] * per_degree), use_degrees=False)
    servos.floor[LIFT] = rest[LIFT] + 8.0 * per_degree[LIFT]

    arm.disconnect()

    _assert_holds(arm, servos, events)
    assert servos.from_rest_deg(rest) == pytest.approx(8.0)


def test_with_use_degrees_false_an_arm_that_gets_there_rests(follower):
    arm, servos, events = follower([10.0, 0.0, 0.0, 0.0, 30.0], use_degrees=False)

    arm.disconnect()

    assert arm.exit_effect == "rest"
    assert events[-1] == ("disconnect", True)
    rest = [10.0, REST_POSE_RANGE["shoulder_lift"], REST_POSE_RANGE["elbow_flex"], REST_POSE_RANGE["wrist_flex"], 30.0]
    assert servos.from_rest_deg(rest) <= 1e-6


def test_park_says_holding_when_the_fold_ends_short_of_rest(follower):
    """``monorobot robot park`` (and serve's park job) reads ``exit_effect``: "released" only at rest."""
    from monorobot.hal import park as park_module

    arm, servos, events = follower([0.0, -80.0, 80.0, -80.0, 0.0], connect=False, connect_mode="attach")
    servos.floor[LIFT] = REST_DEG[LIFT] + 8.0
    emitted: list[dict] = []

    code = park_module._take_over_and_fold(
        arm, "hf_so101_follower", "f1", park_module._Stopper(None, 5.0), emitted.append,
    )

    assert code == 1
    assert [event["event"] for event in emitted] == ["connected", "lowering", "error"]
    assert emitted[-1]["code"] == "holding"
    assert events[-1] == ("disconnect", False)


@pytest.fixture
def leader(request, clock):
    """``make(start, mode, **kwargs)``: a leader in ``mode`` on ``_Servos`` at ``start`` (degrees), and its events."""
    _, lerobot_leader = request.getfixturevalue("fake_leader")

    def make(start, mode=TorqueMode.HOLD, **kwargs):
        events: list = []
        servos = _Servos(clock, start)
        lerobot_leader.get_action.return_value = None
        lerobot_leader.get_action.side_effect = servos.read
        lerobot_leader.send_feedback.side_effect = servos.write
        lerobot_leader.disable_torque.side_effect = lambda: events.append("torque off")

        def disconnect():
            events.append("disconnect")       # SOLeader.disconnect() turns torque off, then closes the port
            lerobot_leader.is_connected = False

        lerobot_leader.disconnect.side_effect = disconnect
        lerobot_leader.bus.disconnect.side_effect = lambda **kw: events.append(("bus.disconnect", kw))
        arm = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False, initial_torque_mode=mode, **kwargs)
        assert arm.connect() is True
        events.clear()
        return arm, servos, events

    return make


@pytest.mark.parametrize("how", ["blocked-8-short", "never-moves", "slow"])
def test_a_leader_whose_fold_ends_short_of_rest_holds(leader, how, caplog):
    """A slow leader as the follower's slow arm above: it keeps within 10 degrees of the fold, so its last goal goes
    out whole, and ends short of rest. (One further behind gives up sooner: test_so101_leader_cap.)"""
    arm, servos, events = leader({"blocked-8-short": _start(40.0), "never-moves": _start(9.0)}.get(how, _start(15.0)))
    if how == "blocked-8-short":
        servos.floor[LIFT] = REST_DEG[LIFT] + 8.0
    else:
        servos.speed = 0.0 if how == "never-moves" else 6.0

    with caplog.at_level(logging.WARNING):
        arm.disconnect()

    assert arm.exit_effect == "hold"
    assert events == [("bus.disconnect", {"disable_torque": False})]     # torque kept on
    assert servos.from_rest_deg(REST_DEG) > TOL
    np.testing.assert_allclose(servos.goal, servos.pos)                  # held where it is
    assert "degrees from its rest pose" in caplog.text


def test_a_leader_that_reaches_rest_still_goes_limp(leader):
    arm, servos, events = leader(_start(40.0), TorqueMode.TRACK)

    arm.disconnect()

    assert arm.exit_effect == "rest"
    assert events[-2:] == ["torque off", "disconnect"]
    assert servos.from_rest_deg(REST_DEG) <= 1e-6


def test_a_leader_stopped_during_its_fold_still_lets_go(leader):
    """Its emergency stop turns torque off: short of rest, but by the stop, not a fold that failed."""
    arm, servos, events = leader(_start(40.0))
    real_write = servos.write
    sent: list = []

    def write_then_stop(action):
        real_write(action)
        sent.append(action)
        if len(sent) == 20:
            arm.emergency_stop()

    servos.write = write_then_stop
    arm._leader.send_feedback.side_effect = write_then_stop

    arm.disconnect()

    assert arm.exit_effect == "release"
    assert arm.torque_mode == TorqueMode.OFF
    assert len(sent) == 20


def test_a_leader_stopped_after_its_fold_ended_short_does_not_say_hold(leader):
    """The fold ends short of rest (hold), then a stop lets go of the arm before the port closes: torque is off."""
    arm, servos, events = leader(_start(9.0))
    servos.speed = 0.0
    real_finish = arm._finish_for_exit

    def finish_then_stop() -> bool:
        keep = real_finish()
        arm.emergency_stop()
        return keep

    arm._finish_for_exit = finish_then_stop

    arm.disconnect()

    assert arm.exit_effect == "release"
    assert ("bus.disconnect", {"disable_torque": False}) not in events


def _obstacle(adapter, joint: int, lowest: float, overload: bool = False) -> None:
    """``joint`` of a simulated arm stops at ``lowest`` degrees. ``overload``: its servo then sets its goal where it
    stalled (as a servo's overload protection may), so the arm reads as at its goal."""
    arm = adapter._arm
    real_step = type(arm).step.__get__(arm)

    def step(sim_dt: float) -> None:
        with arm.lock:
            before = arm.q.copy()
            real_step(sim_dt)
            if arm.q[joint] < lowest:
                arm.q[joint] = min(before[joint], lowest)
                if overload:
                    arm.goal[joint] = arm.q[joint]

    arm.step = step


def _sim_state(tmp_path: Path, robot_id: str) -> dict:
    return json.loads((tmp_path / f"{robot_id}.json").read_text())


@pytest.mark.parametrize("overload", [False, True], ids=["blocked", "blocked-goal-reset"])
def test_a_simulated_fold_that_ends_short_of_rest_holds(tmp_path, overload, caplog):
    """The simulated follower waits for its arm to reach the fold's last goal: a blocked arm never does, and holds.
    A servo that sets its goal where it stalled reads as there all the same: the joints measured say it isn't."""
    arm = SimSO101FollowerAdapter("fold-1", state_dir=tmp_path, time_scale=20.0)
    assert arm.connect()
    try:
        assert arm.move_joints([math.radians(v) for v in _start(12.0)], speed=1.0)
        _obstacle(arm, LIFT, REST_DEG[LIFT] + 8.0, overload)
    finally:
        with caplog.at_level(logging.WARNING):
            arm.disconnect()

    state = _sim_state(tmp_path, "fold-1")
    assert arm.exit_effect == "hold"
    assert (state["torque"], state["held"]) == ("on", True)
    assert state["joints_deg"][LIFT] == pytest.approx(REST_DEG[LIFT] + 8.0, abs=0.01)
    if overload:
        assert "8.0 degrees from its rest pose (shoulder_lift)" in caplog.text


def test_a_simulated_fold_that_gets_there_rests(tmp_path):
    arm = SimSO101FollowerAdapter("fold-2", state_dir=tmp_path, time_scale=20.0)
    assert arm.connect()
    assert arm.move_joints([math.radians(v) for v in _start(40.0)], speed=1.0)
    arm.disconnect()

    state = _sim_state(tmp_path, "fold-2")
    assert arm.exit_effect == "rest"
    assert state["torque"] == "off"
    np.testing.assert_allclose(state["joints_deg"], REST_DEG, atol=0.01)


@pytest.mark.parametrize("overload", [False, True], ids=["blocked", "blocked-goal-reset"])
def test_a_simulated_leader_whose_fold_ends_short_of_rest_holds(tmp_path, overload):
    """As the real leader: torque stays on, the arm held where it is."""
    leader = SimSO101LeaderAdapter("fold-3", state_dir=tmp_path, time_scale=20.0, motion="still")
    assert leader.connect()
    try:
        assert leader.set_torque_mode(TorqueMode.HOLD)
        assert leader.move_joints([math.radians(v) for v in _start(12.0)])
        deadline = time.monotonic() + 5.0
        while not np.allclose(np.degrees(leader.get_joint_positions()), _start(12.0), atol=1e-6):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        _obstacle(leader, LIFT, REST_DEG[LIFT] + 8.0, overload)
    finally:
        leader.disconnect()

    state = _sim_state(tmp_path, "fold-3")
    assert leader.exit_effect == "hold"
    assert (state["torque"], state["held"]) == ("on", True)
    assert state["joints_deg"][LIFT] == pytest.approx(REST_DEG[LIFT] + 8.0, abs=0.01)


def test_a_simulated_leader_stopped_after_its_fold_ended_short_lets_go(tmp_path):
    leader = SimSO101LeaderAdapter("fold-5", state_dir=tmp_path, time_scale=20.0, motion="still")
    assert leader.connect()
    assert leader.set_torque_mode(TorqueMode.HOLD)
    assert leader.move_joints([math.radians(v) for v in _start(12.0)])
    time.sleep(0.2)
    _obstacle(leader, LIFT, REST_DEG[LIFT] + 8.0, overload=True)
    real_finish = leader._finish_for_exit

    def finish_then_stop() -> bool:
        keep = real_finish()
        assert keep is True                   # short of rest: it would hold
        leader.emergency_stop()
        return keep

    leader._finish_for_exit = finish_then_stop
    leader.disconnect()

    assert leader.exit_effect == "release"
    assert _sim_state(tmp_path, "fold-5")["torque"] == "off"


def test_a_simulated_leader_stopped_during_its_fold_lets_go(tmp_path):
    leader = SimSO101LeaderAdapter("fold-4", state_dir=tmp_path, time_scale=1.0, motion="still")
    assert leader.connect()
    assert leader.set_torque_mode(TorqueMode.HOLD)
    assert leader.move_joints([math.radians(v) for v in _start(60.0)])
    time.sleep(0.6)
    folding = threading.Thread(target=leader.disconnect)
    folding.start()                       # 60 degrees at 30 a second: 2 s
    time.sleep(0.3)
    leader.emergency_stop()
    folding.join(timeout=5.0)

    assert not folding.is_alive()
    assert leader.exit_effect == "release"
    assert _sim_state(tmp_path, "fold-4")["torque"] == "off"
