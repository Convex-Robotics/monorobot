"""What an SO-101 does when its app ends: the ``on_exit`` setting of both adapters.

LeRobot 0.6.1 turns torque off on disconnect, so a follower left as it is goes limp and falls onto the table.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from pathlib import Path

import numpy as np
import pytest

from monorobot.hal.adapters.hf_so101 import follower as follower_module
from monorobot.hal.adapters.hf_so101.follower import (
    ARM_MOTOR_NAMES,
    REST_POSE_DEG,
    REST_POSE_RANGE,
    REST_SPEED_DEG_S,
    SO101FollowerAdapter,
)
from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter
from monorobot.hal.base import TorqueMode

from .test_so101_follower_adapter import (  # noqa: F401 — fixtures
    fake_lerobot,
    instant_moves,
    no_hf_cache_variables,
)
from .test_so101_leader_adapter import fake_leader  # noqa: F401 — fixture
from .test_so101_move_to_pose import GRIPPER, START_RAD, _SaggingServos

START_DEG = np.degrees(START_RAD)
REST_INDEX = {name: ARM_MOTOR_NAMES.index(name) for name in REST_POSE_DEG}
# The most one joint may move between two goals 1/60 s apart, in degrees.
MAX_STEP_DEG = REST_SPEED_DEG_S / follower_module._MOVE_STREAM_RATE_HZ


def _rest_goal_deg(start_deg: np.ndarray) -> np.ndarray:
    goal = np.array(start_deg, dtype=float)
    for name, value in REST_POSE_DEG.items():
        goal[REST_INDEX[name]] = value
    return goal


@pytest.fixture
def clock(request):
    return request.getfixturevalue("instant_moves")


@pytest.fixture
def follower(request, clock):
    _, lerobot_follower = request.getfixturevalue("fake_lerobot")

    def make(**kwargs):
        events: list = []
        servos = _SaggingServos(events, droop_deg=(0.0,) * 5)
        lerobot_follower.get_observation.side_effect = servos.read
        lerobot_follower.registers["present"] = servos.present
        lerobot_follower.send_action.side_effect = servos.write

        def disconnect():
            # What lerobot does on disconnect depends on this config field, read at that moment.
            events.append(("disconnect", lerobot_follower.config.disable_torque_on_disconnect))
            lerobot_follower.is_connected = False

        lerobot_follower.disconnect.side_effect = disconnect
        arm = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False, **kwargs)
        assert arm.connect() is True
        return arm, servos, events

    return make


@pytest.fixture
def leader(request, clock):
    _, lerobot_leader = request.getfixturevalue("fake_leader")

    def make(mode: TorqueMode, **kwargs):
        events: list = []
        servos = _SaggingServos(events, droop_deg=(0.0,) * 5)
        lerobot_leader.get_action.side_effect = servos.read
        lerobot_leader.send_feedback.side_effect = servos.write
        lerobot_leader.disable_torque.side_effect = lambda: events.append("torque off")

        def disconnect():
            events.append("disconnect")  # SOLeader.disconnect() turns torque off, then closes the port
            lerobot_leader.is_connected = False

        lerobot_leader.disconnect.side_effect = disconnect
        lerobot_leader.bus.disconnect.side_effect = lambda **kw: events.append(("bus.disconnect", kw))
        arm = SO101LeaderAdapter(
            port="/dev/null", calibrate_on_connect=False, initial_torque_mode=mode, **kwargs,
        )
        assert arm.connect() is True
        events.clear()
        return arm, servos, events

    return make


@pytest.mark.parametrize("cls", [SO101FollowerAdapter, SO101LeaderAdapter])
def test_on_exit_defaults_to_rest_and_refuses_anything_else(cls):
    assert cls(port="/dev/null")._on_exit == "rest"
    for value in ("hold", "release"):
        assert cls(port="/dev/null", on_exit=value)._on_exit == value
    with pytest.raises(ValueError, match="on_exit must be 'rest', 'hold' or 'release'"):
        cls(port="/dev/null", on_exit="park")


def test_robot_info_lists_on_exit_and_its_values():
    from typer.testing import CliRunner

    from monorobot.cli.main import app

    result = CliRunner().invoke(app, ["robot", "info", "hf_so101_follower"], env={"NO_COLOR": "1"})
    assert result.exit_code == 0, result.output
    assert re.search(r"on_exit\s+'rest' \(one of 'rest', 'hold', 'release'\)", result.output)


def test_follower_folds_slowly_to_rest_then_turns_torque_off(follower):
    arm, servos, events = follower()

    arm.disconnect()

    goals = np.array(servos.goals)
    assert len(goals) > 100  # a slow move, not one jump
    np.testing.assert_allclose(goals[-1], _rest_goal_deg(START_DEG), atol=1e-9)
    steps = np.abs(np.diff(np.vstack([START_DEG, goals]), axis=0))
    assert steps.max() <= MAX_STEP_DEG + 1e-9
    # shoulder_pan, wrist_roll and the gripper stay where they were.
    np.testing.assert_allclose(goals[:, [0, 4]], np.tile(START_DEG[[0, 4]], (len(goals), 1)))
    assert set(servos.grippers) == {GRIPPER}
    assert events[-1] == ("disconnect", True)
    assert events.index(("disconnect", True)) == len(events) - 1
    assert not arm.is_connected()


def test_follower_folds_to_a_calibrated_rest_pose(follower):
    pose = [5.0, -96.0, 92.0, -92.0, 3.0]
    arm, servos, events = follower(rest_pose_deg=pose)

    arm.disconnect()

    goals = np.array(servos.goals)
    np.testing.assert_allclose(goals[-1], pose, atol=1e-9)
    steps = np.abs(np.diff(np.vstack([START_DEG, goals]), axis=0))
    assert steps.max() <= MAX_STEP_DEG + 1e-9
    assert events[-1] == ("disconnect", True)
    assert arm.exit_effect == "rest"


def test_follower_hold_keeps_torque_on_and_moves_nothing(follower):
    arm, servos, events = follower(on_exit="hold")

    arm.disconnect()

    assert servos.goals == []
    assert events == [("disconnect", False)]
    assert arm.exit_effect == "hold"


def test_follower_release_turns_torque_off_where_it_is(follower):
    arm, servos, events = follower(on_exit="release")

    arm.disconnect()

    assert servos.goals == []
    assert events == [("disconnect", True)]


def test_emergency_stop_stays_instant_and_never_starts_the_move_to_rest(follower, clock):
    arm, servos, events = follower()
    started = clock.now

    arm.emergency_stop()

    assert len(servos.goals) == 1
    np.testing.assert_allclose(servos.goals[0], START_DEG)
    assert clock.now == started
    assert events == ["send"]


def test_after_an_emergency_stop_the_arm_holds_where_it_stopped(follower):
    arm, servos, events = follower()
    arm.emergency_stop()
    goals_after_stop = len(servos.goals)

    arm.disconnect()

    assert len(servos.goals) == goals_after_stop
    assert events[-1] == ("disconnect", False)


def test_a_command_after_the_stop_brings_back_the_move_to_rest(follower):
    arm, servos, events = follower()
    arm.emergency_stop()
    arm.move_joints(list(START_RAD))

    arm.disconnect()

    np.testing.assert_allclose(servos.goals[-1], _rest_goal_deg(START_DEG), atol=1e-9)
    assert events[-1] == ("disconnect", True)


class _GatedBusLock:
    """The adapter's bus lock, except that ``gated`` (a thread) waits at the gate before taking it."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.gated: threading.Thread | None = None
        self.waiting = threading.Event()
        self.gate = threading.Event()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if threading.current_thread() is self.gated:
            self.waiting.set()
            assert self.gate.wait(timeout=5.0)
        return self._lock.acquire(blocking, timeout)

    def release(self) -> None:
        self._lock.release()

    __enter__ = acquire

    def __exit__(self, *exc_info) -> None:
        self.release()


@pytest.mark.parametrize("command", [
    lambda arm: arm.send_teleop_action([0.3] * 5, 0.2),
    lambda arm: arm.move_joints([0.3] * 5),
    lambda arm: arm.gripper_close(),
    lambda arm: arm.gripper_open(),
], ids=["send_teleop_action", "move_joints", "gripper_close", "gripper_open"])
def test_a_command_waiting_for_the_bus_when_the_stop_comes_sends_nothing(follower, command):
    """Telemetry holds the bus at 60 Hz, so a command can begin, then wait while a stop freezes the arm."""
    arm, servos, events = follower()
    arm._bus_lock = bus = _GatedBusLock()
    result: list = []
    caller = threading.Thread(target=lambda: result.append(command(arm)))
    bus.gated = caller
    caller.start()
    assert bus.waiting.wait(timeout=5.0)

    arm.emergency_stop()
    bus.gate.set()
    caller.join(timeout=5.0)

    assert result == [False]
    assert len(servos.goals) == 1
    np.testing.assert_allclose(servos.goals[0], START_DEG)
    arm.disconnect()
    assert len(servos.goals) == 1
    assert events[-1] == ("disconnect", False)


def test_a_stop_that_has_begun_when_the_app_ends_keeps_the_arm_holding(follower):
    arm, servos, events = follower()
    arm._bus_lock = bus = _GatedBusLock()
    stopper = threading.Thread(target=arm.emergency_stop)
    bus.gated = stopper
    stopper.start()
    assert bus.waiting.wait(timeout=5.0)

    arm.disconnect()
    bus.gate.set()
    stopper.join(timeout=5.0)

    assert len(servos.goals) == 1
    np.testing.assert_allclose(servos.goals[0], START_DEG)
    assert events[-1] == ("disconnect", False)
    assert arm.exit_effect == "hold"


@pytest.mark.parametrize("on_exit", ["rest", "release"])
def test_a_latched_follower_sends_no_goal_and_holds_at_its_end(follower, on_exit):
    arm, servos, events = follower(on_exit=on_exit)
    arm._stop_and_latch()
    goals = len(servos.goals)
    assert arm.move_joints([0.3] * 5) is False
    assert arm.send_teleop_action([0.3] * 5, 0.2) is False
    assert arm.gripper_close() is False
    assert len(servos.goals) == goals

    arm.disconnect()

    assert len(servos.goals) == goals
    assert events[-1] == ("disconnect", False)
    assert arm.exit_effect == "hold"


@pytest.mark.parametrize("how", ["_stop_and_latch", "emergency_stop"])
def test_a_stop_after_the_folds_last_check_still_keeps_torque_on(follower, how):
    arm, servos, events = follower()
    real_move = arm._move_to_rest

    def move_then_stop(stop_count):
        done = real_move(stop_count)
        getattr(arm, how)()
        return done

    arm._move_to_rest = move_then_stop

    arm.disconnect()

    assert np.allclose(servos.goals[-1][:5], _rest_goal_deg(START_DEG), atol=0.5)
    assert events[-1] == ("disconnect", False)
    assert arm.exit_effect == "hold"


def test_a_fold_whose_torque_off_write_fails_does_not_say_rest(follower):
    arm, servos, events = follower()

    def failing_disconnect():
        events.append("torque off write failed")
        raise ConnectionError("Failed to write 'Torque_Enable' on id_=1 after 5 tries")

    arm._follower.disconnect.side_effect = failing_disconnect

    arm.disconnect()

    assert "torque off write failed" in events
    assert arm.exit_effect is None


def test_a_held_arm_whose_disconnect_fails_still_says_hold(follower):
    arm, servos, events = follower(on_exit="hold")
    arm._follower.disconnect.side_effect = ConnectionError("the port went away")

    arm.disconnect()

    assert arm.exit_effect == "hold"


def test_emergency_stop_during_the_move_to_rest_holds_there(follower):
    arm, servos, events = follower()
    servos.stop_after_goals(20, arm.emergency_stop)

    arm.disconnect()

    assert len(servos.goals) == servos.goals_at_stop
    assert not np.allclose(servos.goals[-1], _rest_goal_deg(START_DEG))
    assert events[-1] == ("disconnect", False)


def test_a_failed_move_to_rest_holds_rather_than_drops(follower):
    arm, servos, events = follower()

    def broken_write(action):
        raise OSError("bus error")

    arm._follower.send_action.side_effect = broken_write

    arm.disconnect()

    assert events[-1] == ("disconnect", False)


class _LaggingServos:
    """Servos that move toward their goal at ``speed`` degrees a second on the fake clock (0: a blocked arm).

    ``leads`` has, for each goal written, how far the worst joint was from it, in degrees.
    """

    def __init__(self, clock, start_deg) -> None:
        self.clock = clock
        self.at = clock.now
        self.pos = np.array(start_deg, dtype=float)
        self.goal = self.pos.copy()
        self.gripper = GRIPPER
        self.speed = 180.0
        self.leads: list[float] = []

    def _advance(self) -> None:
        dt, self.at = max(0.0, self.clock.now - self.at), self.clock.now
        delta = self.goal - self.pos
        step = self.speed * dt
        self.pos = np.where(np.abs(delta) <= step, self.goal, self.pos + np.sign(delta) * step)

    def present(self) -> dict[str, float]:
        self._advance()
        reply = {name: float(v) for name, v in zip(ARM_MOTOR_NAMES, self.pos)}
        reply["gripper"] = self.gripper
        return reply

    def read(self) -> dict[str, float]:
        return {f"{name}.pos": value for name, value in self.present().items()}

    def write(self, action: dict[str, float]) -> None:
        self._advance()
        self.goal = np.array([action[f"{name}.pos"] for name in ARM_MOTOR_NAMES], dtype=float)
        self.gripper = action["gripper.pos"]
        self.leads.append(float(np.max(np.abs(self.goal - self.pos))))


@pytest.fixture
def lagging_follower(request, clock):
    _, lerobot_follower = request.getfixturevalue("fake_lerobot")

    def make(start_deg, connect: bool = True, **kwargs):
        events: list = []
        servos = _LaggingServos(clock, start_deg)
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


# A work pose far from rest: shoulder_lift 138, elbow_flex 124 and wrist_flex 154 degrees from it.
WORK_DEG = [60.0, 40.0, -30.0, 60.0, 30.0]


@pytest.mark.parametrize("speed", [0.0, 5.0, 20.0], ids=["blocked", "slow", "slower-than-the-fold"])
def test_a_fold_the_arm_cannot_follow_holds_with_torque_on(lagging_follower, speed, caplog):
    """Torque off far from rest would drop the arm, so a fold it cannot follow ends holding, torque on."""
    from monorobot.hal.pacing import MAX_LEAD_DEG

    arm, servos, events = lagging_follower(WORK_DEG)
    servos.speed = speed

    with caplog.at_level(logging.WARNING):
        arm.disconnect()

    assert arm.exit_effect == "hold"
    assert events[-1] == ("disconnect", False)
    assert max(servos.leads) <= MAX_LEAD_DEG + 1e-9
    assert not np.allclose(servos.pos, _rest_goal_deg(WORK_DEG), atol=1.0)
    np.testing.assert_allclose(servos.goal, servos.pos)
    assert "could not follow the move to rest" in caplog.text
    assert "emergency stop" not in caplog.text


def test_an_arm_that_keeps_up_with_the_fold_still_rests(lagging_follower):
    arm, servos, events = lagging_follower(WORK_DEG)
    servos.speed = 60.0                                         # twice the fold's 30 degrees a second

    arm.disconnect()

    assert arm.exit_effect == "rest"
    assert events[-1] == ("disconnect", True)
    np.testing.assert_allclose(servos.pos, _rest_goal_deg(WORK_DEG), atol=1e-6)


def test_after_a_teleop_goal_90_degrees_ahead_the_fold_still_leads_the_arm_by_10_at_most(lagging_follower, clock):
    from monorobot.hal.pacing import MAX_LEAD_DEG, TELEOP_MAX_LEAD_DEG

    arm, servos, events = lagging_follower(WORK_DEG)
    servos.speed = 60.0                                         # a degree a goal at 60 goals a second
    for k in range(16):                                         # shoulder_pan 60 to -60, 8 degrees a goal
        asked = np.array(WORK_DEG) + [-120.0 * k / 15, 0.0, 0.0, 0.0, 0.0]
        assert arm.send_teleop_action(list(np.radians(asked)), 0.5)
        clock.sleep(1 / 60)
    assert servos.leads[-1] == pytest.approx(TELEOP_MAX_LEAD_DEG)
    servos.speed = 0.0
    servos.leads.clear()

    arm.disconnect()

    assert arm.exit_effect == "hold"
    assert len(servos.leads) > 10 and max(servos.leads) <= MAX_LEAD_DEG + 1e-9


def test_park_says_holding_when_the_fold_stalls(lagging_follower):
    from monorobot.hal import park as park_module
    from monorobot.hal.pacing import MAX_LEAD_DEG

    arm, servos, events = lagging_follower(WORK_DEG, connect=False, connect_mode="attach")
    servos.speed = 0.0
    emitted: list[dict] = []

    code = park_module._take_over_and_fold(
        arm, "hf_so101_follower", "f1", park_module._Stopper(None, 5.0), emitted.append,
    )

    assert code == 1
    assert [event["event"] for event in emitted] == ["connected", "lowering", "error"]
    assert emitted[-1]["code"] == "holding"
    assert events[-1] == ("disconnect", False)
    assert len(servos.leads) > 10 and max(servos.leads) <= MAX_LEAD_DEG + 1e-9


@pytest.fixture
def urdf_kinematics():
    """The real FK/IK on the vendored URDF. Request it before ``follower`` or ``leader``: they fake lerobot."""
    pytest.importorskip("placo")
    return follower_module._new_kinematics()


# The arm reaching down close in front of its base: every part above the table (the lowest, the
# gripper tip, 3 cm up), but a straight joint-space line to rest would push the tip 9 cm into it.
CONTORTED_DEG = np.array([0.0, 95.0, 75.0, 0.0, 0.0])


def test_a_path_to_rest_through_the_table_holds_instead(urdf_kinematics, follower):
    arm, servos, events = follower()
    arm._kinematics = urdf_kinematics
    servos.goal = CONTORTED_DEG.copy()

    arm.disconnect()

    assert servos.goals == []
    assert events == [("disconnect", False)]


def test_a_work_pose_still_folds_to_rest_with_the_table_check(urdf_kinematics, follower):
    arm, servos, events = follower()
    arm._kinematics = urdf_kinematics

    arm.disconnect()

    np.testing.assert_allclose(servos.goals[-1], _rest_goal_deg(START_DEG), atol=1e-9)
    assert events[-1] == ("disconnect", True)


def test_the_leader_checks_its_path_to_rest_too(urdf_kinematics, leader):
    arm, servos, events = leader(TorqueMode.HOLD)
    arm._kinematics = urdf_kinematics
    servos.goal = CONTORTED_DEG.copy()

    arm.disconnect()

    assert servos.goals == []
    assert events == [("bus.disconnect", {"disable_torque": False})]


def test_rest_pose_in_lerobot_range_units(follower):
    arm, servos, _ = follower(use_degrees=False)
    start = servos.measured_deg()  # with use_degrees=False the same numbers are -100..100 units

    arm.disconnect()

    expected = np.array(start, dtype=float)
    for name, value in REST_POSE_RANGE.items():
        expected[REST_INDEX[name]] = value
    np.testing.assert_allclose(servos.goals[-1], expected, atol=1e-9)


def test_the_move_to_rest_fits_in_the_disconnect_budget():
    """The fold from the farthest URDF pose, its catch-up, its settle step and the kinematics load (about 1.5 s) end
    before close() gives up."""
    from monorobot.hal.pacing import CATCH_UP_S

    lo, hi = _urdf_limits_deg()
    worst_deg = max(max(abs(value - lo[name]), abs(hi[name] - value)) for name, value in REST_POSE_DEG.items())
    settle_s = (follower_module._MOVE_SETTLE_MAX_CORRECTIONS + 1) * follower_module._MOVE_SETTLE_WAIT_S
    fold_s = worst_deg / REST_SPEED_DEG_S + CATCH_UP_S + settle_s + 1.5
    assert fold_s < SO101FollowerAdapter.DISCONNECT_TIMEOUT_S
    assert fold_s < SO101LeaderAdapter.DISCONNECT_TIMEOUT_S


def _urdf_limits_deg() -> tuple[dict[str, float], dict[str, float]]:
    text = (Path(follower_module.__file__).parent / "urdf" / "so101_new_calib.urdf").read_text()
    lo: dict[str, float] = {}
    hi: dict[str, float] = {}
    for name, lower, upper in re.findall(
        r'<joint name="(\w+)" type="revolute">.*?<limit [^>]*lower="([-\d.e]+)" upper="([-\d.e]+)"',
        text, flags=re.S,
    ):
        lo[name], hi[name] = math.degrees(float(lower)), math.degrees(float(upper))
    return lo, hi


def test_rest_pose_is_within_the_urdf_joint_limits():
    lo, hi = _urdf_limits_deg()
    for name, value in REST_POSE_DEG.items():
        assert lo[name] <= value <= hi[name], name


@pytest.fixture
def urdf_robot():
    pytest.importorskip("placo")
    kin = follower_module._new_kinematics()
    robot = kin._kin.robot

    def pose(joints_deg: dict[str, float]):
        for name in ARM_MOTOR_NAMES:
            robot.set_joint(name, math.radians(joints_deg.get(name, 0.0)))
        robot.update_kinematics()
        return robot

    return pose


def test_rest_pose_is_folded_low_on_the_base(urdf_robot):
    robot = urdf_robot(REST_POSE_DEG)
    heights = {link: float(robot.get_T_world_frame(link)[2, 3]) for link in ("lower_arm_link", "wrist_link")}
    assert all(0.0 < z <= 0.15 for z in heights.values()), heights
    rest_tip = robot.get_T_world_frame("gripper_frame_link")[:3, 3]
    home_tip = urdf_robot({}).get_T_world_frame("gripper_frame_link")[:3, 3]
    # Folded: the tip ends up over the base instead of 39 cm out in front of it.
    assert np.linalg.norm(rest_tip[:2]) < 0.1 < np.linalg.norm(home_tip[:2])


def test_with_torque_off_gravity_settles_the_rest_pose_onto_its_stops(urdf_robot):
    stop_side = {"shoulder_lift": -1.0, "elbow_flex": 1.0, "wrist_flex": -1.0}  # stops near -102, +96, -100
    for name, side in stop_side.items():
        nudged = [dict(REST_POSE_DEG, **{name: REST_POSE_DEG[name] + d}) for d in (-0.5, 0.5)]
        lower, higher = (float(urdf_robot(p).com_world()[2]) for p in nudged)
        # The centre of mass drops as the joint moves toward its stop.
        assert (higher - lower) * side < 0, name


def test_leader_off_stays_limp_and_moves_nothing(leader):
    arm, servos, events = leader(TorqueMode.OFF)

    arm.disconnect()

    assert servos.goals == []
    assert events == ["disconnect"]


@pytest.mark.parametrize("mode", [TorqueMode.HOLD, TorqueMode.TRACK])
def test_leader_holding_a_pose_folds_to_rest_then_goes_limp(leader, mode):
    arm, servos, events = leader(mode)

    arm.disconnect()

    np.testing.assert_allclose(servos.goals[-1], _rest_goal_deg(START_DEG), atol=1e-9)
    assert events[-2:] == ["torque off", "disconnect"]


def test_leader_hold_keeps_torque_on(leader):
    arm, servos, events = leader(TorqueMode.HOLD, on_exit="hold")

    arm.disconnect()

    assert servos.goals == []
    assert events == [("bus.disconnect", {"disable_torque": False})]


def test_leader_release_goes_limp_where_it_is(leader):
    arm, servos, events = leader(TorqueMode.HOLD, on_exit="release")

    arm.disconnect()

    assert servos.goals == []
    assert events == ["torque off", "disconnect"]


@pytest.mark.parametrize(("mode", "on_exit", "effect"), [
    (TorqueMode.OFF, "rest", "release"),
    (TorqueMode.HOLD, "rest", "rest"),
    (TorqueMode.TRACK, "rest", "rest"),
    (TorqueMode.HOLD, "hold", "hold"),
    (TorqueMode.HOLD, "release", "release"),
])
def test_leader_says_what_its_end_left_it_doing(leader, mode, on_exit, effect):
    arm, servos, events = leader(mode, on_exit=on_exit)
    assert arm.exit_effect is None

    arm.disconnect()

    assert arm.exit_effect == effect


def test_leader_whose_fold_fails_says_it_holds(leader):
    arm, servos, events = leader(TorqueMode.HOLD)

    def boom():
        raise RuntimeError("bus write failed")

    arm._move_to_rest = boom

    arm.disconnect()

    assert ("bus.disconnect", {"disable_torque": False}) in events
    assert arm.exit_effect == "hold"


def test_leader_stopped_during_its_fold_says_it_let_go(leader):
    arm, servos, events = leader(TorqueMode.HOLD)
    servos.stop_after_goals(20, arm.emergency_stop)

    arm.disconnect()

    assert arm.exit_effect == "release"


def test_leader_whose_torque_off_fails_says_nothing(leader):
    arm, servos, events = leader(TorqueMode.HOLD, on_exit="release")
    arm._leader.disable_torque.side_effect = ConnectionError("Failed to write 'Torque_Enable'")

    arm.disconnect()

    assert arm.exit_effect is None


def test_leader_emergency_stop_during_the_move_to_rest_leaves_it_limp(leader):
    arm, servos, events = leader(TorqueMode.HOLD)
    servos.stop_after_goals(20, arm.emergency_stop)

    arm.disconnect()

    assert len(servos.goals) == 20
    assert arm.torque_mode == TorqueMode.OFF
    assert "torque off" in events and events[-1] == "disconnect"
