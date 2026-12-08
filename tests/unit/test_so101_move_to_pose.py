"""SO-101 ``move_to_pose`` on both adapters: plan every waypoint first, then correct gravity sag.

The STS3215s (P gain halved by lerobot) settle a degree or two short of their goals under the arm's weight. Here
lerobot is faked with servos that stop a fixed droop short of each goal, and placo with a toy model.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from monorobot.hal.adapters.hf_so101 import follower as follower_module
from monorobot.hal.adapters.hf_so101.follower import (
    ARM_MOTOR_NAMES,
    GRIPPER_MOTOR_NAME,
    SO101FollowerAdapter,
)
from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter
from monorobot.hal.base import TorqueMode

from .test_so101_follower_adapter import fake_lerobot, instant_moves, no_hf_cache_variables  # noqa: F401 — fixtures
from .test_so101_leader_adapter import fake_leader  # noqa: F401 — fixture

START_RAD = np.array([0.10, 0.0, 0.05, 0.2, -0.1])  # the toy tip at (0.10, 0.00, 0.05)
TARGET = (0.15, 0.03, 0.08)  # 6.6 cm away, inside the toy's reach
PLANNED_FINAL_DEG = np.degrees([*TARGET, *START_RAD[3:]])
GRIPPER = 40.0  # lerobot units, 0 closed to 100 open


class _ToyKinematics:
    """placo stand-in: the tip sits at the first three joints (radians read as metres), and IK reaches
    any point within ``reach`` of the origin. Each IK solve goes into ``events``."""

    def __init__(self, events: list[str], reach: float = 0.30) -> None:
        self.events = events
        self.reach = reach

    def fk(self, joints_rad):
        T = np.eye(4)
        T[:3, 3] = np.asarray(joints_rad, dtype=float)[:3]
        return T

    def ik_converge(self, target_pose, q_init_rad, **kwargs):
        self.events.append("ik")
        q = np.array(q_init_rad, dtype=float)
        p = np.asarray(target_pose[:3, 3], dtype=float)
        distance = float(np.linalg.norm(p))
        if distance > self.reach:
            q[:3] = p * self.reach / distance  # as close as the arm gets
            return q, kwargs["max_iters"], distance - self.reach
        q[:3] = p
        return q, 1, 0.0

    def plan_cartesian_path(self, pose_start, pose_end, num_waypoints):
        path = []
        for alpha in np.linspace(0.0, 1.0, num_waypoints):
            T = np.eye(4)
            T[:3, 3] = pose_start[:3, 3] + alpha * (pose_end[:3, 3] - pose_start[:3, 3])
            path.append(T)
        return path


class _SaggingServos:
    """The bus's six servos. Each arm joint settles ``droop_deg`` short of its goal, as the real ones do
    under the arm's weight. Every goal sent goes into ``events`` and ``goals`` (degrees)."""

    def __init__(self, events: list[str], droop_deg) -> None:
        self.events = events
        self.droop = np.array(droop_deg, dtype=float)
        self.goal = np.degrees(START_RAD) + self.droop  # holding a goal, sagged to START_RAD
        self.gripper = GRIPPER
        self.goals: list[np.ndarray] = []
        self.grippers: list[float] = []
        self.reads = 0                       # read-backs: get_observation (the leader's get_action)
        self.present_reads = 0               # the position read before each goal (follower and leader)
        self.goals_at_stop: int | None = None
        self._stop_after_goals: tuple[int, object] | None = None
        self._stop_on_settle_read = None

    def stop_after_goals(self, count: int, emergency_stop) -> None:
        """Call ``emergency_stop`` (as another thread would) once ``count`` goals have been sent."""
        self._stop_after_goals = (count, emergency_stop)

    def stop_on_settle_read(self, emergency_stop) -> None:
        """Call ``emergency_stop`` on the first read after a goal: during a move, only the settle step reads."""
        self._stop_on_settle_read = emergency_stop

    def measured_deg(self) -> np.ndarray:
        return self.goal - self.droop

    def present(self) -> dict[str, float]:
        """Where the motors are, ``{motor: value}``: the read either adapter makes before each goal
        (``registers["present"]`` of the fake bus). Not a read-back: ``reads`` doesn't count it."""
        self.present_reads += 1
        reply = {name: float(v) for name, v in zip(ARM_MOTOR_NAMES, self.measured_deg())}
        reply[GRIPPER_MOTOR_NAME] = self.gripper
        return reply

    def read(self) -> dict[str, float]:
        self.reads += 1
        if self._stop_on_settle_read is not None and self.goals:
            self._stop(self._stop_on_settle_read)
            self._stop_on_settle_read = None
        reply = {f"{name}.pos": float(v) for name, v in zip(ARM_MOTOR_NAMES, self.measured_deg())}
        reply[f"{GRIPPER_MOTOR_NAME}.pos"] = self.gripper
        return reply

    def write(self, action: dict[str, float]) -> None:
        self.events.append("send")
        self.goal = np.array([action[f"{name}.pos"] for name in ARM_MOTOR_NAMES], dtype=float)
        self.gripper = action[f"{GRIPPER_MOTOR_NAME}.pos"]
        self.goals.append(self.goal.copy())
        self.grippers.append(self.gripper)
        if self._stop_after_goals is not None and len(self.goals) == self._stop_after_goals[0]:
            self._stop(self._stop_after_goals[1])

    def _stop(self, emergency_stop) -> None:
        self._stop_after_goals = self._stop_on_settle_read = None  # the stop itself reads and writes
        emergency_stop()
        self.goals_at_stop = len(self.goals)  # the follower's freeze included


@pytest.fixture(params=["follower", "leader"])
def so101(request):
    """Build a connected SO-101 adapter (the leader in HOLD) on sagging servos and toy kinematics."""
    kind = request.param
    _, lerobot_device = request.getfixturevalue("fake_lerobot" if kind == "follower" else "fake_leader")

    def make(droop_deg=(0.0,) * 5, reach: float = 0.30):
        events: list[str] = []
        servos = _SaggingServos(events, droop_deg)
        if kind == "follower":
            lerobot_device.get_observation.side_effect = servos.read
            lerobot_device.send_action.side_effect = servos.write
            lerobot_device.registers["present"] = servos.present
            arm = SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)
        else:
            lerobot_device.get_action.side_effect = servos.read
            lerobot_device.send_feedback.side_effect = servos.write
            lerobot_device.registers["present"] = servos.present
            arm = SO101LeaderAdapter(
                port="/dev/null", calibrate_on_connect=False, initial_torque_mode=TorqueMode.HOLD
            )
        assert arm.connect() is True
        arm._kinematics = _ToyKinematics(events, reach)
        return arm, servos, events

    return make


def _settle_constants() -> tuple[float, float, int]:
    """(tolerance, cap) in degrees and the most corrections, as the adapters use them."""
    return (
        follower_module._MOVE_SETTLE_TOL_DEG,
        follower_module._MOVE_SETTLE_MAX_CORRECTION_DEG,
        follower_module._MOVE_SETTLE_MAX_CORRECTIONS,
    )


def test_unreachable_waypoint_late_in_the_path_moves_nothing(so101):
    arm, servos, events = so101()

    # 23.7 cm along x: 49 waypoints. The 42nd is the first more than 5 mm past the 30 cm reach.
    assert arm.move_to_pose((0.337, 0.0, 0.05), speed=1.0) is False

    assert events.count("ik") == 42  # planned up to that waypoint
    assert servos.goals == []


def test_every_waypoint_is_solved_before_the_first_is_sent_then_all_go_out_in_order(so101):
    arm, servos, events = so101()

    assert arm.move_to_pose(TARGET, speed=1.0) is True

    n = events.count("ik")
    assert n > 2
    assert events == ["ik"] * n + ["send"] * n  # on target, so the settle step sends nothing
    start_tip, target = START_RAD[:3], np.array(TARGET)
    expected = [np.degrees([*(start_tip + a * (target - start_tip)), *START_RAD[3:]]) for a in np.linspace(0, 1, n)]
    np.testing.assert_allclose(np.array(servos.goals), np.array(expected), atol=1e-9)
    assert servos.grippers == [GRIPPER] * n


def test_settle_step_corrects_gravity_sag(so101):
    droop = (0.0, 1.6, 2.2, -0.9, 0.0)  # shoulder_lift and elbow_flex sag most, as on the real arm
    arm, servos, events = so101(droop_deg=droop)
    tol, _, max_corrections = _settle_constants()

    assert arm.move_to_pose(TARGET, speed=1.0) is True

    assert np.max(np.abs(servos.measured_deg() - PLANNED_FINAL_DEG)) <= tol
    corrections = np.array(servos.goals[events.count("ik"):])
    assert 1 <= len(corrections) <= max_corrections
    # Joints that do not sag are left at the plan, and the gripper stays where it was.
    np.testing.assert_allclose(corrections[:, [0, 4]], np.tile(PLANNED_FINAL_DEG[[0, 4]], (len(corrections), 1)))
    assert set(servos.grippers) == {GRIPPER}


def test_settle_correction_never_exceeds_its_cap(so101):
    # Far more than any real sag (twice the cap), less than a goal may lead the arm (pacing.MAX_LEAD_DEG).
    arm, servos, events = so101(droop_deg=(0.0, 8.0, 0.0, 0.0, 0.0))
    _, cap, max_corrections = _settle_constants()

    assert arm.move_to_pose(TARGET, speed=1.0) is True  # the move is done, the error left is logged

    corrections = np.array(servos.goals[events.count("ik"):])
    assert len(corrections) == max_corrections
    assert np.all(np.abs(corrections - PLANNED_FINAL_DEG) <= cap + 1e-9)
    assert corrections[-1][1] == pytest.approx(PLANNED_FINAL_DEG[1] + cap)


def test_emergency_stop_while_settling_ends_the_move(so101):
    arm, servos, _ = so101(droop_deg=(0.0, 2.0, 0.0, 0.0, 0.0))
    servos.stop_on_settle_read(arm.emergency_stop)

    assert arm.move_to_pose(TARGET, speed=1.0) is False

    assert servos.goals_at_stop is not None
    assert len(servos.goals) == servos.goals_at_stop  # no correction after the stop


def test_emergency_stop_mid_move_sends_nothing_more_and_returns_false(so101):
    arm, servos, _ = so101()
    servos.stop_after_goals(3, arm.emergency_stop)

    assert arm.move_to_pose(TARGET, speed=1.0) is False
    assert len(servos.goals) == servos.goals_at_stop


def test_joint_and_teleop_commands_send_without_settling(so101):
    arm, servos, _ = so101(droop_deg=(0.0, 3.0, 3.0, 0.0, 0.0))
    reads_before = servos.reads
    near = np.degrees(START_RAD) + 2.0
    commands = [(lambda: arm.move_joints(list(START_RAD)), np.degrees(START_RAD)),
                (lambda: arm.move_joints(list(np.radians(near))), near)]
    if isinstance(arm, SO101FollowerAdapter):
        commands.append((lambda: arm.send_teleop_action([0.1] * 5, 0.5), np.full(5, math.degrees(0.1))))

    for i, (command, goal_deg) in enumerate(commands, start=1):
        assert command() is True
        assert len(servos.goals) == i      # small steps: one goal each, sent at once
        np.testing.assert_allclose(servos.goals[-1], goal_deg)
    # A big move: paced (hal.pacing), on the follower and the leader alike; never a settle step. After a teleop
    # goal the follower reads where the arm is once, to pace from there (not from a goal up to 90 degrees ahead).
    assert arm.move_to_home() is True
    np.testing.assert_allclose(servos.goals[-1], np.zeros(5), atol=1e-9)
    after_teleop = 1 if isinstance(arm, SO101FollowerAdapter) else 0
    assert servos.reads == reads_before + after_teleop  # nothing else read back, nothing corrected


class _FastToyKinematics(_ToyKinematics):
    """The toy, its first three joints moving 10 radians a metre of the tip: a 5 mm waypoint is about 2.9 degrees."""

    def fk(self, joints_rad):
        return super().fk(np.asarray(joints_rad, dtype=float) / 10.0)

    def ik_converge(self, target_pose, q_init_rad, **kwargs):
        q, iters, miss = super().ik_converge(target_pose, q_init_rad, **kwargs)
        q[:3] = q[:3] * 10.0
        return q, iters, miss


def test_move_to_pose_keeps_every_goal_within_10_degrees_of_a_lagging_arm(so101, instant_moves):  # noqa: F811
    """``move_to_pose`` streams its waypoints as goals cut to ``pacing.MAX_LEAD_DEG``, not the follower's teleop cap:
    on an arm that lags them, moving half a degree a goal (not stalled, so a teleop stream would lead it by up to 90),
    a target 46 degrees away on shoulder_pan, waypoints about 2.9 degrees apart, is approached 10 degrees ahead of
    the arm at most."""
    from monorobot.hal.pacing import MAX_LEAD_DEG

    arm, servos, events = so101(reach=2.0)
    arm._kinematics = _FastToyKinematics(events, reach=2.0)
    pos = servos.measured_deg().copy()
    leads: list[float] = []

    def creeping() -> np.ndarray:                           # half a degree toward the goal at each read
        pos[:] = pos + np.clip(servos.goal - pos, -0.5, 0.5)
        return pos.copy()
    servos.measured_deg = creeping
    write = servos.write

    def writing(action) -> None:
        write(action)
        leads.append(float(np.max(np.abs(servos.goal - pos))))
    if isinstance(arm, SO101FollowerAdapter):
        arm._follower.send_action.side_effect = writing
    else:
        arm._leader.send_feedback.side_effect = writing
    tip = START_RAD[:3] / 10.0
    target = (float(tip[0]) + 0.08, float(tip[1]), float(tip[2]))   # shoulder_pan 0.8 rad (46 degrees) on

    arm.move_to_pose(target, speed=1.0)

    assert len(leads) > 10 and max(leads) == pytest.approx(MAX_LEAD_DEG)   # it lagged: cut to 10, never more
