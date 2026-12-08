"""A tiny base with two arms on it that records each command on channel ``base``, ``left`` or ``right``."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from monorobot.hal.base import MOBILE_PAIR_SIDES, ManipulatorMixin, MobileBimanualRobot
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.protocol import TelemetryFrame
from tests.robots.record import Recorder

TINY_ARM_LO = [-1.0, -0.5]
TINY_ARM_HI = [1.0, 2.0]
TINY_SPEED_M_S = 0.2
TINY_VYAW_RAD_S = 1.0
# What the tiny base would send to turn a motor off. It never sends it; a broken one in the tests does.
OFF_WORDS = frozenset({"torque_off", "release"})
POSE_WORDS = "move_to_pose moves one arm: use get_left_arm() or get_right_arm()"


class TinyPairArm(ManipulatorMixin):
    def __init__(self, robot: TinyMobilePair, side: str) -> None:
        self._robot = robot
        self.side = side

    def get_joint_positions(self) -> list[float]:
        return list(self._robot._joints[self.side])

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        return self._robot._arms_to("move_joints", {self.side: [float(v) for v in joints]})

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        return self._robot._arms_to("move_to_pose", {self.side: [0.1, 0.2]})

    def move_to_home(self) -> bool:
        return self._robot._arms_to("move_joints", {self.side: [0.0, 0.0]})

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def gripper_open(self, width: float | None = None) -> bool:
        return self._robot._grips_to({self.side: 1.0})

    def gripper_close(self, force: float = 10.0) -> bool:
        return self._robot._grips_to({self.side: 0.0})

    def gripper_get_width(self) -> float:
        return self._robot._grips[self.side]

    def model_dump(self) -> dict[str, Any]:
        return {"side": self.side, "joint_positions": self.get_joint_positions()}


class TinyMobilePair(MobileBimanualRobot, HoldsAtStop):
    """A base and two two-joint arms, each with a gripper. ``move_s`` is how long an arm move takes."""

    CAPABILITIES: dict[str, Any] = {
        "dof": 4,
        "joint_limits_lo": TINY_ARM_LO * 2,
        "joint_limits_hi": TINY_ARM_HI * 2,
        "arms": {side: {"joint_limits_lo": list(TINY_ARM_LO), "joint_limits_hi": list(TINY_ARM_HI)}
                 for side in MOBILE_PAIR_SIDES},
        "max_base_speed_m_s": TINY_SPEED_M_S,
        "max_vyaw_rad_s": TINY_VYAW_RAD_S,
    }

    def __init__(self, recorder: Recorder | None = None, move_s: float = 0.05, fail_connect: bool = False) -> None:
        super().__init__()
        self.recorder = recorder if recorder is not None else Recorder.still()
        self.move_s = move_s
        self.fail_connect = fail_connect
        self._up = False
        self._joints = {side: [0.0, 0.0] for side in MOBILE_PAIR_SIDES}
        self._grips = dict.fromkeys(MOBILE_PAIR_SIDES, 1.0)
        self._views = {side: TinyPairArm(self, side) for side in MOBILE_PAIR_SIDES}
        self.speed: tuple[float, float, float] = (0.0, 0.0, 0.0)


    def _do_connect(self) -> bool:
        if self.fail_connect:
            return False
        self._up = True
        return True

    def _do_disconnect(self) -> None:
        if self._up:
            self._do_stop_base()
        self._up = False

    def is_connected(self) -> bool:
        return self._up

    def get_joint_positions(self) -> list[float]:
        return [q for side in MOBILE_PAIR_SIDES for q in self._joints[side]]

    def get_telemetry(self) -> TelemetryFrame:
        return TelemetryFrame(ts=time.time(), robot="tiny_mobile_pair", joints=self.get_joint_positions(),
                              pose=[0.0] * 7, gripper=1.0 - self.gripper_get_width(), is_moving=False)

    def get_left_arm(self) -> TinyPairArm:
        return self._views["left"]

    def get_right_arm(self) -> TinyPairArm:
        return self._views["right"]

    def _do_move_base(self, vx: float, vy: float, vyaw: float) -> None:
        if not self._up:
            raise RuntimeError("TinyMobilePair is not connected")
        self.speed = (vx, vy, vyaw)
        self.recorder.add("base", "speed", (vx, vy, vyaw), moves=any((vx, vy, vyaw)))

    def _do_stop_base(self) -> None:
        self.speed = (0.0, 0.0, 0.0)
        self.recorder.add("base", "speed", (0.0, 0.0, 0.0), moves=False)

    def _do_freeze_arms(self) -> None:
        for side in MOBILE_PAIR_SIDES:
            self.recorder.add(side, "freeze", tuple(self._joints[side]), moves=False)


    def _arms_to(self, what: str, goals: dict[str, list[float]]) -> bool:
        """Each arm lands where it is sent: holding the limits is the safety check's job."""
        def run(stops: int) -> bool:
            if not self._up:
                raise RuntimeError("TinyMobilePair is not connected")
            for side, joints in goals.items():
                self.recorder.add(side, what, tuple(joints), moves=True)
            if not self._wait(self.move_s, stops):
                return False
            for side, joints in goals.items():
                self._joints[side] = list(joints)
            return True
        return self._arm_move(what, run, tuple(goals))

    def _grips_to(self, widths: dict[str, float]) -> bool:
        def run(stops: int) -> bool:
            if not self._up:
                raise RuntimeError("TinyMobilePair is not connected")
            for side, width in widths.items():
                self.recorder.add(side, "gripper", (width,), moves=True)
                self._grips[side] = width
            return True
        return self._arm_move("gripper", run, tuple(widths))

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Both arms: the left arm's two joints, then the right's."""
        values = [float(v) for v in joints]
        if len(values) != 4:
            raise ValueError(f"move_joints expects 4 values (the left arm's 2, then the right's), got {len(values)}")
        return self._arms_to("move_joints", {"left": values[:2], "right": values[2:]})

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        raise ValueError(POSE_WORDS)

    def move_to_home(self) -> bool:
        return self.move_joints([0.0] * 4)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self._views["right"].get_end_effector_pose()

    def gripper_open(self, width: float | None = None) -> bool:
        return self._grips_to(dict.fromkeys(MOBILE_PAIR_SIDES, 1.0))

    def gripper_close(self, force: float = 10.0) -> bool:
        return self._grips_to(dict.fromkeys(MOBILE_PAIR_SIDES, 0.0))

    def gripper_get_width(self) -> float:
        return sum(self.gripper_get_widths()) / 2

    def gripper_get_widths(self) -> tuple[float, float]:
        return self._grips["left"], self._grips["right"]


def turns_off(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return what in OFF_WORDS


__all__ = ["OFF_WORDS", "POSE_WORDS", "TINY_ARM_HI", "TINY_ARM_LO", "TINY_SPEED_M_S", "TINY_VYAW_RAD_S",
           "TinyMobilePair", "TinyPairArm", "turns_off"]
