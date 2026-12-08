"""A tiny base with one arm on it that records each command and drives nothing."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from monorobot.hal.base import MobileArmRobot
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.protocol import TelemetryFrame
from tests.robots.record import Recorder

TINY_ARM_LO = [-1.0, -0.5]
TINY_ARM_HI = [1.0, 2.0]
TINY_SPEED_M_S = 0.2
TINY_VYAW_RAD_S = 1.0
# What the tiny mobile arm would send to turn a motor off. It never sends it; a broken one in the tests does.
OFF_WORDS = frozenset({"torque_off", "release"})


class TinyMobileArm(MobileArmRobot, HoldsAtStop):
    """A base and a two-joint arm with a gripper. ``move_s`` is how long an arm move takes."""

    CAPABILITIES: dict[str, Any] = {
        "kind": "base",
        "dof": 2,
        "joint_limits_lo": list(TINY_ARM_LO),
        "joint_limits_hi": list(TINY_ARM_HI),
        "max_base_speed_m_s": TINY_SPEED_M_S,
        "max_vyaw_rad_s": TINY_VYAW_RAD_S,
    }

    def __init__(self, recorder: Recorder | None = None, move_s: float = 0.05, fail_connect: bool = False) -> None:
        super().__init__()
        self.recorder = recorder if recorder is not None else Recorder.still()
        self.move_s = move_s
        self.fail_connect = fail_connect
        self._up = False
        self._joints = [0.0, 0.0]
        self._grip = 1.0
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
        return list(self._joints)

    def get_base_speed(self) -> list[float]:
        """The speed last set on the wheels: (vx, vy, vyaw)."""
        return list(self.speed)

    def get_telemetry(self) -> TelemetryFrame:
        return TelemetryFrame(ts=time.time(), robot="tiny_mobile_arm", joints=self.get_joint_positions(),
                              pose=[0.0] * 7, gripper=self._grip, is_moving=self._arm_lock.locked())

    def _do_move_base(self, vx: float, vy: float, vyaw: float) -> None:
        if not self._up:
            raise RuntimeError("TinyMobileArm is not connected")
        self.speed = (vx, vy, vyaw)
        self.recorder.add("base", "speed", (vx, vy, vyaw), moves=any((vx, vy, vyaw)))

    def _do_stop_base(self) -> None:
        self.speed = (0.0, 0.0, 0.0)
        self.recorder.add("base", "speed", (0.0, 0.0, 0.0), moves=False)

    def _do_freeze_arm(self) -> None:
        self.recorder.add("arm", "freeze", tuple(self._joints), moves=False)


    def _arm_to(self, what: str, joints: list[float]) -> bool:
        def run(stops: int) -> bool:
            if not self._up:
                raise RuntimeError("TinyMobileArm is not connected")
            for i, value in enumerate(joints):
                if not TINY_ARM_LO[i] <= value <= TINY_ARM_HI[i]:
                    raise ValueError(f"joint {i} {value} is past its limits")
            self.recorder.add("arm", what, tuple(joints), moves=True)
            if not self._wait(self.move_s, stops):
                return False
            self._joints = list(joints)
            return True
        return self._arm_move(what, run)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        return self._arm_to("move_joints", [float(v) for v in joints])

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        return self._arm_to("move_to_pose", [0.1, 0.2])

    def move_to_home(self) -> bool:
        return self._arm_to("move_joints", [0.0, 0.0])

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def _grip_to(self, width: float) -> bool:
        def run(stops: int) -> bool:
            if not self._up:
                raise RuntimeError("TinyMobileArm is not connected")
            self.recorder.add("arm", "gripper", (width,), moves=True)
            self._grip = width
            return True
        return self._arm_move("gripper", run)

    def gripper_open(self, width: float | None = None) -> bool:
        return self._grip_to(1.0)

    def gripper_close(self, force: float = 10.0) -> bool:
        return self._grip_to(0.0)

    def gripper_get_width(self) -> float:
        return self._grip


def turns_off(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return what in OFF_WORDS


__all__ = ["OFF_WORDS", "TINY_ARM_HI", "TINY_ARM_LO", "TINY_SPEED_M_S", "TINY_VYAW_RAD_S", "TinyMobileArm",
           "turns_off"]
