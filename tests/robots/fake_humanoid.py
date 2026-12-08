"""A tiny walking humanoid and a tiny pair of arms that record each command and drive nothing."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from monorobot.hal.base import BimanualArmRobot, LeggedHumanoidRobot, ManipulatorMixin
from monorobot.hal.protocol import TelemetryFrame
from tests.robots.record import Recorder

# Two joints per arm, so a check that counts them arm by arm has something to count.
TINY_ARM = {"joint_limits_lo": [-1.0, -0.5], "joint_limits_hi": [1.0, 2.0]}
TINY_WALK = {"vx": [-0.3, 0.5], "vy": [-0.3, 0.3], "vyaw": [-0.6, 0.6], "navigate_m": [0.05, 3.0]}
TINY_GESTURES = ["wave", "clap"]
# What the tiny walker would send to make the robot go limp. It never sends it; a broken one in the tests does.
LIMP_WORDS = frozenset({"damp", "zero_torque"})


def limp(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return what in LIMP_WORDS


def _caps(kind: str, **more: Any) -> dict[str, Any]:
    return {
        "kind": kind,
        "dof": 4,
        "joint_limits_lo": TINY_ARM["joint_limits_lo"] * 2,
        "joint_limits_hi": TINY_ARM["joint_limits_hi"] * 2,
        "arms": {"left": dict(TINY_ARM), "right": dict(TINY_ARM)},
        **more,
    }


class TinyWalker(LeggedHumanoidRobot):
    """``gesture_s`` is how long a gesture takes. ``allowed`` is what ``_walking_allowed()`` says while connected."""

    CAPABILITIES = _caps(
        "humanoid", walk=TINY_WALK, max_base_speed_m_s=0.5, max_vyaw_rad_s=0.6, extras={"gestures": TINY_GESTURES},
    )

    def __init__(self, recorder: Recorder | None = None, gesture_s: float = 0.05, fail_connect: bool = False) -> None:
        super().__init__()
        self.recorder = recorder if recorder is not None else Recorder.still()
        self.gesture_s = gesture_s
        self.fail_connect = fail_connect
        self.allowed = True
        self._up = False
        self._arms = {"left": [0.1, 0.2], "right": [-0.1, 0.3]}

    def _do_connect(self) -> bool:
        if self.fail_connect:
            return False
        self._up = True
        return True

    def _do_disconnect(self) -> None:
        self._up = False

    def is_connected(self) -> bool:
        return self._up

    def get_state(self) -> dict[str, Any]:
        return {"fsm_id": 500 if self._up else None, "fsm_mode": 0 if self._up else None,
                "walking_allowed": self._walking_allowed(), "battery_pct": 80.0 if self._up else None}

    def get_joint_positions(self) -> list[float]:
        return self._arm_joints("left") + self._arm_joints("right")

    def get_telemetry(self) -> TelemetryFrame:
        return TelemetryFrame(ts=time.time(), robot="tiny_walker", joints=self.get_joint_positions(),
                              pose=[0.0] * 7, gripper=0.0, is_moving=self._move_lock.locked())

    def _do_walk(self, vx: float, vy: float, vyaw: float, duration: float) -> None:
        self.recorder.add("loco", "walk", (vx, vy, vyaw, duration), moves=any((vx, vy, vyaw)))

    def _do_gesture(self, name: str, stops: int) -> bool:
        if self._stopped_since(stops):
            return False
        self.recorder.add("arm", "gesture", (name,), moves=True)
        return self._wait(self.gesture_s, stops)

    def _do_stop(self) -> None:
        self.recorder.add("loco", "walk", (0.0, 0.0, 0.0, self.WALK_TICK_S), moves=False)

    def _walking_allowed(self) -> bool:
        return self._up and self.allowed

    def _arm_joints(self, side: str) -> list[float]:
        return list(self._arms[side])


class TinyPairArm(ManipulatorMixin):
    def __init__(self, pair: TinyPair, side: str) -> None:
        self.pair = pair
        self.side = side

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        return self.pair._send(self.side, "move_joints", list(joints))

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        return self.pair._send(self.side, "move_to_pose", list(position))

    def move_to_home(self) -> bool:
        return self.pair._send(self.side, "move_to_home", [0.0, 0.0])

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def gripper_open(self, width: float | None = None) -> bool:
        return False

    def gripper_close(self, force: float = 10.0) -> bool:
        return False

    def gripper_get_width(self) -> float:
        return 0.0

    def get_joint_positions(self) -> list[float]:
        return list(self.pair._arms[self.side])


class TinyPair(BimanualArmRobot):
    """Two arms of two joints each. Its own arm calls move both arms; each view moves one."""

    CAPABILITIES = _caps("bimanual_arm")

    def __init__(self, recorder: Recorder | None = None) -> None:
        super().__init__()
        self.recorder = recorder if recorder is not None else Recorder.still()
        self._up = False
        self._latched = False
        self._arms = {"left": [0.0, 0.0], "right": [0.0, 0.0]}
        self._lock = threading.Lock()
        self._views = {side: TinyPairArm(self, side) for side in self._arms}

    def _send(self, side: str, what: str, joints: list[float]) -> bool:
        if self._latched or not self._up:
            return False
        self.recorder.add(f"arm:{side}", what, tuple(joints), moves=True)
        if what == "move_joints":
            with self._lock:
                if side == "both":
                    self._arms["left"], self._arms["right"] = joints[:2], joints[2:]
                else:
                    self._arms[side] = list(joints)
        return True

    def _do_connect(self) -> bool:
        if self._latched:
            return False
        self._up = True
        return True

    def _do_disconnect(self) -> None:
        self._up = False

    def is_connected(self) -> bool:
        return self._up

    def emergency_stop(self) -> None:
        self.recorder.add("arm:both", "stop", moves=False)

    def _stop_and_latch(self) -> None:
        self._latched = True
        self.emergency_stop()

    def get_left_arm(self) -> TinyPairArm:
        return self._views["left"]

    def get_right_arm(self) -> TinyPairArm:
        return self._views["right"]

    def get_joint_positions(self) -> list[float]:
        with self._lock:
            return self._arms["left"] + self._arms["right"]

    def get_telemetry(self) -> TelemetryFrame:
        return TelemetryFrame(ts=time.time(), robot="tiny_pair", joints=self.get_joint_positions(),
                              pose=[0.0] * 7, gripper=0.0, is_moving=False)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        return self._send("both", "move_joints", list(joints))

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        return self._send("both", "move_to_pose", list(position))

    def move_to_home(self) -> bool:
        return self._send("both", "move_joints", [0.0] * 4)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def gripper_open(self, width: float | None = None) -> bool:
        return False

    def gripper_close(self, force: float = 10.0) -> bool:
        return False

    def gripper_get_width(self) -> float:
        return 0.0


__all__ = ["LIMP_WORDS", "TINY_ARM", "TINY_GESTURES", "TINY_WALK", "TinyPair", "TinyPairArm", "TinyWalker", "limp"]
