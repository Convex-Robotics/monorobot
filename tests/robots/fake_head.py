"""A tiny head robot for the head class's tests and the conformance suite's head section. It drives nothing: each
move is recorded, then waits out its duration (or a stop) and lands where it was sent."""

from __future__ import annotations

import math
import threading
import time

from monorobot.hal.base import HEAD_POSE_KEYS, HeadRobot
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.safety import SafetyViolation
from tests.robots.record import Recorder

TINY_HEAD_LIMITS = {
    "roll": [-0.5, 0.5],
    "pitch": [-0.6, 0.4],
    "yaw": [-1.2, 1.2],
    "body_yaw": [-2.8, 2.8],
    "antenna": [-3.0, 3.0],
    "duration_s": [0.05, 10.0],
    "look_at_m": [0.05, 5.0],
}
AWAKE = {"roll": 0.0, "pitch": 0.0, "yaw": 0.0, "body_yaw": 0.0, "right_antenna": 0.0, "left_antenna": 0.0}
ASLEEP = {**AWAKE, "pitch": 0.35, "right_antenna": -3.0, "left_antenna": 3.0}


class TinyHead(HeadRobot):
    """``move_s`` is how long wake_up() and sleep() take. ``look_reach`` is the yaw and pitch look_at() may turn to;
    a point needing more is refused."""

    CAPABILITIES = {"kind": "head", "dof": len(HEAD_POSE_KEYS), "head": TINY_HEAD_LIMITS}

    def __init__(self, recorder: Recorder | None = None, move_s: float = 0.05, fail_connect: bool = False) -> None:
        super().__init__()
        self.recorder = recorder if recorder is not None else Recorder.still()
        self.move_s = move_s
        self.fail_connect = fail_connect
        self._up = False
        self._pose = dict(ASLEEP)
        self._lock = threading.Lock()

    def _send(self, what: str, stops: int, seconds: float, **target: float) -> bool:
        if self._stopped_since(stops):
            return False
        self.recorder.add("head", what, (), target, moves=True)
        if not self._wait(seconds, stops):
            return False
        with self._lock:
            self._pose.update(target)
        return True

    def _do_connect(self) -> bool:
        if self.fail_connect:
            return False
        self._up = True
        return True

    def _do_disconnect(self) -> None:
        self._up = False

    def is_connected(self) -> bool:
        return self._up

    def get_head_pose(self) -> dict[str, float]:
        with self._lock:
            return dict(self._pose)

    def get_joint_positions(self) -> list[float]:
        pose = self.get_head_pose()
        return [pose[key] for key in HEAD_POSE_KEYS]

    def get_telemetry(self) -> TelemetryFrame:
        return TelemetryFrame(ts=time.time(), robot="tiny_head", joints=self.get_joint_positions(),
                              pose=[0.0] * 7, gripper=0.0, is_moving=self._move_lock.locked())

    def _do_move_head(self, roll: float, pitch: float, yaw: float, duration: float, stops: int) -> bool:
        return self._send("move_head", stops, duration, roll=roll, pitch=pitch, yaw=yaw)

    def _do_look_at(self, x: float, y: float, z: float, duration: float, stops: int) -> bool:
        yaw, pitch = math.atan2(y, x), -math.atan2(z, math.hypot(x, y))
        if not (self._inside("yaw", yaw) and self._inside("pitch", pitch)):
            raise SafetyViolation(f"the head cannot turn to look at ({x}, {y}, {z})")
        return self._send("look_at", stops, duration, roll=0.0, pitch=pitch, yaw=yaw)

    def _do_set_antennas(self, right: float, left: float, duration: float, stops: int) -> bool:
        return self._send("set_antennas", stops, duration, right_antenna=right, left_antenna=left)

    def _do_turn_body(self, yaw: float, duration: float, stops: int) -> bool:
        return self._send("turn_body", stops, duration, body_yaw=yaw)

    def _do_wake_up(self, stops: int) -> bool:
        return self._send("wake_up", stops, self.move_s, **AWAKE)

    def _do_sleep(self, stops: int) -> bool:
        return self._send("sleep", stops, self.move_s, **ASLEEP)

    def _do_stop(self) -> None:
        self.recorder.add("head", "stop", moves=False)

    @staticmethod
    def _inside(key: str, value: float) -> bool:
        lower, upper = TINY_HEAD_LIMITS[key]
        return lower <= value <= upper


__all__ = ["ASLEEP", "AWAKE", "TINY_HEAD_LIMITS", "TinyHead"]
