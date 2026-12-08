"""A fake arm whose hold after a Stop lasts only while its driver's process runs, as a Damiao motor's does. Each event
is appended to ``trace_path``, one word a line, so a test can read what happened in another process.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, ClassVar

import numpy as np

from monorobot.hal.base import ArmRobot
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.protocol import TelemetryFrame

DOF = 5
REST = [0.0] * DOF
KEEPALIVE_S = 0.02


class ProcessHoldArm(ArmRobot, HoldsAtStop):
    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = True
    CAPABILITIES: ClassVar[dict[str, Any]] = {
        "dof": DOF,
        "joint_limits_lo": [-3.0] * DOF,
        "joint_limits_hi": [3.0] * DOF,
    }
    DISCONNECT_TIMEOUT_S = 2.0

    def __init__(self, trace_path: str | None = None, lower_s: float = 0.6, lower_fails: bool = False,
                 move_s: float = 0.0, hand_over_s: float = 0.0, host: str | None = None,
                 port: int | None = None) -> None:
        # host and port: the address serve hands a robot added by its address; the fake reaches nothing.
        # hand_over_s: how long a disconnect after a Stop takes before it says "hold" (a slow computer's driver).
        super().__init__()
        self.trace_path = trace_path
        self.lower_s = float(lower_s)
        self.lower_fails = bool(lower_fails)
        self.move_s = float(move_s)
        self.hand_over_s = float(hand_over_s)
        self.joints = [0.5] * DOF
        self.motors_on = False
        self.closed = False
        self.latched = False
        self.exit_effect: str | None = None
        self.keepalives = 0
        self._stops = 0
        self._lock = threading.Lock()
        self._keepalive: threading.Thread | None = None

    def trace(self, word: str) -> None:
        if self.trace_path is None:
            return
        fd = os.open(self.trace_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, f"{word}\n".encode())
        finally:
            os.close(fd)

    def _do_connect(self) -> bool:
        self.closed = False
        self.trace("connect")
        return True

    def _motors(self, on: bool) -> None:
        self.motors_on = on
        if on and (self._keepalive is None or not self._keepalive.is_alive()):
            self._keepalive = threading.Thread(target=self._keep_alive, daemon=True, name="fake-keepalive")
            self._keepalive.start()

    def _keep_alive(self) -> None:
        while self.motors_on and not self.closed:
            self.keepalives += 1
            time.sleep(KEEPALIVE_S)

    def _do_disconnect(self) -> None:
        if self.closed:
            return
        if not self.motors_on:
            self.closed = True
            self.exit_effect = None
            self.trace("closed")
        elif self.latched:
            time.sleep(self.hand_over_s)
            self.exit_effect = "hold"
            self.trace("hold")
        else:
            self.joints = list(REST)
            self._motors(False)
            self.closed = True
            self.exit_effect = "rest"
            self.trace("rest")

    def emergency_stop(self) -> None:
        with self._lock:
            self._stops += 1
            self.latched = True
        self.trace("stop")

    def lower_to_rest(self) -> bool:
        self.trace("lowering")
        stops = self._stops
        deadline = time.monotonic() + self.lower_s
        start = list(self.joints)
        while time.monotonic() < deadline:
            if self._stops != stops:
                self.trace("lower_stopped")
                return False
            left = max(0.0, deadline - time.monotonic()) / self.lower_s if self.lower_s else 0.0
            self.joints = [v * left for v in start]
            time.sleep(0.01)
        if self.lower_fails:
            self.trace("lower_failed")
            return False
        self.joints = list(REST)
        self._motors(False)
        self.closed = True
        self.exit_effect = "rest"
        self.trace("lowered")
        return True

    def release(self) -> None:
        self._motors(False)
        self.closed = True
        self.trace("released")

    def is_connected(self) -> bool:
        return not self.closed

    def get_joint_positions(self) -> list[float]:
        return list(self.joints)

    def get_keepalives(self) -> int:
        return self.keepalives

    def is_motors_on(self) -> bool:
        return self.motors_on

    def get_telemetry(self) -> TelemetryFrame:
        return TelemetryFrame(ts=time.time(), robot="fake_process_hold", joints=list(self.joints), pose=[0.0] * 7,
                              gripper=0.0, is_moving=False)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        if self.latched:
            return False
        stops = self._stops
        self._motors(True)
        self.trace("move")
        deadline = time.monotonic() + self.move_s
        while time.monotonic() < deadline:
            if self._stops != stops:
                return False
            time.sleep(0.01)
        self.joints = [float(v) for v in joints]
        return True

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        return False

    def move_to_home(self) -> bool:
        return self.move_joints(list(REST))

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def gripper_open(self, width: float | None = None) -> bool:
        return False

    def gripper_close(self, force: float = 10.0) -> bool:
        return False

    def gripper_get_width(self) -> float:
        return 0.0


def read_trace(path: str | os.PathLike[str]) -> list[str]:
    try:
        with open(path, encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        return []
