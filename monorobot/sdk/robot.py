"""``Robot``: the synchronous client app code uses to drive a robot through its HALServer.

Each method sends a ``Command`` over ZMQ REQ/REP and returns the result, or raises on error.
"""

from __future__ import annotations

from typing import Any

import zmq

from monorobot.hal.protocol import Command, Response
from monorobot.hal.registry import get_ports
from monorobot.sdk.camera import CameraClient
from monorobot.sdk.telemetry import TelemetryStream

# How long a head call waits for its reply, whatever ``timeout_ms`` is. A head call blocks until its move ends, and
# the robot's own driver bounds every call it runs (the Reachy Mini's longest is about 70 s, a slow daemon included),
# so this is past every such bound: the reply comes first.
HEAD_CALL_WAIT_MS = 90_000


class GripperClient:
    """Gripper commands for a ``Robot``, exposed as ``robot.gripper``."""

    def __init__(self, robot: Robot) -> None:
        self._robot = robot

    def open(self, width: float | None = None) -> None:
        """Open the gripper to ``width`` metres; ``None`` opens fully."""
        self._robot._call("gripper_open", width=width)

    def close(self, force: float | None = None) -> None:
        """Close the gripper with ``force`` newtons; ``None`` uses the adapter's default.

        An explicit force needs adapter support and is checked against the configured force limit
        before it reaches the adapter.
        """
        if force is None:
            self._robot._call("gripper_close")
        else:
            self._robot._call("gripper_close", force=force)

    def get_width(self) -> float:
        """Current opening, normalized: 0 = closed, 1 = fully open."""
        return self._robot._call("gripper_get_width")

class Robot:
    """Client for one robot's HALServer. Every call blocks until the server replies.

    ``camera``, ``gripper`` and ``telemetry`` are its ``CameraClient``, ``GripperClient`` and
    ``TelemetryStream``. A call raises ``RuntimeError`` when the server reports an error and
    ``zmq.error.Again`` when a send or receive times out. After a timeout the client reconnects, so the next call,
    ``emergency_stop()`` included, is sent; the server answers it once it has finished the call that timed out.
    """

    def __init__(self, robot_name: str, timeout_ms: int = 5000) -> None:
        """Connect to the HALServer for ``robot_name`` and start the telemetry subscriber.

        ``robot_name`` is a key in ``monorobot.hal.registry.PORT_REGISTRY`` such as ``"unitree_go2"``.
        ``timeout_ms`` is the send and receive timeout. A head call (``move_head``, ``look_at``, ``set_antennas``,
        ``turn_body``, ``wake_up``, ``sleep``) waits for its reply at least ``HEAD_CALL_WAIT_MS``, so a long move
        returns when it ends.
        """
        self.robot_name = robot_name
        cmd_port, tel_port = get_ports(robot_name)
        self._cmd_port = cmd_port
        self._timeout_ms = timeout_ms

        self._ctx = zmq.Context()
        self._socket = self._connect()

        self.camera = CameraClient(self)
        self.gripper = GripperClient(self)
        self.telemetry = TelemetryStream(tel_port)

    def _connect(self) -> zmq.Socket:
        socket = self._ctx.socket(zmq.REQ)
        socket.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
        socket.setsockopt(zmq.SNDTIMEO, self._timeout_ms)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(f"tcp://127.0.0.1:{self._cmd_port}")
        return socket

    def _call(self, method: str, *, _wait_ms: int | None = None, **params: Any) -> Any:
        cmd = Command(method=method, params=params)
        try:
            self._socket.send_json(cmd.model_dump())
            if _wait_ms is not None and _wait_ms > self._timeout_ms:
                self._socket.setsockopt(zmq.RCVTIMEO, _wait_ms)
                try:
                    raw = self._socket.recv_json()
                finally:
                    self._socket.setsockopt(zmq.RCVTIMEO, self._timeout_ms)
            else:
                raw = self._socket.recv_json()
        except zmq.error.Again:
            # A REQ socket that timed out can send nothing more: start a new one, whose next request the server
            # takes after the one that timed out (whose late reply goes nowhere).
            self._socket.close()
            self._socket = self._connect()
            raise
        resp = Response(**raw)

        if not resp.success:
            raise RuntimeError(f"HAL error ({method}): {resp.error}")
        return resp.result

    def move_to_pose(
        self,
        position: list[float],
        orientation: list[float] | None = None,
        speed: float = 0.1,
    ) -> None:
        """Move the end-effector to a Cartesian pose; the adapter solves IK.

        Args:
            position: Target ``[x, y, z]`` in metres, in the robot's base frame.
            orientation: Quaternion ``[qx, qy, qz, qw]``; ``None`` lets the adapter choose.
            speed: The tip's speed in m/s on most arms; the AL5D and Pepper read it as a fraction, 0 to 1
                (``ManipulatorMixin.move_to_pose`` in ``monorobot.hal.base`` says which does what).
        """
        self._call("move_to_pose", position=position, orientation=orientation, speed=speed)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> None:
        """Command all joints to target angles: one per DOF, in radians.

        ``speed`` is a fraction of maximum speed (0.0–1.0).
        """
        self._call("move_joints", joints=joints, speed=speed)

    def move_to_home(self) -> None:
        """Move the robot to its predefined safe home position."""
        self._call("move_to_home")

    def move_base(self, vx: float, vy: float, vyaw: float) -> None:
        """Set base velocity (mobile robots only).

        Args:
            vx: Forward velocity in m/s.
            vy: Lateral velocity in m/s (positive = left).
            vyaw: Rotational velocity in rad/s (positive = counter-clockwise).
        """
        self._call("move_base", vx=vx, vy=vy, vyaw=vyaw)

    def navigate_to(self, x: float, y: float, theta: float = 0.0) -> None:
        """Go to (x, y) metres in the robot's own frame where it stands, +x ahead and +y to its left, and block
        until done (mobile robots only). ``theta`` is in radians; the Go2 and the Create 2 ignore it.
        """
        self._call("navigate_to", x=x, y=y, theta=theta)

    def stand(self) -> None:
        """Move to a standing pose (legged robots only)."""
        self._call("stand")

    def sit(self) -> None:
        """Move to a sitting / low pose (legged robots only)."""
        self._call("sit")

    def recover(self) -> None:
        """Attempt to recover from a fall (legged robots only)."""
        self._call("recover")

    def move_head(self, roll: float, pitch: float, yaw: float, duration: float = 1.0) -> bool:
        """Turn the head to ``roll``, ``pitch`` and ``yaw`` radians relative to the body, taking ``duration``
        seconds, and block until there (True) or stopped (False) (heads only). A Pepper is not a head: its own
        ``move_head`` takes ``yaw_rad``, ``pitch_rad`` and ``speed``, and the robot refuses this call with a message
        saying so."""
        return self._call("move_head", _wait_ms=HEAD_CALL_WAIT_MS, roll=roll, pitch=pitch, yaw=yaw, duration=duration)

    def look_at(self, x: float, y: float, z: float, duration: float = 1.0) -> bool:
        """Turn the head to look at the point (x, y, z) metres in the robot's base frame, taking ``duration``
        seconds, and block until there (True) or stopped (False) (heads only)."""
        return self._call("look_at", _wait_ms=HEAD_CALL_WAIT_MS, x=x, y=y, z=z, duration=duration)

    def set_antennas(self, right: float, left: float, duration: float = 0.5) -> bool:
        """Turn the right and left antennas to ``right`` and ``left`` radians, taking ``duration`` seconds, and
        block until there (True) or stopped (False) (heads only)."""
        return self._call("set_antennas", _wait_ms=HEAD_CALL_WAIT_MS, right=right, left=left, duration=duration)

    def turn_body(self, yaw: float, duration: float = 1.0) -> bool:
        """Turn the body on its base to ``yaw`` radians, taking ``duration`` seconds, and block until there (True)
        or stopped (False) (heads only)."""
        return self._call("turn_body", _wait_ms=HEAD_CALL_WAIT_MS, yaw=yaw, duration=duration)

    def get_head_pose(self) -> dict[str, float]:
        """Where the head, the body and the antennas are now, in radians: ``roll``, ``pitch``, ``yaw``,
        ``body_yaw``, ``right_antenna`` and ``left_antenna`` (heads only)."""
        return self._call("get_head_pose")

    def wake_up(self) -> bool:
        """Move to the robot's awake pose and block until there (True) or stopped (False) (heads only)."""
        return self._call("wake_up", _wait_ms=HEAD_CALL_WAIT_MS)

    def sleep(self) -> bool:
        """Move to the robot's rest pose and block until there (True) or stopped (False) (heads only)."""
        return self._call("sleep", _wait_ms=HEAD_CALL_WAIT_MS)

    def emergency_stop(self) -> None:
        """Stop all motion immediately. Safe to call at any time.

        The adapter holds the current joint positions or enters a damping / safe mode.
        """
        self._call("emergency_stop")

    def get_state(self) -> dict:
        """Return the robot state (``"joints"``, ``"pose"``, ``"gripper"``, ``"is_moving"``, ... per adapter)."""
        return self._call("get_state")

    def close(self) -> None:
        """Disconnect and release ZMQ resources. The instance is unusable afterwards."""
        self.telemetry.stop()
        self._socket.close()
        self._ctx.term()
