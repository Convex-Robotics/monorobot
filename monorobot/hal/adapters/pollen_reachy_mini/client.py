"""A small client of the Reachy Mini daemon's HTTP API, standard library only, and the head's angle arithmetic.

The routes, their payloads and their answers are those of the daemon in ``reachy_mini`` 1.14.0
(``reachy_mini/daemon/app/routers/``, read from the wheel, none of it run). Every route is under ``/api`` on
port 8000. This client never asks the daemon for its camera, its microphones, its sound direction or its IMU.

Angles: the daemon writes a head pose as x, y, z (metres) and roll, pitch, yaw (radians), the extrinsic x, y, z
Euler angles of the head's rotation in the frame fixed to the robot's base. Antennas are [right, left], radians.
"""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

DEFAULT_PORT = 8000

STATUS = "/api/daemon/status"
MOTORS = "/api/motors/status"
ENABLE_MOTORS = "/api/motors/set_mode/enabled"
FULL_STATE = "/api/state/full"
GOTO = "/api/move/goto"
RUNNING = "/api/move/running"
STOP = "/api/move/stop"
WAKE_UP = "/api/move/play/wake_up"
SLEEP = "/api/move/play/goto_sleep"

# The motor modes of /api/motors/status.
ENABLED = "enabled"
DISABLED = "disabled"

# What the state route is asked for: never the sound direction (the microphones) nor the IMU.
_STATE_QUERY = {
    "with_control_mode": "true", "with_head_pose": "true", "with_body_yaw": "true",
    "with_antenna_positions": "true", "with_doa": "false", "with_imu": "false", "use_pose_matrix": "false",
}
_TARGET_QUERY = {"with_target_head_pose": "true", "with_target_body_yaw": "true",
                 "with_target_antenna_positions": "true"}


class DaemonError(Exception):
    """The daemon could not be reached, or it answered with an error or with something this client cannot read."""


class DaemonRefused(DaemonError):
    """The daemon answered with an HTTP error status (``status``)."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Pose:
    """A head pose in the base frame: metres and radians."""

    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float

    def as_json(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "z": self.z, "roll": self.roll, "pitch": self.pitch, "yaw": self.yaw}


@dataclass(frozen=True)
class State:
    """What /api/state/full says. ``target_*`` is what the daemon is commanding, when asked for, else None."""

    control_mode: str | None
    head: Pose
    body_yaw: float
    antennas: tuple[float, float]                    # right, left
    target_head: Pose | None = None
    target_body_yaw: float | None = None
    target_antennas: tuple[float, float] | None = None


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise DaemonError(f"the daemon's {what} is {value!r}, not a finite number")
    return float(value)


def _pose(data: Any, what: str) -> Pose:
    if not isinstance(data, dict):
        raise DaemonError(f"the daemon's {what} is {data!r}, not x, y, z, roll, pitch and yaw")
    return Pose(*(_number(data.get(key), f"{what} {key}") for key in ("x", "y", "z", "roll", "pitch", "yaw")))


def _pair(data: Any, what: str) -> tuple[float, float]:
    if not isinstance(data, list) or len(data) != 2:
        raise DaemonError(f"the daemon's {what} is {data!r}, not two numbers")
    return _number(data[0], what), _number(data[1], what)


def parse_state(data: Any) -> State:
    if not isinstance(data, dict):
        raise DaemonError(f"the daemon's state is {data!r}, not an object")
    mode = data.get("control_mode")
    target_head = data.get("target_head_pose")
    target_yaw = data.get("target_body_yaw")
    target_antennas = data.get("target_antennas_position")
    return State(
        control_mode=mode if isinstance(mode, str) else None,
        head=_pose(data.get("head_pose"), "head pose"),
        body_yaw=_number(data.get("body_yaw"), "body yaw"),
        antennas=_pair(data.get("antennas_position"), "antenna positions"),
        target_head=None if target_head is None else _pose(target_head, "target head pose"),
        target_body_yaw=None if target_yaw is None else _number(target_yaw, "target body yaw"),
        target_antennas=None if target_antennas is None else _pair(target_antennas, "target antenna positions"),
    )


class Daemon:
    """The daemon at ``host``:``port``. Each call is one HTTP request with its own timeout; nothing stays open.
    No proxy is ever used, whatever the environment says: the daemon is on this computer or on the local
    network."""

    def __init__(self, host: str, port: int = DEFAULT_PORT, timeout_s: float = 2.0) -> None:
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        name = f"[{host}]" if ":" in host and not host.startswith("[") else host
        self.base = f"http://{name}:{port}"
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _call(self, method: str, path: str, query: dict[str, str] | None = None, body: Any = None,
              timeout_s: float | None = None) -> Any:
        url = self.base + path + ("?" + urllib.parse.urlencode(query) if query else "")
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(url, data=data, method=method, headers={"Accept": "application/json"})
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with self._opener.open(request, timeout=self.timeout_s if timeout_s is None else timeout_s) as answer:
                raw = answer.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise DaemonRefused(f"{method} {path}: the daemon answered {exc.code}: {detail}", exc.code) from None
        except (urllib.error.URLError, OSError, ValueError) as exc:
            reason = getattr(exc, "reason", exc)
            raise DaemonError(f"{method} {path}: no answer from {self.base} ({reason})") from None
        try:
            return json.loads(raw) if raw else None
        except ValueError:
            raise DaemonError(f"{method} {path}: the answer is not JSON: {raw[:120]!r}") from None

    def get(self, path: str, query: dict[str, str] | None = None, timeout_s: float | None = None) -> Any:
        return self._call("GET", path, query, timeout_s=timeout_s)

    def post(self, path: str, body: Any = None, timeout_s: float | None = None) -> Any:
        return self._call("POST", path, body=body, timeout_s=timeout_s)

    # ------------------------------------------------------------------------------------------ reads

    def status(self) -> dict[str, Any]:
        answer = self.get(STATUS)
        if not isinstance(answer, dict):
            raise DaemonError(f"the daemon's status is {answer!r}, not an object")
        return answer

    def motor_mode(self) -> str:
        answer = self.get(MOTORS)
        mode = answer.get("mode") if isinstance(answer, dict) else None
        if not isinstance(mode, str):
            raise DaemonError(f"the daemon's motor status is {answer!r}")
        return mode

    def state(self, *, targets: bool = False) -> State:
        """The state; with ``targets``, also what the daemon is commanding. A daemon that has commanded nothing yet
        (no move and no motor turned on since it started) refuses the targets with an error status; the state then
        comes without them (``target_*`` None)."""
        if targets:
            try:
                return parse_state(self.get(FULL_STATE, {**_STATE_QUERY, **_TARGET_QUERY}))
            except DaemonRefused:
                pass
        return parse_state(self.get(FULL_STATE, _STATE_QUERY))

    def running(self, timeout_s: float | None = None) -> list[str]:
        """The ids of the moves the daemon lists as running: those started through its HTTP API, by any client. A
        move a program runs through the maker's Python SDK in its own session is not in this list."""
        answer = self.get(RUNNING, timeout_s=timeout_s)
        if not isinstance(answer, list):
            raise DaemonError(f"the daemon's running moves are {answer!r}, not a list")
        return [str(item["uuid"]) for item in answer if isinstance(item, dict) and "uuid" in item]

    # ------------------------------------------------------------------------------------------ moves

    def goto(self, *, duration: float, head: Pose | None = None, antennas: tuple[float, float] | None = None,
             body_yaw: float | None = None) -> str:
        """Start the daemon's timed move (its ``goto_target``, minimum jerk); return the move's id. What is left
        out stays where it is."""
        body: dict[str, Any] = {"duration": duration, "interpolation": "minjerk"}
        if head is not None:
            body["head_pose"] = head.as_json()
        if antennas is not None:
            body["antennas"] = list(antennas)
        if body_yaw is not None:
            body["body_yaw"] = body_yaw
        return self._move_id(self.post(GOTO, body), GOTO)

    def play(self, path: str) -> str:
        """Start one of the daemon's own moves (``WAKE_UP``, ``SLEEP``); return its id."""
        return self._move_id(self.post(path), path)

    def enable_motors(self) -> None:
        """Turn the motors on. The daemon first sets every target to where the motor is, so nothing jumps."""
        self.post(ENABLE_MOTORS)

    def cancel(self, move: str, timeout_s: float | None = None) -> None:
        """Cancel one running move: it ends where it is, motors on. A move that already ended is not an error."""
        try:
            self.post(STOP, {"uuid": move}, timeout_s=timeout_s)
        except DaemonRefused:
            # The daemon answers a move it no longer runs with an error status (it looks the id up and fails).
            pass

    @staticmethod
    def _move_id(answer: Any, path: str) -> str:
        move = answer.get("uuid") if isinstance(answer, dict) else None
        if not isinstance(move, str) or not move:
            raise DaemonError(f"POST {path}: the daemon gave no move id ({answer!r})")
        return move


# ---------------------------------------------------------------------------------------------- angles


def wrap(angle: float) -> float:
    """The same angle in -pi..pi."""
    return math.atan2(math.sin(angle), math.cos(angle))


def look_at_angles(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Roll, pitch and yaw of the head pointing its +x at (x, y, z), by the shortest turn from straight ahead, as
    the maker's ``look_at_world_pose`` turns it. The point must not be the origin."""
    norm = math.sqrt(x * x + y * y + z * z)
    tx, ty, tz = x / norm, y / norm, z / norm
    # Axis (1, 0, 0) x t = (0, -tz, ty); angle acos(tx). Rodrigues' formula for the rotation matrix.
    s = math.hypot(ty, tz)
    if s < 1e-12:
        if tx > 0:
            return 0.0, 0.0, 0.0
        return 0.0, 0.0, math.pi                       # straight behind: half a turn about z
    ax, ay, az = 0.0, -tz / s, ty / s
    angle = math.acos(max(-1.0, min(1.0, tx)))
    c, sn, v = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    r00 = c + ax * ax * v
    r10 = ay * ax * v + az * sn
    r20 = az * ax * v - ay * sn
    r21 = az * ay * v + ax * sn
    r22 = c + az * az * v
    return math.atan2(r21, r22), math.asin(max(-1.0, min(1.0, -r20))), math.atan2(r10, r00)


def quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """(qx, qy, qz, qw) of the extrinsic x, y, z rotation."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


__all__ = [
    "DEFAULT_PORT", "DISABLED", "ENABLED", "Daemon", "DaemonError", "DaemonRefused", "Pose", "State", "look_at_angles",
    "parse_state", "quaternion", "wrap",
]
