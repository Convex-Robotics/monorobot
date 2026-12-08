"""A stand-in for the Reachy Mini daemon's HTTP API, on ``FakeHttpServer``: its status, motors, state, timed moves,
wake-up and sleep moves, the running list and the cancel, as ``reachy_mini`` 1.14.0's routes answer them.

A timed move takes its ``duration`` in real time, the head going from where it is to the target in a straight
line, and a cancel ends it where it is. As the daemon does, it turns the head's base-frame yaw as a plain number from
the one it reads to the one sent, so a move whose short way passes straight behind the base goes the long way round;
``widest_from_body`` is the largest angle, in radians, the head has been from the body during a move. The wake-up
and sleep moves also turn the body to face front, as the daemon's do. A move sent while another runs ends at once
without moving, as the daemon's busy refusal does (its id is given, then it is gone). Knobs, any time:
``version``, ``daemon_state``, ``motors``, ``wireless``, ``simulation``, ``wake_s``, ``sleep_s``, ``commanded``
(False: a daemon that has commanded nothing since it started, which fails a request for its targets, as the
daemon's own check does, until a move or turning the motors on); ``foreign_move()`` starts a move of another
program. ``refuse_connections()`` closes the server.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from tests.robots.fake_net import FakeHttpServer
from tests.robots.record import Recorder

MOTION_ROUTES = frozenset({
    "POST /api/move/goto", "POST /api/move/play/wake_up", "POST /api/move/play/goto_sleep",
    "POST /api/move/set_target", "POST /api/motors/set_mode/enabled", "POST /api/motors/set_mode/disabled",
    "POST /api/motors/set_mode/gravity_compensation",
})
# What would open a camera, a microphone or the sound direction on a real daemon.
MEDIA_PREFIXES = ("/api/camera", "/api/media", "/api/audio", "/api/volume", "/api/state/doa")

AWAKE = {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
ASLEEP = {"x": -0.021, "y": 0.001, "z": -0.044, "roll": 0.0, "pitch": 0.426, "yaw": 0.0}
AWAKE_ANTENNAS = [-0.1745, 0.1745]
ASLEEP_ANTENNAS = [-3.05, 3.05]


def reachy_moves(channel: str, what: str, args: tuple, kwargs: dict) -> bool:
    return channel == "http" and what in MOTION_ROUTES


@dataclass
class _Body:
    head: dict[str, float] = field(default_factory=lambda: dict(AWAKE))
    body_yaw: float = 0.0
    antennas: list[float] = field(default_factory=lambda: list(AWAKE_ANTENNAS))

    def copy(self) -> _Body:
        return _Body(dict(self.head), self.body_yaw, list(self.antennas))


@dataclass
class _Move:
    target: _Body
    duration: float
    then: Callable[[], None] | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


class FakeReachyDaemon:
    """One daemon and one robot. ``recorder`` records every request; the motion routes are classed as motion."""

    def __init__(self, recorder: Recorder | None = None) -> None:
        self.recorder = recorder if recorder is not None else Recorder(reachy_moves)
        self.version: str | None = "1.14.0"
        self.daemon_state = "running"
        self.motors = "enabled"
        self.wireless = False
        self.simulation = False
        self.wake_s = 0.2
        self.sleep_s = 0.3
        self.commanded = True
        self.present = _Body()
        self.target = self.present.copy()
        self.moves: dict[str, _Move] = {}
        self.cancels: list[str] = []
        self.widest_from_body = 0.0
        self._lock = threading.Lock()
        routes = {
            ("GET", "/api/daemon/status"): self._status,
            ("GET", "/api/motors/status"): lambda q, b: (200, {"mode": self.motors}),
            ("POST", "/api/motors/set_mode/enabled"): self._enable,
            ("GET", "/api/state/full"): self._state,
            ("GET", "/api/move/running"): self._running,
            ("POST", "/api/move/goto"): self._goto,
            ("POST", "/api/move/stop"): self._stop,
            ("POST", "/api/move/play/wake_up"): self._wake_up,
            ("POST", "/api/move/play/goto_sleep"): self._sleep,
        }
        self.server = FakeHttpServer(routes, self.recorder)

    # ------------------------------------------------------------------------------------------ life

    def start(self) -> FakeReachyDaemon:
        self.server.start()
        return self

    def close(self) -> None:
        for move in list(self.moves.values()):
            move.cancelled.set()
        self.server.close()

    def __enter__(self) -> FakeReachyDaemon:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def settings(self) -> dict[str, Any]:
        """The driver's settings that point at this fake."""
        return {"host": "127.0.0.1", "net_port": self.server.port}

    def refuse_connections(self) -> None:
        """The daemon goes away: the next request finds no one listening."""
        self.server.close()

    @property
    def moving(self) -> bool:
        with self._lock:
            return bool(self.moves)

    def media_requests(self) -> list[str]:
        """Every request that would reach a camera, a microphone or the sound direction."""
        out = []
        for sent in self.recorder.sent:
            path = sent.what.split(" ", 1)[-1]
            query = sent.args[0] if sent.args else {}
            if path.startswith(MEDIA_PREFIXES) or query.get("with_doa") == "true" or query.get("with_imu") == "true":
                out.append(sent.what)
        return out

    # ------------------------------------------------------------------------------------------ routes

    def _status(self, query: dict, body: Any) -> tuple[int, Any]:
        return 200, {
            "type": "daemon_status", "robot_name": "reachy_mini", "state": self.daemon_state,
            "wireless_version": self.wireless, "desktop_app_daemon": not self.wireless,
            "simulation_enabled": self.simulation, "mockup_sim_enabled": False, "no_media": False,
            "backend_status": {}, "error": None, "version": self.version,
        }

    def _enable(self, query: dict, body: Any) -> tuple[int, Any]:
        with self._lock:
            # As the daemon does: every target is first set to where the motor is, so nothing jumps.
            self.target = self.present.copy()
            self.motors = "enabled"
            self.commanded = True
        return 200, {"status": "motors changed to enabled mode"}

    def _state(self, query: dict, body: Any) -> tuple[int, Any]:
        with self._lock:
            present, target = self.present.copy(), self.target.copy()
        if not self.commanded and any(query.get(key) == "true" for key in (
                "with_target_head_pose", "with_target_body_yaw", "with_target_antenna_positions")):
            return 500, {"detail": "Internal Server Error"}
        out: dict[str, Any] = {"control_mode": self.motors, "head_pose": present.head, "body_yaw": present.body_yaw,
                               "antennas_position": present.antennas, "timestamp": "2026-11-12T00:00:00Z"}
        if query.get("with_target_head_pose") == "true":
            out["target_head_pose"] = target.head
        if query.get("with_target_body_yaw") == "true":
            out["target_body_yaw"] = target.body_yaw
        if query.get("with_target_antenna_positions") == "true":
            out["target_antennas_position"] = target.antennas
        return 200, out

    def _running(self, query: dict, body: Any) -> tuple[int, Any]:
        with self._lock:
            return 200, [{"uuid": key} for key in self.moves]

    def _goto(self, query: dict, body: Any) -> tuple[int, Any]:
        if not isinstance(body, dict) or not isinstance(body.get("duration"), (int, float)) or body["duration"] <= 0:
            return 422, {"detail": "duration must be a positive number"}
        with self._lock:
            target = self.target.copy()
        if body.get("head_pose") is not None:
            target.head = {key: float(body["head_pose"].get(key, 0.0)) for key in AWAKE}
        if body.get("antennas") is not None:
            target.antennas = [float(v) for v in body["antennas"]]
        if body.get("body_yaw") is not None:
            target.body_yaw = float(body["body_yaw"])
        return 200, {"uuid": self._begin(target, float(body["duration"]))}

    def _wake_up(self, query: dict, body: Any) -> tuple[int, Any]:
        target = _Body(dict(AWAKE), 0.0, list(AWAKE_ANTENNAS))
        return 200, {"uuid": self._begin(target, self.wake_s)}

    def _sleep(self, query: dict, body: Any) -> tuple[int, Any]:
        target = _Body(dict(ASLEEP), 0.0, list(ASLEEP_ANTENNAS))

        def limp() -> None:
            self.motors = "disabled"

        return 200, {"uuid": self._begin(target, self.sleep_s, then=limp)}

    def _stop(self, query: dict, body: Any) -> tuple[int, Any]:
        key = body.get("uuid") if isinstance(body, dict) else None
        with self._lock:
            move = self.moves.get(key)
        self.cancels.append(str(key))
        if move is None:
            # The daemon looks the id up and fails on one it no longer runs.
            return 500, {"detail": "Internal Server Error"}
        move.cancelled.set()
        if move.thread is not None:
            move.thread.join(2.0)
        return 200, {"message": f"Stopped move with UUID: {key}"}

    # ------------------------------------------------------------------------------------------ moves

    def foreign_move(self, duration: float = 1.0) -> str:
        """Another program's timed move, of the head to where it is now."""
        with self._lock:
            target = self.target.copy()
        return self._begin(target, duration)

    def _begin(self, target: _Body, duration: float, then: Callable[[], None] | None = None) -> str:
        key = str(uuid.uuid4())
        move = _Move(target, duration, then)
        with self._lock:
            busy = bool(self.moves)
            if not busy:
                self.moves[key] = move
                self.commanded = True
        if busy:
            return key                     # refused: it never runs, and it is not in the running list
        move.thread = threading.Thread(target=self._play, args=(key, move), daemon=True, name="fake-reachy-move")
        move.thread.start()
        return key

    def _play(self, key: str, move: _Move) -> None:
        with self._lock:
            start = self.present.copy()
        began = time.monotonic()
        try:
            while not move.cancelled.is_set():
                t = min(1.0, (time.monotonic() - began) / move.duration)
                with self._lock:
                    self.target = _mix(start, move.target, t)
                    apart = self.target.head["yaw"] - self.target.body_yaw
                    self.widest_from_body = max(self.widest_from_body,
                                                abs(math.atan2(math.sin(apart), math.cos(apart))))
                    if self.motors == "enabled":
                        self.present = self.target.copy()
                if t >= 1.0:
                    if move.then is not None:
                        move.then()
                    return
                move.cancelled.wait(0.01)
        finally:
            with self._lock:
                self.moves.pop(key, None)


def _mix(a: _Body, b: _Body, t: float) -> _Body:
    return _Body(
        {key: a.head[key] + (b.head[key] - a.head[key]) * t for key in AWAKE},
        a.body_yaw + (b.body_yaw - a.body_yaw) * t,
        [x + (y - x) * t for x, y in zip(a.antennas, b.antennas, strict=True)],
    )


__all__ = ["ASLEEP", "ASLEEP_ANTENNAS", "AWAKE", "AWAKE_ANTENNAS", "MOTION_ROUTES", "FakeReachyDaemon",
           "reachy_moves"]
