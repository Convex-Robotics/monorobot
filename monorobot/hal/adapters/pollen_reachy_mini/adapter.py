"""Pollen Robotics Reachy Mini (Lite and Wireless): a head that tilts and turns on a body that turns, with two
antennas, through the maker's daemon.

Preview: not yet run on a real robot. Tested against a stand-in for the Reachy Mini daemon, written from the
daemon's routes in ``reachy_mini`` 1.14.0.

How it talks to the robot: the daemon's HTTP API on port 8000 (``client.py``), standard library only, so there is
no extra. The daemon runs on this computer for the Lite (``localhost``) and on the robot for the Wireless
(``reachy-mini.local`` or its address). The maker's Python package is not used: importing it loads its camera code,
and it needs GStreamer.

- Connect reads the daemon's status and version (1.14.0 or a newer 1.x; an older or unknown one is refused, as
  is a daemon that is not running), the motor mode and the robot's state. It moves nothing and never starts or
  wakes the robot. With the motors off (asleep), every move but ``wake_up()`` and ``sleep()`` is refused until
  ``wake_up()``.
- Every move is the daemon's timed move (its ``goto_target``, minimum jerk, over ``duration`` seconds), never the
  stream of raw targets. A move blocks until the daemon has run it (True), or a stop ends it (False). It returns
  True only when the daemon's commanded target is the one asked for, so a move another program replaced is a
  False. A move is refused while the daemon runs another program's move.
- Angles: ``roll``, ``pitch`` and ``yaw`` are the head's, relative to the body; the daemon's head pose is in the
  base frame, so the driver adds the body's yaw. ``turn_body()`` turns the head with the body. ``move_head()``
  and ``look_at()`` leave the body where it is and put the head back at its centre (x, y, z of zero), as the
  maker's ``look_at_world`` does. ``look_at(x, y, z)`` is a point in metres in the frame fixed to the base at the
  head's centre, +x ahead, +y left, +z up; the head turns to it by the shortest turn, and a point the head would
  need more than its limits for is refused (``SafetyViolation``, nothing sent).
- The daemon turns the head's yaw in the base frame as a plain number between -180 and 180 degrees, so a move
  whose short way passes straight behind the base (base-frame yaw 180 degrees) would swing the head the long way
  round, far past its limit from the body. Such a move is refused (``SafetyViolation``, nothing sent): with the
  body turned far round, the head can face no further back than straight behind.
- ``wake_up()`` turns the motors on if they are off (the daemon first sets each target to where the motor is, so
  nothing jumps), then runs the daemon's own wake-up move, which plays a short sound on the robot's speaker.
  ``sleep()`` runs the daemon's sleep move, which also plays a sound, and at its end the daemon turns the motors
  off: the head rests limp. Both moves also turn the body back to face front (body yaw 0).
- ``emergency_stop()`` cancels this driver's move and every other move started through the daemon's HTTP API
  (the only ones the daemon lists). A move another program runs through the maker's Python SDK in its own
  session is not listed there, so the stop does not reach it: cut the robot's power for that. The robot stays
  where it stopped with its motors on (stop effect ``stops``). A move whose daemon stops answering is cancelled
  if the daemon still takes the cancel; if the link is gone the daemon finishes the timed move it was given,
  which ends by itself.
- This driver never asks the daemon for the camera, the microphones, the sound direction or the IMU.
- Limits: ``body_yaw`` and ``antenna`` from the robot URDF in ``reachy_mini`` 1.14.0, read with
  ``urdf_joint_limits`` from ``description/reachy_mini_joints.urdf`` (the nine motor joints only; see
  ``description/SOURCE.txt``); ``yaw`` at most 65 degrees from the body, the daemon's own solver's bound in the same
  package; ``roll`` and ``pitch`` -40..40 degrees, the maker's documented safety limits.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from monorobot.hal.adapters.pollen_reachy_mini import client
from monorobot.hal.adapters.pollen_reachy_mini.client import Daemon, DaemonError, DaemonRefused, Pose
from monorobot.hal.base import HEAD_POSE_KEYS, HeadRobot
from monorobot.hal.limits import tighter, urdf_joint_limits
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.safety import SafetyViolation

logger = logging.getLogger(__name__)

SLUG = "pollen_reachy_mini"
URDF_PATH = Path(__file__).parent / "description" / "reachy_mini_joints.urdf"

# The daemon version the driver was written from, and the oldest it takes.
TESTED_VERSION = (1, 14, 0)

_BODY = urdf_joint_limits(URDF_PATH, ("yaw_body",))[0]
_ANTENNA = tighter(urdf_joint_limits(URDF_PATH, ("right_antenna",)), urdf_joint_limits(URDF_PATH, ("left_antenna",)))[0]
ROLL_PITCH_LIMIT_RAD = math.radians(40.0)
HEAD_YAW_FROM_BODY_RAD = math.radians(65.0)

HEAD_LIMITS: dict[str, list[float]] = {
    "roll": [-ROLL_PITCH_LIMIT_RAD, ROLL_PITCH_LIMIT_RAD],
    "pitch": [-ROLL_PITCH_LIMIT_RAD, ROLL_PITCH_LIMIT_RAD],
    "yaw": [-HEAD_YAW_FROM_BODY_RAD, HEAD_YAW_FROM_BODY_RAD],
    "body_yaw": [_BODY[0], _BODY[1]],
    "antenna": [_ANTENNA[0], _ANTENNA[1]],
    # The driver's own bounds: no move shorter than a tenth of a second or longer than ten seconds, and a point to
    # look at between 5 cm and 5 m from the head's centre.
    "duration_s": [0.1, 10.0],
    "look_at_m": [0.05, 5.0],
}

POLL_S = 0.05
# How long past its duration a move may run before the driver calls it late, cancels it and returns False.
MOVE_MARGIN_S = 3.0
# The daemon's wake-up and sleep moves take a few seconds each (sleep up to about eight).
PLAY_TIMEOUT_S = 20.0
# A move's commanded target counts as the one asked for within this (the daemon's last step lands a hair short).
TARGET_TOLERANCE_RAD = 0.03
STOP_TIMEOUT_S = 1.0
# The longest one request may take (the request_timeout_s setting). It is bounded so that a whole call, every
# request of it waiting its full time, still fits inside RPC_TIMEOUT_S.
MAX_REQUEST_TIMEOUT_S = 5.0
# The most requests one move call makes up to and including the one that starts its move, and after the move has
# left the running list.
REQUESTS_BEFORE = 5
REQUESTS_AFTER = 3
_VERSION = re.compile(r"^(\d+)\.(\d+)\.(\d+)")
_BAD_HOST = re.compile(r"[\s/?#@\\]")


def _port(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 65535:
        raise ValueError(f"net_port must be a TCP port number, 1 to 65535, not {value!r}")
    return value


def _timeout(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not 0.0 < value <= MAX_REQUEST_TIMEOUT_S:
        raise ValueError(f"request_timeout_s must be a number above 0 and at most {MAX_REQUEST_TIMEOUT_S:g}, not "
                         f"{value!r}")
    return float(value)


def call_budget_s(request_timeout_s: float) -> float:
    """The longest one move call can take when every request waits ``request_timeout_s``: the requests before the
    move, the longest wait for it, one more poll of the running list, then a cancel or the checks after it."""
    longest = max(PLAY_TIMEOUT_S, HEAD_LIMITS["duration_s"][1] + MOVE_MARGIN_S)
    return (REQUESTS_BEFORE + 1) * request_timeout_s + longest + POLL_S \
        + max(STOP_TIMEOUT_S, REQUESTS_AFTER * request_timeout_s)


def _turns(relative: float) -> int:
    """How many whole turns a plain-number angle is away from the same angle in -pi..pi."""
    return round((relative - client.wrap(relative)) / math.tau)


def _close(a: float, b: float) -> bool:
    return abs(client.wrap(a - b)) <= TARGET_TOLERANCE_RAD


def parse_version(text: Any) -> tuple[int, int, int] | None:
    match = _VERSION.match(text) if isinstance(text, str) else None
    return None if match is None else (int(match[1]), int(match[2]), int(match[3]))


class ReachyMiniAdapter(HeadRobot):
    """One Reachy Mini, Lite or Wireless, through its daemon. Preview: not yet run on a real robot."""

    CAPABILITIES: dict[str, Any] = {
        "kind": "head",
        "dof": len(HEAD_POSE_KEYS),
        "position_feedback": True,
        "head": HEAD_LIMITS,
        "extras": {"interface": "the daemon's HTTP API, port 8000", "daemon_version": "1.14.0 or a newer 1.x"},
    }
    # A call reads, runs the longest move, then checks it, every request with its own timeout: the bound for the
    # largest request_timeout_s allowed, and a margin.
    RPC_TIMEOUT_S = call_budget_s(MAX_REQUEST_TIMEOUT_S) + 5.0
    DISCONNECT_TIMEOUT_S = 8.0
    TELEMETRY_HZ = 10.0

    def __init__(self, host: str, net_port: int = client.DEFAULT_PORT, request_timeout_s: float = 2.0) -> None:
        """``host``: where the daemon runs: ``localhost`` for a Lite on this computer, ``reachy-mini.local`` or the
        robot's address for a Wireless; never guessed. ``net_port``: the daemon's port. ``request_timeout_s``: how
        long one request to the daemon may take, at most 5 s."""
        super().__init__()
        if not isinstance(host, str) or not host.strip() or _BAD_HOST.search(host.strip()):
            raise ValueError(f"{type(self).__name__} needs the daemon's host name or address (host), such as "
                             f"localhost or reachy-mini.local, not {host!r}; none is ever guessed")
        self.host = host.strip()
        self.net_port = _port(net_port)
        self.request_timeout_s = _timeout(request_timeout_s)
        # Building the client opens nothing: each call is one request.
        self._daemon = Daemon(self.host, self.net_port, self.request_timeout_s)
        self._connected = False
        self._lost: str | None = None
        # Set by the first connect: from then on a stop reaches the daemon, even after disconnect.
        self._reached = False
        self._info: dict[str, Any] = {}
        self._move_id: str | None = None

    # ------------------------------------------------------------------------------------------ connect

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        self._reached = True
        try:
            status = self._daemon.status()
            self._info = self._check_status(status)
            mode = self._daemon.motor_mode()
            self._daemon.state()
        except DaemonError as exc:
            logger.error("Reachy Mini at %s:%d: %s", self.host, self.net_port, exc)
            self._connected = False
            return False
        self._connected = True
        self._lost = None
        logger.info("Reachy Mini at %s:%d connected: daemon %s, %s, motors %s", self.host, self.net_port,
                    self._info["version"], "Wireless" if self._info["wireless"] else "Lite", mode)
        if mode != client.ENABLED:
            logger.warning("Reachy Mini: the motors are %s (asleep). Every move but sleep() is refused until "
                           "wake_up() turns them on and lifts the head.", mode)
        return True

    @staticmethod
    def _check_status(status: dict[str, Any]) -> dict[str, Any]:
        state = status.get("state")
        if state != "running":
            error = status.get("error")
            raise DaemonError(
                f"the daemon is {state!r}, not running{f' ({error})' if error else ''}. Start it (for a Lite, with the "
                f"maker's desktop app or reachy-mini-daemon; a Wireless starts its own), then connect again; this "
                f"driver never starts it")
        version = parse_version(status.get("version"))
        if version is None:
            raise DaemonError(f"the daemon did not say its version (it said {status.get('version')!r}); this driver "
                              f"was written for 1.14.0")
        words = ".".join(str(n) for n in version)
        if version[0] != TESTED_VERSION[0] or version < TESTED_VERSION:
            raise DaemonError(f"the daemon is version {words}; this driver takes 1.14.0 or a newer 1.x. Update the "
                              f"maker's software, then connect again")
        if version[:2] != TESTED_VERSION[:2]:
            logger.warning("Reachy Mini: daemon %s is newer than 1.14, the version this driver was written from",
                           words)
        simulated = bool(status.get("simulation_enabled") or status.get("mockup_sim_enabled"))
        if simulated:
            logger.warning("Reachy Mini: this daemon runs a simulation, not the robot")
        return {"version": words, "robot_name": str(status.get("robot_name") or ""),
                "wireless": bool(status.get("wireless_version")), "simulated": simulated}

    def _do_disconnect(self) -> None:
        """Cancel this driver's move, if one runs, then let go. The robot stays where it is, motors as they are."""
        move = self._move_id
        if self._connected and move is not None:
            try:
                self._daemon.cancel(move, timeout_s=STOP_TIMEOUT_S)
            except DaemonError as exc:
                logger.warning("Reachy Mini: the running move was not cancelled: %s", exc)
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected and self._lost is None

    # ------------------------------------------------------------------------------------------ stop

    def _do_stop(self) -> None:
        """Cancel this driver's move and every move the daemon lists as running: those started through its HTTP
        API. A move another program runs through the maker's SDK in its own session is not listed, so it is not
        reached. Before the first connect nothing of this driver can be running, so nothing is sent."""
        if not self._reached:
            return
        problems: list[str] = []
        moves = [] if self._move_id is None else [self._move_id]
        try:
            moves += [m for m in self._daemon.running(timeout_s=STOP_TIMEOUT_S) if m not in moves]
        except DaemonError as exc:
            problems.append(str(exc))
        for move in moves:
            try:
                self._daemon.cancel(move, timeout_s=STOP_TIMEOUT_S)
            except DaemonError as exc:
                problems.append(str(exc))
        if problems:
            logger.error("Reachy Mini: the stop may not have reached the daemon (%s). Cut the robot's power if it "
                         "still moves.", "; ".join(problems))
        elif moves:
            logger.warning("Reachy Mini: stopped")

    # ------------------------------------------------------------------------------------------ reads

    def _connected_daemon(self) -> Daemon:
        if not self.is_connected():
            why = f" ({self._lost})" if self._lost else ""
            raise RuntimeError(f"Reachy Mini is not connected{why}; call connect() first")
        return self._daemon

    def _read(self, read: Callable[[Daemon], Any]) -> Any:
        daemon = self._connected_daemon()
        try:
            return read(daemon)
        except DaemonRefused as exc:
            raise RuntimeError(f"Reachy Mini: {exc}") from None
        except DaemonError as exc:
            self._lost = str(exc)
            raise RuntimeError(f"Reachy Mini: {exc}") from None

    def _state(self, *, targets: bool = False) -> client.State:
        return self._read(lambda d: d.state(targets=targets))

    @staticmethod
    def _pose_of(state: client.State) -> dict[str, float]:
        head = state.head
        return {
            "roll": head.roll, "pitch": head.pitch, "yaw": client.wrap(head.yaw - state.body_yaw),
            "body_yaw": state.body_yaw, "right_antenna": state.antennas[0], "left_antenna": state.antennas[1],
        }

    def get_head_pose(self) -> dict[str, float]:
        """Where the head is (roll, pitch, and yaw from the body's), the body's yaw and each antenna, in radians,
        as the daemon reads the motors."""
        return self._pose_of(self._state())

    def get_joint_positions(self) -> list[float]:
        """``get_head_pose()``'s values in the order of ``HEAD_POSE_KEYS``."""
        pose = self.get_head_pose()
        return [pose[key] for key in HEAD_POSE_KEYS]

    def get_motor_mode(self) -> str:
        """The daemon's motor mode: ``enabled``, ``disabled`` (limp, asleep) or ``gravity_compensation``."""
        return self._read(lambda d: d.motor_mode())

    def get_daemon_info(self) -> dict[str, Any]:
        """What connect read: the daemon's version, the robot's name, Wireless or not, and whether the daemon runs
        a simulation."""
        self._connected_daemon()
        return dict(self._info)

    def get_telemetry(self) -> TelemetryFrame:
        state = self._state()
        pose = self._pose_of(state)
        head = state.head
        return TelemetryFrame(
            ts=time.time(), robot=SLUG, joints=[pose[key] for key in HEAD_POSE_KEYS],
            pose=[head.x, head.y, head.z, *client.quaternion(head.roll, head.pitch, head.yaw)],
            gripper=0.0, is_moving=self._move_lock.locked(),
        )

    # ------------------------------------------------------------------------------------------ moves

    def _ready(self, daemon: Daemon, *, motors: bool = True) -> None:
        """RuntimeError naming what stops the head from taking a move now, if anything does."""
        if motors:
            mode = daemon.motor_mode()
            if mode != client.ENABLED:
                raise RuntimeError(f"Reachy Mini: the motors are {mode} (asleep); call wake_up() first")
        if daemon.running():
            raise RuntimeError("Reachy Mini: the daemon is running a move another program started through its "
                               "HTTP API (another app or its dashboard); this driver does not replace it. Wait for "
                               "it, or stop it first")

    def _run(self, what: str, stops: int, deadline_s: float,
             prepare: Callable[[Daemon], Callable[[], str] | None], done: Callable[[Daemon], bool], *,
             motors: bool = True) -> bool:
        """Check the robot, start one daemon move, wait for it to end under the stop count, then check it landed.

        ``prepare`` reads what it needs and returns the call that starts the move, or None when a stop came while
        it ran; it may raise SafetyViolation to refuse, sending nothing. ``done`` says whether the move did what
        was asked. A move whose daemon stops answering while it runs is cancelled before the False."""
        daemon = self._connected_daemon()
        if self._stopped_since(stops):
            return False
        try:
            self._ready(daemon, motors=motors)
            start = prepare(daemon)
        except DaemonError as exc:
            return self._failed(what, exc)
        if start is None or self._stopped_since(stops):
            return False
        try:
            move = start()
        except DaemonError as exc:
            return self._failed(what, exc)
        self._move_id = move
        try:
            if self._stopped_since(stops):
                # A stop came while the move was being sent: the stop may have missed it, so cancel it here too.
                self._cancel_quietly(move)
                return False
            end = time.monotonic() + deadline_s
            while True:
                if not self._wait(POLL_S, stops):
                    self._cancel_quietly(move)
                    return False
                try:
                    running = daemon.running()
                except DaemonError as exc:
                    # The move may still run: cancel it, or it would go on after this call said False.
                    self._cancel_quietly(move)
                    return self._failed(what, exc)
                if move not in running:
                    break
                if time.monotonic() > end:
                    logger.error("Reachy Mini: %s took more than %.1f s; cancelling it", what, deadline_s)
                    self._cancel_quietly(move)
                    return False
            if self._stopped_since(stops):
                return False
            try:
                if done(daemon):
                    return True
            except DaemonError as exc:
                self._cancel_quietly(move)
                return self._failed(what, exc)
            logger.error("Reachy Mini: %s ended away from its target (another program's move may have replaced it)",
                         what)
            return False
        finally:
            self._move_id = None

    def _failed(self, what: str, exc: DaemonError) -> bool:
        if not isinstance(exc, DaemonRefused):
            self._lost = str(exc)
        logger.error("Reachy Mini: %s: %s", what, exc)
        return False

    def _cancel_quietly(self, move: str) -> None:
        try:
            self._daemon.cancel(move, timeout_s=STOP_TIMEOUT_S)
        except DaemonError as exc:
            logger.error("Reachy Mini: the move was not cancelled: %s", exc)

    @staticmethod
    def _check_sweep(what: str, state: client.State, head_yaw: float, body_yaw: float) -> None:
        """SafetyViolation, sending nothing, when the daemon would turn the head the long way round.

        The daemon's timed move starts from the head's base-frame yaw it reads (in -pi..pi) and goes to the one sent
        (in -pi..pi) as plain numbers, the body's yaw likewise, so the head's yaw from the body runs in a straight
        line between its start and its end as plain numbers. When those lie whole turns apart, the head swings round
        through the front, far past its limit from the body."""
        start = state.head.yaw - state.body_yaw
        end = head_yaw - body_yaw
        if _turns(start) != _turns(end):
            raise SafetyViolation(
                f"{what}: the head would pass straight behind the base (base-frame yaw 180 degrees), from "
                f"{math.degrees(state.head.yaw):.0f} to {math.degrees(head_yaw):.0f} degrees; the daemon would turn "
                f"it the long way round, past {math.degrees(HEAD_YAW_FROM_BODY_RAD):.0f} degrees from the body. "
                f"Refused, nothing was sent")

    def _head_landed(self, roll: float, pitch: float, yaw: float) -> Callable[[Daemon], bool]:
        def done(daemon: Daemon) -> bool:
            target = daemon.state(targets=True).target_head
            return target is not None and _close(target.roll, roll) and _close(target.pitch, pitch) \
                and _close(target.yaw, yaw)

        return done

    def _do_move_head(self, roll: float, pitch: float, yaw: float, duration: float, stops: int) -> bool:
        sent: dict[str, float] = {}

        def prepare(daemon: Daemon) -> Callable[[], str]:
            state = daemon.state()
            sent["yaw"] = client.wrap(state.body_yaw + yaw)
            self._check_sweep("move_head", state, sent["yaw"], state.body_yaw)
            return lambda: daemon.goto(duration=duration, head=Pose(0.0, 0.0, 0.0, roll, pitch, sent["yaw"]))

        return self._run("move_head", stops, duration + MOVE_MARGIN_S, prepare,
                         lambda d: self._head_landed(roll, pitch, sent["yaw"])(d))

    def _do_look_at(self, x: float, y: float, z: float, duration: float, stops: int) -> bool:
        roll, pitch, yaw = client.look_at_angles(x, y, z)
        sent: dict[str, float] = {}

        def prepare(daemon: Daemon) -> Callable[[], str]:
            state = daemon.state()
            body = state.body_yaw
            from_body = client.wrap(yaw - body)
            for name, value in (("roll", roll), ("pitch", pitch), ("yaw", from_body)):
                lower, upper = HEAD_LIMITS[name]
                if not lower <= value <= upper:
                    raise SafetyViolation(
                        f"look_at: to look at ({x}, {y}, {z}) the head would need {name} {value:.3f} rad, outside "
                        f"{lower:.3f}..{upper:.3f} rad{' from the body' if name == 'yaw' else ''}; turn the body "
                        f"first. Refused, nothing was sent")
            self._check_sweep("look_at", state, yaw, body)
            sent["yaw"] = yaw
            return lambda: daemon.goto(duration=duration, head=Pose(0.0, 0.0, 0.0, roll, pitch, yaw))

        return self._run("look_at", stops, duration + MOVE_MARGIN_S, prepare,
                         lambda d: self._head_landed(roll, pitch, sent["yaw"])(d))

    def _do_set_antennas(self, right: float, left: float, duration: float, stops: int) -> bool:
        def prepare(daemon: Daemon) -> Callable[[], str]:
            return lambda: daemon.goto(duration=duration, antennas=(right, left))

        def done(daemon: Daemon) -> bool:
            target = daemon.state(targets=True).target_antennas
            return target is not None and _close(target[0], right) and _close(target[1], left)

        return self._run("set_antennas", stops, duration + MOVE_MARGIN_S, prepare, done)

    def _do_turn_body(self, yaw: float, duration: float, stops: int) -> bool:
        sent: dict[str, float] = {}

        def prepare(daemon: Daemon) -> Callable[[], str]:
            state = daemon.state(targets=True)
            head = state.target_head or state.head
            body = state.body_yaw if state.target_body_yaw is None else state.target_body_yaw
            # The head keeps its yaw from the body, so it turns with it.
            sent["head_yaw"] = client.wrap(yaw + client.wrap(head.yaw - body))
            self._check_sweep("turn_body", state, sent["head_yaw"], yaw)
            target = Pose(head.x, head.y, head.z, head.roll, head.pitch, sent["head_yaw"])
            return lambda: daemon.goto(duration=duration, head=target, body_yaw=yaw)

        def done(daemon: Daemon) -> bool:
            state = daemon.state(targets=True)
            return state.target_body_yaw is not None and _close(state.target_body_yaw, yaw) \
                and state.target_head is not None and _close(state.target_head.yaw, sent["head_yaw"])

        return self._run("turn_body", stops, duration + MOVE_MARGIN_S, prepare, done)

    def _do_wake_up(self, stops: int) -> bool:
        def prepare(daemon: Daemon) -> Callable[[], str] | None:
            # The daemon's wake-up move turns the head and the body to face front.
            self._check_sweep("wake_up", daemon.state(), 0.0, 0.0)
            if daemon.motor_mode() != client.ENABLED:
                if self._stopped_since(stops):
                    return None
                daemon.enable_motors()
            # _run checks the stop count again before this sends the move.
            return lambda: daemon.play(client.WAKE_UP)

        def done(daemon: Daemon) -> bool:
            target = daemon.state(targets=True).target_head
            return daemon.motor_mode() == client.ENABLED and target is not None \
                and all(_close(v, 0.0) for v in (target.roll, target.pitch, target.yaw))

        return self._run("wake_up", stops, PLAY_TIMEOUT_S, prepare, done, motors=False)

    def _do_sleep(self, stops: int) -> bool:
        def prepare(daemon: Daemon) -> Callable[[], str]:
            # The daemon's sleep move turns the head and the body to face front, then lowers the head.
            self._check_sweep("sleep", daemon.state(), 0.0, 0.0)
            return lambda: daemon.play(client.SLEEP)

        return self._run("sleep", stops, PLAY_TIMEOUT_S, prepare,
                         lambda d: d.motor_mode() == client.DISABLED, motors=False)


__all__ = ["HEAD_LIMITS", "SLUG", "TESTED_VERSION", "URDF_PATH", "ReachyMiniAdapter", "call_budget_s", "parse_version"]
