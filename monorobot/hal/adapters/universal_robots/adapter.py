"""Universal Robots e-Series (UR3e, UR5e, UR10e, UR16e, UR20, UR30) and CB3 (UR3, UR5, UR10) arms over Ethernet.

Preview: not yet run on a real robot. Tested against a stand-in for the controller's dashboard, script and RTDE
interfaces, written from the maker's documents.

How it talks to the arm: our own client (``client.py``), no maker package. The dashboard server (TCP 29999) is read
at connect; RTDE (TCP 30004) streams the joints, the tool pose and the modes at 125 Hz; URScript programs go to the
secondary interface (TCP 30002). PolyScope X controllers are refused at connect.

- Connect reads the software version, the model, the robot mode, the safety mode and, on an e-Series, whether the
  arm is in Remote Control. It moves nothing: it never powers the arm on and never releases the brakes (releasing
  moves the arm a little). ``power_on_and_release()`` does both, when an app calls it.
- ``move_joints(joints, speed)`` sends ``movej`` with ``v = speed * the model's slowest joint top speed`` (rad/s),
  ``speed`` a 0..1 fraction capped by the ``max_speed`` setting. ``move_to_pose(position, orientation, speed)``
  sends ``movel`` to the pose in the arm's base frame (metres; the quaternion becomes a rotation vector), ``speed``
  the tool speed in m/s, capped by ``max_tool_speed_m_s``. Both block until the arm is there (True), or a stop, a
  safety stop, the program's end short of the target or a lost link ends them (False). Never ``servoj``.
- Every moving program starts with the maker's own watchdog, ``rtde_set_watchdog(..., "stop")``: the driver writes
  an RTDE input register 20 times a second, and when the controller gets no write for half a second (this computer
  died, or the network went) it stops the program, and with it the arm. When the driver itself hears nothing on RTDE
  for half a second, it sends the stop too, on a new connection if the old one is gone.
- Every moving program marks itself: it writes a number of its own to an RTDE output register before it moves and
  the negative once it is done. A move waits for that number only, so a program that was already playing (a stop
  still slowing the arm, a program from the teach pendant) is never taken for it. A move waits up to a few seconds
  for such a program to end, and refuses if it does not.
- ``emergency_stop()`` sends ``stopj`` on the secondary interface, which replaces the running program: the arm
  decelerates and stays where it stops, brakes released and powered (stop effect ``stops``).
- No built-in gripper: the gripper calls return False.
- Joint limits: the maker's ``Universal_Robots_ROS2_Description`` ``config/<model>/joint_limits.yaml``, commit
  0eb1a861f7772fceb38510d90fa2f98ec668070c, read 2026-11-11 (BSD 3-Clause; the files and the licence are in
  ``joint_limits/``). Every joint is -360..360 degrees except the elbow, -180..180. The UR3e's and the UR3's wrist 3
  has no limit there; this driver bounds it to -360..360 degrees too.
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from monorobot.hal.adapters.universal_robots import client
from monorobot.hal.adapters.universal_robots.client import UrError
from monorobot.hal.base import ArmRobot
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

JOINT_NAMES: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")

_FULL_TURN = (-360.0, 360.0)
_HALF_TURN = (-180.0, 180.0)
# Degrees, in JOINT_NAMES order: the same on every model of the family (source above).
POSITION_LIMITS_DEG: tuple[tuple[float, float], ...] = (
    _FULL_TURN, _FULL_TURN, _HALF_TURN, _FULL_TURN, _FULL_TURN, _FULL_TURN,
)
# An upright arm, the pose the maker's documents draw: shoulder lift and wrist 1 at -90 degrees.
HOME_RAD: tuple[float, ...] = (0.0, -math.pi / 2, 0.0, -math.pi / 2, 0.0, 0.0)

# Accelerations this driver asks for: under the URScript defaults of movej (1.4 rad/s^2) and movel (1.2 m/s^2).
JOINT_ACCELERATION_RAD_S2 = 1.0
TOOL_ACCELERATION_M_S2 = 0.5
# stopj's deceleration. Faster than the moves accelerate, so a stop takes less time and travel than a start.
STOP_DECELERATION_RAD_S2 = 4.0
# The longest move a call may ask for; a slower one is refused before anything is sent.
MAX_MOVE_S = 90.0
# A move is done when every joint is this close to its target (0.57 degrees), or the tool this close to its pose.
JOINT_TOLERANCE_RAD = 0.01
TOOL_TOLERANCE_M = 0.002
TOOL_TOLERANCE_RAD = 0.01
# How long a sent program may take to start playing (to write its mark).
START_WAIT_S = 1.5
# How long a move waits for a program already playing (a stop slowing the arm, say) to end before it refuses.
IDLE_WAIT_S = 3.0
# The longest a move polls: 1.5 times the longest move, and 10 s more (a pose move's deadline). The driver's call
# timeout is longer than this and the wait before it, so a move always ends (with a stop, when it runs late)
# before its caller gives up.
LONGEST_WAIT_S = 1.5 * MAX_MOVE_S + 10.0
POLL_S = 0.008                     # one RTDE package at 125 Hz
HEARTBEAT_S = 0.05


@dataclass(frozen=True)
class UrModel:
    """What differs between the models: the name, what the dashboard calls it, the series and the speeds."""

    slug: str
    model: str
    dashboard_name: str                       # the answer to "get robot model"
    series: str                               # "e-Series" or "CB3"
    software_major: int                       # PolyScope 5 on e-Series, 3 on CB3
    reach_m: float                            # the maker's published reach
    joint_speeds_deg_s: tuple[float, ...]     # max_velocity of each joint in joint_limits.yaml
    unbounded_in_source: tuple[str, ...] = ()  # joints with no position limit in the source file

    @property
    def joint_speeds_rad_s(self) -> tuple[float, ...]:
        return tuple(math.radians(v) for v in self.joint_speeds_deg_s)

    @property
    def top_speed_rad_s(self) -> float:
        """The slowest joint's top speed: movej's ``v`` is the leading joint's, and any joint may lead."""
        return min(self.joint_speeds_rad_s)


def _model(slug: str, model: str, dashboard: str, series: str, reach: float, speeds: tuple[float, ...],
           unbounded: tuple[str, ...] = ()) -> UrModel:
    return UrModel(slug, model, dashboard, series, 5 if series == "e-Series" else 3, reach, speeds, unbounded)


_S180 = (180.0,) * 6
_S120 = (120.0, 120.0, 180.0, 180.0, 180.0, 180.0)
_S_UR3 = (180.0, 180.0, 180.0, 360.0, 360.0, 360.0)
_S_UR20 = (120.0, 120.0, 150.0, 210.0, 210.0, 210.0)

MODELS: dict[str, UrModel] = {m.slug: m for m in (
    _model("universal_robots_ur3e", "UR3e", "UR3", "e-Series", 0.5, _S_UR3, ("wrist_3",)),
    _model("universal_robots_ur5e", "UR5e", "UR5", "e-Series", 0.85, _S180),
    _model("universal_robots_ur10e", "UR10e", "UR10", "e-Series", 1.3, _S120),
    _model("universal_robots_ur16e", "UR16e", "UR16", "e-Series", 0.9, _S120),
    _model("universal_robots_ur20", "UR20", "UR20", "e-Series", 1.75, _S_UR20),
    _model("universal_robots_ur30", "UR30", "UR30", "e-Series", 1.3, _S_UR20),
    _model("universal_robots_ur3", "UR3", "UR3", "CB3", 0.5, _S_UR3, ("wrist_3",)),
    _model("universal_robots_ur5", "UR5", "UR5", "CB3", 0.85, _S180),
    _model("universal_robots_ur10", "UR10", "UR10", "CB3", 1.3, _S120),
)}


def joint_limits_rad() -> tuple[tuple[float, float], ...]:
    return tuple((math.radians(lo), math.radians(hi)) for lo, hi in POSITION_LIMITS_DEG)


def capabilities(model: UrModel) -> dict[str, Any]:
    limits = joint_limits_rad()
    return {
        "kind": "arm", "dof": len(JOINT_NAMES), "has_gripper": False, "position_feedback": True,
        "max_reach_m": model.reach_m,
        # The tool stays above the plane the base stands on.
        "min_z_m": 0.0,
        "joint_limits_lo": [lo for lo, _ in limits],
        "joint_limits_hi": [hi for _, hi in limits],
        "extras": {
            "series": model.series,
            "joint_speed_rad_s": list(model.joint_speeds_rad_s),
            "interfaces": ["dashboard 29999", "secondary 30002", "RTDE 30004"],
        },
    }


def _port(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 65535:
        raise ValueError(f"{name} must be a TCP port number, 1 to 65535, not {value!r}")
    return value


def _positive(name: str, value: Any, top: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not 0.0 < value <= top:
        raise ValueError(f"{name} must be a number above 0 and at most {top}, not {value!r}")
    return float(value)


def _finite(values: Any, count: int, what: str) -> tuple[float, ...]:
    try:
        out = tuple(float(v) for v in values)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be {count} numbers") from None
    if len(out) != count:
        raise ValueError(f"{what} must be {count} numbers, not {len(out)}")
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{what} holds a number that is not finite: {list(out)}")
    return out


class UniversalRobotsAdapter(ArmRobot):
    """One Universal Robots arm. Use the subclass of the model (``UR5eAdapter``, ...): each knows its speeds and
    reach and checks at connect that the controller is that model."""

    MODEL: ClassVar[UrModel]
    CAPABILITIES: ClassVar[dict[str, Any]]
    # A call may wait for the arm to be idle, poll for the longest move (LONGEST_WAIT_S), then stop and answer.
    RPC_TIMEOUT_S = IDLE_WAIT_S + LONGEST_WAIT_S + 30.0
    # Disconnect sends a stop and closes three sockets, each with its own short timeout.
    DISCONNECT_TIMEOUT_S = 8.0

    def __init__(
        self,
        host: str,
        net_port: int = client.DASHBOARD_PORT,
        secondary_port: int = client.SECONDARY_PORT,
        rtde_port: int = client.RTDE_PORT,
        max_speed: float = 0.25,
        max_tool_speed_m_s: float = 0.25,
        watchdog_register: int = 24,
        home_joints: list[float] | None = None,
    ) -> None:
        """``host``: the controller's address. ``net_port``, ``secondary_port``, ``rtde_port``: its dashboard,
        secondary and RTDE ports. ``max_speed``: the top ``speed`` fraction any joint move runs at (0..1).
        ``max_tool_speed_m_s``: the top tool speed of ``move_to_pose`` (at most 1 m/s). ``watchdog_register``: the
        RTDE input int register the heartbeat uses, and the output int register of the same number the programs mark
        themselves in (0..47; 24..47 are kept for RTDE clients). ``home_joints``: the
        pose of ``move_to_home()``, six radians (an upright arm by default)."""
        super().__init__()
        if not isinstance(host, str) or not host.strip():
            raise ValueError(f"{type(self).__name__} needs the controller's address (host); none is ever guessed")
        self.host = host.strip()
        self.net_port = _port("net_port", net_port)
        self.secondary_port = _port("secondary_port", secondary_port)
        self.rtde_port = _port("rtde_port", rtde_port)
        self.max_speed = _positive("max_speed", max_speed, 1.0)
        self.max_tool_speed_m_s = _positive("max_tool_speed_m_s", max_tool_speed_m_s, 1.0)
        if not isinstance(watchdog_register, int) or isinstance(watchdog_register, bool) \
                or not 0 <= watchdog_register <= 47:
            raise ValueError(f"watchdog_register must be an RTDE int register, 0 to 47, not {watchdog_register!r}")
        self.watchdog_register = watchdog_register
        self._home = self._joint_target(HOME_RAD if home_joints is None else home_joints, "home_joints")

        self._dashboard: client.Dashboard | None = None
        self._secondary: client.Secondary | None = None
        self._rtde: client.Rtde | None = None
        self._software: tuple[int, ...] = ()
        self._connected = False
        self._lost: str | None = None
        # Counted by every stop, under _send_lock. A move that sees a different count ends with False.
        self._stops = 0
        # Set by a stop from the user and never cleared: no motion is sent from then on.
        self._latched = False
        # One program on the secondary interface at a time; the stop takes it too, so they never interleave.
        self._send_lock = threading.Lock()
        self._move_lock = threading.Lock()
        self._halt = threading.Event()
        self._heartbeat: threading.Thread | None = None
        self._gripper_warned = False
        # The mark of the next moving program; random, so another driver's program is not taken for this one's.
        self._token = random.randint(1, 2 ** 30)
        # Set: the heartbeat writes nothing, as if this computer had gone (for the checklist's lost-link step).
        self._beat_held = threading.Event()

    # ------------------------------------------------------------------------------------------ checks

    def _joint_target(self, joints: Any, what: str = "joints") -> tuple[float, ...]:
        target = _finite(joints, len(JOINT_NAMES), what)
        for i, (value, (lo, hi)) in enumerate(zip(target, joint_limits_rad(), strict=True)):
            if not lo <= value <= hi:
                raise ValueError(f"{what}: joint {i} ({JOINT_NAMES[i]}) at {value:.4f} rad is outside "
                                 f"{lo:.4f}..{hi:.4f}")
        return target

    # ------------------------------------------------------------------------------------------ connect

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        if self._latched:
            logger.error("%s was stopped by the user: this driver does not start it again (start a new one)",
                         self.MODEL.model)
            return False
        self._close_all()
        try:
            report = self._open_all()
        except (UrError, OSError, ValueError) as exc:
            self._close_all()
            logger.error("%s at %s: %s", self.MODEL.model, self.host, exc)
            return False
        logger.info("%s at %s connected: %s", self.MODEL.model, self.host, report)
        state = self._rtde.state if self._rtde is not None else None
        if state is not None and state.robot_mode != client.RUNNING:
            logger.warning(
                "%s is %s, not running: it cannot move until it is powered on with its brakes released. With the "
                "arm clear, call power_on_and_release(), or do it on the teach pendant.",
                self.MODEL.model, client.ROBOT_MODES.get(state.robot_mode, state.robot_mode),
            )
        return True

    def _open_all(self) -> str:
        model = self.MODEL
        dashboard = client.Dashboard(self.host, self.net_port)
        self._dashboard = dashboard
        try:
            dashboard.open()
        except UrError as exc:
            raise UrError(f"{exc}. Is the arm on and on this network? A PolyScope X controller may have no "
                          f"dashboard server on this port; this driver does not support PolyScope X.") from exc
        answer = dashboard.ask("PolyscopeVersion")
        version = client.software_version(answer)
        if version is None:
            raise UrError(f"the dashboard server did not say its software version (it said {answer!r})")
        self._software = version
        words = ".".join(str(n) for n in version)
        if version[0] >= 10:
            raise UrError(f"this controller runs PolyScope X {words}. This driver supports PolyScope 5 (e-Series) "
                          f"and 3 (CB3) only: PolyScope X's real-time and dashboard interfaces differ.")
        if version[0] != model.software_major:
            other = "an e-Series" if version[0] == 5 else "a CB3" if version[0] == 3 else "an unknown"
            raise UrError(f"this controller runs software {words}, which is {other} arm's; the {model.model} is "
                          f"{model.series} (software {model.software_major}). Pick the type of the arm you have.")
        named = dashboard.ask("get robot model")
        if client.understood(named) and named.strip().upper() != model.dashboard_name:
            raise UrError(f"the controller says it is a {named.strip()} {model.series} arm, not a {model.model}. "
                          f"Pick the type of the arm you have.")
        mode = client.after_colon(dashboard.ask("robotmode"))
        safety = dashboard.ask("safetystatus" if version[0] >= 5 else "safetymode")
        if not client.understood(safety):
            safety = dashboard.ask("safetymode")
        remote = "not asked (a CB3 has no Remote Control)"
        if version[0] >= 5:
            answer = dashboard.ask("is in remote control").strip().lower()
            if answer == "false":
                raise UrError("the arm is in Local control, so it takes no program from the network. On the teach "
                              "pendant, switch it to Remote Control (top right corner), then connect again.")
            remote = "yes" if answer == "true" else f"unknown ({answer!r}; older software)"
        rtde = client.Rtde(self.host, self.rtde_port)
        rtde.on_lost = self._on_link_lost
        self._rtde = rtde
        rtde.open(self.watchdog_register)
        secondary = client.Secondary(self.host, self.secondary_port)
        self._secondary = secondary
        secondary.open()
        self._lost = None
        self._halt.clear()
        self._heartbeat = threading.Thread(target=self._beat, daemon=True, name="ur-heartbeat")
        self._heartbeat.start()
        self._connected = True
        return (f"software {words}, robot mode {mode}, safety {client.after_colon(safety)}, Remote Control {remote}")

    def _beat(self) -> None:
        count = 0
        while not self._halt.wait(HEARTBEAT_S):
            rtde = self._rtde
            if rtde is None:
                return
            if self._beat_held.is_set():
                continue
            count = (count + 1) % (2 ** 31)
            try:
                rtde.write_register(count)
            except UrError as exc:
                self._on_link_lost(f"the heartbeat could not be sent: {exc}")
                return

    def _hold_heartbeat(self) -> None:
        """Write no heartbeat until ``_release_heartbeat``: the controller's watchdog stops a moving program within
        ``client.WATCHDOG_S``, as when this computer goes. For checking the watchdog on a real arm."""
        self._beat_held.set()

    def _release_heartbeat(self) -> None:
        self._beat_held.clear()

    def _on_link_lost(self, why: str) -> None:
        """RTDE went quiet or broke: stop the arm (the controller's watchdog does the same on its side)."""
        if not self._connected or self._halt.is_set() or self._lost is not None:
            return
        self._lost = why
        logger.error("%s at %s: %s. Sending a stop; the arm's own watchdog stops it within %.1f s if that does not "
                     "reach it.", self.MODEL.model, self.host, why, client.WATCHDOG_S)
        problem = self._stop()
        if problem:
            logger.error("%s: %s", self.MODEL.model, problem)

    def _close_all(self) -> None:
        self._halt.set()
        heartbeat, self._heartbeat = self._heartbeat, None
        if heartbeat is not None and heartbeat is not threading.current_thread():
            heartbeat.join(timeout=1.0)
        for part in (self._secondary, self._rtde, self._dashboard):
            if part is not None:
                try:
                    part.close()
                except Exception:  # noqa: BLE001 - closing what is left; nothing else to do
                    logger.debug("closing a link to the controller failed", exc_info=True)
        self._secondary = self._rtde = self._dashboard = None
        self._connected = False

    def _do_disconnect(self) -> None:
        """Stop whatever this driver started, then close. The arm stays where it stops, powered."""
        if self._connected:
            problem = self._stop()
            if problem:
                logger.warning("%s: %s", self.MODEL.model, problem)
        self._close_all()

    def is_connected(self) -> bool:
        if not self._connected or self._lost is not None or self._rtde is None:
            return False
        state = self._rtde.state
        return state is not None and time.monotonic() - state.received_at <= client.STALE_AFTER_S

    # ------------------------------------------------------------------------------------------ stop

    def _stop(self) -> str | None:
        """Count a stop and send ``stopj`` (under the send lock); return a problem to log after the lock, or None.
        With no open link, a new connection carries it; before the first connect there is nothing to stop."""
        program = client.stop_program(STOP_DECELERATION_RAD_S2)
        with self._send_lock:
            self._stops += 1
            secondary = self._secondary
            if secondary is None:
                return None
            try:
                secondary.send(program)
                return None
            except UrError as first:
                try:
                    client.send_once(self.host, self.secondary_port, program)
                    return None
                except UrError as second:
                    return (f"the stop could not be sent ({first}; then {second}). The arm's watchdog stops a "
                            f"move of this driver within {client.WATCHDOG_S} s; use the emergency stop button")

    def emergency_stop(self) -> None:
        """Stop at once: ``stopj`` on the secondary interface. Safe at any time and from any thread; a move in
        progress returns False. The arm stays where it stops, powered and with its brakes released."""
        problem = self._stop()
        if problem:
            logger.error("%s: %s", self.MODEL.model, problem)
        elif self._connected:
            logger.warning("%s: stopped", self.MODEL.model)

    def _stop_and_latch(self) -> None:
        """Latch, then stop. Once latched no motion is sent and connect is refused. Nothing unlatches."""
        self._latched = True
        self.emergency_stop()

    # ------------------------------------------------------------------------------------------ state

    def _state(self) -> client.State:
        if not self.is_connected():
            why = f" ({self._lost})" if self._lost else ""
            raise RuntimeError(f"{self.MODEL.model} is not connected{why}; call connect() first")
        assert self._rtde is not None
        state = self._rtde.state
        assert state is not None
        return state

    def get_joint_positions(self) -> list[float]:
        """The six joint angles in radians, from RTDE ``actual_q``."""
        return list(self._state().q)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The tool's position (metres) and quaternion (qx, qy, qz, qw) in the base frame, from RTDE
        ``actual_TCP_pose``. The tool is the one set on the teach pendant."""
        tcp = self._state().tcp
        return np.array(tcp[:3], dtype=float), np.array(client.rotvec_to_quat(tcp[3:]), dtype=float)

    def get_robot_mode(self) -> str:
        """The controller's robot mode, as the maker words it: ``RUNNING``, ``IDLE``, ``POWER_OFF``, ..."""
        mode = self._state().robot_mode
        return client.ROBOT_MODES.get(mode, f"UNKNOWN_{mode}")

    def get_safety_mode(self) -> str:
        """``NORMAL``, ``REDUCED``, ``PROTECTIVE_STOP``, ``SAFEGUARD_STOP``, an emergency stop, ..."""
        mode = self._state().safety_mode
        return client.SAFETY_MODES.get(mode, f"UNKNOWN_{mode}")

    def get_program_state(self) -> str:
        """``PLAYING`` while a program (a move of this driver) runs, else ``STOPPED`` and the like."""
        state = self._state().runtime_state
        return client.PROGRAM_STATES.get(state, f"UNKNOWN_{state}")

    def get_controller_version(self) -> str:
        """The controller's software version, read at connect: ``"5.15.0.12345"``."""
        self._state()
        return ".".join(str(n) for n in self._software)

    def is_in_remote_control(self) -> bool:
        """Asks the dashboard server. A CB3 has no Remote Control setting and takes programs from the network, so
        it says True; so does e-Series software too old to answer."""
        self._state()
        if self._software[:1] != (5,) or self._dashboard is None:
            return True
        try:
            answer = self._dashboard.ask("is in remote control").strip().lower()
        except UrError as exc:
            raise RuntimeError(f"{self.MODEL.model}: {exc}") from exc
        return answer != "false"

    def get_telemetry(self) -> TelemetryFrame:
        state = self._state()
        quat = client.rotvec_to_quat(state.tcp[3:])
        return TelemetryFrame(
            ts=time.time(), robot=self.MODEL.slug, joints=list(state.q), pose=[*state.tcp[:3], *quat],
            gripper=0.0,
            is_moving=state.runtime_state == client.PLAYING or any(abs(v) > 0.01 for v in state.qd),
        )

    # ------------------------------------------------------------------------------------------ motion

    def _ready(self) -> client.State:
        """The state when the arm can take a move; RuntimeError naming what is wrong otherwise."""
        state = self._state()
        if state.robot_mode != client.RUNNING:
            mode = client.ROBOT_MODES.get(state.robot_mode, state.robot_mode)
            raise RuntimeError(f"{self.MODEL.model} is {mode}, not running: power it on and release its brakes "
                               f"first (power_on_and_release(), with the arm clear)")
        if state.safety_mode not in client.SAFE_TO_MOVE:
            mode = client.SAFETY_MODES.get(state.safety_mode, state.safety_mode)
            raise RuntimeError(f"{self.MODEL.model} is in {mode}: clear it on the teach pendant first")
        return state

    def _send_motion(self, program: str, stops: int) -> bool:
        """Send one moving program unless a stop came since ``stops`` or the driver is latched."""
        problem = None
        with self._send_lock:
            if self._latched or self._stops != stops:
                return False
            secondary = self._secondary
            if secondary is None:
                return False
            try:
                secondary.send(program)
                return True
            except UrError as exc:
                problem = str(exc)
        logger.error("%s: the move was not sent: %s", self.MODEL.model, problem)
        return False

    def _next_token(self) -> int:
        self._token = self._token % (2 ** 31 - 2) + 1
        return self._token

    def _wait_idle(self, stops: int) -> bool:
        """Wait up to ``IDLE_WAIT_S`` for no program to be playing. False on a stop; RuntimeError when a program
        still plays (one from the teach pendant or another computer: this driver does not replace it)."""
        asked = time.monotonic()
        deadline = asked + IDLE_WAIT_S
        while True:
            if self._latched or self._stops != stops:
                return False
            state = self._state()
            # Only a package read after the call counts: an older one may predate a program that plays now.
            if state.received_at > asked and state.runtime_state == client.STOPPED:
                return True
            if time.monotonic() > deadline:
                what = client.PROGRAM_STATES.get(state.runtime_state, state.runtime_state)
                raise RuntimeError(
                    f"{self.MODEL.model}: a program is {what} on the controller (from the teach pendant or another "
                    f"computer); this driver does not replace it. Stop it first.")
            time.sleep(POLL_S)

    def _wait(self, token: int, stops: int, sent_at: float, deadline: float,
              there: Callable[[client.State], bool]) -> bool:
        """Block until the program marked ``token`` ends at the target (True) or something ends it first (False).

        The program writes ``token`` when it starts and ``-token`` when its motion is done; a package that shows
        ``token`` with no program playing means it was stopped (by a stop, the watchdog, or a program that
        replaced it)."""
        started = False
        paused_said = False
        while True:
            if self._latched or self._stops != stops:
                return False
            if not self.is_connected():
                # The reader may not have seen the silence yet; the stop goes out now, not after it.
                self._on_link_lost(f"the controller sent no RTDE data for {client.STALE_AFTER_S} s")
                return False
            assert self._rtde is not None
            state = self._rtde.state
            assert state is not None
            fresh = state.received_at > sent_at
            if fresh and state.safety_mode not in client.SAFE_TO_MOVE:
                mode = client.SAFETY_MODES.get(state.safety_mode, state.safety_mode)
                logger.error("%s: the move ended in %s", self.MODEL.model, mode)
                return False
            if fresh and state.token == -token:
                if there(state):
                    return True
                logger.error("%s: the program ended away from the target", self.MODEL.model)
                return False
            if fresh and state.token == token:
                started = True
                if state.runtime_state == client.PAUSED and not paused_said:
                    paused_said = True
                    logger.warning("%s: the move is paused on the controller", self.MODEL.model)
                if state.runtime_state not in client.RUNNING_STATES:
                    logger.error("%s: the program was stopped before the arm reached the target", self.MODEL.model)
                    return False
            elif fresh and started:
                logger.error("%s: another program replaced the move", self.MODEL.model)
                return False
            now = time.monotonic()
            if not started and now - sent_at > START_WAIT_S:
                logger.error("%s: the controller did not run the move. Is the arm in Remote Control, with no "
                             "pop-up open on the teach pendant?", self.MODEL.model)
                return False
            if now > deadline:
                logger.error("%s: the move took too long; stopping it", self.MODEL.model)
                self.emergency_stop()
                return False
            time.sleep(POLL_S)

    def _one_move(self) -> threading.Lock:
        if not self._move_lock.acquire(blocking=False):
            raise RuntimeError(f"{self.MODEL.model} is already moving: one move at a time")
        return self._move_lock

    def _refused_by_latch(self, what: str) -> bool:
        if self._latched:
            logger.warning("%s: %s not sent: the arm was stopped by the user", self.MODEL.model, what)
            return True
        return False

    def joint_speed(self, speed: float) -> float:
        """movej's ``v`` in rad/s for a ``speed`` fraction: ``min(speed, max_speed)`` of the slowest joint's top
        speed."""
        speed = _positive("speed", speed, 1.0)
        return min(speed, self.max_speed) * self.MODEL.top_speed_rad_s

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move every joint to ``joints`` (radians) with ``movej``. ``speed``: 0..1 of the slowest joint's top speed,
        capped by ``max_speed``. Blocks until there (True) or stopped (False)."""
        target = self._joint_target(joints)
        v = self.joint_speed(speed)
        if self._refused_by_latch("move_joints"):
            return False
        lock = self._one_move()
        try:
            start = self._ready()
            stops = self._stops
            travel = max(abs(a - b) for a, b in zip(target, start.q, strict=True))
            estimate = travel / v + v / JOINT_ACCELERATION_RAD_S2
            if estimate > MAX_MOVE_S:
                raise ValueError(f"this move would take about {estimate:.0f} s, more than {MAX_MOVE_S:.0f} s: "
                                 f"raise speed or move a shorter way")
            if not self._wait_idle(stops):
                return False
            token = self._next_token()
            program = client.movej_program(target, JOINT_ACCELERATION_RAD_S2, v, self.watchdog_register, token)
            sent_at = time.monotonic()
            if not self._send_motion(program, stops):
                return False

            def there(state: client.State) -> bool:
                return max(abs(a - b) for a, b in zip(target, state.q, strict=True)) <= JOINT_TOLERANCE_RAD

            return self._wait(token, stops, sent_at, sent_at + min(1.5 * estimate + 5.0, LONGEST_WAIT_S), there)
        finally:
            lock.release()

    def move_to_home(self) -> bool:
        """``move_joints`` to the home pose (``home_joints``) at a tenth of the top speed."""
        return self.move_joints(list(self._home), speed=0.1)

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """Move the tool in a straight line with ``movel`` to ``position`` (metres, base frame) and ``orientation``
        (qx, qy, qz, qw; None keeps the present one). ``speed``: the tool's speed in m/s, capped by
        ``max_tool_speed_m_s``. The controller solves the joints; a pose it cannot reach ends the move with False."""
        xyz = _finite(position, 3, "position")
        quat = None if orientation is None else _finite(orientation, 4, "orientation")
        v = min(_positive("speed", speed, math.inf), self.max_tool_speed_m_s)
        distance = math.sqrt(sum(c * c for c in xyz))
        if distance > self.MODEL.reach_m:
            raise ValueError(f"{xyz} is {distance:.3f} m from the base, past the {self.MODEL.model}'s reach of "
                             f"{self.MODEL.reach_m} m")
        if xyz[2] < self.CAPABILITIES["min_z_m"]:
            raise ValueError(f"z = {xyz[2]:.3f} m is below the plane the base stands on")
        rotvec = None if quat is None else client.quat_to_rotvec(quat)
        if self._refused_by_latch("move_to_pose"):
            return False
        lock = self._one_move()
        try:
            start = self._ready()
            stops = self._stops
            pose = (*xyz, *(start.tcp[3:] if rotvec is None else rotvec))
            travel = math.dist(xyz, start.tcp[:3])
            estimate = travel / v + v / TOOL_ACCELERATION_M_S2
            if estimate > MAX_MOVE_S:
                raise ValueError(f"this move would take about {estimate:.0f} s, more than {MAX_MOVE_S:.0f} s: "
                                 f"raise speed")
            if not self._wait_idle(stops):
                return False
            token = self._next_token()
            program = client.movel_program(pose, TOOL_ACCELERATION_M_S2, v, self.watchdog_register, token)
            sent_at = time.monotonic()
            if not self._send_motion(program, stops):
                return False

            def there(state: client.State) -> bool:
                return (math.dist(pose[:3], state.tcp[:3]) <= TOOL_TOLERANCE_M
                        and client.rotation_between(pose[3:], state.tcp[3:]) <= TOOL_TOLERANCE_RAD)

            # A turn of the tool takes time too, so the deadline has 10 s more than the travel.
            return self._wait(token, stops, sent_at, sent_at + min(1.5 * estimate + 10.0, LONGEST_WAIT_S), there)
        finally:
            lock.release()

    def power_on_and_release(self, timeout_s: float = 60.0) -> bool:
        """Power the arm on and release its brakes, through the dashboard server. Releasing the brakes moves the arm
        a little: call it only with the arm clear. True once the robot mode is RUNNING; False on a stop, a refusal
        or ``timeout_s``. Never called by the driver itself."""
        timeout_s = _positive("timeout_s", timeout_s, 600.0)
        if self._refused_by_latch("power_on_and_release"):
            return False
        state = self._state()
        if state.robot_mode == client.RUNNING:
            return True
        stops = self._stops
        deadline = time.monotonic() + timeout_s
        steps = (("power on", "powering on", (5, client.RUNNING)), ("brake release", "brake releasing",
                                                                     (client.RUNNING,)))
        for command, expected, modes in steps:
            if self._state().robot_mode in modes:
                continue
            answer = self._dashboard_motion(command, stops)
            if answer is None:
                return False
            if not answer.lower().startswith(expected):
                logger.error("%s: %r was refused: %s", self.MODEL.model, command, answer)
                return False
            while self._state().robot_mode not in modes:
                if self._latched or self._stops != stops:
                    return False
                if time.monotonic() > deadline:
                    logger.error("%s: %r did not finish in %.0f s", self.MODEL.model, command, timeout_s)
                    return False
                time.sleep(0.05)
        return True

    def _dashboard_motion(self, command: str, stops: int) -> str | None:
        """Send a dashboard command that moves or powers the arm, unless a stop came since ``stops``."""
        problem = None
        with self._send_lock:
            if self._latched or self._stops != stops or self._dashboard is None:
                return None
            try:
                return self._dashboard.ask(command)
            except UrError as exc:
                problem = str(exc)
        logger.error("%s: %s", self.MODEL.model, problem)
        return None

    # ------------------------------------------------------------------------------------------ gripper

    def _no_gripper(self) -> bool:
        if not self._gripper_warned:
            self._gripper_warned = True
            logger.warning("%s has no built-in gripper: gripper calls do nothing and return False", self.MODEL.model)
        return False

    def gripper_open(self, width: float | None = None) -> bool:
        """No built-in gripper: returns False."""
        return self._no_gripper()

    def gripper_close(self, force: float = 10.0) -> bool:
        """No built-in gripper: returns False."""
        return self._no_gripper()

    def gripper_get_width(self) -> float:
        """No built-in gripper: 0.0."""
        return 0.0


class UR3eAdapter(UniversalRobotsAdapter):
    """Universal Robots UR3e (e-Series). Preview: not yet run on a real robot."""

    MODEL = MODELS["universal_robots_ur3e"]
    CAPABILITIES = capabilities(MODEL)


class UR5eAdapter(UniversalRobotsAdapter):
    """Universal Robots UR5e (e-Series). Preview: not yet run on a real robot."""

    MODEL = MODELS["universal_robots_ur5e"]
    CAPABILITIES = capabilities(MODEL)


class UR10eAdapter(UniversalRobotsAdapter):
    """Universal Robots UR10e (e-Series). Preview: not yet run on a real robot."""

    MODEL = MODELS["universal_robots_ur10e"]
    CAPABILITIES = capabilities(MODEL)


class UR16eAdapter(UniversalRobotsAdapter):
    """Universal Robots UR16e (e-Series). Preview: not yet run on a real robot."""

    MODEL = MODELS["universal_robots_ur16e"]
    CAPABILITIES = capabilities(MODEL)


class UR20Adapter(UniversalRobotsAdapter):
    """Universal Robots UR20 (e-Series). Preview: not yet run on a real robot."""

    MODEL = MODELS["universal_robots_ur20"]
    CAPABILITIES = capabilities(MODEL)


class UR30Adapter(UniversalRobotsAdapter):
    """Universal Robots UR30 (e-Series). Preview: not yet run on a real robot."""

    MODEL = MODELS["universal_robots_ur30"]
    CAPABILITIES = capabilities(MODEL)


class UR3Adapter(UniversalRobotsAdapter):
    """Universal Robots UR3 (CB3). Preview: not yet run on a real robot."""

    MODEL = MODELS["universal_robots_ur3"]
    CAPABILITIES = capabilities(MODEL)


class UR5Adapter(UniversalRobotsAdapter):
    """Universal Robots UR5 (CB3). Preview: not yet run on a real robot."""

    MODEL = MODELS["universal_robots_ur5"]
    CAPABILITIES = capabilities(MODEL)


class UR10Adapter(UniversalRobotsAdapter):
    """Universal Robots UR10 (CB3). Preview: not yet run on a real robot."""

    MODEL = MODELS["universal_robots_ur10"]
    CAPABILITIES = capabilities(MODEL)


ADAPTERS: dict[str, type[UniversalRobotsAdapter]] = {
    cls.MODEL.slug: cls for cls in (
        UR3eAdapter, UR5eAdapter, UR10eAdapter, UR16eAdapter, UR20Adapter, UR30Adapter, UR3Adapter, UR5Adapter,
        UR10Adapter,
    )
}

__all__ = [
    "ADAPTERS", "HOME_RAD", "JOINT_NAMES", "MODELS", "POSITION_LIMITS_DEG", "UR3Adapter", "UR3eAdapter",
    "UR5Adapter", "UR5eAdapter", "UR10Adapter", "UR10eAdapter", "UR16eAdapter", "UR20Adapter", "UR30Adapter",
    "UniversalRobotsAdapter", "UrModel", "capabilities", "joint_limits_rad",
]
