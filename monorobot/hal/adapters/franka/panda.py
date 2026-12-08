"""The Franka Panda arm (the maker's FER) over Ethernet to its Control unit, through panda-python 1.1.1.

Preview: not yet run on a real robot. panda-python bundles libfranka 0.9.2 (robot system 4.2.1 or later) and runs
each move as an impedance controller at 1 kHz in this process, so a real-time kernel matters more than for the FR3.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any, ClassVar, Literal

import numpy as np

from monorobot.hal.adapters.franka.adapter import (
    DYNAMICS_CAP,
    GRIPPER_WIDTH_M,
    HOME_RAD,
    LINUX_ONLY,
    MAX_REACH_M,
    X86_64_ONLY,
    _finite,
    _machine,
    _positive,
    _quaternion_angle,
    _system,
)
from monorobot.hal.base import ArmRobot
from monorobot.hal.limits import capability_limits
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

SLUG = "franka_panda"
MODEL = "Panda"
VERSION_MISMATCH = ("This Panda driver needs robot system 4.2.1 or later (libfranka 0.9). Update the arm, or for an "
                    "FR3 use the FR3 type.")

JOINT_NAMES: tuple[str, ...] = tuple(f"joint_{i}" for i in range(1, 8))

# The maker's FER joint limits in rad and rad/s, joints 1 to 7, from
# https://frankarobotics.github.io/docs/robot_specifications.html and ``description/fer/``.
FER_TABLE_RAD: tuple[tuple[float, float], ...] = (
    (-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973), (-3.0718, -0.0698), (-2.8973, 2.8973),
    (-0.0175, 3.7525), (-2.8973, 2.8973),
)
FER_TABLE_SPEEDS_RAD_S: tuple[float, ...] = (2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100)
# The FER's joint accelerations as panda-python plans with them (kQMaxAcceleration, include/constants.h).
FER_ACCELERATIONS_RAD_S2: tuple[float, ...] = (15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0)
# The maker gives no rectangular set for the FER; JOINT_LIMITS_RAD is the table with this margin off each end.
MARGIN_RAD = 0.05
JOINT_LIMITS_RAD: tuple[tuple[float, float], ...] = (
    (-2.8473, 2.8473), (-1.7128, 1.7128), (-2.8473, 2.8473), (-3.0218, -0.1198), (-2.8473, 2.8473),
    (0.0325, 3.7025), (-2.8473, 2.8473),
)
# panda-python limits each of x, y and z to 1.7 m/s times the speed factor (kXMaxVelocity, include/constants.h), and
# the rotation to 2.5 rad/s times it, with accelerations of 13 m/s2 and 25 rad/s2.
AXIS_SPEED_M_S = 1.7
AXIS_ACCELERATION_M_S2 = 13.0
ROTATION_SPEED_RAD_S = 2.5
ROTATION_ACCELERATION_RAD_S2 = 25.0
# panda-python refuses a speed factor below this (kMinSpeedFactor).
MIN_SPEED_FACTOR = 1e-3

GRIPPER_SPEED_M_S = 0.05
GRIPPER_WAIT_S = 10.0
# The longest move a call may ask for; a slower one is refused before anything is sent.
MAX_MOVE_S = 120.0
LONGEST_WAIT_S = 1.5 * MAX_MOVE_S + 5.0
# A stop that lands before panda-python starts its control loop ends nothing, so it is resent for this long.
KEEP_STOPPING_S = 5.0
POLL_S = 0.02
# The arm is compliant and may stop short of a target, so each move is checked against these (panda-python's own
# pose check is 0.02 m and 0.1 rad).
JOINT_TOLERANCE_RAD = 0.01
TOOL_TOLERANCE_M = 0.01
TOOL_TOLERANCE_RAD = 0.05
GRIPPER_READ_EVERY_S = 0.5

MODE_WORDS = {
    "Other": "Other", "Idle": "Idle", "Move": "Move", "Guiding": "Guiding", "Reflex": "Reflex",
    "UserStopped": "User stopped", "AutomaticErrorRecovery": "Automatic error recovery",
}


def joint_move_seconds(travel: tuple[float, ...], factor: float) -> float:
    """Estimated seconds for a joint move of ``travel`` rad per joint at ``factor`` of the FER's limits."""
    return max(abs(d) / (v * factor) + v / a
               for d, v, a in zip(travel, FER_TABLE_SPEEDS_RAD_S, FER_ACCELERATIONS_RAD_S2, strict=True))


def tool_move_seconds(distance: float, angle: float, factor: float) -> float:
    """Estimated upper bound in seconds for a Cartesian move at ``factor``: the whole distance at one axis's top
    speed."""
    return max(distance / (AXIS_SPEED_M_S * factor) + AXIS_SPEED_M_S / AXIS_ACCELERATION_M_S2,
               angle / (ROTATION_SPEED_RAD_S * factor) + ROTATION_SPEED_RAD_S / ROTATION_ACCELERATION_RAD_S2)


def tip_speed_factor(speed_m_s: float, dynamics: float) -> float:
    """panda-python's speed factor for a top tip speed of ``speed_m_s``, never above ``dynamics``.

    panda-python limits each axis separately, so a diagonal tip runs sqrt(3) times one axis's speed."""
    return min(dynamics, speed_m_s / (AXIS_SPEED_M_S * math.sqrt(3.0)))


def _mode_name(mode: Any) -> str:
    """libfranka's mode name without pybind11's ``k`` prefix: ``kIdle`` is ``Idle``."""
    name = str(getattr(mode, "name", mode))
    if len(name) > 1 and name[0] == "k" and name[1].isupper():
        name = name[1:]
    return name


def _quaternion_from_matrix(m: np.ndarray) -> tuple[float, float, float, float]:
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)
    norm = math.sqrt(sum(float(c) * float(c) for c in q))
    return tuple(float(c) / norm for c in q)  # type: ignore[return-value]


def pose_of(state: Any) -> tuple[np.ndarray, np.ndarray]:
    """Position and quaternion (qx, qy, qz, qw) from a state's ``O_T_EE``, which libfranka stores column-major."""
    matrix = np.array(state.O_T_EE, dtype=float).reshape(4, 4, order="F")
    return matrix[:3, 3].copy(), np.array(_quaternion_from_matrix(matrix[:3, :3]))


class FrankaPandaAdapter(ArmRobot):
    """One Franka Panda (FER) with its Franka Hand, through panda-python. Preview: not yet run on a real robot."""

    CAPABILITIES: ClassVar[dict[str, Any]] = {
        "kind": "arm", "dof": len(JOINT_NAMES), "has_gripper": True, "position_feedback": True,
        "max_reach_m": MAX_REACH_M,
        # The tool stays above the plane the base stands on.
        "min_z_m": 0.0,
        **capability_limits(JOINT_LIMITS_RAD),
        "extras": {
            "joint_speed_rad_s": list(FER_TABLE_SPEEDS_RAD_S),
            "gripper_width_m": GRIPPER_WIDTH_M,
            "interface": "Franka Control Interface, through panda-python 1.1.1 (libfranka 0.9.2)",
        },
    }
    # Covers the longest move's wait, the stop that ends it and the answer.
    RPC_TIMEOUT_S = LONGEST_WAIT_S + KEEP_STOPPING_S + 30.0
    DISCONNECT_TIMEOUT_S = 5.0
    TELEMETRY_HZ = 30.0

    def __init__(self, host: str, realtime: Literal["enforce", "ignore"] = "enforce", dynamics: float = 0.1) -> None:
        """``host``: the Control unit's address (the one Desk is on). ``realtime``: ``"enforce"`` refuses to connect
        without a real-time kernel, as the maker asks; ``"ignore"`` connects anyway (the arm may then stop with a
        communication error). ``dynamics``: the top of panda-python's speed factor for every move, above 0 and at
        most ``DYNAMICS_CAP``."""
        super().__init__()
        if not isinstance(host, str) or not host.strip():
            raise ValueError(f"{type(self).__name__} needs the Control unit's address (host); none is ever guessed")
        if realtime not in ("enforce", "ignore"):
            raise ValueError(f"realtime must be 'enforce' or 'ignore', not {realtime!r}")
        self.host = host.strip()
        self.realtime = realtime
        self.dynamics = _positive("dynamics", dynamics, DYNAMICS_CAP)

        self._panda: Any = None
        self._gripper: Any = None
        self._lost: str | None = None
        # Counted by every stop under _send_lock; a move that sees the count change ends with False.
        self._stops = 0
        # Set by a stop from the user and never cleared; no motion is sent once it is set.
        self._latched = False
        # Every check before a move or a hand command, and every stop, runs under this lock.
        self._send_lock = threading.Lock()
        self._move_lock = threading.Lock()
        self._grip_lock = threading.Lock()
        # Held while a state is read and while a move is marked started or ended: a read must not overlap the reads
        # panda-python makes itself as a move starts and ends.
        self._state_lock = threading.Lock()
        self._moving = False
        # Counted by every move as it starts, under _send_lock; a resent stop or an overdue timer acts only on its move.
        self._move_number = 0
        self._gripping = False
        self._last_state: Any = None
        self._gripper_warned = False
        self._width_warned = False
        self._width_m = 0.0
        self._width_read_at = 0.0

    def _joint_target(self, joints: Any, what: str = "joints") -> tuple[float, ...]:
        target = _finite(joints, len(JOINT_NAMES), what)
        for i, (value, (lo, hi)) in enumerate(zip(target, JOINT_LIMITS_RAD, strict=True)):
            if not lo <= value <= hi:
                raise ValueError(f"{what}: joint {i} ({JOINT_NAMES[i]}) at {value:.4f} rad is outside "
                                 f"{lo:.4f}..{hi:.4f}")
        return target

    @staticmethod
    def _factor(value: float) -> float:
        if value < MIN_SPEED_FACTOR:
            raise ValueError(f"this speed is too slow for the Panda: its speed factor would be {value:.5f}, below "
                             f"panda-python's {MIN_SPEED_FACTOR}")
        return value

    def _import_panda_py(self) -> tuple[Any, Any]:
        import panda_py
        import panda_py.libfranka

        return panda_py, panda_py.libfranka

    def _this_system(self) -> str:
        return _system()

    def _this_machine(self) -> str:
        return _machine()

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        if self._latched:
            logger.error("%s was stopped by the user: this driver does not start it again (start a new one)", MODEL)
            return False
        system = self._this_system()
        if system != "Linux":
            logger.error("%s at %s: %s, and this computer runs %s. The maker's library and panda-python have "
                         "builds for Linux on x86_64 only.", MODEL, self.host, LINUX_ONLY, system or "an unknown OS")
            return False
        machine = self._this_machine()
        if machine.lower() not in ("x86_64", "amd64"):
            logger.error("%s at %s: %s, and this computer is %s. panda-python has no build for it.", MODEL,
                         self.host, X86_64_ONLY, machine or "an unknown machine")
            return False
        try:
            panda_py, libfranka = self._import_panda_py()
        except ImportError:
            from monorobot.install_hints import missing

            logger.error("%s: %s", MODEL, missing(
                "franka", why="panda-python is not installed", end=".",
                checkout="panda-python is not installed. Install monorobot's franka extra, on Linux x86_64 (it has "
                         "no build for any other machine)."))
            return False
        self._close()
        config = libfranka.RealtimeConfig
        realtime = config.kEnforce if self.realtime == "enforce" else config.kIgnore
        try:
            # panda-python's constructor connects, loads the arm's model and reads its state once: no motion, no
            # error recovery.
            panda = panda_py.Panda(self.host, realtime_config=realtime)
            state = panda.get_state()
            mode, errors = _mode_name(state.robot_mode), bool(state.current_errors)
        except Exception as exc:  # noqa: BLE001 - panda-python raises RuntimeError for libfranka's errors
            if type(exc).__name__ == "IncompatibleVersionError":
                logger.error("%s at %s: %s (%s)", MODEL, self.host, VERSION_MISMATCH, exc)
                return False
            hint = (" Without a real-time kernel, connect with realtime='ignore' only for a test."
                    if "realtime" in f"{type(exc).__name__} {exc}".lower() else "")
            logger.error("%s at %s: %s: %s. Is the arm on this network, with its brakes released and FCI active in "
                         "the maker's web interface (Desk)?%s", MODEL, self.host, type(exc).__name__, exc, hint)
            return False
        gripper = None
        try:
            gripper = libfranka.Gripper(self.host)
            self._width_m = float(gripper.read_once().width)
            self._width_read_at = time.monotonic()
        except Exception as exc:  # noqa: BLE001 - no hand, or it did not answer: the arm still runs
            logger.warning("%s at %s: no Franka Hand answered (%s); the gripper calls return False", MODEL,
                           self.host, exc)
            gripper = None
        self._panda, self._gripper, self._last_state = panda, gripper, state
        self._lost = None
        logger.info("%s at %s connected: robot mode %s, dynamics %.2f, hand %s", MODEL, self.host,
                    MODE_WORDS.get(mode, mode), self.dynamics, "yes" if gripper is not None else "no")
        if errors:
            logger.warning("%s reports an error: no move starts until it is cleared. With the arm clear, call "
                           "recover_from_errors(), or clear it in Desk.", MODEL)
        return True

    def _close(self) -> None:
        # panda-python closes the connection when the last reference to its Panda and Gripper goes.
        self._panda = self._gripper = None

    def _do_disconnect(self) -> None:
        if self._panda is not None:
            self.emergency_stop()
        self._close()

    def is_connected(self) -> bool:
        return self._panda is not None and self._lost is None

    def emergency_stop(self) -> None:
        """Stop at once with libfranka's stop, and the hand's ``stop()`` when a hand command runs. Safe from any
        thread; a move in progress returns False and the arm holds where it stops."""
        problems = []
        with self._send_lock:
            self._stops += 1
            stops = self._stops
            panda, gripper, moving, gripping = self._panda, self._gripper, self._moving, self._gripping
            number = self._move_number
            if panda is None:
                return
            try:
                panda.get_robot().stop()
            except Exception as exc:  # noqa: BLE001 - said below; the stop must not raise
                problems.append(f"the arm's stop failed: {type(exc).__name__}: {exc}")
            if gripping and gripper is not None:
                try:
                    gripper.stop()
                except Exception as exc:  # noqa: BLE001 - said below
                    problems.append(f"the hand's stop failed: {type(exc).__name__}: {exc}")
        if moving:
            threading.Thread(target=self._keep_stopping, args=(panda, stops, number), daemon=True,
                             name="panda-keep-stopping").start()
        if problems and (moving or gripping):
            logger.error("%s: %s. Use the arm's emergency stop.", MODEL, "; ".join(problems))
        elif problems:
            logger.warning("%s: stopped; nothing was moving (%s)", MODEL, "; ".join(problems))
        else:
            logger.warning("%s: stopped", MODEL)

    def _still_running(self, number: int) -> bool:
        return self._moving and self._move_number == number

    def _keep_stopping(self, panda: Any, stops: int, number: int) -> None:
        """Resend the stop while the move it ended still runs; a move started after the stop is never stopped."""
        deadline = time.monotonic() + KEEP_STOPPING_S
        while time.monotonic() < deadline:
            time.sleep(POLL_S)
            with self._send_lock:
                if not self._still_running(number) or self._stops != stops:
                    return
                try:
                    panda.get_robot().stop()
                except Exception as exc:  # noqa: BLE001 - nothing running yet can refuse a stop; try again
                    logger.debug("%s: the repeated stop: %s: %s", MODEL, type(exc).__name__, exc)
        if self._still_running(number):
            logger.error("%s: the move still runs %.0f s after the stop. Use the arm's emergency stop.", MODEL,
                         KEEP_STOPPING_S)

    def _stop_and_latch(self) -> None:
        """Once latched, no motion is sent and connect is refused; nothing unlatches."""
        self._latched = True
        self.emergency_stop()

    def _ready(self) -> Any:
        if not self.is_connected():
            why = f" ({self._lost})" if self._lost else ""
            raise RuntimeError(f"{MODEL} is not connected{why}; call connect() first")
        return self._panda

    def _failed(self, what: str, exc: BaseException) -> None:
        if "connection" in str(exc).lower():
            self._lost = f"{type(exc).__name__}: {exc}"
        logger.error("%s: %s: %s: %s", MODEL, what, type(exc).__name__, exc)

    def _state(self) -> Any:
        """panda-python's ``get_state()``. During a move it is read only while panda-python's control loop runs;
        otherwise the last state read is returned."""
        panda = self._ready()
        with self._state_lock:
            if self._moving:
                try:
                    if panda.is_moving():
                        self._last_state = panda.get_state()
                except Exception as exc:  # noqa: BLE001 - keep the last state; the move says how it ended
                    logger.debug("%s: a state read during a move: %s", MODEL, exc)
                if self._last_state is None:
                    raise RuntimeError(f"{MODEL}: no state read yet")
                return self._last_state
            try:
                self._last_state = panda.get_state()
            except Exception as exc:  # noqa: BLE001 - panda-python's errors, raised again as one
                self._failed("reading the state failed", exc)
                raise RuntimeError(f"{MODEL}: reading the state failed: {exc}") from exc
            return self._last_state

    def get_joint_positions(self) -> list[float]:
        return [float(v) for v in self._state().q]

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Position (m) and quaternion (qx, qy, qz, qw) in the base frame of the end effector set in Desk (with the
        Franka Hand, the point between its fingertips)."""
        return pose_of(self._state())

    def get_robot_mode(self) -> str:
        """The arm's mode, as libfranka words it: ``Idle``, ``Move``, ``Guiding``, ``Reflex``, ``UserStopped``,
        ``AutomaticErrorRecovery`` or ``Other``."""
        return _mode_name(self._state().robot_mode)

    def is_in_error(self) -> bool:
        """True while the arm reports an error; no move starts until ``recover_from_errors()`` clears it."""
        return bool(self._state().current_errors)

    def get_server_version(self) -> int:
        """The arm's robot server version, as libfranka reads it: 5 on a Panda with robot system 4.2.1 or later."""
        return int(self._ready().get_robot().server_version())

    def has_hand(self) -> bool:
        """True when a Franka Hand answered at connect."""
        self._ready()
        return self._gripper is not None

    def _width(self, fresh: bool = False) -> float:
        gripper = self._gripper
        if gripper is None:
            return 0.0
        now = time.monotonic()
        if fresh or now - self._width_read_at >= GRIPPER_READ_EVERY_S:
            try:
                self._width_m = float(gripper.read_once().width)
                self._width_read_at = now
            except Exception as exc:  # noqa: BLE001 - keep the last width; warned once, then at debug level
                if not self._width_warned:
                    self._width_warned = True
                    logger.warning("%s: reading the hand's width failed (%s); the last width read is kept", MODEL,
                                   exc)
                else:
                    logger.debug("%s: reading the hand's width failed: %s", MODEL, exc)
        return min(1.0, max(0.0, self._width_m / GRIPPER_WIDTH_M))

    def get_telemetry(self) -> TelemetryFrame:
        state = self._state()
        position, quaternion = pose_of(state)
        return TelemetryFrame(
            ts=time.time(), robot=SLUG, joints=[float(v) for v in state.q],
            pose=[*map(float, position), *map(float, quaternion)],
            # TelemetryFrame's gripper is 0.0 open, 1.0 closed.
            gripper=1.0 - self._width(),
            is_moving=self._moving or self._gripping,
        )

    def _refused_by_latch(self, what: str) -> bool:
        if self._latched:
            logger.warning("%s: %s not sent: the arm was stopped by the user", MODEL, what)
            return True
        return False

    def _one(self, lock: threading.Lock, what: str) -> threading.Lock:
        if not lock.acquire(blocking=False):
            raise RuntimeError(f"{MODEL} is already moving its {what}: one move at a time")
        return lock

    def _refused_by_state(self, what: str) -> bool:
        """True (and logged) unless the arm is Idle with no error. panda-python otherwise runs the maker's error
        recovery on its own before a move; a small race remains between this read and its own."""
        state = self._state()
        mode, errors = _mode_name(state.robot_mode), state.current_errors
        if mode == "Idle" and not errors:
            return False
        why = f"the arm is in {MODE_WORDS.get(mode, mode)} mode" if mode != "Idle" else "the arm reports an error"
        if errors:
            why += f" ({errors!r})" if mode == "Idle" else f" and reports an error ({errors!r})"
        logger.error("%s: %s not sent: %s. A move starts only from Idle with no error; clear the error with "
                     "recover_from_errors() with the arm clear, or in Desk.", MODEL, what, why)
        return True

    def _run(self, what: str, stops: int, seconds: float, move: Callable[[Any], Any]) -> bool:
        """True when ``move`` ran to its end with no stop since ``stops`` and panda-python said True; a move past
        ``seconds`` is stopped."""
        with self._send_lock:
            panda = self._panda
            if self._latched or self._stops != stops or panda is None:
                return False
            self._move_number += 1
            number = self._move_number
            with self._state_lock:
                self._moving = True
        timer = threading.Timer(seconds, self._overdue, args=(what, stops, number))
        timer.daemon = True
        timer.start()
        try:
            done = bool(move(panda))
        except Exception as exc:  # noqa: BLE001 - panda-python's errors end the move
            if self._latched or self._stops != stops:
                return False
            self._failed(f"{what} ended early", exc)
            return False
        finally:
            timer.cancel()
            with self._state_lock:
                self._end_controller(panda)
                self._moving = False
        if self._latched or self._stops != stops:
            return False
        if not done:
            logger.error("%s: panda-python says %s did not reach its target", MODEL, what)
        return done

    def _end_controller(self, panda: Any) -> None:
        """panda-python counts a returned move as running until ``stop_controller()``, and until then
        ``get_state()`` gives the control loop's last state in Move mode, so every later move is refused. This sends
        nothing to the arm."""
        try:
            panda.stop_controller()
        except Exception as exc:  # noqa: BLE001 - the next read says how the arm is
            logger.warning("%s: ending panda-python's controller after a move failed: %s: %s", MODEL,
                           type(exc).__name__, exc)

    def _overdue(self, what: str, stops: int, number: int) -> None:
        if self._still_running(number) and self._stops == stops:
            logger.error("%s: %s took too long; stopping it", MODEL, what)
            self.emergency_stop()

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move every joint to ``joints`` (radians). ``speed`` (0..1) times ``dynamics`` is panda-python's speed
        factor. Blocks; True when every joint ends within 0.01 rad of the target, False otherwise or on a stop."""
        target = self._joint_target(joints)
        factor = self._factor(_positive("speed", speed, 1.0) * self.dynamics)
        if self._refused_by_latch("move_joints"):
            return False
        # Counted before anything is read, so a stop during the read ends this move too.
        stops = self._stops
        lock = self._one(self._move_lock, "arm")
        try:
            if self._refused_by_state("move_joints"):
                return False
            start = tuple(float(v) for v in self._state().q)
            estimate = joint_move_seconds(tuple(a - b for a, b in zip(target, start, strict=True)), factor)
            if estimate > MAX_MOVE_S:
                raise ValueError(f"this move would take about {estimate:.0f} s, more than {MAX_MOVE_S:.0f} s: "
                                 f"raise speed or move a shorter way")
            # panda-python's own success check is relative to the joint vector's size, so it is set wide here.
            if not self._run("move_joints", stops, min(1.5 * estimate + 5.0, LONGEST_WAIT_S),
                             lambda panda: panda.move_to_joint_position(
                                 np.array(target, dtype=float), speed_factor=factor, success_threshold=1.0)):
                return False
            there = self.get_joint_positions()
            off = max(abs(a - b) for a, b in zip(target, there, strict=True))
            if off > JOINT_TOLERANCE_RAD:
                logger.error("%s: the move ended %.4f rad from the target, more than %.2f", MODEL, off,
                             JOINT_TOLERANCE_RAD)
                return False
            return True
        finally:
            lock.release()

    def move_to_home(self) -> bool:
        return self.move_joints(list(HOME_RAD), speed=0.5)

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """Move the end effector to ``position`` (m, base frame) and ``orientation`` (qx, qy, qz, qw; None keeps the
        present one). ``speed`` is the tip's planned top speed in m/s, at most ``1.7 * sqrt(3) * dynamics``. True
        when the tip ends within 0.01 m and 0.05 rad of the target. Only the target's reach and height are checked:
        the joints on the way are bounded by the arm's own limits and reflexes."""
        xyz = _finite(position, 3, "position")
        quat = None if orientation is None else _finite(orientation, 4, "orientation")
        if quat is not None and math.sqrt(sum(v * v for v in quat)) < 1e-9:
            raise ValueError("orientation is not a rotation: its quaternion is all zeros")
        v = _positive("speed", speed, math.inf)
        distance = math.sqrt(sum(c * c for c in xyz))
        if distance > MAX_REACH_M:
            raise ValueError(f"{xyz} is {distance:.3f} m from the base, past the {MODEL}'s reach")
        if xyz[2] < self.CAPABILITIES["min_z_m"]:
            raise ValueError(f"z = {xyz[2]:.3f} m is below the plane the base stands on")
        factor = self._factor(tip_speed_factor(v, self.dynamics))
        if self._refused_by_latch("move_to_pose"):
            return False
        # Counted before anything is read, so a stop during the read ends this move too.
        stops = self._stops
        lock = self._one(self._move_lock, "arm")
        try:
            if self._refused_by_state("move_to_pose"):
                return False
            here, here_quat = self.get_end_effector_pose()
            goal_quat = tuple(float(c) for c in (here_quat if quat is None else quat))
            norm = math.sqrt(sum(c * c for c in goal_quat))
            goal_quat = tuple(c / norm for c in goal_quat)
            angle = _quaternion_angle(goal_quat, tuple(float(c) for c in here_quat))
            estimate = tool_move_seconds(math.dist(xyz, here), angle, factor)
            if estimate > MAX_MOVE_S:
                raise ValueError(f"this move would take about {estimate:.0f} s, more than {MAX_MOVE_S:.0f} s: "
                                 f"raise speed")
            if not self._run("move_to_pose", stops, min(1.5 * estimate + 5.0, LONGEST_WAIT_S),
                             lambda panda: panda.move_to_pose(
                                 np.array(xyz, dtype=float), np.array(goal_quat, dtype=float),
                                 speed_factor=factor)):
                return False
            reached, reached_quat = self.get_end_effector_pose()
            off_m = math.dist(xyz, reached)
            off_rad = _quaternion_angle(goal_quat, tuple(float(c) for c in reached_quat))
            if off_m > TOOL_TOLERANCE_M or off_rad > TOOL_TOLERANCE_RAD:
                logger.error("%s: the move ended %.4f m and %.3f rad from the pose, more than %.2f m or %.2f rad",
                             MODEL, off_m, off_rad, TOOL_TOLERANCE_M, TOOL_TOLERANCE_RAD)
                return False
            return True
        finally:
            lock.release()

    def recover_from_errors(self) -> bool:
        """Clear an error (after a collision, say) with libfranka's automatic error recovery. Call it only with the
        arm clear; True when the arm is then Idle with no error. The driver never calls it itself."""
        if self._refused_by_latch("recover_from_errors"):
            return False
        panda = self._ready()
        stops = self._stops
        problem = None
        with self._send_lock:
            if self._latched or self._stops != stops:
                return False
            try:
                panda.get_robot().automatic_error_recovery()
            except Exception as exc:  # noqa: BLE001 - said below
                problem = exc
        if problem is not None:
            self._failed("the error recovery failed", problem)
            return False
        state = self._state()
        return _mode_name(state.robot_mode) == "Idle" and not state.current_errors

    def _no_gripper(self) -> bool:
        if not self._gripper_warned:
            self._gripper_warned = True
            logger.warning("%s: no Franka Hand answered at connect: gripper calls do nothing and return False", MODEL)
        return False

    def _grip(self, what: str, command: Callable[[Any], Any]) -> bool:
        if self._refused_by_latch(what):
            return False
        stops = self._stops
        self._ready()
        if self._gripper is None:
            return self._no_gripper()
        lock = self._one(self._grip_lock, "hand")
        try:
            with self._send_lock:
                gripper = self._gripper
                if self._latched or self._stops != stops or gripper is None:
                    return False
                self._gripping = True
            timer = threading.Timer(GRIPPER_WAIT_S, self._overdue_grip, args=(what, stops))
            timer.daemon = True
            timer.start()
            try:
                done = bool(command(gripper))
            except Exception as exc:  # noqa: BLE001 - a stopped command ends with libfranka's error
                if self._latched or self._stops != stops:
                    return False
                self._failed(f"{what} failed", exc)
                return False
            finally:
                timer.cancel()
            return done and not self._latched and self._stops == stops
        finally:
            self._gripping = False
            self._width(fresh=True)
            lock.release()

    def _overdue_grip(self, what: str, stops: int) -> None:
        if self._gripping and self._stops == stops:
            logger.error("%s: %s took more than %.0f s; stopping it", MODEL, what, GRIPPER_WAIT_S)
            self.emergency_stop()

    def gripper_open(self, width: float | None = None) -> bool:
        target = GRIPPER_WIDTH_M if width is None else float(width)
        if not math.isfinite(target) or not 0.0 <= target <= GRIPPER_WIDTH_M:
            raise ValueError(f"width must be 0 to {GRIPPER_WIDTH_M} m, not {width!r}")
        return self._grip("gripper_open", lambda g: g.move(target, GRIPPER_SPEED_M_S))

    def gripper_close(self, force: float = 10.0) -> bool:
        """Grasp with ``force`` newtons until the fingers stop on something or meet; False on a stop."""
        force = _positive("force", force, math.inf)
        return self._grip("gripper_close", lambda g: g.grasp(
            0.0, GRIPPER_SPEED_M_S, force, epsilon_inner=0.005, epsilon_outer=GRIPPER_WIDTH_M))

    def gripper_get_width(self) -> float:
        """The opening, 0.0 closed to 1.0 at 0.08 m; 0.0 with no hand."""
        self._ready()
        return self._width(fresh=True)


__all__ = [
    "FER_TABLE_RAD", "FER_TABLE_SPEEDS_RAD_S", "FrankaPandaAdapter", "JOINT_LIMITS_RAD", "JOINT_NAMES", "MARGIN_RAD",
    "VERSION_MISMATCH", "tip_speed_factor",
]
