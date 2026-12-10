"""UFACTORY xArm 5, xArm 6, xArm 7, Lite 6 and 850 arms over Ethernet, through xarm-python-sdk 1.18.12.

Preview: not yet run on a real robot; tested against a stand-in written from the SDK's source.
"""

from __future__ import annotations

import logging
import math
import re
import socket
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from monorobot.hal.base import ArmRobot
from monorobot.hal.limits import tighter
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

# Fixed by the SDK (XCONF.SocketConf.TCP_CONTROL_PORT).
CONTROL_PORT = 502
GRIPPERS = ("none", "xarm_gripper", "g2", "lite6")

# The arm's states as the SDK numbers them (XArmAPI.state).
MOVING, PAUSED, SLOWING = 1, 3, 6
STATE_NAMES = {0: "ready", 1: "moving", 2: "sleeping", 3: "paused", 4: "stopped", 5: "stopped (not ready)",
               6: "slowing to a stop"}
STOPPED_STATES = (4, 5)
# Nothing is sent to a busy arm: state 0 would resume a paused motion of other software.
BUSY_STATES = (1, 3, 6)
# The SDK's pattern for the version reply "axis,type,serial,control box serial,...vX.Y.Z" (x3/base.py _check_version).
_VERSION = re.compile(r".*(\d+),(\d+),(.*),(.*),.*[vV]*(\d+)\.(\d+)\.(\d+).*")

# What the SDK's return codes mean (xarm/x3/code.py APIState, xarm/core/config/x_config.py UxbusState).
CODES = {
    -1: "not connected", -2: "not ready: motors not enabled or state not set", -3: "an exception in the SDK",
    -4: "no such command", -6: "a Cartesian limit", -7: "a joint limit", -8: "out of range", -9: "emergency stop",
    -10: "no such joint", 1: "an error is set on the arm", 2: "a warning is set on the arm", 3: "no reply in time",
    4: "a reply of the wrong length", 5: "a reply out of order", 6: "a reply with a wrong protocol flag",
    7: "a reply to another command", 8: "it could not be sent", 9: "the arm is not ready to move",
    10: "the result is not valid", 11: "another error", 12: "a wrong argument",
}

_TWO_PI = 2 * math.pi
_TURN = (-_TWO_PI, _TWO_PI)
# The SDK's XCONF.Robot.JOINT_LIMITS (x_config.py, BSD 3-Clause, copied in sdk_limits/), radians, joint 1 first.
# The xArm 5, 6 and 7 have a second table for serial numbers from 1305 on; the driver takes the tighter of the two.
_XARM5_TYPE5 = (_TURN, (-2.059488, 2.094395), (-3.92699, 0.191986), (-1.692969, math.pi), _TURN)
_XARM5_TYPE51305 = (_TURN, (-2.042035, 2.024581), (-3.822271, 0.174532), (-1.692969, math.pi), _TURN)
_XARM6_TYPE6 = (_TURN, (-2.059488, 2.094395), (-3.92699, 0.191986), _TURN, (-1.692969, math.pi), _TURN)
_XARM6_TYPE61305 = (_TURN, (-2.042035, 2.024581), (-3.822271, 0.174532), _TURN, (-1.692969, math.pi), _TURN)
_XARM7_TYPE7 = (_TURN, (-2.059488, 2.094395), _TURN, (-0.191986, 3.92699), _TURN, (-1.692969, math.pi), _TURN)
_XARM7_TYPE71305 = (_TURN, (-2.042035, 2.024581), _TURN, (-0.10472, 3.92699), _TURN, (-1.692969, math.pi), _TURN)
_LITE6_TYPE9 = (_TURN, (-2.6179938779914944, 2.6179938779914944), (-0.061086523819801536, 5.235987755982989), _TURN,
                (-2.1642082724729685, 2.1642082724729685), _TURN)
_850_TYPE12 = (_TURN, (-2.303834612632515, 2.303834612632515), (-4.223696789826278, 0.061086523819801536), _TURN,
               (-2.1642082724729685, 2.1642082724729685), _TURN)

# The SDK's _max_joint_speed (x3/base.py); a lower figure reported by the control box wins.
SDK_TOP_JOINT_SPEED_RAD_S = 4.0
# The SDK's _max_tcp_speed (x3/base.py).
SDK_TOP_TOOL_SPEED_M_S = 1.0
# Below the SDK's defaults of 500 degrees/s^2 and 2000 mm/s^2.
JOINT_ACCELERATION_RAD_S2 = 3.0
TOOL_ACCELERATION_MM_S2 = 1000.0
MAX_MOVE_S = 90.0
# RPC_TIMEOUT_S must stay above this, so a move ends (with a stop when late) before its caller gives up.
LONGEST_WAIT_S = 1.5 * MAX_MOVE_S + 10.0
JOINT_TOLERANCE_RAD = 0.01
TOOL_TOLERANCE_MM = 2.0
TOOL_TOLERANCE_RAD = 0.01
START_WAIT_S = 1.5
POLL_S = 0.02
MODE_WAIT_S = 2.0
SETTLE_S = 2.0
# The xArm Gripper runs 0 (closed) to 850 pulses, an 85 mm stroke by the maker's figure; the G2 runs 0 to 84 mm.
XARM_GRIPPER_OPEN = 850
XARM_GRIPPER_STROKE_M = 0.085
XARM_GRIPPER_SPEED = 3000          # r/min, as in the SDK's gripper example
G2_OPEN_MM = 84.0
G2_SPEED_MM_S = 100                # the SDK's default
G2_FORCE = 50                      # the SDK's default, of 1..100
GRIPPER_TIMEOUT_S = 5.0
GRIPPER_STILL_S = 0.3
GRIPPER_TOUCH_S = 0.1
# The Lite 6 gripper reports nothing back, so a call just waits this long.
LITE6_GRIPPER_S = 1.0


@dataclass(frozen=True)
class XArmModel:
    slug: str
    model: str
    axis: int
    device_type: int
    reach_m: float                                      # the SDK's TCP_LIMITS x bound for the type
    limits_rad: tuple[tuple[float, float], ...]
    source_tables: tuple[str, ...]

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(f"joint{i}" for i in range(1, self.axis + 1))


MODELS: dict[str, XArmModel] = {m.slug: m for m in (
    XArmModel("ufactory_xarm5", "xArm 5", 5, 5, 0.75, tighter(_XARM5_TYPE5, _XARM5_TYPE51305),
              ("XARM5_X4", "XARM5_X4_1305")),
    XArmModel("ufactory_xarm6", "xArm 6", 6, 6, 0.75, tighter(_XARM6_TYPE6, _XARM6_TYPE61305),
              ("XARM6_X4", "XARM6_X4_1305")),
    XArmModel("ufactory_xarm7", "xArm 7", 7, 7, 0.75, tighter(_XARM7_TYPE7, _XARM7_TYPE71305),
              ("XARM7_X4", "XARM7_X4_1305")),
    XArmModel("ufactory_lite6", "Lite 6", 6, 9, 0.5, _LITE6_TYPE9, ("XARM6_X9",)),
    XArmModel("ufactory_850", "850", 6, 12, 1.0, _850_TYPE12, ("XARM6_X12",)),
)}
KNOWN_ARMS = {(m.axis, m.device_type): m.model for m in MODELS.values()}


def capabilities(model: XArmModel) -> dict[str, Any]:
    return {
        "kind": "arm", "dof": model.axis, "has_gripper": False, "position_feedback": True,
        "max_reach_m": model.reach_m,
        "min_z_m": 0.0,
        "joint_limits_lo": [lo for lo, _ in model.limits_rad],
        "joint_limits_hi": [hi for _, hi in model.limits_rad],
        "extras": {
            "device_type": model.device_type,
            "grippers": list(GRIPPERS[1:]),
            "interfaces": ["control 502", "reports 30000-30003"],
        },
    }


class XArmError(RuntimeError):
    """An SDK call was refused, or the arm is not in a state to go on."""


class _StoppedWhileConnecting(XArmError):
    pass


def _with_article(model: str) -> str:
    return f"a {model}" if model.startswith("Lite") else f"an {model}"


def meaning(code: Any) -> str:
    return CODES.get(code, "a code this driver does not know") if isinstance(code, int) else "no code"


def checked(what: str, answer: Any) -> Any:
    """The value of an SDK answer, ``code`` or ``(code, value)``; XArmError when the code is not 0."""
    code, value = (answer[0], answer[1] if len(answer) > 1 else None) if isinstance(answer, (tuple, list)) \
        else (answer, None)
    if code != 0:
        raise XArmError(f"{what} returned {code} ({meaning(code)})")
    return value


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """The SDK's roll, pitch, yaw (about the fixed X, then Y, then Z axes) as (qx, qy, qz, qw)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def quat_to_rpy(quat: Sequence[float]) -> tuple[float, float, float]:
    """(qx, qy, qz, qw), of any non-zero length, as the SDK's roll, pitch, yaw in radians."""
    x, y, z, w = (float(v) for v in quat)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-9:
        raise ValueError("orientation is a quaternion of length zero")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def rotation_between(a: Sequence[float], b: Sequence[float]) -> float:
    qa, qb = rpy_to_quat(*a), rpy_to_quat(*b)
    dot = abs(sum(p * q for p, q in zip(qa, qb, strict=True)))
    return 2 * math.acos(min(1.0, dot))


def pose_to_sdk(position: Sequence[float], rpy: Sequence[float]) -> dict[str, float]:
    x, y, z = (1000.0 * float(v) for v in position)
    roll, pitch, yaw = (float(v) for v in rpy)
    return {"x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw}


def pose_from_sdk(pose: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """``get_position``'s [x, y, z (mm), roll, pitch, yaw (rad)] as (metres, quaternion qx, qy, qz, qw)."""
    return (np.array([float(v) / 1000.0 for v in pose[:3]], dtype=float),
            np.array(rpy_to_quat(*(float(v) for v in pose[3:6])), dtype=float))


def _port(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 65535:
        raise ValueError(f"net_port must be a TCP port number, 1 to 65535, not {value!r}")
    if value != CONTROL_PORT:
        raise ValueError(f"net_port is {value}, but the maker's SDK always talks to the arm on TCP {CONTROL_PORT}")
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


_IPV4 = re.compile(r"(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)")


def sdk_address(host: str) -> str:
    """An IPv4 address for ``host``: the SDK reads anything else as a serial port. OSError when there is none."""
    if host == "localhost" or _IPV4.fullmatch(host):
        return host
    found = socket.getaddrinfo(host, CONTROL_PORT, socket.AF_INET, socket.SOCK_STREAM)
    if not found:
        raise OSError(f"{host!r} has no IPv4 address")
    return str(found[0][4][0])


class UFactoryXArmAdapter(ArmRobot):
    """One UFACTORY arm. Use the model's subclass, which checks at connect that the arm is that model."""

    MODEL: ClassVar[XArmModel]
    CAPABILITIES: ClassVar[dict[str, Any]]
    RPC_TIMEOUT_S = LONGEST_WAIT_S + 30.0
    # The SDK reads the arm's version up to 100 times at connect, a tenth of a second apart.
    READY_TIMEOUT_S = 40.0
    DISCONNECT_TIMEOUT_S = 5.0
    TELEMETRY_HZ = 30.0

    def __init__(
        self,
        host: str,
        net_port: int = CONTROL_PORT,
        gripper: str = "none",
        max_speed: float = 0.25,
        max_tool_speed_m_s: float = 0.25,
        home_joints: list[float] | None = None,
    ) -> None:
        """``host``: the control box's address. ``net_port``: 502, the only port the SDK uses. ``gripper``: ``"lite6"``
        fits a Lite 6 only. ``max_speed``: the top ``speed`` fraction (0..1) of any joint move. ``max_tool_speed_m_s``:
        the top tool speed of ``move_to_pose``, at most 1. ``home_joints``: radians, all zero (the SDK's home) by
        default."""
        super().__init__()
        model = self.MODEL
        if not isinstance(host, str) or not host.strip():
            raise ValueError(f"{type(self).__name__} needs the arm's address (host); none is ever guessed")
        self.host = host.strip()
        self.net_port = _port(net_port)
        if gripper not in GRIPPERS:
            raise ValueError(f"gripper must be one of {', '.join(GRIPPERS)}, not {gripper!r}")
        if gripper == "lite6" and model.device_type != MODELS["ufactory_lite6"].device_type:
            raise ValueError(f"the Lite 6 gripper fits a Lite 6 only, not an {model.model}")
        self.gripper = gripper
        self.max_speed = _positive("max_speed", max_speed, 1.0)
        self.max_tool_speed_m_s = _positive("max_tool_speed_m_s", max_tool_speed_m_s, SDK_TOP_TOOL_SPEED_M_S)
        self._home = self._joint_target([0.0] * model.axis if home_joints is None else home_joints, "home_joints")

        self._arm: Any = None
        # [error, warning] when the last connect was refused for them.
        self.refused_codes: list[int] | None = None
        self._connected = False
        self._lost: str | None = None
        self._top_joint_speed = SDK_TOP_JOINT_SPEED_RAD_S
        # A move that sees this count change sends nothing more and ends with False.
        self._stops = 0
        self._count_lock = threading.Lock()
        # Set by a stop from the user and never cleared.
        self._latched = False
        # Motion commands one at a time; a stop never waits for this lock.
        self._send_lock = threading.Lock()
        self._move_lock = threading.Lock()
        self._gripper_warned = False
        self._lite6_width = 0.0
        # A stop also stops the gripper while this is set; it is read and cleared under _count_lock.
        self._gripping = False
        # Closing fingers stand on something; a stop then leaves them their closing goal, so the grip stays tight.
        self._squeezing = False

    def _joint_target(self, joints: Any, what: str = "joints") -> tuple[float, ...]:
        model = self.MODEL
        target = _finite(joints, model.axis, what)
        for i, (value, (lo, hi)) in enumerate(zip(target, model.limits_rad, strict=True)):
            if not lo <= value <= hi:
                raise ValueError(f"{what}: joint {i} ({model.joint_names[i]}) at {value:.4f} rad is outside "
                                 f"{lo:.4f}..{hi:.4f}")
        return target

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        if self._latched:
            logger.error("%s was stopped by the user: this driver does not start it again (start a new one)",
                         self.MODEL.model)
            return False
        self._close()
        self.refused_codes = None
        stops = self._stops
        try:
            report = self._open(stops)
        except _StoppedWhileConnecting as exc:
            self._send_stop()
            self._close()
            logger.error("%s at %s: %s", self.MODEL.model, self.host, exc)
            return False
        except Exception as exc:  # noqa: BLE001 - the SDK raises bare Exception when it cannot connect
            self._close()
            logger.error("%s at %s: %s", self.MODEL.model, self.host, exc)
            return False
        logger.info("%s at %s connected: %s", self.MODEL.model, self.host, report)
        return True

    def _identify(self, arm: Any) -> tuple[int, int, str]:
        """Axis count, device type and serial from the arm's version reply. The SDK falls back to built-in defaults
        when it missed that reply, so its own reading must match too."""
        text = checked("get_version", arm.get_version())
        found = _VERSION.match(text) if isinstance(text, str) else None
        if found is None:
            raise XArmError(f"the arm's version reply {text!r} does not say its model, so its model cannot be "
                            f"checked")
        axis, device_type = int(found.group(1)), int(found.group(2))
        if (arm.axis, arm.device_type) != (axis, device_type):
            raise XArmError(f"the SDK did not read the arm's version (it works from {arm.axis} joints, device type "
                            f"{arm.device_type}; the arm says {axis} joints, device type {device_type}). Connect "
                            f"again")
        serial = arm.sn
        if not serial:
            raise XArmError("the arm did not say its serial number, so its model cannot be checked")
        return axis, device_type, str(serial)

    def _busy(self, state: int) -> str:
        name = STATE_NAMES.get(state, state)
        if state == PAUSED:
            return (f"{self.MODEL.model} is paused, with a motion of other software waiting (UFACTORY Studio or a "
                    f"Blockly program?). Readying it would resume that motion, so this driver sends nothing: stop "
                    f"the motion there, then connect again")
        return (f"{self.MODEL.model} is {name} under other software (UFACTORY Studio or a Blockly program?); this "
                f"driver sends nothing to it. Stop it there, then connect again")

    def _connect_step(self, what: str, call: Callable[[], Any], stops: int) -> None:
        with self._send_lock:
            if self._stopped_since(stops):
                raise _StoppedWhileConnecting(f"a stop came while connecting; {what} was not sent")
            answer = call()
        if self._stopped_since(stops):
            self._send_stop()
            raise _StoppedWhileConnecting(f"a stop came while {what} was being sent; the stop was sent after it")
        checked(what, answer)

    def _link(self) -> tuple[Any, str]:
        """Open the SDK and check the arm is this model and not busy. Reads only: nothing that enables or moves it."""
        from xarm.wrapper import XArmAPI

        model = self.MODEL
        address = sdk_address(self.host)
        arm = XArmAPI(address, is_radian=True, do_not_open=True, check_robot_sn=True)
        self._arm = arm
        arm.connect()
        if not arm.connected:
            raise XArmError(f"no answer on {address}:{CONTROL_PORT}. Is the control box on and on this network?")
        axis, device_type, serial = self._identify(arm)
        if (axis, device_type) != (model.axis, model.device_type):
            other = KNOWN_ARMS.get((axis, device_type))
            named = _with_article(other) if other else \
                f"an arm this driver does not know ({axis} joints, device type {device_type})"
            raise XArmError(f"the arm says it is {named}, not {_with_article(model.model)}. "
                            "Pick the type of the arm you have.")
        # The state is read before anything that lets the arm move: state 0 resumes a paused motion.
        state = checked("get_state", arm.get_state())
        if state in BUSY_STATES:
            raise XArmError(self._busy(state))
        return arm, serial

    def _open(self, stops: int) -> str:
        model = self.MODEL
        arm, serial = self._link()
        err, warn = checked("get_err_warn_code", arm.get_err_warn_code())[:2]
        if err or warn:
            self.refused_codes = [int(err), int(warn)]
            raise XArmError(f"the arm reports error {err} and warning {warn}, so this driver sends nothing that "
                            f"enables or moves it. See the maker's error list and fix the cause; then, with the arm "
                            f"clear, call clear_errors() (or clear them in UFACTORY Studio) and connect again")
        self._connect_step("motion_enable", lambda: arm.motion_enable(enable=True), stops)
        checked("set_mode", arm.set_mode(0))
        self._connect_step("set_state", lambda: arm.set_state(state=0), stops)
        # The SDK answers 0 to these commands even with an error set on the arm, so the error code is read after.
        err = checked("get_err_warn_code", arm.get_err_warn_code())[0]
        if err:
            raise XArmError(f"the arm reports error {err} once its motors were enabled; see the maker's error list "
                            f"and fix the cause; then, with the arm clear, call clear_errors() and connect again")
        state = checked("get_state", arm.get_state())
        if state in STOPPED_STATES:
            raise XArmError(f"the arm stays {STATE_NAMES.get(state, state)} after set_state(0). Is its emergency "
                            f"stop button pressed?")
        if state in BUSY_STATES:
            self._send_stop()
            raise XArmError(self._busy(state) + " (it started while connecting; it was stopped)")
        mode_by = time.monotonic() + MODE_WAIT_S
        while arm.mode != 0:
            if time.monotonic() > mode_by:
                raise XArmError(f"the arm still says mode {arm.mode} {MODE_WAIT_S:.0f} s after set_mode(0)")
            time.sleep(POLL_S)
        joints = checked("get_servo_angle", arm.get_servo_angle(is_radian=True))
        if joints is None or len(joints) < model.axis:
            raise XArmError(f"get_servo_angle gave {joints!r}, not {model.axis} angles")
        if self.gripper == "xarm_gripper":
            checked("set_gripper_mode", arm.set_gripper_mode(0))
            checked("set_gripper_enable", arm.set_gripper_enable(True))
            checked("set_gripper_speed", arm.set_gripper_speed(XARM_GRIPPER_SPEED))
        limit = getattr(arm, "joint_speed_limit", None)
        if isinstance(limit, (list, tuple)) and len(limit) == 2 and isinstance(limit[1], (int, float)) \
                and math.isfinite(limit[1]) and limit[1] > 0:
            self._top_joint_speed = min(SDK_TOP_JOINT_SPEED_RAD_S, float(limit[1]))
        if self._stopped_since(stops):
            raise _StoppedWhileConnecting("a stop came while connecting")
        self._lost = None
        self._connected = True
        return (f"firmware {arm.version}, serial {serial}, state {STATE_NAMES.get(state, state)}, gripper "
                f"{self.gripper}")

    def clear_errors(self) -> bool:
        """Clear the arm's error and warning (``clean_error``, ``clean_warn``); fix the cause first. Works connected or
        not, sends nothing that moves or enables the arm, and leaves the driver disconnected. True when the arm then
        reports neither. The driver never calls it; refused once latched."""
        if self._refused_by_latch("clear_errors"):
            return False
        lock = self._one_move()
        stops = self._stops
        try:
            if self.is_connected():
                arm = self._arm
                state = checked("get_state", arm.get_state())
                if state in BUSY_STATES:
                    raise XArmError(self._busy(state))
            else:
                self._close()
                arm, _ = self._link()
            before = checked("get_err_warn_code", arm.get_err_warn_code())[:2]
            with self._send_lock:
                if self._stopped_since(stops):
                    logger.warning("%s: clear_errors not sent: a stop came", self.MODEL.model)
                    return False
                checked("clean_error", arm.clean_error())
                checked("clean_warn", arm.clean_warn())
            err, warn = checked("get_err_warn_code", arm.get_err_warn_code())[:2]
            if err or warn:
                logger.error("%s: the arm still reports error %s and warning %s after clearing them; see the "
                             "maker's error list and fix the cause", self.MODEL.model, err, warn)
                return False
            logger.warning("%s: cleared error %s and warning %s; connect again to enable the arm", self.MODEL.model,
                           *before)
            return True
        except Exception as exc:  # noqa: BLE001 - the SDK raises bare Exception when it cannot connect
            logger.error("%s at %s: clear_errors: %s", self.MODEL.model, self.host, exc)
            return False
        finally:
            self._close()
            lock.release()

    def _close(self) -> None:
        arm, self._arm = self._arm, None
        self._connected = False
        if arm is not None:
            try:
                arm.disconnect()
            except Exception:  # noqa: BLE001 - closing what is left; nothing else to do
                logger.debug("closing the SDK failed", exc_info=True)

    def _do_disconnect(self) -> None:
        if self._connected:
            problem = self._stop()
            if problem:
                logger.warning("%s: %s", self.MODEL.model, problem)
        self._close()

    def is_connected(self) -> bool:
        arm = self._arm
        return self._connected and self._lost is None and arm is not None and bool(arm.connected)

    def _on_link_lost(self, why: str) -> None:
        if self._lost is None:
            self._lost = why
            logger.error("%s at %s: %s", self.MODEL.model, self.host, why)

    def _stop(self) -> str | None:
        """Count a stop and send ``set_state(4)``; a problem to log, or None. Never waits for the send lock."""
        with self._count_lock:
            self._stops += 1
            # Read with the count: the gripper move may clear its marks before set_state(4) below returns.
            gripping = self._gripping and not self._squeezing
        return self._send_stop(gripping)

    def _send_stop(self, gripping: bool = False) -> str | None:
        arm = self._arm
        try:
            linked = arm is not None and bool(arm.connected)
        except Exception:  # noqa: BLE001 - a link that cannot even say so is down
            linked = False
        if not linked:
            return None
        problems = []
        try:
            code = arm.set_state(state=4)
            if code != 0:
                problems.append(f"set_state(4) returned {code} ({meaning(code)}); use the emergency stop button")
        except Exception as exc:  # noqa: BLE001 - a stop must not raise; it says what went wrong
            problems.append(f"the stop could not be sent ({exc}); use the emergency stop button")
        if gripping:
            problem = self._stop_gripper(arm)
            if problem:
                problems.append(problem)
        return "; ".join(problems) or None

    def _stop_gripper(self, arm: Any) -> str | None:
        """The SDK has no stop for the xArm Gripper or G2, and set_state(4) is not known to stop the tool's devices,
        so those are held where they are."""
        try:
            if self.gripper == "lite6":
                code = arm.stop_lite6_gripper()
                what = "stop_lite6_gripper"
            elif self.gripper == "g2":
                where = checked("get_gripper_g2_position", arm.get_gripper_g2_position())
                code = arm.set_gripper_g2_position(where, speed=G2_SPEED_MM_S, force=G2_FORCE, wait=False)
                what = "the G2 hold"
            else:
                where = checked("get_gripper_position", arm.get_gripper_position())
                code = arm.set_gripper_position(where, wait=False, speed=XARM_GRIPPER_SPEED)
                what = "the gripper hold"
        except Exception as exc:  # noqa: BLE001 - a stop must not raise
            return f"the gripper could not be stopped ({exc})"
        if code != 0:
            return f"{what} returned {code} ({meaning(code)}): the gripper may still move"
        return None

    def emergency_stop(self) -> None:
        """``set_state(4)``: the arm stops where it is, motors on, and drops its queued motions. Any thread."""
        problem = self._stop()
        if problem:
            logger.error("%s: %s", self.MODEL.model, problem)
        elif self._connected:
            logger.warning("%s: stopped", self.MODEL.model)

    def _stop_and_latch(self) -> None:
        self._latched = True
        self.emergency_stop()

    def _live(self) -> Any:
        if not self.is_connected():
            why = f" ({self._lost})" if self._lost else ""
            raise RuntimeError(f"{self.MODEL.model} is not connected{why}; call connect() first")
        return self._arm

    def _read(self, what: str, answer: Any) -> Any:
        try:
            return checked(what, answer)
        except XArmError as exc:
            if isinstance(answer, (tuple, list)) and answer and answer[0] == -1:
                self._on_link_lost(f"{what} found the link down")
            raise RuntimeError(f"{self.MODEL.model}: {exc}") from exc

    def get_joint_positions(self) -> list[float]:
        arm = self._live()
        angles = self._read("get_servo_angle", arm.get_servo_angle(is_radian=True))
        return [float(v) for v in angles[: self.MODEL.axis]]

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The tool is the TCP offset set on the arm."""
        arm = self._live()
        return pose_from_sdk(self._read("get_position", arm.get_position(is_radian=True)))

    def get_arm_state(self) -> str:
        """One of the names in ``STATE_NAMES``, such as ``moving`` or ``sleeping`` (ready and still)."""
        arm = self._live()
        state = self._read("get_state", arm.get_state())
        return STATE_NAMES.get(state, f"unknown ({state})")

    def get_error_codes(self) -> list[int]:
        """``[error, warning]`` as the arm reports them; 0 means none. The maker's error list explains each code."""
        arm = self._live()
        err, warn = self._read("get_err_warn_code", arm.get_err_warn_code())[:2]
        return [int(err), int(warn)]

    def get_controller_version(self) -> str:
        return str(self._live().version)

    def get_serial_number(self) -> str:
        return str(self._live().sn)

    def get_telemetry(self) -> TelemetryFrame:
        arm = self._live()
        joints = self.get_joint_positions()
        pose = self._read("get_position", arm.get_position(is_radian=True))
        position, quat = pose_from_sdk(pose)
        width = self.gripper_get_width()
        return TelemetryFrame(
            ts=time.time(), robot=self.MODEL.slug, joints=joints, pose=[*position.tolist(), *quat.tolist()],
            gripper=0.0 if self.gripper == "none" else 1.0 - width, is_moving=arm.state == MOVING,
        )

    def _refused_by_latch(self, what: str) -> bool:
        if self._latched:
            logger.warning("%s: %s not sent: the arm was stopped by the user", self.MODEL.model, what)
            return True
        return False

    def _one_move(self) -> threading.Lock:
        if not self._move_lock.acquire(blocking=False):
            raise RuntimeError(f"{self.MODEL.model} is already moving: one move at a time")
        return self._move_lock

    def _stopped_since(self, stops: int) -> bool:
        return self._latched or self._stops != stops

    def _send(self, what: str, call: Callable[[], Any], stops: int) -> bool:
        with self._send_lock:
            if self._stopped_since(stops) or self._arm is None:
                return False
            try:
                code = call()
            except Exception as exc:  # noqa: BLE001 - the SDK raises on a broken link; the move ends with False
                logger.error("%s: %s was not sent: %s", self.MODEL.model, what, exc)
                return False
        # A stop sent during this command may have reached the arm before it, so the stop is sent again.
        if self._stopped_since(stops):
            problem = self._stop()
            if problem:
                logger.error("%s: %s", self.MODEL.model, problem)
            return False
        if code != 0:
            logger.error("%s: the arm refused %s: code %s (%s)", self.MODEL.model, what, code, meaning(code))
            return False
        return True

    def _ready(self, stops: int) -> Any:
        """The arm, readied for a move (a stopped arm is set ready again); None when a stop came."""
        arm = self._live()
        err = self._read("get_err_warn_code", arm.get_err_warn_code())[0]
        if err:
            raise RuntimeError(f"{self.MODEL.model} has error {err} set: see the maker's error list and fix the "
                               f"cause; then, with the arm clear, call clear_errors() and connect again")
        mode = arm.mode
        if mode != 0:
            raise RuntimeError(f"{self.MODEL.model} is in mode {mode}, set by other software (this driver uses mode "
                               f"0 only); connect again")
        motors = getattr(arm, "motor_enable_states", None) or []
        off = [i + 1 for i, on in enumerate(list(motors)[: self.MODEL.axis]) if on is not None and on == 0]
        if off:
            raise RuntimeError(f"{self.MODEL.model}'s motors {off} are off (other software?); connect again")
        state = self._read("get_state", arm.get_state())
        settle_by = time.monotonic() + SETTLE_S
        while state == SLOWING and time.monotonic() < settle_by:
            if self._stopped_since(stops):
                return None
            time.sleep(POLL_S)
            state = self._read("get_state", arm.get_state())
        if state in BUSY_STATES:
            raise RuntimeError(self._busy(state))
        if state in STOPPED_STATES:
            if not self._send("set_state(0)", lambda: arm.set_state(state=0), stops):
                return None
            state = self._read("get_state", arm.get_state())
            if state in STOPPED_STATES:
                raise RuntimeError(f"{self.MODEL.model} stays {STATE_NAMES.get(state, state)}. Is its emergency "
                                   f"stop button pressed?")
            if state in BUSY_STATES:
                self.emergency_stop()
                raise RuntimeError(self._busy(state) + " (it started when the arm was readied; it was stopped)")
        return arm

    def _wait(self, stops: int, sent_at: float, deadline: float, there: Callable[[Any], bool]) -> bool:
        started = paused_said = False
        while True:
            if self._stopped_since(stops):
                return False
            arm = self._arm
            if arm is None or not arm.connected:
                self._on_link_lost("the link to the arm went down during a move")
                return False
            try:
                state = checked("get_state", arm.get_state())
                arrived = there(arm)
            except XArmError as exc:
                logger.error("%s: %s during a move; stopping it", self.MODEL.model, exc)
                self.emergency_stop()
                return False
            if self._stopped_since(stops):
                return False
            err = arm.error_code
            if err:
                logger.error("%s: the move ended with error %s on the arm", self.MODEL.model, err)
                return False
            if state == MOVING:
                started = True
            elif state in STOPPED_STATES:
                logger.error("%s: the arm stopped before the target (its stop button, or the maker's software)",
                             self.MODEL.model)
                return False
            elif arrived:
                return True
            elif state == PAUSED:
                started = True
                if not paused_said:
                    paused_said = True
                    logger.warning("%s: the move is paused on the arm", self.MODEL.model)
            elif started:
                logger.error("%s: the move ended away from the target", self.MODEL.model)
                return False
            now = time.monotonic()
            if not started and now - sent_at > START_WAIT_S:
                # The controller queues motions: one that starts late would run unwatched.
                logger.error("%s: the arm did not start the move; stopping it", self.MODEL.model)
                self.emergency_stop()
                return False
            if now > deadline:
                logger.error("%s: the move took too long; stopping it", self.MODEL.model)
                self.emergency_stop()
                return False
            time.sleep(POLL_S)

    def joint_speed(self, speed: float) -> float:
        speed = _positive("speed", speed, 1.0)
        return min(speed, self.max_speed) * self._top_joint_speed

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        target = self._joint_target(joints)
        v = self.joint_speed(speed)
        if self._refused_by_latch("move_joints"):
            return False
        lock = self._one_move()
        try:
            stops = self._stops
            arm = self._ready(stops)
            if arm is None:
                return False
            start = self.get_joint_positions()
            travel = max(abs(a - b) for a, b in zip(target, start, strict=True))
            estimate = travel / v + v / JOINT_ACCELERATION_RAD_S2
            if estimate > MAX_MOVE_S:
                raise ValueError(f"this move would take about {estimate:.0f} s, more than {MAX_MOVE_S:.0f} s: "
                                 f"raise speed or move a shorter way")
            sent_at = time.monotonic()
            if not self._send("set_servo_angle", lambda: arm.set_servo_angle(
                    angle=list(target), speed=v, mvacc=JOINT_ACCELERATION_RAD_S2, is_radian=True, wait=False), stops):
                return False

            def there(arm: Any) -> bool:
                angles = checked("get_servo_angle", arm.get_servo_angle(is_radian=True))[: self.MODEL.axis]
                return max(abs(a - b) for a, b in zip(target, angles, strict=True)) <= JOINT_TOLERANCE_RAD

            return self._wait(stops, sent_at, sent_at + min(1.5 * estimate + 5.0, LONGEST_WAIT_S), there)
        finally:
            lock.release()

    def move_to_home(self) -> bool:
        return self.move_joints(list(self._home), speed=0.1)

    def _target_rpy(self, quat: tuple[float, ...] | None, arm: Any) -> tuple[float, float, float]:
        if quat is None:
            pose = self._read("get_position", arm.get_position(is_radian=True))
            return float(pose[3]), float(pose[4]), float(pose[5])
        return quat_to_rpy(quat)

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """A straight line with ``set_position``; ``speed`` is the tool's in m/s, capped by ``max_tool_speed_m_s``.
        An xArm 5 keeps its tool pointing down (roll pi, pitch 0). A pose the arm cannot reach ends with False."""
        xyz = _finite(position, 3, "position")
        quat = None if orientation is None else _finite(orientation, 4, "orientation")
        v = min(_positive("speed", speed, math.inf), self.max_tool_speed_m_s)
        distance = math.sqrt(sum(c * c for c in xyz))
        if distance > self.MODEL.reach_m:
            raise ValueError(f"{xyz} is {distance:.3f} m from the base, past the {self.MODEL.model}'s reach of "
                             f"{self.MODEL.reach_m} m")
        if xyz[2] < self.CAPABILITIES["min_z_m"]:
            raise ValueError(f"z = {xyz[2]:.3f} m is below the plane the base stands on")
        if quat is not None:
            roll, pitch, _ = quat_to_rpy(quat)
            if self.MODEL.axis == 5 and (abs(abs(roll) - math.pi) > 0.01 or abs(pitch) > 0.01):
                raise ValueError("an xArm 5 keeps its tool pointing down: give an orientation of roll pi and pitch "
                                 "0 (only the yaw may change), or None")
        if self._refused_by_latch("move_to_pose"):
            return False
        lock = self._one_move()
        try:
            stops = self._stops
            arm = self._ready(stops)
            if arm is None:
                return False
            rpy = self._target_rpy(quat, arm)
            goal = pose_to_sdk(xyz, rpy)
            start = self._read("get_position", arm.get_position(is_radian=True))
            travel_mm = math.dist((goal["x"], goal["y"], goal["z"]), [float(c) for c in start[:3]])
            v_mm = 1000.0 * v
            estimate = travel_mm / v_mm + v_mm / TOOL_ACCELERATION_MM_S2
            if estimate > MAX_MOVE_S:
                raise ValueError(f"this move would take about {estimate:.0f} s, more than {MAX_MOVE_S:.0f} s: "
                                 f"raise speed")
            sent_at = time.monotonic()
            if not self._send("set_position", lambda: arm.set_position(
                    **goal, speed=v_mm, mvacc=TOOL_ACCELERATION_MM_S2, is_radian=True, wait=False), stops):
                return False

            def there(arm: Any) -> bool:
                now = checked("get_position", arm.get_position(is_radian=True))
                near = math.dist((goal["x"], goal["y"], goal["z"]), [float(c) for c in now[:3]]) <= TOOL_TOLERANCE_MM
                return near and rotation_between(rpy, [float(c) for c in now[3:6]]) <= TOOL_TOLERANCE_RAD

            return self._wait(stops, sent_at, sent_at + min(1.5 * estimate + 10.0, LONGEST_WAIT_S), there)
        finally:
            lock.release()

    def _no_gripper(self) -> bool:
        if not self._gripper_warned:
            self._gripper_warned = True
            logger.warning("%s: no gripper is set (the gripper setting is \"none\"): gripper calls do nothing and "
                           "return False", self.MODEL.model)
        return False

    def gripper_open(self, width: float | None = None) -> bool:
        """The Lite 6 gripper only opens fully. False with no gripper set."""
        if width is not None:
            stroke = G2_OPEN_MM / 1000.0 if self.gripper == "g2" else XARM_GRIPPER_STROKE_M
            width = float(width)
            if not math.isfinite(width) or not 0.0 <= width <= stroke:
                raise ValueError(f"width must be 0 to {stroke} m, not {width!r}")
        if self.gripper == "none":
            return self._no_gripper()
        if width is None or self.gripper == "lite6":
            fraction = 1.0
        else:
            fraction = width / (G2_OPEN_MM / 1000.0 if self.gripper == "g2" else XARM_GRIPPER_STROKE_M)
        return self._grip(fraction, closing=False)

    def gripper_close(self, force: float = 10.0) -> bool:
        """``force`` is not sent: none of these grippers takes newtons. False with no gripper set."""
        _positive("force", force, math.inf)
        if self.gripper == "none":
            return self._no_gripper()
        return self._grip(0.0, closing=True)

    def gripper_get_width(self) -> float:
        """0.0 with no gripper. The Lite 6 gripper reports nothing, so its width is the last command's."""
        if self.gripper == "none":
            return 0.0
        if self.gripper == "lite6":
            return self._lite6_width
        arm = self._live()
        if self.gripper == "g2":
            return max(0.0, min(1.0, float(self._read("get_gripper_g2_position", arm.get_gripper_g2_position()))
                                / G2_OPEN_MM))
        return max(0.0, min(1.0, float(self._read("get_gripper_position", arm.get_gripper_position()))
                            / XARM_GRIPPER_OPEN))

    def _grip(self, fraction: float, closing: bool) -> bool:
        if self._refused_by_latch("the gripper move"):
            return False
        lock = self._one_move()
        self._gripping = True
        try:
            stops = self._stops
            arm = self._live()
            if self.gripper == "lite6":
                call = arm.close_lite6_gripper if closing else arm.open_lite6_gripper
                if not self._send("the Lite 6 gripper", call, stops):
                    return False
                deadline = time.monotonic() + LITE6_GRIPPER_S
                while time.monotonic() < deadline:
                    if self._stopped_since(stops):
                        return False
                    time.sleep(POLL_S)
                self._lite6_width = 0.0 if closing else 1.0
                return True
            if self.gripper == "g2":
                goal = fraction * G2_OPEN_MM
                sent = self._send("set_gripper_g2_position", lambda: arm.set_gripper_g2_position(
                    goal, speed=G2_SPEED_MM_S, force=G2_FORCE, wait=False), stops)
                read, near = arm.get_gripper_g2_position, 1.0
            else:
                goal = round(fraction * XARM_GRIPPER_OPEN)
                sent = self._send("set_gripper_position", lambda: arm.set_gripper_position(
                    goal, wait=False, speed=XARM_GRIPPER_SPEED), stops)
                read, near = arm.get_gripper_position, 10.0
            if not sent:
                return False
            return self._wait_gripper(arm, stops, read, goal, near, closing)
        finally:
            # Under _count_lock, so a stop reads the marks as they were when it came.
            with self._count_lock:
                self._gripping = self._squeezing = False
            lock.release()

    def _wait_gripper(self, arm: Any, stops: int, read: Callable[[], Any], goal: float, near: float,
                      closing: bool) -> bool:
        """Fingers not yet seen moving are never marked squeezing: they may not have started, and a stop must hold
        them."""
        deadline = time.monotonic() + GRIPPER_TIMEOUT_S
        last, still_since, moved = None, time.monotonic(), False
        while True:
            if self._stopped_since(stops):
                return False
            try:
                where = float(checked("reading the gripper", read()))
            except XArmError as exc:
                logger.error("%s: %s%s", self.MODEL.model, exc, self._halt_gripper(arm, stops))
                return False
            now = time.monotonic()
            if abs(where - goal) <= near:
                return True
            if last is None or abs(where - last) > near / 10:
                moved = moved or last is not None
                last, still_since = where, now
                self._squeezing = False
            elif closing:
                self._squeezing = moved and now - still_since >= GRIPPER_TOUCH_S
                if now - still_since >= GRIPPER_STILL_S:
                    return True
            if now > deadline:
                logger.error("%s: the gripper did not get there in %.0f s (at %.1f, asked %.1f)", self.MODEL.model,
                             GRIPPER_TIMEOUT_S, where, goal)
                return False
            time.sleep(POLL_S)

    def _halt_gripper(self, arm: Any, stops: int) -> str:
        """Hold fingers that can no longer be read, as a stop would, so they do not go on unwatched. Returns the
        words to add to the log line."""
        if self._stopped_since(stops):
            return ""
        if self._squeezing:
            return "; the gripper keeps its closing goal on what it holds"
        problem = self._stop_gripper(arm)
        return f"; {problem}" if problem else "; the gripper was held where it is"


class XArm5Adapter(UFactoryXArmAdapter):
    MODEL = MODELS["ufactory_xarm5"]
    CAPABILITIES = capabilities(MODEL)


class XArm6Adapter(UFactoryXArmAdapter):
    MODEL = MODELS["ufactory_xarm6"]
    CAPABILITIES = capabilities(MODEL)


class XArm7Adapter(UFactoryXArmAdapter):
    MODEL = MODELS["ufactory_xarm7"]
    CAPABILITIES = capabilities(MODEL)


class Lite6Adapter(UFactoryXArmAdapter):
    MODEL = MODELS["ufactory_lite6"]
    CAPABILITIES = capabilities(MODEL)


class UFactory850Adapter(UFactoryXArmAdapter):
    MODEL = MODELS["ufactory_850"]
    CAPABILITIES = capabilities(MODEL)


ADAPTERS: dict[str, type[UFactoryXArmAdapter]] = {
    cls.MODEL.slug: cls for cls in (XArm5Adapter, XArm6Adapter, XArm7Adapter, Lite6Adapter, UFactory850Adapter)
}

__all__ = [
    "ADAPTERS", "CODES", "MODELS", "Lite6Adapter", "UFactory850Adapter", "UFactoryXArmAdapter", "XArm5Adapter",
    "XArm6Adapter", "XArm7Adapter", "XArmError", "XArmModel", "capabilities", "checked", "pose_from_sdk",
    "pose_to_sdk", "quat_to_rpy", "rpy_to_quat",
]
