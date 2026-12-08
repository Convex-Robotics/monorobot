"""AgileX Piper, Piper H, Piper L and Piper X (six joints and a gripper) and NERO (seven joints) over CAN at 1 Mbit/s.

Preview: not yet run on a real robot. The engine speaks the arm's CAN protocol itself (``protocol.py``) through
python-can: ``socketcan`` on Linux (``sudo ip link set can0 up type can bitrate 1000000``), ``slcan`` on macOS.
"""

from __future__ import annotations

import logging
import math
import platform
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np

from monorobot.hal.adapters.agilex_piper import protocol as wire
from monorobot.hal.base import ArmRobot
from monorobot.hal.limits import LimitsError, capability_limits, tighter
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

BITRATE = 1_000_000
INTERFACES = ("socketcan", "slcan")
FEEDBACK_WAIT_S = 1.5
ANSWER_WAIT_S = 0.5
FIRMWARE_WAIT_S = 1.0
# The arm pushes its status about 200 times a second; no feedback for this long means the link is lost.
STALE_AFTER_S = 0.5
ENABLE_WAIT_S = 2.0
POLL_S = 0.005
JOINT_TOLERANCE_RAD = math.radians(1.0)
TOOL_TOLERANCE_M = 0.005
# A "reached" status right after a send may predate the controller taking the move: it counts once the arm was seen
# moving since the send, or after this long (a move to where the arm already is).
REACHED_SETTLE_S = 0.1
MAX_MOVE_S = 90.0
MAX_ESTIMATE_S = MAX_MOVE_S * 2.0 / 3.0
LIMIT_SLACK_RAD = math.radians(0.5)
TIP_SPEED_WINDOW_S = 0.1
TIP_SPEED_SLACK = 1.25
# Used when the arm reports no joint speed: the highest top speed piper_sdk 0.6.2 lets a joint be set to
# (MotorAngleLimitMaxSpdSet: 0 to 3000 in 0.001 rad/s).
FALLBACK_JOINT_SPEED_RAD_S = 3.0
GRIPPER_FORCE_N = (0.0, 3.0)        # the maker's gripper documents: force 0.0 to 3.0 N
GRIPPER_STROKES_M = (0.07, 0.1)     # the gripper's maximum stroke settings in the maker's documents
GRIPPER_TOLERANCE_M = 0.001
GRIPPER_SETTLE_S = 0.3
GRIPPER_WAIT_S = 3.0


@dataclass(frozen=True)
class AgxModel:
    slug: str
    model: str
    line: str
    limits_rad: tuple[tuple[float, float], ...]
    has_gripper: bool
    max_reach_m: float
    enable_motors: int                                # 0x471 byte 0 for every motor (NERO's is unconfirmed)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(f"joint{i + 1}" for i in range(len(self.limits_rad)))


def _sym(value: float) -> tuple[float, float]:
    return (-value, value)


# Piper: the maker's URDF (piper_ros 017ffefa64511bc6325bd77ddc4e16065c152051, urdf/piper_description.urdf) and
# piper_sdk 0.6.2's presets (piper_param/piper_param_manager.py); the tighter of the two is kept per joint.
PIPER_URDF_RAD = (_sym(2.618), (0.0, 3.14), (-2.967, 0.0), _sym(1.745), _sym(1.22), _sym(2.0944))
PIPER_SDK_PRESET_RAD = (_sym(2.6179), (0.0, 3.14), (-2.967, 0.0), _sym(1.745), _sym(1.22), _sym(2.09439))
# pyAgxArm 1.0.0's presets for the four Piper models (degrees: +-150, 0..180, -170..0, J4, J5, +-170):
# pyAgxArm/api/constants.py:43-74 (radians), commit d90e234ba8e408cfa964b38aa9120b3131fc9f85.
_J123 = (_sym(2.617994), (0.0, 3.141593), (-2.967060, 0.0))
PYAGXARM_PRESET_RAD: dict[str, tuple[tuple[float, float], ...]] = {
    "agilex_piper": (*_J123, _sym(1.745330), _sym(1.221730), _sym(2.967060)),
    "agilex_piper_h": (*_J123, _sym(2.356195), _sym(1.562070), _sym(2.967060)),
    "agilex_piper_l": (*_J123, _sym(2.216569), _sym(1.562070), _sym(2.967060)),
    "agilex_piper_x": (*_J123, _sym(1.553344), _sym(1.553344), _sym(2.967060)),
}
# NERO: the documents' numbers (docs/nero/nero_api.md:196-202), with joint 6's upper bound from the presets
# (constants.py:34-42; 50 degrees, under the documents' 55), commit d90e234ba8e408cfa964b38aa9120b3131fc9f85.
NERO_DOCS_RAD = (_sym(2.705261), _sym(1.745330), _sym(2.757621), (-1.012291, 2.146755), _sym(2.757621),
                 (-0.733039, 0.959932), _sym(1.570797))
NERO_PRESET_RAD = (_sym(2.705261), _sym(1.745330), _sym(2.757621), (-1.012291, 2.146755), _sym(2.757621),
                   (-0.733039, 0.872665), _sym(1.570797))

PIPER_LIMITS_RAD = tighter(tighter(PIPER_URDF_RAD, PIPER_SDK_PRESET_RAD), PYAGXARM_PRESET_RAD["agilex_piper"])
NERO_LIMITS_RAD = tighter(NERO_DOCS_RAD, NERO_PRESET_RAD)

# Reach: the Piper models' published reach. NERO's is not published, so it keeps the safety check's default 1 m.
MODELS: dict[str, AgxModel] = {m.slug: m for m in (
    AgxModel("agilex_piper", "Piper", wire.PIPER, PIPER_LIMITS_RAD, True, 0.626, 7),
    AgxModel("agilex_piper_h", "Piper H", wire.PIPER, PYAGXARM_PRESET_RAD["agilex_piper_h"], True, 0.636, 7),
    AgxModel("agilex_piper_l", "Piper L", wire.PIPER, PYAGXARM_PRESET_RAD["agilex_piper_l"], True, 0.75, 7),
    AgxModel("agilex_piper_x", "Piper X", wire.PIPER, PYAGXARM_PRESET_RAD["agilex_piper_x"], True, 0.669, 7),
    AgxModel("agilex_nero", "NERO", wire.NERO, NERO_LIMITS_RAD, False, 1.0, 0xFF),
)}


def capabilities(model: AgxModel, limits: tuple[tuple[float, float], ...] | None = None) -> dict[str, Any]:
    caps: dict[str, Any] = {
        "kind": "arm", "dof": len(model.limits_rad), "has_gripper": model.has_gripper, "position_feedback": True,
        "max_reach_m": model.max_reach_m,
        "min_z_m": 0.0,
        **capability_limits(model.limits_rad if limits is None else limits),
        "extras": {"line": model.line, "bus": "CAN 1 Mbit/s"},
    }
    if model.has_gripper:
        caps["max_gripper_force_n"] = GRIPPER_FORCE_N[1]
    return caps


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


def default_interface() -> str:
    return "slcan" if platform.system() == "Darwin" else "socketcan"


class _Feedback:
    """What the arm last said, kept by the reader thread. Times are ``time.monotonic()``."""

    def __init__(self, joints: int) -> None:
        self.lock = threading.Lock()
        self.joint_count = joints
        self.joints: list[float | None] = [None] * joints
        self.joints_at: list[float] = [0.0] * joints
        self.pose: list[int | None] = [None] * 6
        self.pose_at = 0.0
        self.status: wire.Status | None = None
        self.status_at = 0.0
        self.gripper: tuple[float, float] | None = None
        self.gripper_at = 0.0
        self.enabled: list[bool | None] = [None] * joints
        self.limits: dict[int, tuple[wire.JointLimit, float]] = {}
        self.tool_speed: tuple[float, float] | None = None
        self.firmware = bytearray()
        self.last_at = 0.0

    def take(self, frame_id: int, data: bytes, now: float) -> None:
        with self.lock:
            self.last_at = now
            if frame_id == wire.STATUS:
                self.status, self.status_at = wire.decode_status(data), now
            elif frame_id in wire.JOINT_FEEDBACK:
                first = 2 * wire.JOINT_FEEDBACK.index(frame_id)
                for i, value in enumerate(wire.pair(data)):
                    self.joints[first + i] = wire.from_millidegrees(value)
                    self.joints_at[first + i] = now
            elif frame_id == wire.JOINT7_FEEDBACK and self.joint_count == 7:
                self.joints[6] = wire.from_millidegrees(wire.pair(data)[0])
                self.joints_at[6] = now
            elif frame_id in wire.POSE_FEEDBACK:
                first = 2 * wire.POSE_FEEDBACK.index(frame_id)
                self.pose[first], self.pose[first + 1] = wire.pair(data)
                self.pose_at = now
            elif frame_id == wire.GRIPPER_FEEDBACK:
                self.gripper, self.gripper_at = wire.decode_gripper(data), now
            elif wire.DRIVER_FEEDBACK_FIRST <= frame_id < wire.DRIVER_FEEDBACK_FIRST + self.joint_count:
                self.enabled[frame_id - wire.DRIVER_FEEDBACK_FIRST] = wire.driver_enabled(data)
            elif frame_id == wire.LIMIT_ANSWER:
                answer = wire.decode_limit(data)
                self.limits[answer.joint] = (answer, now)
            elif frame_id == wire.TOOL_SPEED_ANSWER:
                self.tool_speed = (wire.decode_tool_speed(data), now)
            elif frame_id == wire.FIRMWARE:
                self.firmware += bytes(data)

    def joints_known(self) -> bool:
        with self.lock:
            return all(v is not None for v in self.joints) and self.status is not None


class AgxArmAdapter(ArmRobot):
    """One AgileX arm. Use the subclass of the model (``PiperAdapter``, ``NeroAdapter``, ...).

    The arm does not say which Piper it is: pick the type of the arm you have.
    """

    MODEL: ClassVar[AgxModel]
    CAPABILITIES: ClassVar[dict[str, Any]]
    TELEMETRY_HZ = 50.0
    RPC_TIMEOUT_S = MAX_MOVE_S + 30.0
    # Disconnect may move home first, then sends one stop and closes the bus; the slcan close waits on the serial port.
    DISCONNECT_TIMEOUT_S = MAX_MOVE_S + ENABLE_WAIT_S + 8.0
    # After emergency_stop() disconnect never moves home. Bounds the driver's exit (subprocess_entry.exit_deadline_s).
    STOPPED_DISCONNECT_TIMEOUT_S = 5.0

    def __init__(
        self,
        channel: str,
        interface: Literal["socketcan", "slcan"] | None = None,
        bitrate: int = BITRATE,
        max_speed: float = 0.5,
        max_tool_speed_m_s: float = 0.2,
        home_joints: list[float] | None = None,
        gripper_stroke_m: float = 0.07,
        firmware: str | None = None,
        fresh_start: bool = False,
    ) -> None:
        """``channel``: ``can0`` on Linux, the USB-CAN module's serial device on macOS; never guessed.
        ``interface``: None picks ``slcan`` on macOS and ``socketcan`` elsewhere. ``home_joints``: radians, all zeros
        (the folded rest pose) by default. ``firmware``: used only when the arm does not say its version
        (``S-V1.8-8`` on a Piper, ``1.12`` on a NERO). ``fresh_start``: Piper firmware below S-V1.8-5 leaves its fast
        follower mode only through a reset, and its status does not show that mode; True says the arm was switched
        off and on since, so it may move without a ``reset_after_stop()``."""
        super().__init__()
        model = self.MODEL
        if not isinstance(channel, str) or not channel.strip():
            raise ValueError(f"{type(self).__name__} needs the CAN channel (channel): can0 on Linux, the USB-CAN "
                             f"module's serial device on macOS; none is ever guessed")
        self.channel = channel.strip()
        if interface is None:
            interface = default_interface()  # type: ignore[assignment]
        if interface not in INTERFACES:
            raise ValueError(f"interface must be one of {', '.join(INTERFACES)}, not {interface!r}")
        self.interface: str = str(interface)
        if not isinstance(bitrate, int) or isinstance(bitrate, bool) or bitrate <= 0:
            raise ValueError(f"bitrate must be a whole number of bits a second, not {bitrate!r}")
        self.bitrate = bitrate
        self.max_speed = _positive("max_speed", max_speed, 1.0)
        self.max_tool_speed_m_s = _positive("max_tool_speed_m_s", max_tool_speed_m_s, 1.0)
        if isinstance(gripper_stroke_m, bool) or gripper_stroke_m not in GRIPPER_STROKES_M:
            raise ValueError(f"gripper_stroke_m must be one of {GRIPPER_STROKES_M}, not {gripper_stroke_m!r}")
        self.gripper_stroke_m = float(gripper_stroke_m)
        if firmware is not None:
            if not isinstance(firmware, str):
                raise ValueError(f"firmware must be a version string, not {firmware!r}")
            wire.profile_for(model.line, firmware)
        self.firmware = firmware
        if not isinstance(fresh_start, bool):
            raise ValueError(f"fresh_start must be true or false, not {fresh_start!r}")
        self.fresh_start = fresh_start
        self._limits: tuple[tuple[float, float], ...] = model.limits_rad
        home = [0.0] * len(model.limits_rad) if home_joints is None else home_joints
        self._home = self._joint_target(home, "home_joints")

        self._can: Any = None
        self._bus: Any = None
        self._feedback = _Feedback(len(model.limits_rad))
        self._reader: threading.Thread | None = None
        self._halt = threading.Event()
        self._connected = False
        self._lost: str | None = None
        self._profile: wire.Profile | None = None
        self._reported: dict[int, wire.JointLimit] = {}
        self._tool_speed: float | None = None
        # Bumped by every stop under _send_lock; a move that sees it change ends with False.
        self._stops = 0
        # Set by a stop from the user and never cleared: no motion is sent from then on.
        self._latched = False
        # Set by a stop this driver sent; cleared by reset_after_stop(). The arm takes no move in between.
        self._stopped = False
        # Set by a reset_after_stop() the arm took: an old Piper is then known to be out of its follower mode.
        self._was_reset = False
        self._send_lock = threading.Lock()
        self._move_lock = threading.Lock()
        self._gripper_warned = False

    def _joint_target(self, joints: Any, what: str = "joints") -> tuple[float, ...]:
        names = self.MODEL.joint_names
        target = _finite(joints, len(names), what)
        for i, (value, (lo, hi)) in enumerate(zip(target, self._limits, strict=True)):
            if not lo <= value <= hi:
                raise ValueError(f"{what}: joint {i} ({names[i]}) at {value:.4f} rad is outside {lo:.4f}..{hi:.4f}")
        return target

    def _send(self, frame: tuple[int, bytes]) -> None:
        """The caller holds ``_send_lock``."""
        frame_id, data = frame
        self._bus.send(self._can.Message(arbitration_id=frame_id, data=bytes(data), is_extended_id=False))

    def _read(self) -> None:
        bus, feedback = self._bus, self._feedback
        while not self._halt.is_set():
            try:
                message = bus.recv(timeout=0.02)
            except Exception as exc:  # noqa: BLE001 - python-can's errors differ by interface
                if not self._halt.is_set():
                    self._on_link_lost(f"reading the CAN bus failed: {exc}")
                return
            if message is None or getattr(message, "is_extended_id", False):
                continue
            try:
                feedback.take(int(message.arbitration_id), bytes(message.data), time.monotonic())
            except Exception:  # noqa: BLE001 - one malformed frame must not end the reader
                logger.debug("a frame from the arm could not be read", exc_info=True)

    def _ask(self, frame: tuple[int, bytes], answered: Callable[[float], bool], wait_s: float) -> bool:
        sent_at = time.monotonic()
        with self._send_lock:
            self._send(frame)
        deadline = sent_at + wait_s
        while time.monotonic() < deadline:
            if answered(sent_at):
                return True
            time.sleep(POLL_S)
        return answered(sent_at)

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        model = self.MODEL
        if self._latched:
            logger.error("%s was stopped by the user: this driver does not start it again (start a new one)",
                         model.model)
            return False
        self._close_all()
        try:
            import can
        except ImportError:
            from monorobot.install_hints import missing

            logger.error("%s needs %s", model.model, missing(
                "agilex_piper", why="python-can", checkout="python-can: install the agilex_piper extra"))
            return False
        self._can = can
        try:
            report = self._open(can)
        except Exception as exc:  # noqa: BLE001 - python-can, the OS and the arm each fail in their own way
            self._close_all()
            logger.error("%s on %s %s: %s", model.model, self.interface, self.channel, exc)
            return False
        logger.info("%s on %s %s connected: %s", model.model, self.interface, self.channel, report)
        return True

    def _open(self, can: Any) -> str:
        model = self.MODEL
        self._feedback = _Feedback(len(model.limits_rad))
        self._bus = can.Bus(interface=self.interface, channel=self.channel, bitrate=self.bitrate)
        self._halt.clear()
        self._lost = None
        # The arm's own status says whether it is still in an emergency stop.
        self._stopped = False
        self._was_reset = False
        self._reader = threading.Thread(target=self._read, daemon=True, name="agx-can-reader")
        self._reader.start()
        deadline = time.monotonic() + FEEDBACK_WAIT_S
        while not self._feedback.joints_known():
            if time.monotonic() > deadline:
                hint = (" A NERO on firmware 1.11 or older sends nothing until CAN push is switched on in its web "
                        "page." if model.line == wire.NERO else "")
                raise RuntimeError(
                    "the arm sent no joint or status feedback. Is it on, on this channel, at 1 Mbit/s, with CAN high "
                    f"and low the right way round?{hint}")
            time.sleep(POLL_S)
        self._profile = self._read_firmware()
        profile = self._profile
        if wire.is_newer_than_known(profile):
            logger.warning("%s firmware %s is newer than the profiles this driver knows; it uses %s",
                           model.model, profile.version, profile.name)
        self._read_limits()
        self._read_tool_speed()
        status = self._feedback.status
        assert status is not None
        if status.arm_status == wire.STOPPED_BY_EMERGENCY:
            logger.warning("%s is in its emergency stop: it takes no move until reset_after_stop(), which lets it go "
                           "limp. Call it only with the arm resting on something or held.", model.model)
        if status.control_mode in (0x02, 0x06):
            logger.warning("%s is in %s mode: it takes no move from this driver until it leaves it", model.model,
                           wire.CONTROL_MODES[status.control_mode])
        self._connected = True
        reported = ", ".join(
            f"J{j} {math.degrees(limit.lo):.1f}..{math.degrees(limit.hi):.1f} deg"
            for j, limit in sorted(self._reported.items())) or "none"
        return (f"firmware {profile.version} (profile {profile.name}), status "
                f"{wire.ARM_STATES.get(status.arm_status, status.arm_status)}, control "
                f"{wire.CONTROL_MODES.get(status.control_mode, status.control_mode)}, limits reported: {reported}")

    def _read_firmware(self) -> wire.Profile:
        model, feedback = self.MODEL, self._feedback

        def answered(_sent_at: float) -> bool:
            with feedback.lock:
                buffer = bytes(feedback.firmware)
            return wire.firmware_text(buffer, model.line) is not None or (
                model.line == wire.NERO and wire.says_piper(buffer))

        with feedback.lock:
            feedback.firmware.clear()
        self._ask(wire.firmware_query_frame(), answered, FIRMWARE_WAIT_S)
        with feedback.lock:
            buffer = bytes(feedback.firmware)
        if model.line == wire.NERO and wire.says_piper(buffer):
            raise RuntimeError("this arm runs Piper firmware, not NERO's. Pick the Piper type of the arm you have.")
        version = wire.firmware_text(buffer, model.line)
        if version is None and model.line == wire.PIPER and buffer:
            raise RuntimeError("this arm's firmware is not a Piper's (no S-V version); is it a NERO? Pick the type "
                               "of the arm you have.")
        if version is None:
            if self.firmware is None:
                raise RuntimeError("the arm did not say its firmware version. Give it as the firmware setting (as "
                                   "the arm's web page or the maker's tool shows it), then connect again.")
            logger.warning("%s did not say its firmware version: using the firmware setting, %s",
                           model.model, self.firmware)
            version = self.firmware
        return wire.profile_for(model.line, version)

    def _read_limits(self) -> None:
        model, feedback = self.MODEL, self._feedback
        self._reported = {}
        for joint in range(1, len(model.limits_rad) + 1):

            def answered(sent_at: float, joint: int = joint) -> bool:
                with feedback.lock:
                    found = feedback.limits.get(joint)
                return found is not None and found[1] > sent_at

            if self._ask(wire.limit_query_frame(joint), answered, ANSWER_WAIT_S):
                with feedback.lock:
                    self._reported[joint] = feedback.limits[joint][0]
            else:
                logger.warning("%s: joint %d did not report its limits; the declared ones stand", model.model, joint)
        limits = list(model.limits_rad)
        for joint, answer in self._reported.items():
            try:
                (limits[joint - 1],) = tighter([limits[joint - 1]], [(answer.lo, answer.hi)])
            except LimitsError:
                logger.warning("%s: joint %d reports %.1f..%.1f degrees, which misses the declared range; the declared "
                               "one stands", model.model, joint, math.degrees(answer.lo), math.degrees(answer.hi))
        self._limits = tuple(limits)
        self.CAPABILITIES = capabilities(model, self._limits)  # type: ignore[misc]
        if any(not lo <= h <= hi for h, (lo, hi) in zip(self._home, self._limits, strict=True)):
            logger.warning("%s: the home pose is outside the limits the arm reports; move_to_home() is refused",
                           model.model)

    def _read_tool_speed(self) -> None:
        feedback = self._feedback

        def answered(sent_at: float) -> bool:
            with feedback.lock:
                found = feedback.tool_speed
            return found is not None and found[1] > sent_at

        self._tool_speed = None
        if self._ask(wire.tool_speed_query_frame(), answered, ANSWER_WAIT_S):
            with feedback.lock:
                assert feedback.tool_speed is not None
                speed = feedback.tool_speed[0]
            self._tool_speed = speed if speed > 0 else None
        if self._tool_speed is None:
            logger.warning("%s did not report its top tool speed; move_to_pose() is refused", self.MODEL.model)

    def _on_link_lost(self, why: str) -> None:
        if not self._connected or self._halt.is_set() or self._lost is not None:
            return
        self._lost = why
        logger.error("%s: %s. Sending the damped stop.", self.MODEL.model, why)
        problem = self._stop()
        if problem:
            logger.error("%s: %s", self.MODEL.model, problem)

    def _close_all(self) -> None:
        self._halt.set()
        reader, self._reader = self._reader, None
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=1.0)
        bus, self._bus = self._bus, None
        if bus is not None:
            try:
                bus.shutdown()
            except Exception:  # noqa: BLE001 - closing what is left; nothing else to do
                logger.debug("closing the CAN bus failed", exc_info=True)
        self._connected = False

    def _do_disconnect(self) -> None:
        """Move home, then send the damped stop and close; Ctrl+C during the move home still stops and closes."""
        try:
            if self._connected and self._bus is not None and not self._stopped and self._any_enabled():
                try:
                    self._home_before_the_stop()
                finally:
                    self.emergency_stop()
        finally:
            self._close_all()

    def _home_before_the_stop(self) -> None:
        """Never raises: the damped stop that follows must go out."""
        model = self.MODEL.model
        if self._latched or self._stopped:
            logger.info("%s: not moved home: it was stopped", model)
            return
        try:
            all_on = self.is_motors_enabled()
        except RuntimeError as exc:
            logger.warning("%s: not moved home (%s); sending the damped stop where it is", model, exc)
            return
        if not all_on:
            logger.warning("%s: not moved home: not every motor is on; sending the damped stop where it is", model)
            return
        try:
            reached = self.move_to_home()
        except Exception as exc:  # noqa: BLE001 - the stop below must go out whatever the move raised
            logger.warning("%s: the move home was refused (%s); sending the damped stop where it is", model, exc)
            return
        if reached:
            logger.info("%s: at its home pose; sending the damped stop", model)
        else:
            logger.warning("%s: the move home did not get there; sending the damped stop where it is", model)

    def is_connected(self) -> bool:
        if not self._connected or self._lost is not None or self._bus is None:
            return False
        with self._feedback.lock:
            last = self._feedback.last_at
        return time.monotonic() - last <= STALE_AFTER_S

    def _stop(self) -> str | None:
        """Count a stop and send the damped stop; returns a problem to log, or None."""
        with self._send_lock:
            self._stops += 1
            if self._bus is None:
                return None
            self._stopped = True
            try:
                self._send(wire.stop_frame())
                return None
            except Exception as exc:  # noqa: BLE001 - python-can's errors differ by interface
                return f"the stop could not be sent ({exc}); use the arm's power switch"

    def emergency_stop(self) -> None:
        """The maker's electronic emergency stop: the arm lowers itself slowly with damping onto whatever is under it,
        then takes no move until ``reset_after_stop()`` or a power cycle."""
        problem = self._stop()
        if problem:
            logger.error("%s: %s", self.MODEL.model, problem)
        elif self._connected:
            logger.warning("%s: stopped; it settles under damping", self.MODEL.model)

    def _stop_and_latch(self) -> None:
        """Once latched no motion is sent and connect is refused; nothing unlatches."""
        self._latched = True
        self.emergency_stop()

    def reset_after_stop(self) -> bool:
        """Take the arm out of its emergency stop. The arm goes limp at once and falls, so call this only once it rests
        on something or is held; the driver never sends the reset or a motor disable on its own. Refused (False,
        nothing sent) unless the arm is in its emergency stop."""
        if self._refused_by_latch("reset_after_stop"):
            return False
        self._state_ready()
        lock = self._one_move()
        try:
            status = self._feedback.status
            if not self._stopped and (status is None or status.arm_status != wire.STOPPED_BY_EMERGENCY):
                logger.warning("%s: reset not sent: the arm is not in its emergency stop, and the reset would drop it",
                               self.MODEL.model)
                return False
            stops = self._stops
            with self._send_lock:
                if self._latched or self._stops != stops or self._bus is None:
                    return False
                sent_at = time.monotonic()
                self._send(wire.reset_frame())
                self._stopped = False
            deadline = sent_at + ENABLE_WAIT_S
            while time.monotonic() < deadline:
                with self._feedback.lock:
                    status, status_at = self._feedback.status, self._feedback.status_at
                if status is not None and status_at > sent_at and status.arm_status == wire.NORMAL:
                    self._was_reset = True
                    return True
                time.sleep(POLL_S)
            logger.error("%s: the arm is still not normal after the reset", self.MODEL.model)
            return False
        finally:
            lock.release()

    def _state_ready(self) -> None:
        if not self.is_connected():
            why = f" ({self._lost})" if self._lost else ""
            raise RuntimeError(f"{self.MODEL.model} is not connected{why}; call connect() first")

    def get_joint_positions(self) -> list[float]:
        self._state_ready()
        with self._feedback.lock:
            return [float(v) for v in self._feedback.joints if v is not None]

    def _pose(self) -> tuple[list[float], list[float]] | None:
        with self._feedback.lock:
            pose = list(self._feedback.pose)
        if any(v is None for v in pose):
            return None
        x, y, z = (wire.from_micrometres(int(v)) for v in pose[:3])  # type: ignore[arg-type]
        roll, pitch, yaw = (wire.from_millidegrees(int(v)) for v in pose[3:])  # type: ignore[arg-type]
        return [x, y, z], list(wire.rpy_to_quat(roll, pitch, yaw))

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The flange's position (metres) and quaternion (qx, qy, qz, qw) in the base frame, as the arm reports it."""
        self._state_ready()
        self._refuse_uncorrected_poses()
        pose = self._pose()
        if pose is None:
            raise RuntimeError(f"{self.MODEL.model} has not reported its pose yet")
        return np.array(pose[0], dtype=float), np.array(pose[1], dtype=float)

    def get_firmware_version(self) -> str:
        """``S-V1.8-8`` on a Piper, ``1.12`` on a NERO; the firmware setting when the arm did not say."""
        self._state_ready()
        assert self._profile is not None
        return self._profile.version

    def get_firmware_profile(self) -> str:
        self._state_ready()
        assert self._profile is not None
        return self._profile.name

    def get_arm_status(self) -> str:
        self._state_ready()
        status = self._feedback.status
        assert status is not None
        return wire.ARM_STATES.get(status.arm_status, f"unknown 0x{status.arm_status:02x}")

    def get_control_mode(self) -> str:
        self._state_ready()
        status = self._feedback.status
        assert status is not None
        return wire.CONTROL_MODES.get(status.control_mode, f"unknown 0x{status.control_mode:02x}")

    def get_reported_limits(self) -> list[list[float]]:
        """``[lo, hi]`` radians per joint as the arm reported them at connect; ``[]`` for a joint that did not say."""
        self._state_ready()
        count = len(self.MODEL.limits_rad)
        return [[self._reported[j].lo, self._reported[j].hi] if j in self._reported else []
                for j in range(1, count + 1)]

    def get_joint_limits(self) -> list[list[float]]:
        """The declared limits narrowed to the arm's; every move is checked against them."""
        return [[lo, hi] for lo, hi in self._limits]

    def is_motors_enabled(self) -> bool:
        self._state_ready()
        with self._feedback.lock:
            return all(v is True for v in self._feedback.enabled)

    def _any_enabled(self) -> bool:
        with self._feedback.lock:
            return any(v is True for v in self._feedback.enabled)

    def get_telemetry(self) -> TelemetryFrame:
        self._state_ready()
        joints = self.get_joint_positions()
        pose = self._pose()
        flat = [*pose[0], *pose[1]] if pose is not None and not self._poses_uncorrected() else \
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        status = self._feedback.status
        moving = status is not None and status.motion_status != wire.REACHED and self._any_enabled()
        closed = 1.0 - self.gripper_get_width() if self.MODEL.has_gripper else 0.0
        return TelemetryFrame(ts=time.time(), robot=self.MODEL.slug, joints=joints, pose=flat, gripper=closed,
                              is_moving=bool(moving))

    def _poses_uncorrected(self) -> bool:
        return self._profile is not None and self._profile.poses_need_correction

    def _refuse_uncorrected_poses(self) -> None:
        if self._poses_uncorrected():
            assert self._profile is not None
            raise RuntimeError(f"{self.MODEL.model} firmware {self._profile.version} sends and takes poses in a form "
                               f"this driver does not correct. Update the arm's firmware to 1.11 or later.")

    def _refused_by_latch(self, what: str) -> bool:
        if self._latched:
            logger.warning("%s: %s not sent: the arm was stopped by the user", self.MODEL.model, what)
            return True
        return False

    def _one_move(self) -> threading.Lock:
        if not self._move_lock.acquire(blocking=False):
            raise RuntimeError(f"{self.MODEL.model} is already moving: one move at a time")
        return self._move_lock

    def _ready_to_move(self) -> wire.Status:
        self._state_ready()
        model = self.MODEL
        status = self._feedback.status
        assert status is not None and self._profile is not None
        if self._stopped or status.arm_status == wire.STOPPED_BY_EMERGENCY:
            raise RuntimeError(f"{model.model} is in its emergency stop. Once it rests on something or is held, call "
                               f"reset_after_stop() (it goes limp), then move it again.")
        if status.arm_status != wire.NORMAL:
            raise RuntimeError(f"{model.model} reports {wire.ARM_STATES.get(status.arm_status, status.arm_status)}: "
                               f"clear it first")
        if status.control_mode in (0x02, 0x06):
            raise RuntimeError(f"{model.model} is in {wire.CONTROL_MODES[status.control_mode]} mode and takes no move "
                               f"from this driver")
        if self._profile.reset_to_leave_mit:
            if status.mode_feedback == self._profile.mit_mode_code:
                raise RuntimeError(f"{model.model} is in the MIT pass-through mode, which firmware below S-V1.8-5 "
                                   f"leaves only through a reset (the arm goes limp). Power it off and on, then "
                                   f"connect again with the fresh_start setting.")
            if not (self.fresh_start or self._was_reset):
                raise RuntimeError(f"{model.model} firmware {self._profile.version} leaves its fast follower mode only "
                                   f"through a reset, and its status does not show that mode. Switch the arm off and "
                                   f"on, then connect with the fresh_start setting (or update its firmware to "
                                   f"S-V1.8-5 or later).")
        return status

    def _send_motion(self, frames: list[tuple[int, bytes]], stops: int) -> bool:
        problem = None
        with self._send_lock:
            if self._latched or self._stopped or self._stops != stops or self._bus is None:
                return False
            try:
                for frame in frames:
                    self._send(frame)
                return True
            except Exception as exc:  # noqa: BLE001 - python-can's errors differ by interface
                problem = str(exc)
        logger.error("%s: the command was not sent: %s", self.MODEL.model, problem)
        return False

    def _enable(self, stops: int) -> bool:
        """The arm stiffens where it is."""
        if self.is_motors_enabled():
            return True
        if not self._send_motion([wire.enable_frame(self.MODEL.enable_motors)], stops):
            return False
        deadline = time.monotonic() + ENABLE_WAIT_S
        while time.monotonic() < deadline:
            if self._latched or self._stops != stops:
                return False
            if self.is_motors_enabled():
                return True
            time.sleep(POLL_S)
        logger.error("%s: the motors did not say they were enabled within %.0f s", self.MODEL.model, ENABLE_WAIT_S)
        return False

    def _top_joint_speed(self) -> float:
        speeds = [limit.top_speed for limit in self._reported.values() if limit.top_speed > 0]
        return min(speeds) if speeds else FALLBACK_JOINT_SPEED_RAD_S

    def joint_percent(self, speed: float) -> int:
        """Rounded down, so never faster than asked."""
        speed = _positive("speed", speed, 1.0)
        percent = min(100, math.floor(min(speed, self.max_speed) * 100 + 1e-9))
        if percent < 1:
            raise ValueError(f"speed {speed} is under the controller's slowest, 1 % (0.01)")
        return percent

    def _outside_limits(self, start: list[float]) -> str | None:
        """A joint further past its limit than ``LIMIT_SLACK_RAD`` and than at ``start``; an arm that starts past one
        may move back in."""
        now = self.get_joint_positions()
        names = self.MODEL.joint_names
        for i, ((lo, hi), was, value) in enumerate(zip(self._limits, start, now, strict=True)):
            past = max(lo - value, value - hi)
            if past > LIMIT_SLACK_RAD and past > max(lo - was, was - hi, 0.0):
                return (f"joint {i} ({names[i]}) reads {math.degrees(value):.1f} degrees, past its limits "
                        f"{math.degrees(lo):.1f}..{math.degrees(hi):.1f}")
        return None

    def _deadline(self, sent_at: float, estimate: float) -> float:
        return sent_at + min(3.0 * estimate + 10.0, MAX_MOVE_S)

    def _refuse_long(self, estimate: float, hint: str) -> None:
        if estimate > MAX_ESTIMATE_S:
            raise ValueError(f"this move would take about {estimate:.0f} s, more than {MAX_ESTIMATE_S:.0f} s: {hint}")

    def _wait(self, stops: int, sent_at: float, deadline: float, there: Callable[[], bool], start: list[float],
              watch: Callable[[], str | None] | None = None) -> bool:
        """A joint past its limits or a problem ``watch()`` names sends the damped stop, even when the arm says it
        arrived: the controller solves a pose move's joints itself."""
        model = self.MODEL
        started = False
        while True:
            if self._latched or self._stops != stops:
                return False
            if not self.is_connected():
                self._on_link_lost(f"the arm sent nothing for {STALE_AFTER_S} s")
                return False
            with self._feedback.lock:
                status, status_at = self._feedback.status, self._feedback.status_at
            fresh = status if status is not None and status_at > sent_at else None
            if fresh is not None and fresh.arm_status != wire.NORMAL:
                logger.error("%s: the move ended with %s", model.model,
                             wire.ARM_STATES.get(fresh.arm_status, fresh.arm_status))
                return False
            problem = self._outside_limits(start) or (watch() if watch is not None else None)
            if problem:
                logger.error("%s: %s; stopping the move", model.model, problem)
                self.emergency_stop()
                return False
            if fresh is not None and fresh.motion_status != wire.REACHED:
                started = True
            elif (fresh is not None and there()
                    and (started or time.monotonic() - sent_at >= REACHED_SETTLE_S)):
                return True
            if time.monotonic() > deadline:
                logger.error("%s: the move took too long; stopping it", model.model)
                self.emergency_stop()
                return False
            time.sleep(POLL_S)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """The controller's planned joint move (move J); ``speed`` (0..1, capped by ``max_speed``) sets its percent.
        Blocks until the arm is there (True) or a stop, an arm error, a lost link or the time limit ends it (False)."""
        target = self._joint_target(joints)
        percent = self.joint_percent(speed)
        if self._refused_by_latch("move_joints"):
            return False
        lock = self._one_move()
        try:
            self._ready_to_move()
            stops = self._stops
            start = self.get_joint_positions()
            travel = max(abs(a - b) for a, b in zip(target, start, strict=True))
            estimate = travel / (self._top_joint_speed() * percent / 100.0)
            self._refuse_long(estimate, "raise speed or move a shorter way")
            if not self._enable(stops):
                return False
            sent_at = time.monotonic()
            if not self._send_motion([wire.mode_frame(wire.MOVE_J, percent), *wire.joint_frames(target)], stops):
                return False

            def there() -> bool:
                now = self.get_joint_positions()
                return max(abs(a - b) for a, b in zip(target, now, strict=True)) <= JOINT_TOLERANCE_RAD

            return self._wait(stops, sent_at, self._deadline(sent_at, estimate), there, start)
        finally:
            lock.release()

    def move_to_home(self) -> bool:
        """``move_joints`` to ``home_joints`` at a tenth of the top speed; ``disconnect()`` runs it before its stop."""
        return self.move_joints(list(self._home), speed=0.1)

    def tool_percent(self, speed: float) -> int:
        """A percent of the top tool speed the arm reported, rounded down, so never faster than asked."""
        speed = min(_positive("speed", speed, math.inf), self.max_tool_speed_m_s)
        if self._tool_speed is None:
            raise RuntimeError(f"{self.MODEL.model} did not report its top tool speed at connect, so a tool speed "
                               f"cannot be turned into its speed percent")
        percent = min(100, math.floor(speed / self._tool_speed * 100 + 1e-9))
        if percent < 1:
            raise ValueError(f"speed {speed} m/s is under the controller's slowest, 1 % of its top tool speed "
                             f"({self._tool_speed / 100:.4f} m/s)")
        return percent

    def _tip_speed_watch(self) -> Callable[[], str | None]:
        """Move P interpolates the joints, so its speed percent does not bound the tool's path speed: this watch
        reads the tool's speed from the pose feedback and names a problem past ``max_tool_speed_m_s`` by the slack."""
        top = self.max_tool_speed_m_s * TIP_SPEED_SLACK
        last: list[tuple[float, list[float]]] = []

        def watch() -> str | None:
            with self._feedback.lock:
                at = self._feedback.pose_at
            pose = self._pose()
            if pose is None:
                return None
            if not last:
                last.append((at, pose[0]))
                return None
            then, where = last[0]
            if at - then < TIP_SPEED_WINDOW_S:
                return None
            last[0] = (at, pose[0])
            speed = math.dist(pose[0], where) / (at - then)
            if speed > top:
                return (f"the tool moved at {speed:.3f} m/s, past max_tool_speed_m_s "
                        f"({self.max_tool_speed_m_s} m/s)")
            return None

        return watch

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """The controller's planned pose move (move P) of the flange, in the base frame. ``speed``: the tool's speed in
        m/s, capped by ``max_tool_speed_m_s``. A pose the controller cannot reach, or one that takes a joint past its
        limits, ends the move with False."""
        xyz = _finite(position, 3, "position")
        quat = None if orientation is None else _finite(orientation, 4, "orientation")
        rpy = None if quat is None else wire.quat_to_rpy(*quat)
        _positive("speed", speed, math.inf)
        distance = math.sqrt(sum(c * c for c in xyz))
        if distance > self.MODEL.max_reach_m:
            raise ValueError(f"{xyz} is {distance:.3f} m from the base, past the {self.MODEL.model}'s reach of "
                             f"{self.MODEL.max_reach_m} m")
        if xyz[2] < 0.0:
            raise ValueError(f"z = {xyz[2]:.3f} m is below the plane the base stands on")
        if self._refused_by_latch("move_to_pose"):
            return False
        lock = self._one_move()
        try:
            self._ready_to_move()
            self._refuse_uncorrected_poses()
            percent = self.tool_percent(speed)
            stops = self._stops
            pose = self._pose()
            if pose is None:
                raise RuntimeError(f"{self.MODEL.model} has not reported its pose yet")
            if rpy is None:
                rpy = wire.quat_to_rpy(*pose[1])
            travel = math.dist(xyz, pose[0])
            assert self._tool_speed is not None
            estimate = travel / (self._tool_speed * percent / 100.0)
            self._refuse_long(estimate, "raise speed")
            start = self.get_joint_positions()
            if not self._enable(stops):
                return False
            sent_at = time.monotonic()
            if not self._send_motion([wire.mode_frame(wire.MOVE_P, percent), *wire.pose_frames(xyz, rpy)], stops):
                return False

            def there() -> bool:
                now = self._pose()
                return now is not None and math.dist(now[0], xyz) <= TOOL_TOLERANCE_M

            return self._wait(stops, sent_at, self._deadline(sent_at, estimate), there, start,
                              self._tip_speed_watch())
        finally:
            lock.release()

    def _no_gripper(self) -> bool:
        if not self._gripper_warned:
            self._gripper_warned = True
            logger.warning("%s: this driver drives no gripper on it; gripper calls do nothing and return False",
                           self.MODEL.model)
        return False

    def _grip(self, width: float, force: float) -> bool:
        if self._refused_by_latch("the gripper"):
            return False
        lock = self._one_move()
        try:
            self._ready_to_move()
            stops = self._stops
            if not self._enable(stops):
                return False
            sent_at = time.monotonic()
            if not self._send_motion([wire.gripper_frame(width, force)], stops):
                return False
            last, still_since = None, sent_at
            deadline = sent_at + GRIPPER_WAIT_S
            while time.monotonic() < deadline:
                if self._latched or self._stops != stops:
                    return False
                with self._feedback.lock:
                    found, found_at = self._feedback.gripper, self._feedback.gripper_at
                if found is not None and found_at > sent_at:
                    stroke = found[0]
                    if abs(stroke - width) <= GRIPPER_TOLERANCE_M:
                        return True
                    if last is None or abs(stroke - last) > GRIPPER_TOLERANCE_M / 4:
                        last, still_since = stroke, time.monotonic()
                    elif time.monotonic() - still_since >= GRIPPER_SETTLE_S:
                        return True          # held by what it closed on
                time.sleep(POLL_S)
            logger.error("%s: the gripper did not settle within %.0f s", self.MODEL.model, GRIPPER_WAIT_S)
            return False
        finally:
            lock.release()

    def gripper_open(self, width: float | None = None) -> bool:
        if not self.MODEL.has_gripper:
            return self._no_gripper()
        target = self.gripper_stroke_m if width is None else float(width)
        if not math.isfinite(target) or not 0.0 <= target <= self.gripper_stroke_m:
            raise ValueError(f"width must be 0 to {self.gripper_stroke_m} m, not {width!r}")
        return self._grip(target, 1.0)

    def gripper_close(self, force: float = 10.0) -> bool:
        """``force`` is capped at the gripper's 3 N."""
        if not self.MODEL.has_gripper:
            return self._no_gripper()
        if not math.isfinite(force) or force < 0:
            raise ValueError(f"force must be a number of newtons, 0 or more, not {force!r}")
        return self._grip(0.0, min(float(force), GRIPPER_FORCE_N[1]))

    def gripper_get_width(self) -> float:
        if not self.MODEL.has_gripper:
            return 0.0
        with self._feedback.lock:
            found = self._feedback.gripper
        if found is None:
            return 0.0
        return max(0.0, min(1.0, found[0] / self.gripper_stroke_m))


class PiperAdapter(AgxArmAdapter):
    """AgileX Piper. Preview: not yet run on a real robot."""

    MODEL = MODELS["agilex_piper"]
    CAPABILITIES = capabilities(MODEL)


class PiperHAdapter(AgxArmAdapter):
    """AgileX Piper H. Preview: not yet run on a real robot."""

    MODEL = MODELS["agilex_piper_h"]
    CAPABILITIES = capabilities(MODEL)


class PiperLAdapter(AgxArmAdapter):
    """AgileX Piper L. Preview: not yet run on a real robot."""

    MODEL = MODELS["agilex_piper_l"]
    CAPABILITIES = capabilities(MODEL)


class PiperXAdapter(AgxArmAdapter):
    """AgileX Piper X. Preview: not yet run on a real robot."""

    MODEL = MODELS["agilex_piper_x"]
    CAPABILITIES = capabilities(MODEL)


class NeroAdapter(AgxArmAdapter):
    """AgileX NERO, seven joints. Preview: not yet run on a real robot."""

    MODEL = MODELS["agilex_nero"]
    CAPABILITIES = capabilities(MODEL)


ADAPTERS: dict[str, type[AgxArmAdapter]] = {
    cls.MODEL.slug: cls for cls in (PiperAdapter, PiperHAdapter, PiperLAdapter, PiperXAdapter, NeroAdapter)
}

__all__ = [
    "ADAPTERS", "MODELS", "NERO_DOCS_RAD", "NERO_LIMITS_RAD", "NERO_PRESET_RAD", "PIPER_LIMITS_RAD",
    "PIPER_SDK_PRESET_RAD", "PIPER_URDF_RAD", "PYAGXARM_PRESET_RAD", "AgxArmAdapter", "AgxModel", "NeroAdapter",
    "PiperAdapter", "PiperHAdapter", "PiperLAdapter", "PiperXAdapter", "capabilities", "default_interface",
]
