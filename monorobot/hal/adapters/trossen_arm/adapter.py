"""The Trossen WidowX AI, follower and leader, over Ethernet to the maker's Arm Controller through trossen-arm 1.11.0.

Preview: not yet run on a real robot. The controller runs every motor loop. Radians for the six arm joints, metres
for the gripper, which is the controller's seventh joint (index 6).
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from monorobot.hal.base import ArmRobot, LeaderArm, TorqueMode, UnsupportedTorqueModeError
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.limits import capability_limits, tighter
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.rest_path import RestPathBlocked, plan_rest_path

logger = logging.getLogger(__name__)

DESCRIPTION = Path(__file__).parent / "description"
URDF = DESCRIPTION / "wxai_follower.urdf"
JOINT_NAMES = ("joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "joint_5")
ARM_JOINTS = len(JOINT_NAMES)
GRIPPER = ARM_JOINTS
# The maker's t_flange_tool frame, 0.156 m past the flange.
TIP_FRAME = "ee_gripper_link"
FLANGE_FRAME = "link_6"

# The maker pairs a trossen-arm release and a firmware by their major and minor versions.
FIRMWARE = (1, 11)
DRIVER_VERSION = "1.11.0"
FACTORY_HOST = "192.168.1.2"

# The maker's URDF (urdf/generated/wxai/wxai_follower.urdf of trossen_arm_description at 1f36d47), radians.
URDF_RAD: tuple[tuple[float, float], ...] = (
    (-3.0543261909900767, 3.0543261909900767), (0.0, 3.141592653589793), (0.0, 2.356194490192345),
    (-1.5707963267948966, 1.5707963267948966), (-1.5707963267948966, 1.5707963267948966),
    (-3.141592653589793, 3.141592653589793),
)
# The controller's default joint limits (default_configurations_wxai_v0.yaml of trossen_arm at 65c1532), radians.
CONTROLLER_RAD: tuple[tuple[float, float], ...] = (
    (-3.1415927410125732, 3.1415927410125732), (0.0, 3.1415927410125732), (0.0, 2.356194496154785),
    (-1.5707963705062866, 1.5707963705062866), (-1.5707963705062866, 1.5707963705062866),
    (-3.1415927410125732, 3.1415927410125732),
)
# The gripper: 0 to 0.044 m per carriage in the URDF, 0 to 0.04 m in the controller's defaults.
URDF_GRIPPER_M = (0.0, 0.044)
CONTROLLER_GRIPPER_M = (0.0, 0.03999999910593033)
# The controller's default speed caps (velocity_max), rad/s for joints 0 to 5.
CONTROLLER_VELOCITY_RAD_S = (6.2831854820251465, 6.2831854820251465, 6.2831854820251465, 9.42477798461914,
                             9.42477798461914, 9.42477798461914)
MARGIN_RAD = 0.02


def _inside(limits: Sequence[tuple[float, float]], margin: float) -> tuple[tuple[float, float], ...]:
    return tuple((lo + margin, hi - margin) for lo, hi in limits)


SOURCE_RAD = tighter(URDF_RAD, CONTROLLER_RAD)
LIMITS_RAD = _inside(SOURCE_RAD, MARGIN_RAD)
GRIPPER_M = (max(URDF_GRIPPER_M[0], CONTROLLER_GRIPPER_M[0]), min(URDF_GRIPPER_M[1], CONTROLLER_GRIPPER_M[1]))

# The maker's sleep pose: on the lower ends of joints 1 and 2, past our margin but inside the maker's limits.
SLEEP_RAD = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
HOME_RAD = (0.0, math.pi / 2, math.pi / 2, 0.0, 0.0, 0.0)      # the maker's home pose in its demos
# The maker's staged pose before the sleep pose (docs/tutorials/lerobot_plugin/configuration.rst of trossen_arm).
STAGED_RAD = (0.0, math.pi / 3, math.pi / 6, math.pi / 5, 0.0, 0.0)
# base_link's origin is the bottom of the base. link_5 sits 0.0455 m off the line from link_4 to the flange, so it
# can be the lowest frame. No maker file gives the leader's handle length, so the follower's tip frame stands in.
LOWER_FRAMES = ("link_3", "link_4", "link_5", FLANGE_FRAME, TIP_FRAME)
MAX_REACH_M = 0.769                       # the maker's reach

PREVIEW_SPEED_CAP = 0.5                   # fraction of the controller's joint speed caps
SHORTEST_MOVE_S = 0.5
MAX_MOVE_S = 60.0
MAX_POSE_MOVE_S = 30.0
JOINT_TOLERANCE_RAD = 0.02
WAIT_FACTOR, WAIT_EXTRA_S = 1.5, 2.0
STREAM_HZ = 50.0
# The controller takes a goal time of 0.001 to 0.2 s for its linear interpolation, and holds the last goal when
# the stream stops.
STEP_S = 1.0 / STREAM_HZ
TOP_TIP_SPEED_M_S = 0.25
TOP_TIP_TURN_RAD_S = 0.5
IK_POSITION_TOLERANCE_M = 0.001
IK_ORIENTATION_TOLERANCE_RAD = 0.01
HOLD_GOAL_S = 0.1
APP_END_SPEED = 0.2
LOWER_SPEED = APP_END_SPEED
LOWER_SETUP_S = 5.0
GRIPPER_SPEED_M_S = 0.05
GRIPPER_TIMEOUT_S = 5.0
GRIPPER_STILL_S = 0.3
GRIPPER_TOUCH_S = 0.1
GRIPPER_TOLERANCE_M = 0.001
DEFAULT_GRIPPER_FORCE_N = 20.0
TOP_GRIPPER_FORCE_N = 40.0                # below the maker's 100 N
CONFIGURE_TIMEOUT_S = 10.0
STOP_LOCK_S = 0.5
POLL_S = 0.02

_VERSION = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")


def capabilities(leader: bool = False) -> dict[str, Any]:
    return {
        "kind": "arm", "dof": ARM_JOINTS, "has_gripper": not leader, "position_feedback": True,
        "max_reach_m": MAX_REACH_M, "min_z_m": 0.0, "max_gripper_force_n": TOP_GRIPPER_FORCE_N,
        **capability_limits(LIMITS_RAD),
        "extras": {
            "gripper_m": list(GRIPPER_M), "firmware": f"{FIRMWARE[0]}.{FIRMWARE[1]}.x",
            "joint_speed_rad_s": [v * PREVIEW_SPEED_CAP for v in CONTROLLER_VELOCITY_RAD_S],
            "tip_speed_m_s": TOP_TIP_SPEED_M_S,
        },
    }


def goal_time(start: Sequence[float], goal: Sequence[float], speed: float,
              caps: Sequence[float] = CONTROLLER_VELOCITY_RAD_S) -> float:
    worst = max(abs(b - a) / (speed * cap * PREVIEW_SPEED_CAP) for a, b, cap in zip(start, goal, caps, strict=True))
    return max(SHORTEST_MOVE_S, worst)


def firmware_of(text: Any) -> tuple[int, int] | None:
    found = _VERSION.search(str(text)) if text is not None else None
    return (int(found.group(1)), int(found.group(2))) if found else None


_kinematics: dict[str, Any] = {}
_kinematics_lock = threading.Lock()


def kinematics(frame: str = TIP_FRAME) -> Any:
    with _kinematics_lock:
        if frame not in _kinematics:
            from monorobot.hal.kinematics import URDFChainKinematics

            _kinematics[frame] = URDFChainKinematics(URDF, JOINT_NAMES, target_frame=frame,
                                                     joint_limits_rad=LIMITS_RAD)
        return _kinematics[frame]


WORDS_CLOSED_BY_THE_CONTROLLER = ("The arm's controller closed the connection: another program may be connected to "
                                  "it, or its network dropped. Close any other program, then try again.")
# The window puts "{robot} can't be lowered from here." before these words.
WORDS_ERROR_STATE = "It reports an error. Support the arm, then switch it off."
WORDS_MOVED_AT_SWITCH = "It moved when it was taken over, so it holds where it is."
WORDS_STOPPED = "It was stopped, so it holds where it is."
WORDS_LATE = "It did not reach its rest pose in time, so it holds where it is."
WORDS_UNREAD = "Its joint positions could not be read."
WORDS_NOT_SENT = "The move could not be sent, so it holds where it is."
WORDS_TOO_SLOW = "Its controller's speed limits are too low to lower it in time."
WORDS_NO_PACKAGE = "The maker's trossen-arm package is not installed here."
WORDS_LIBRARY_WHY = f"The installed trossen-arm package is not {DRIVER_VERSION}, the one this driver is written for"
WORDS_LIBRARY = f"{WORDS_LIBRARY_WHY}. Install the trossen_arm extra again."
WORDS_NOT_SET_UP = ("The Arm Controller could not be set up. If it reports an error, this driver does not clear it: "
                    "fix the cause, support the arm, restart the Arm Controller, then connect again.")
WORDS_JOINTS = "Its controller does not report the WidowX AI's 7 joints."
WORDS_FORCE_LIMIT = "Its controller did not take the gripper's force limit."
WORDS_STOPPED_CONNECTING = "A stop came while connecting."
# The maker's message for a connection the controller closed. Its docs/troubleshooting/connection.rst names the
# network settings, the computer's resources and another driver owning the controller as likely causes.
CLOSED_BY_THE_CONTROLLER = "TCP connection closed unexpectedly"
# The maker's error state descriptions (ERROR_INFORMATION in include/libtrossen_arm/trossen_arm_type.hpp, 1.11.0).
# No maker file says how ``configure`` words a refusal, so a refusal is matched against these.
ERROR_DESCRIPTIONS = (
    "Controller's Ethernet manager failed to initialize", "Controller's CAN interface failed to initialize",
    "Controller's CAN interface failed to send a message", "Controller's CAN interface failed to receive a message",
    "Joint clear error command failed", "Joint enable command failed", "Joint disable command failed",
    "Joint home calibration command failed", "Joint disabled unexpectedly", "Joint overheated",
    "Invalid mode command received", "Invalid robot command indicator received", "Invalid configuration address",
    "Robot input with modes different than configured modes received", "Joint limit exceeded",
    "Robot input with infinite values received",
)


def sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


def take_over_words(library_text: str) -> str | None:
    if CLOSED_BY_THE_CONTROLLER in library_text:
        return WORDS_CLOSED_BY_THE_CONTROLLER
    if any(description in library_text for description in ERROR_DESCRIPTIONS):
        return WORDS_ERROR_STATE
    return None


def lower_worst_s(start: Sequence[float], path: Sequence[Sequence[float]],
                  caps: Sequence[float] = CONTROLLER_VELOCITY_RAD_S) -> float:
    total, here = LOWER_SETUP_S, start
    for goal in path:
        total += WAIT_FACTOR * goal_time(here, goal, LOWER_SPEED, caps) + WAIT_EXTRA_S
        here = goal
    return total


class WidowXAIError(RuntimeError):
    """The arm or its controller is not in a state to go on; ``lower_words``, when set, is what the window says."""

    def __init__(self, message: str, lower_words: str | None = None) -> None:
        super().__init__(message)
        self.lower_words = lower_words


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


def _positive(name: str, value: Any, top: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not 0.0 < value <= top:
        raise ValueError(f"{name} must be a number above 0 and at most {top}, not {value!r}")
    return float(value)


def _rotation_between(a: np.ndarray, b: np.ndarray) -> float:
    cos = (float(np.trace(a.T @ b)) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, cos)))


class _WidowXAIBase:
    _LABEL: ClassVar[str] = "WidowX AI"
    _SLUG: ClassVar[str] = "trossen_wxai"
    _LEADER: ClassVar[bool] = False
    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = False
    LOWER: ClassVar[str | None] = "hold"
    LOWER_MOST_S: ClassVar[float] = 45.0
    LOWER_CLEARANCE_M: ClassVar[float] = 0.02
    RPC_TIMEOUT_S = WAIT_FACTOR * MAX_MOVE_S + WAIT_EXTRA_S + 30.0
    READY_TIMEOUT_S = CONFIGURE_TIMEOUT_S + 20.0
    DISCONNECT_TIMEOUT_S = 30.0
    TELEMETRY_HZ = 30.0

    def _setup(self, host: Any) -> None:
        if not isinstance(host, str) or not host.strip():
            raise ValueError(f"{self._LABEL} needs its Arm Controller's address (host; the maker's factory address "
                             f"is {FACTORY_HOST}); none is ever guessed")
        self.host = host.strip()
        self._driver: Any = None
        self._module: Any = None
        self._connected = False
        self._lost: str | None = None
        self._controller_version: str | None = None
        self._caps = tuple(CONTROLLER_VELOCITY_RAD_S)
        self._mode = "idle"
        # Counted by every stop. A move that sees a different count sends nothing more and ends with False.
        self._stops = 0
        # Cleared at connect. After a stop the app end only closes the connection and a Lower sends nothing.
        self._stopped = False
        self._count_lock = threading.Lock()
        self._cond = threading.Condition()
        self._latched = False
        # Every SDK call, one at a time; a stop waits at most STOP_LOCK_S for the one under way.
        self._io = threading.Lock()
        self._move_lock = threading.Lock()
        self._moved = False
        # From a gripper goal's send until that move ends: a stop then holds the gripper too.
        self._gripping = False
        # A closing gripper's fingers are on something: a stop leaves its closing goal so the grip does not loosen.
        self._squeezing = False
        # During a Lower a stop never changes a joint's mode.
        self._lowering = False
        # Under the count lock: the stops whose hold is sent. A stop's own call and the close each send the hold owed.
        self._held_stops = 0
        self._owed_gripper = False
        # A driver being closed: a stop that comes meanwhile still reaches it.
        self._closing: Any = None
        # Once the clean-up begins a stop calls nothing; the clean-up waits for holds sent without the io lock.
        self._cleaning = False
        self._unlocked_holds = 0
        self._holds_done = threading.Condition(self._count_lock)
        self.lower_words: str | None = None
        self.motors_unreachable = False
        self.partly_released = False
        # Radians each arm joint moved at a Lower's switch to position mode; None before a switch.
        self.moved_at_switch_rad: list[float] | None = None

    def _end_effector(self, module: Any) -> Any:
        standard = module.StandardEndEffector
        return standard.wxai_v0_leader if self._LEADER else standard.wxai_v0_follower

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        if self._latched:
            logger.error("%s was stopped by the user: this driver does not start it again (start a new one)",
                         self._LABEL)
            return False
        self._close()
        self._stopped = False
        stops = self._stops
        self.lower_words = None
        try:
            import trossen_arm
        except ImportError:
            from monorobot.install_hints import missing

            logger.error("%s needs %s", self._LABEL, missing(
                "trossen_arm", why="the maker's trossen-arm package",
                checkout="the maker's trossen-arm package: install the trossen_arm extra (macOS on Apple silicon or "
                         "Linux)"))
            self.lower_words = WORDS_NO_PACKAGE
            return False
        try:
            report = self._open(trossen_arm, stops)
        except Exception as exc:  # noqa: BLE001 - the compiled library raises its own errors as RuntimeError
            logger.error("%s at %s: %s", self._LABEL, self.host, exc)
            # The window gets only this driver's own words; the library's go to the log.
            self.lower_words = exc.lower_words if isinstance(exc, WidowXAIError) else None
            self._close()
            return False
        logger.info("%s at %s connected: %s", self._LABEL, self.host, report)
        return True

    def _configure(self, module: Any, driver: Any) -> None:
        try:
            # clear_error=False: the driver never clears an error state.
            driver.configure(module.Model.wxai_v0, self._end_effector(module), self.host, False, CONFIGURE_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 - the library's own words are kept
            text = str(exc)
            if "major and minor" in text:
                raise WidowXAIError(self._firmware_words(None) + f" (the maker's library said: {text})",
                                    lower_words=self._firmware_words(None)) from exc
            raise WidowXAIError(
                f"the Arm Controller could not be set up ({text}). If it reports an error, this driver does not "
                f"clear it: fix the cause, support the arm, restart the Arm Controller, then connect again",
                lower_words=take_over_words(text) or WORDS_NOT_SET_UP) from exc

    def _firmware_words(self, version: str | None) -> str:
        found = f" (it says {version})" if version else ""
        return (f"This driver needs the arm's controller on firmware {FIRMWARE[0]}.{FIRMWARE[1]}{found}. Update it "
                f"with the maker's firmware tool.")

    def _open(self, module: Any, stops: int) -> str:
        driver = module.TrossenArmDriver()
        self._module = module
        self._driver = driver
        library = str(driver.get_driver_version())
        if firmware_of(library) != FIRMWARE:
            from monorobot.install_hints import missing

            why = f"the installed trossen-arm is {library}; this driver is written for {DRIVER_VERSION}"
            raise WidowXAIError(
                missing("trossen_arm", why=why, checkout=f"{why}. Install the trossen_arm extra again"),
                lower_words=missing("trossen_arm", why=WORDS_LIBRARY_WHY, checkout=WORDS_LIBRARY, end="."))
        self._configure(module, driver)
        version = str(driver.get_controller_version())
        self._controller_version = version
        if firmware_of(version) != FIRMWARE:
            raise WidowXAIError(self._firmware_words(version), lower_words=self._firmware_words(None))
        modes = [self._mode_name(m) for m in driver.get_modes()]
        if len(modes) != ARM_JOINTS + 1:
            raise WidowXAIError(f"the controller reports {len(modes)} joints, not the WidowX AI's 7",
                                lower_words=WORDS_JOINTS)
        self._mode = modes[0] if len(set(modes)) == 1 else "mixed"
        limits = list(driver.get_joint_limits())
        if len(limits) != ARM_JOINTS + 1:
            raise WidowXAIError(f"the controller gives limits for {len(limits)} joints, not 7",
                                lower_words=WORDS_JOINTS)
        caps = []
        for i, limit in enumerate(limits[:ARM_JOINTS]):
            cap = float(limit.velocity_max)
            caps.append(min(cap, CONTROLLER_VELOCITY_RAD_S[i]) if math.isfinite(cap) and cap > 0
                        else CONTROLLER_VELOCITY_RAD_S[i])
        self._caps = tuple(caps)
        self._set_limits(driver, limits)
        here = _finite(driver.get_all_positions(), ARM_JOINTS + 1, "the arm's positions")
        if self._stopped_since(stops):
            raise WidowXAIError("a stop came while connecting", lower_words=WORDS_STOPPED_CONNECTING)
        self._lost = None
        self._connected = True
        return (f"controller firmware {version}, library {library}, modes {self._mode}, joints "
                f"{[round(v, 3) for v in here[:ARM_JOINTS]]}")

    def _set_limits(self, driver: Any, limits: list[Any]) -> None:
        pass

    def _mode_name(self, mode: Any) -> str:
        return str(getattr(mode, "name", mode)).rsplit(".", 1)[-1]

    def _close(self) -> None:
        """Send every hold owed to a Stop, then clean the library's driver up under the io lock.

        The controller then returns to idle, as it also does when the connection is lost (changelog 1.8.0). Idle
        holds each joint with its motors while it has power (docs/programming_guide/concepts.rst). It is not a
        brake: a heavy load can sag, and the arm may drop if power is cut.
        The library makes no promise for a call made during or after ``cleanup()``."""
        with self._count_lock:
            driver, self._driver = self._driver, None
            self._connected = False
            self._closing = driver
            self._cleaning = False
        if driver is not None:
            try:
                with self._io:
                    self._last_holds(driver)
                    driver.cleanup()        # never with a reboot
            except Exception:  # noqa: BLE001 - closing what is left; nothing else to do
                logger.debug("closing the trossen-arm driver failed", exc_info=True)
        with self._count_lock:
            self._closing = None
            self._cleaning = False
            self._held_stops = self._stops
            self._owed_gripper = False

    def _last_holds(self, driver: Any) -> None:
        failed = False
        while True:
            with self._count_lock:
                while self._unlocked_holds:
                    self._holds_done.wait()
                if failed or self._held_stops == self._stops:
                    self._cleaning = True
                    return
            try:
                if self._hold_owed(driver):
                    logger.warning("%s: stopped; its hold was sent as the connection closed", self._LABEL)
            except Exception as exc:  # noqa: BLE001 - the controller still goes to idle as it closes
                logger.error("%s: the stop's hold could not be sent as the connection closed (%s)", self._LABEL, exc)
                failed = True

    def is_connected(self) -> bool:
        return self._connected and self._lost is None and self._driver is not None

    def _do_disconnect(self) -> None:
        """With no Stop, an arm this driver moved goes slowly to the sleep pose before the close."""
        if self.is_connected() and not self._stopped and not self._latched and self._sleeps_at_end():
            try:
                if not self._sleep():
                    logger.warning("%s: the move to the sleep pose did not finish; the arm holds where it is",
                                   self._LABEL)
            except Exception as exc:  # noqa: BLE001 - the close still runs
                logger.error("%s: the move to the sleep pose failed (%s); the arm holds where it is",
                             self._LABEL, exc)
        self._close()

    def _sleeps_at_end(self) -> bool:
        return self._moved

    def _sleep(self) -> bool:
        return self._joint_move(SLEEP_RAD, APP_END_SPEED, check=False)

    def _stopped_since(self, stops: int) -> bool:
        return self._latched or self._stops != stops

    def _stop(self) -> str | None:
        with self._count_lock:
            self._stops += 1
            self._stopped = True
            # A gripper squeezing something keeps its closing goal: holding its present position would loosen it.
            if self._gripping and not self._squeezing:
                self._owed_gripper = True
            # Read in the same step: a close from here on sends this stop's hold before its clean-up.
            driver = self._driver if self._connected else self._closing
            if driver is not None and driver is self._closing and self._cleaning:
                driver = None
        with self._cond:
            self._cond.notify_all()
        if driver is None:
            return None
        got = self._io.acquire(timeout=STOP_LOCK_S)
        unlocked = False
        try:
            with self._count_lock:
                if driver is not self._driver and (driver is not self._closing or self._cleaning):
                    return None
                if not got:
                    # Sent beside the call under way: a close holding the io lock cleans up only after this.
                    self._unlocked_holds += 1
                    unlocked = True
            self._hold_owed(driver)
            return None
        except Exception as exc:  # noqa: BLE001 - a stop must not raise; it says what went wrong
            return f"the hold could not be sent ({exc}); the controller holds the last goal it had"
        finally:
            if unlocked:
                with self._count_lock:
                    self._unlocked_holds -= 1
                    self._holds_done.notify_all()
            if got:
                self._io.release()

    def _hold_owed(self, driver: Any) -> bool:
        with self._count_lock:
            asked, grip = self._stops, self._owed_gripper
            if asked == self._held_stops:
                return False
        self._send_hold(driver, grip)
        with self._count_lock:
            self._held_stops = max(self._held_stops, asked)
            if self._stops == asked:
                self._owed_gripper = False
        return True

    def _send_hold(self, driver: Any, hold_gripper: bool) -> str | None:
        if self._mode == "idle":
            return None
        if self._mode == "position":
            here = list(driver.get_arm_positions())
            driver.set_arm_positions(here, HOLD_GOAL_S, False)
            if hold_gripper:
                driver.set_gripper_position(float(driver.get_gripper_position()), HOLD_GOAL_S, False)
            return None
        if self._lowering:
            # A Lower before its switch: the controller holds the arm as found, and a Lower never changes modes here.
            return None
        driver.set_all_modes(self._module.Mode.position)
        self._mode = "position"
        driver.set_all_positions(list(driver.get_all_positions()), HOLD_GOAL_S, False)
        return None

    def emergency_stop(self) -> None:
        """Hold the arm where it is, motors on. Safe at any time from any thread; a move under way returns False."""
        problem = self._stop()
        if problem:
            logger.error("%s: %s", self._LABEL, problem)
        elif self._connected:
            logger.warning("%s: stopped; the arm holds where it is", self._LABEL)

    def _stop_and_latch(self) -> None:
        """Latch, then stop. Once latched no motion is sent and connect is refused. Nothing unlatches."""
        self._latched = True
        self.emergency_stop()

    def _live(self) -> Any:
        driver = self._driver
        if not self.is_connected() or driver is None:
            why = f" ({self._lost})" if self._lost else ""
            raise RuntimeError(f"{self._LABEL} is not connected{why}; call connect() first")
        return driver

    def _read(self, what: str, call: Callable[[Any], Any]) -> Any:
        driver = self._live()
        try:
            with self._io:
                return call(driver)
        except Exception as exc:  # noqa: BLE001 - the library raises on a lost link or an error state
            raise RuntimeError(f"{self._LABEL}: {what} could not be read: {exc}") from exc

    def _all(self) -> tuple[float, ...]:
        return _finite(self._read("the joints", lambda d: d.get_all_positions()), ARM_JOINTS + 1, "the joints")

    def get_joint_positions(self) -> list[float]:
        """The six arm joints in radians, joint_0 first."""
        return list(self._all()[:ARM_JOINTS])

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The tool's position (metres) and quaternion (qx, qy, qz, qw) in the base frame, from the URDF."""
        from monorobot.hal.kinematics import xyz_quat_from_pose

        return xyz_quat_from_pose(kinematics(self._tip()).fk(self.get_joint_positions()))

    def _tip(self) -> str:
        return TIP_FRAME

    def get_controller_version(self) -> str:
        self._live()
        return str(self._controller_version)

    def get_driver_version(self) -> str:
        return str(self._read("the library version", lambda d: d.get_driver_version()))

    def get_error_information(self) -> str:
        return str(self._read("the error state", lambda d: d.get_error_information()))

    def get_modes(self) -> list[str]:
        """Each joint's mode on the controller (``idle``, ``position``, ...), the gripper last."""
        return [self._mode_name(m) for m in self._read("the modes", lambda d: d.get_modes())]

    def gripper_get_width(self) -> float:
        """How far open the gripper is, 0.0 closed to 1.0 open (the controller's 0 to 0.04 m)."""
        here = self._all()[GRIPPER]
        return max(0.0, min(1.0, (here - GRIPPER_M[0]) / (GRIPPER_M[1] - GRIPPER_M[0])))

    def get_telemetry(self) -> TelemetryFrame:
        from monorobot.hal.kinematics import xyz_quat_from_pose

        here = self._all()
        joints = list(here[:ARM_JOINTS])
        position, quat = xyz_quat_from_pose(kinematics(self._tip()).fk(joints))
        width = max(0.0, min(1.0, (here[GRIPPER] - GRIPPER_M[0]) / (GRIPPER_M[1] - GRIPPER_M[0])))
        return TelemetryFrame(ts=time.time(), robot=self._SLUG, joints=joints,
                              pose=[*position.tolist(), *quat.tolist()], gripper=1.0 - width,
                              is_moving=self._move_lock.locked())

    def _refused_by_latch(self, what: str) -> bool:
        if self._latched:
            logger.warning("%s: %s not sent: the arm was stopped by the user", self._LABEL, what)
            return True
        return False

    def _one_move(self) -> threading.Lock:
        if not self._move_lock.acquire(blocking=False):
            raise RuntimeError(f"{self._LABEL} is already moving: one move at a time")
        return self._move_lock

    def _send(self, stops: int, what: str, call: Callable[[Any], Any]) -> bool:
        """Send one motion command unless a stop came since ``stops``. False when it was not sent or failed.

        A stop during the call sends its hold beside it, so the hold is sent again here once the call is back: after
        a stop, a hold is the last thing the controller is sent."""
        with self._io:
            driver = self._driver
            if self._stopped_since(stops) or driver is None or not self._connected:
                return False
            sent = True
            try:
                call(driver)
            except Exception as exc:  # noqa: BLE001 - the library raises on a lost link or an error state
                logger.error("%s: %s failed: %s", self._LABEL, what, exc)
                sent = False
            if self._stopped_since(stops):
                try:
                    self._send_hold(driver, self._gripping and not self._squeezing)
                except Exception as exc:  # noqa: BLE001 - the stop's own hold says the same
                    logger.error("%s: the hold after %s could not be sent (%s)", self._LABEL, what, exc)
        return sent

    def _to_position_mode(self, stops: int) -> bool:
        if self._mode == "position":
            return True
        def position(driver: Any) -> None:
            driver.set_all_modes(self._module.Mode.position)
            self._mode = "position"        # under the io lock, so a stop that follows sees it and holds

        return self._send(stops, "set_all_modes(position)", position)

    def _wait(self, seconds: float, stops: int) -> bool:
        until = time.monotonic() + seconds
        with self._cond:
            while not self._stopped_since(stops):
                left = until - time.monotonic()
                if left <= 0:
                    return True
                self._cond.wait(left)
        return False

    def _arrive(self, goal: Sequence[float], stops: int, deadline: float) -> bool:
        while True:
            if self._stopped_since(stops):
                return False
            try:
                here = self.get_joint_positions()
            except RuntimeError as exc:
                logger.error("%s: %s during a move", self._LABEL, exc)
                return False
            if max(abs(a - b) for a, b in zip(here, goal, strict=True)) <= JOINT_TOLERANCE_RAD:
                return True
            if time.monotonic() > deadline:
                logger.error("%s: the move did not get there in time; holding where it is", self._LABEL)
                self._hold_here(stops)
                return False
            if not self._wait(POLL_S, stops):
                return False

    def _hold_here(self, stops: int) -> None:
        here = self.get_joint_positions()
        self._send(stops, "the hold", lambda d: d.set_arm_positions(here, HOLD_GOAL_S, False))

    def _joint_target(self, joints: Any, check: bool = True) -> tuple[float, ...]:
        target = _finite(joints, ARM_JOINTS, "joints")
        bounds = LIMITS_RAD if check else SOURCE_RAD
        for i, (value, (lo, hi)) in enumerate(zip(target, bounds, strict=True)):
            if not lo <= value <= hi:
                raise ValueError(f"joints: joint {i} ({JOINT_NAMES[i]}) at {value:.4f} rad is outside "
                                 f"{lo:.4f}..{hi:.4f}")
        return target

    def _joint_move(self, joints: Any, speed: float, check: bool = True) -> bool:
        target = self._joint_target(joints, check)
        speed = _positive("speed", speed, 1.0)
        if self._refused_by_latch("move_joints"):
            return False
        lock = self._one_move()
        try:
            stops = self._stops
            start = self.get_joint_positions()
            seconds = goal_time(start, target, speed, self._caps)
            if seconds > MAX_MOVE_S:
                raise ValueError(f"this move would take {seconds:.0f} s, more than {MAX_MOVE_S:.0f} s: raise speed or "
                                 f"move a shorter way")
            if not self._to_position_mode(stops):
                return False
            if not self._send(stops, "set_arm_positions",
                              lambda d: d.set_arm_positions(list(target), seconds, False)):
                return False
            self._moved = True
            return self._arrive(target, stops, time.monotonic() + WAIT_FACTOR * seconds + WAIT_EXTRA_S)
        finally:
            lock.release()

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move the six arm joints to ``joints`` (radians) in one position goal the controller interpolates.
        ``speed``: 0..1 of half the controller's joint speed caps. Blocks until there (True) or stopped (False)."""
        return self._joint_move(joints, speed)

    def move_to_home(self) -> bool:
        """``move_joints`` to the maker's home pose (joints 1 and 2 at pi/2) at a fifth of the top speed."""
        return self.move_joints(list(HOME_RAD), speed=0.2)

    def plan_pose(self, position: Sequence[float], orientation: Sequence[float] | None, speed: float,
                  start: Sequence[float]) -> list[tuple[float, ...]]:
        """The joint goals of a straight tip path from ``start`` to the pose, one per stream step, each inside the
        limits and the joint speed caps. ValueError names the first that is not, or a ``start`` past the margin."""
        from monorobot.hal.kinematics import cartesian_path, pose_from_xyz_quat

        past = [i for i, (value, (lo, hi)) in enumerate(zip(start, LIMITS_RAD, strict=True)) if not lo <= value <= hi]
        if past:
            raise ValueError(f"the arm starts with joint {past[0]} ({JOINT_NAMES[past[0]]}) past the driver's margin "
                             f"(at its sleep pose?), where no tip path can be checked: move it off first with "
                             f"move_joints or move_to_home; nothing was sent")
        chain = kinematics(self._tip())
        seed = np.clip(np.asarray(start, dtype=float), [lo for lo, _ in LIMITS_RAD], [hi for _, hi in LIMITS_RAD])
        here = chain.fk(list(start))
        goal = pose_from_xyz_quat(position, orientation)
        if orientation is None:
            goal[:3, :3] = here[:3, :3]
        distance = float(np.linalg.norm(goal[:3, 3] - here[:3, 3]))
        turn = _rotation_between(here[:3, :3], goal[:3, :3])
        seconds = max(distance / speed, turn / TOP_TIP_TURN_RAD_S, SHORTEST_MOVE_S)
        if seconds > MAX_POSE_MOVE_S:
            raise ValueError(f"this path would take {seconds:.0f} s, more than {MAX_POSE_MOVE_S:.0f} s: raise speed "
                             f"or move a shorter way")
        steps = max(2, math.ceil(seconds * STREAM_HZ) + 1)
        plan: list[tuple[float, ...]] = []
        last = np.asarray(start, dtype=float)
        top_step = [cap * PREVIEW_SPEED_CAP * STEP_S for cap in self._caps]
        for k, pose in enumerate(cartesian_path(here, goal, steps)):
            q, _, error = chain.ik_converge(pose, seed)
            q = np.asarray(q, dtype=float)
            if error > IK_POSITION_TOLERANCE_M:
                raise ValueError(f"point {k} of the path, {np.round(pose[:3, 3], 3).tolist()}, is out of reach "
                                 f"({error * 1000:.1f} mm off); nothing was sent")
            off = _rotation_between(chain.fk(q)[:3, :3], pose[:3, :3])
            if off > IK_ORIENTATION_TOLERANCE_RAD:
                raise ValueError(f"point {k} of the path cannot keep the tool's orientation ({off:.3f} rad off); "
                                 f"nothing was sent")
            for i, (value, (lo, hi)) in enumerate(zip(q, LIMITS_RAD, strict=True)):
                if not lo <= value <= hi:
                    raise ValueError(f"point {k} of the path puts joint {i} at {value:.4f} rad, outside "
                                     f"{lo:.4f}..{hi:.4f}; nothing was sent")
            jumps = np.abs(q - last)
            fast = [i for i in range(ARM_JOINTS) if jumps[i] > top_step[i]]
            if fast:
                raise ValueError(f"point {k} of the path needs joint {fast[0]} faster than its cap (near a "
                                 f"singularity?); nothing was sent")
            plan.append(tuple(float(v) for v in q))
            last, seed = q, q
        return plan

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """Move the tool in a straight line to ``position`` (metres, base frame) and ``orientation`` (qx, qy, qz,
        qw; None keeps the present one), solved on the URDF and streamed at 50 Hz. ``speed``: the tip's speed in
        m/s, capped at 0.25. A path that leaves the limits or the joint speed caps is refused before anything is
        sent. Blocks until there (True) or stopped (False). The controller's own Cartesian moves are not used: their
        joint path cannot be checked first."""
        xyz = _finite(position, 3, "position")
        quat = None if orientation is None else _finite(orientation, 4, "orientation")
        if quat is not None and math.sqrt(sum(c * c for c in quat)) < 1e-9:
            raise ValueError("orientation is a quaternion of length zero")
        v = min(_positive("speed", speed, math.inf), TOP_TIP_SPEED_M_S)
        if self._refused_by_latch("move_to_pose"):
            return False
        lock = self._one_move()
        try:
            stops = self._stops
            plan = self.plan_pose(xyz, quat, v, self.get_joint_positions())
            if not self._to_position_mode(stops):
                return False
            started = time.monotonic()
            for k, q in enumerate(plan):
                if not self._send(stops, "set_arm_positions", lambda d, q=q: d.set_arm_positions(list(q), STEP_S,
                                                                                                 False)):
                    return False
                self._moved = True
                if not self._wait(max(0.0, started + (k + 1) * STEP_S - time.monotonic()), stops):
                    return False
            seconds = len(plan) * STEP_S
            return self._arrive(plan[-1], stops, time.monotonic() + WAIT_FACTOR * seconds + WAIT_EXTRA_S)
        finally:
            lock.release()

    def lower_to_rest(self) -> bool:
        """Move slowly to the maker's sleep pose, then close the connection; the controller holds the arm there.

        True at the sleep pose. False, with ``lower_words``, when it did not get there: the arm then holds where it
        is. A Stop since the driver connected means nothing is sent. The connection is always closed at the end.
        It moves whatever arm answers at the stored address: the controller gives no serial number to check."""
        self.lower_words = None
        try:
            return self._lower()
        finally:
            self._lowering = False
            self._close()

    def _lower_failed(self, words: str) -> bool:
        self.lower_words = words
        logger.error("%s: no Lower: %s", self._LABEL, words)
        return False

    def plan_lower(self, start: Sequence[float]) -> list[tuple[float, ...]]:
        """The sleep pose, or the staged pose then the sleep pose; ``RestPathBlocked`` when neither way passes."""
        path = plan_rest_path(kinematics(TIP_FRAME), start, SLEEP_RAD, staged=STAGED_RAD, frames=LOWER_FRAMES,
                              limits=LIMITS_RAD, goal_limits=SOURCE_RAD, clearance_m=self.LOWER_CLEARANCE_M)
        return [tuple(float(v) for v in goal) for goal in path]

    def _lower(self) -> bool:
        # Read together under the count lock: a Stop either shows here or changes the count every send checks.
        with self._count_lock:
            stopped = self._stopped or self._latched
            stops = self._stops
            self._lowering = not stopped
        if stopped:
            logger.warning("%s: a Stop came before the Lower began, so nothing is sent", self._LABEL)
            return self._lower_failed(WORDS_STOPPED)
        lock = self._one_move()
        try:
            try:
                start = self.get_joint_positions()
                arm_modes = self.get_modes()[:ARM_JOINTS]
            except RuntimeError as exc:
                logger.error("%s: %s", self._LABEL, exc)
                return self._lower_failed(WORDS_UNREAD)
            try:
                path = self.plan_lower(start)
            except RestPathBlocked as blocked:
                logger.error("%s: %s", self._LABEL, blocked)
                return self._lower_failed(sentence(blocked.words))
            if self._stopped_since(stops):
                return self._lower_failed(WORDS_STOPPED)
            worst = lower_worst_s(start, path, self._caps)
            longest = max((goal_time(a, b, LOWER_SPEED, self._caps) for a, b in zip([start, *path], path)), default=0.0)
            if worst > self.LOWER_MOST_S or longest > MAX_MOVE_S:
                logger.error("%s: a Lower would take up to %.0f s at the controller's speed limits, more than %.0f s",
                             self._LABEL, worst, self.LOWER_MOST_S)
                return self._lower_failed(WORDS_TOO_SLOW)
            if any(mode != "position" for mode in arm_modes):
                if not self._arm_to_position(stops, start):
                    return False
            else:
                with self._io:
                    self._mode = "position"
            here: Sequence[float] = start
            for goal in path:
                seconds = goal_time(here, goal, LOWER_SPEED, self._caps)
                if not self._send(stops, "set_arm_positions",
                                  lambda d, g=goal, t=seconds: d.set_arm_positions(list(g), t, False)):
                    return self._lower_failed(WORDS_STOPPED if self._stopped_since(stops) else WORDS_NOT_SENT)
                self._moved = True
                sent = time.monotonic()
                deadline = sent + WAIT_FACTOR * seconds + WAIT_EXTRA_S
                if not self._arrive(goal, stops, deadline):
                    if self._stopped_since(stops):
                        return self._lower_failed(WORDS_STOPPED)
                    return self._lower_failed(WORDS_LATE if time.monotonic() > deadline else WORDS_UNREAD)
                here = goal
            # The controller may still be on its way inside the tolerance: close only once the goal's time is up.
            if not self._wait(max(0.0, sent + seconds - time.monotonic()), stops):
                return self._lower_failed(WORDS_STOPPED)
            logger.info("%s: lowered to the sleep pose; its controller holds it there", self._LABEL)
            return True
        finally:
            lock.release()

    def _arm_to_position(self, stops: int, before: Sequence[float]) -> bool:
        """Switch the six arm joints to position mode, leaving the gripper's; a joint that moved at the switch ends
        the Lower, held where it reads."""
        def position(driver: Any) -> None:
            driver.set_arm_modes(self._module.Mode.position)
            self._mode = "position"        # under the io lock, so a stop that follows holds the arm

        if not self._send(stops, "set_arm_modes(position)", position):
            return self._lower_failed(WORDS_STOPPED if self._stopped_since(stops) else WORDS_NOT_SENT)
        try:
            after = self.get_joint_positions()
        except RuntimeError as exc:
            logger.error("%s: %s", self._LABEL, exc)
            return self._lower_failed(WORDS_UNREAD)
        self.moved_at_switch_rad = [abs(a - b) for a, b in zip(after, before, strict=True)]
        moved = max(self.moved_at_switch_rad)
        logger.info("%s: the switch to position mode moved the arm %.4f rad at most", self._LABEL, moved)
        if moved > JOINT_TOLERANCE_RAD:
            self._send(stops, "the hold", lambda d: d.set_arm_positions(list(after), HOLD_GOAL_S, False))
            return self._lower_failed(WORDS_MOVED_AT_SWITCH)
        return True


class WidowXAIAdapter(_WidowXAIBase, ArmRobot, HoldsAtStop):
    """The WidowX AI follower: six joints and its gripper. Preview: not yet run on a real robot."""

    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities()
    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = False

    def __init__(self, host: str, gripper_force_n: float = DEFAULT_GRIPPER_FORCE_N) -> None:
        """``host``: the Arm Controller's address (the maker's factory address is 192.168.1.2). ``gripper_force_n``:
        the most the gripper squeezes, above 0 and at most 40 N."""
        super().__init__()
        self._setup(host)
        self.gripper_force_n = _positive("gripper_force_n", gripper_force_n, TOP_GRIPPER_FORCE_N)

    def _set_limits(self, driver: Any, limits: list[Any]) -> None:
        # The controller forgets the gripper's force limit when it restarts, so it is set at every connect.
        limits[GRIPPER].effort_max = self.gripper_force_n
        driver.set_joint_limits(limits)
        got = float(driver.get_joint_limits()[GRIPPER].effort_max)
        if abs(got - self.gripper_force_n) > 1e-6:
            raise WidowXAIError(f"the controller kept the gripper's force limit at {got} N, not the "
                                f"{self.gripper_force_n} N asked", lower_words=WORDS_FORCE_LIMIT)

    def gripper_open(self, width: float | None = None) -> bool:
        """Open the gripper fully, or to ``width`` metres between the fingers (0 to 0.08: each finger moves half,
        as the controller's gripper joint counts it; not confirmed on a real arm)."""
        if width is None:
            goal = GRIPPER_M[1]
        else:
            width = float(width)
            if not math.isfinite(width) or not 0.0 <= width <= 2 * GRIPPER_M[1]:
                raise ValueError(f"width must be 0 to {2 * GRIPPER_M[1]:.2f} m, not {width!r}")
            goal = width / 2
        return self._grip(goal, closing=False)

    def gripper_close(self, force: float = 10.0) -> bool:
        """Close the gripper until it is shut or holds something. ``force`` is not sent: the squeeze is capped by
        the ``gripper_force_n`` setting, the controller's force limit."""
        _positive("force", force, math.inf)
        return self._grip(GRIPPER_M[0], closing=True)

    def _grip(self, goal: float, closing: bool) -> bool:
        if self._refused_by_latch("the gripper move"):
            return False
        lock = self._one_move()
        try:
            stops = self._stops
            here = self._all()[GRIPPER]
            seconds = max(SHORTEST_MOVE_S, abs(goal - here) / GRIPPER_SPEED_M_S)
            if not self._to_position_mode(stops):
                return False

            def move(driver: Any) -> None:
                # Marked as the goal is sent, not before: a stop that came first leaves a held part's squeeze.
                self._gripping = True
                driver.set_gripper_position(goal, seconds, False)

            if not self._send(stops, "set_gripper_position", move):
                return False
            self._moved = True
            planned_end = time.monotonic() + seconds
            deadline = planned_end + GRIPPER_TIMEOUT_S
            last, still_since = here, time.monotonic()
            while True:
                if not self._wait(POLL_S, stops):
                    return False
                where = self._all()[GRIPPER]
                now = time.monotonic()
                if abs(where - goal) <= GRIPPER_TOLERANCE_M:
                    return True
                if abs(where - last) > GRIPPER_TOLERANCE_M / 10:
                    last, still_since = where, now
                    self._squeezing = False
                else:
                    self._squeezing = closing and now - still_since >= GRIPPER_TOUCH_S
                    if closing and now >= planned_end and now - still_since >= GRIPPER_STILL_S:
                        return True
                if now > deadline:
                    logger.error("%s: the gripper did not get there (at %.4f m, asked %.4f m)", self._LABEL, where,
                                 goal)
                    return False
        finally:
            with self._count_lock:
                self._gripping = self._squeezing = False
            lock.release()


class WidowXAILeaderAdapter(_WidowXAIBase, LeaderArm, HoldsAtStop):
    """The WidowX AI as a leader: read, held where it is, or weightless for a person to move. Preview: not yet run
    on a real robot."""

    CAPABILITIES: ClassVar[dict[str, Any]] = capabilities(leader=True)
    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = False
    SUPPORTED_TORQUE_MODES: set[TorqueMode] = {TorqueMode.HOLD, TorqueMode.GRAVITY_COMP}
    _LABEL = "WidowX AI leader"
    _SLUG = "trossen_wxai_leader"
    _LEADER = True

    def __init__(self, host: str) -> None:
        super().__init__()
        self._setup(host)
        self._torque = TorqueMode.HOLD

    def _tip(self) -> str:
        return FLANGE_FRAME

    def _sleeps_at_end(self) -> bool:
        """Never: a person may be holding the leader, so the app end leaves it where it is."""
        return False

    @property
    def torque_mode(self) -> TorqueMode:
        return self._torque

    def set_torque_mode(self, mode: TorqueMode | str) -> bool:
        """HOLD: the present positions as a position goal. GRAVITY_COMP: every joint in the controller's
        ``external_effort`` mode with one zero effort command, as the maker's gravity compensation demo does. False
        when a stop came (the leader is then in HOLD) or the command was not sent."""
        mode = TorqueMode(mode)
        if mode not in self.SUPPORTED_TORQUE_MODES:
            raise UnsupportedTorqueModeError(f"{self._LABEL} supports only torque modes "
                                             f"{sorted(m.value for m in self.SUPPORTED_TORQUE_MODES)}")
        if self._refused_by_latch(f"torque mode {mode.value}"):
            return False
        lock = self._one_move()
        try:
            stops = self._stops
            self._live()
            if mode is TorqueMode.HOLD and self._mode == "position":
                here = self.get_joint_positions()

                def send(driver: Any) -> None:
                    driver.set_arm_positions(here, HOLD_GOAL_S, False)
            else:
                send = self._hold_all if mode is TorqueMode.HOLD else self._weightless

            def switch(driver: Any) -> None:
                send(driver)
                # A stop counts itself before it holds and sets HOLD, so one that came during the send keeps HOLD.
                if not self._stopped_since(stops):
                    self._torque = mode

            what = "the hold" if mode is TorqueMode.HOLD else "the weightless mode"
            return self._send(stops, what, switch) and not self._stopped_since(stops)
        finally:
            lock.release()

    def _hold_all(self, driver: Any) -> None:
        driver.set_all_modes(self._module.Mode.position)
        self._mode = "position"
        driver.set_all_positions(list(driver.get_all_positions()), HOLD_GOAL_S, False)

    def _weightless(self, driver: Any) -> None:
        driver.set_all_modes(self._module.Mode.external_effort)
        self._mode = "external_effort"
        driver.set_all_external_efforts([0.0] * (ARM_JOINTS + 1), 0.0, False)

    def _stop(self) -> str | None:
        problem = super()._stop()
        self._torque = TorqueMode.HOLD
        return problem

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """In HOLD only: move the six joints to ``joints`` (radians), as the follower does."""
        self._require_position_control_mode()
        return self._joint_move(joints, speed)

    def move_to_home(self) -> bool:
        """In HOLD only: the maker's home pose, as the follower's."""
        self._require_position_control_mode()
        return self._joint_move(HOME_RAD, 0.2)

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """The leader takes joint moves only: False."""
        self._require_position_control_mode()
        logger.warning("%s takes joint moves only; move_to_pose sent nothing", self._LABEL)
        return False

    def gripper_open(self, width: float | None = None) -> bool:
        """The leader has a handle, no gripper: False."""
        return False

    def gripper_close(self, force: float = 10.0) -> bool:
        """The leader has a handle, no gripper: False."""
        return False


ADAPTERS: dict[str, type] = {"trossen_wxai": WidowXAIAdapter, "trossen_wxai_leader": WidowXAILeaderAdapter}

__all__ = [
    "ADAPTERS", "CONTROLLER_GRIPPER_M", "CONTROLLER_RAD", "CONTROLLER_VELOCITY_RAD_S", "FIRMWARE", "GRIPPER_M",
    "HOME_RAD", "LIMITS_RAD", "LOWER_FRAMES", "MARGIN_RAD", "SLEEP_RAD", "SOURCE_RAD", "STAGED_RAD", "URDF",
    "URDF_GRIPPER_M", "URDF_RAD", "WidowXAIAdapter", "WidowXAIError", "WidowXAILeaderAdapter", "capabilities",
    "firmware_of", "goal_time", "kinematics", "lower_worst_s", "sentence", "take_over_words",
]
