"""The Kinova Gen3 arm (7 or 6 joints) over Ethernet, through the engine's copy of the maker's Kortex API 2.8.0.

Preview: not yet run on a real robot. Only high-level ``ReachJointAngles``, ``Stop`` and gripper commands are sent.
A Stop holds the arm on its motors while it has power; whether it has brakes is not read, so without power it may sag.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from monorobot.hal.adapters.kinova_gen3 import link
from monorobot.hal.base import ArmRobot
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.limits import capability_limits
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.rest_path import RestPathBlocked, plan_rest_path

logger = logging.getLogger(__name__)

DESCRIPTION = Path(__file__).resolve().parent / "description"
TIP_FRAME = "end_effector_link"

# Joint bounds from the URDF. The joints the maker marks continuous turn without end: the description gives them one
# turn, -pi to pi, which is only where their angles are counted, so they get no margin and any angle is taken,
# normalised into (-pi, pi]. Only the limited joints have real ends, kept MARGIN_RAD inside.
TURN = (-math.pi, math.pi)
URDF_7DOF_RAD: tuple[tuple[float, float], ...] = (TURN, (-2.24, 2.24), TURN, (-2.57, 2.57), TURN, (-2.09, 2.09), TURN)
URDF_6DOF_RAD: tuple[tuple[float, float], ...] = (TURN, (-2.24, 2.24), (-2.57, 2.57), TURN, (-2.09, 2.09), TURN)
CONTINUOUS_7DOF = (0, 2, 4, 6)
CONTINUOUS_6DOF = (0, 3, 5)
MARGIN_RAD = 0.02
# The maker's top joint speed for every joint of both arms (joint_limits.yaml, maximum_velocities).
JOINT_SPEED_LIMIT_RAD_S = 0.8727
PREVIEW_SHARE = 0.5
JOINT_SPEED_CAP_RAD_S = JOINT_SPEED_LIMIT_RAD_S * PREVIEW_SHARE
# Peak over average speed of a quintic profile, assumed for the arm's own profile, which is not read.
PEAK_OVER_AVERAGE = 1.875
TIP_SPEED_CAP_M_S = 0.25
TIP_SAMPLES = 100
SHORTEST_MOVE_S = 0.5
MAX_MOVE_S = 120.0
LONGEST_WAIT_S = 1.5 * MAX_MOVE_S + 5.0
JOINT_TOLERANCE_RAD = 0.02
POSE_TOLERANCE_M = 0.002
ORIENTATION_TOLERANCE_RAD = 0.02
# A continuous joint's goal this close to the arm's fresh reading (mod 360) is sent as that reading: a reading near 0
# can jitter across 0/360 between an app's read and the driver's, which would otherwise ask for almost a full turn.
SAME_ANGLE_DEG = 0.1
# A continuous joint is watched during each move, at every poll: one that goes this far the wrong way, or this far past
# its goal, is taking the long way round, and the arm is stopped and held until it is connected again.
WRONG_WAY_RAD = math.radians(5.0)
POLL_S = 0.02
STOP_ANSWER_S = 1.0
NOTICE_WAIT_S = 1.0
LOWEST_FIRMWARE = (2, 8)
MODEL_GEN3 = "MODEL_ID_L53"
MODEL_LITE = "MODEL_ID_L31"
SERVOING_HIGH_LEVEL = "SINGLE_LEVEL_SERVOING"
READY = "ARMSTATE_SERVOING_READY"
# EndEffectorType values of Kinova's two-finger grippers for the Gen3 (ProductConfiguration.proto).
TWO_FINGER_GRIPPERS = (3, 4)
GRIPPER_WAIT_S = 5.0
GRIPPER_STILL_S = 0.3
GRIPPER_START_S = 0.5
GRIPPER_TOLERANCE = 0.01
GRIPPER_READ_EVERY_S = 0.5
LOWER_SHARE = 0.5
LOWER_SETUP_S = 5.0
# Session refusals that mean a login the arm does not know (Errors.proto, API 2.8.0).
LOGIN_REFUSED = ("INVALID_PASSWORD", "USER_NOT_FOUND")
FACTORY_LOGIN = ("admin", "admin")
WORDS_ANOTHER_SESSION = "Another program controls the arm (its web app or a gamepad). Release it there, then try again."
WORDS_LOGIN = ("Its login is not the factory one, so it can be lowered only from a terminal, where its login can be "
               "given.")
LOG_LOGIN = ("its login is not the factory one: lower it with `monorobot robot park` and `--kwarg=username=...` and "
             "`--kwarg=password=...`")
WORDS_LOGIN_SET = "The arm refused its login. Check the username and password settings."
WORDS_STOPPED = "It was stopped, so it holds where it is."
WORDS_LATE = "It did not reach its rest pose in time, so it holds where it is."
WORDS_UNREAD = "Its joint positions could not be read."
WORDS_LOST = "The arm stopped answering during the move."
WORDS_NOT_SENT = "The move could not be sent, so it holds where it is."
WORDS_UNANSWERED = "The arm did not answer the move, so it was stopped and holds where it is."
WORDS_REFUSED = "The arm refused the move, so it holds where it is."
WORDS_OFF = "It ended away from its rest pose, so it holds where it is."
WORDS_ABORT = "The arm stopped the move by itself, so it holds where it is."
WORDS_WRONG_WAY = ("The arm began to turn a joint the long way round. It holds where it is; reconnect it to move it "
                   "again.")
WORDS_STOP_REFUSED = ("The arm did not take its Stop, so it may still be moving. Use the arm's own emergency "
                      "stop.")
# The window shows only this driver's sentences; what the arm, the API copy or an exception said goes to the log.
WORDS_LATCHED = "Stopped by the user: this driver does not start it again (start a new one)."
WORDS_NO_PROTOBUF = "Protobuf is not installed: install monorobot's kinova_gen3 extra."
WORDS_NO_ANSWER = ("The arm does not answer at its address. Check that it is on and has finished starting, and that "
                   "this computer is on its network.")
WORDS_SESSION_REFUSED = "The arm refused the session. Check the username and password settings."
WORDS_UNREAD_AT_CONNECT = "Reading the arm failed, so it was not taken over."
WORDS_LITE = "This is a Gen3 lite, and the Gen3 lite is not supported yet."
WORDS_NOT_GEN3 = "This arm is not a Kinova Gen3."
WORDS_FIRMWARE_UNREAD = "Its firmware version could not be read: update the arm to firmware 2.8."
WORDS_FIRMWARE_OLD = "Its firmware is older than 2.8: update the arm to firmware 2.8."
WORDS_SERVOING = ("It is not in single-level servoing (the arm's own high-level control), which this driver needs. Set "
                  "it in the maker's web app; the driver never changes it.")
WORDS_FAULT = ("The arm reports a fault. Find its cause, then clear it with scripts/check_kinova.py, which asks first; "
               "the driver never clears a fault.")
WORDS_NOT_READY = "The arm is not ready to move."
BRAKE_WORDS = {
    "BRAKE_TYPE_NOT_INSTALLED": "no brakes installed",
    "BRAKE_TYPE_UNSPECIFIED": "the brake type is not specified",
}


def inside(bounds: Sequence[tuple[float, float]], margin: float = MARGIN_RAD) -> tuple[tuple[float, float], ...]:
    return tuple((lo + margin, hi - margin) for lo, hi in bounds)


def to_turn(degrees: float) -> float:
    """A joint reading in degrees (0 to 360) as radians in (-pi, pi]."""
    value = math.remainder(math.radians(degrees), 2 * math.pi)
    return math.pi if value <= -math.pi else value


def normalised(radians: float) -> float:
    """An angle in radians moved by whole turns into (-pi, pi], as a continuous joint is read."""
    value = math.remainder(radians, 2 * math.pi)
    return math.pi if value <= -math.pi else value


def short_way_deg(start_deg: float, goal_deg: float) -> float:
    """The shorter way round from ``start_deg`` to ``goal_deg``, in degrees in (-180, 180]."""
    value = math.remainder(goal_deg - start_deg, 360.0)
    return 180.0 if value <= -180.0 else value


def wrap_deg(degrees: float) -> float:
    """Degrees in [0, 360), as the arm reports a joint."""
    value = math.fmod(degrees, 360.0)
    value = value + 360.0 if value < 0 else value
    return 0.0 if value >= 360.0 else value


def to_degrees(radians: float) -> float:
    """A joint goal in radians as degrees in [0, 360), as the arm reports joints."""
    value = math.fmod(math.degrees(radians), 360.0)
    return value + 360.0 if value < 0 else value


def sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


def firmware_version(text: str) -> tuple[int, int] | None:
    match = re.match(r"\s*v?(\d+)\.(\d+)", text or "")
    return (int(match[1]), int(match[2])) if match else None


@dataclass(frozen=True)
class Model:
    slug: str
    name: str
    dof: int
    urdf: Path
    bounds: tuple[tuple[float, float], ...]
    continuous: tuple[int, ...]
    max_reach_m: float
    retract: tuple[float, ...] = ()
    lower_frames: tuple[str, ...] = ()

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(f"joint_{i}" for i in range(1, self.dof + 1))

    @property
    def limits(self) -> tuple[tuple[float, float], ...]:
        """The limited joints' bounds less the margin; a continuous joint's one turn, -pi to pi, as it is."""
        margined = inside(self.bounds)
        return tuple(self.bounds[i] if i in self.continuous else margined[i] for i in range(self.dof))


# The maker's Retract pose: group state "Retract" of the ros2_kortex SRDFs at
# b2aa46b29ae8fadd5b293c57e3500925c61eb8e8 (BSD-3-Clause), in radians. The arm's stored Retract action is not used:
# its owner can edit it.
RETRACT_7DOF_RAD = (0.0, -0.35, 3.14, -2.54, 0.0, -0.87, 1.57)
RETRACT_6DOF_RAD = (0.0, -0.35, -2.54, 0.0, -0.87, 1.5708)
# Every link past the second joint. base_link's origin is the base's mounting face (gen3_macro.xacro, base_joint).
LOWER_FRAMES_7DOF = ("half_arm_2_link", "forearm_link", "spherical_wrist_1_link", "spherical_wrist_2_link",
                     "bracelet_link", TIP_FRAME)
LOWER_FRAMES_6DOF = ("forearm_link", "spherical_wrist_1_link", "spherical_wrist_2_link", "bracelet_link", TIP_FRAME)

# The reach is the sum of the description's joint offsets, base to flange, rounded up.
GEN3_7DOF = Model("kinova_gen3_7dof", "Gen3 7 DoF", 7, DESCRIPTION / "gen3_7dof.urdf", URDF_7DOF_RAD, CONTINUOUS_7DOF,
                  1.19, retract=RETRACT_7DOF_RAD, lower_frames=LOWER_FRAMES_7DOF)
GEN3_6DOF = Model("kinova_gen3_6dof", "Gen3 6 DoF", 6, DESCRIPTION / "gen3_6dof.urdf", URDF_6DOF_RAD, CONTINUOUS_6DOF,
                  1.18, retract=RETRACT_6DOF_RAD, lower_frames=LOWER_FRAMES_6DOF)

_kinematics: dict[str, Any] = {}
_kinematics_lock = threading.Lock()


def kinematics(model: Model) -> Any:
    """The description's base-to-flange chain within the driver's limits, built once per model."""
    with _kinematics_lock:
        if model.slug not in _kinematics:
            from monorobot.hal.kinematics import URDFChainKinematics

            _kinematics[model.slug] = URDFChainKinematics(model.urdf, model.joint_names, target_frame=TIP_FRAME,
                                                          joint_limits_rad=model.limits)
        return _kinematics[model.slug]


def joint_lines(model: Model, start: Sequence[float], goal: Sequence[float]) -> list[np.ndarray]:
    """Travel per joint from ``start`` to ``goal``, each continuous joint the shorter way round: the only way the
    driver lets the arm take (``_run`` watches each move and stops one that turns the long way). One line, in a list
    as ``tip_seconds`` samples it."""
    line = np.asarray(goal, dtype=float) - np.asarray(start, dtype=float)
    for i in model.continuous:
        line[i] = math.remainder(float(line[i]), 2 * math.pi)
    return [line]


def joint_seconds(model: Model, start: Sequence[float], goal: Sequence[float], share: float) -> float:
    """The duration a move at ``share`` (0..1) of the joint speed cap takes the short way round, and never less than
    the long way round of any continuous joint that moves takes at the maker's top joint speed: should the arm take
    the long way after all, it turns no faster than the maker allows until the watch stops it."""
    (line,) = joint_lines(model, start, goal)
    seconds = PEAK_OVER_AVERAGE * float(np.max(np.abs(line))) / (share * JOINT_SPEED_CAP_RAD_S)
    for i in model.continuous:
        short = abs(float(line[i]))
        if short >= math.radians(SAME_ANGLE_DEG):
            seconds = max(seconds, PEAK_OVER_AVERAGE * (2 * math.pi - short) / JOINT_SPEED_LIMIT_RAD_S)
    return seconds


def tip_seconds(model: Model, start: Sequence[float], goal: Sequence[float], tip_m_s: float) -> float:
    """The duration that keeps the flange under ``tip_m_s`` on each joint-space line, sampled by forward kinematics."""
    chain = kinematics(model)
    q0 = np.asarray(start, dtype=float)
    steepest = 0.0
    for line in joint_lines(model, start, goal):
        points = [chain.fk(q0 + s * line)[:3, 3] for s in np.linspace(0.0, 1.0, TIP_SAMPLES + 1)]
        steps = [float(np.linalg.norm(b - a)) for a, b in zip(points, points[1:], strict=False)]
        steepest = max(steepest, max(steps) * TIP_SAMPLES)
    return PEAK_OVER_AVERAGE * steepest / tip_m_s


def _number(name: str, value: Any, low: float, high: float, *, low_open: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a number, not {value!r}")
    if (value <= low if low_open else value < low) or value > high:
        raise ValueError(f"{name} must be above {low} and at most {high}, not {value!r}")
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


def _after_the_stop(ended: str, stop: str) -> str:
    return {"answered": ended, "refused": "stop_refused"}.get(stop, "lost")


def _answered_by_the_arm(error: BaseException) -> bool:
    """True for the copy's ``KServerException``, built from an error frame the arm sent; anything else failed here."""
    from monorobot.hal.adapters.kinova_sdk.kortex_api.Exceptions.KServerException import KServerException

    return isinstance(error, KServerException)


def _text(name: str, value: Any, *, empty_ok: bool = False) -> str:
    if not isinstance(value, str) or (not empty_ok and not value.strip()):
        raise ValueError(f"{name} must be text{'' if empty_ok else ', not empty'}, not {value!r}")
    return value.strip() if name == "host" else value


class _Waiter:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.outcome: str | None = None
        self.reason = ""


class _KinovaGen3(ArmRobot, HoldsAtStop):
    MODEL: ClassVar[Model]
    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = False
    # A Lower ends at Retract, held there by the arm's controller.
    LOWER: ClassVar[str | None] = "hold"
    LOWER_MOST_S: ClassVar[float] = 120.0
    # Room for the arm's own interpolation profile, which is not confirmed.
    LOWER_CLEARANCE_M: ClassVar[float] = 0.02
    RPC_TIMEOUT_S = LONGEST_WAIT_S + 30.0
    DISCONNECT_TIMEOUT_S = 5.0
    TELEMETRY_HZ = 20.0

    @classmethod
    def capabilities_for(cls, model: Model) -> dict[str, Any]:
        return {
            "kind": "arm", "dof": model.dof, "has_gripper": True, "position_feedback": True,
            "max_reach_m": model.max_reach_m,
            "min_z_m": 0.0,
            **capability_limits(model.limits),
            "extras": {
                "joint_speed_rad_s": [JOINT_SPEED_CAP_RAD_S] * model.dof,
                "tip_speed_cap_m_s": TIP_SPEED_CAP_M_S,
                # Joints that turn without end: any angle is taken, normalised; the SafetyMonitor checks only finite.
                "continuous_joints": list(model.continuous),
                "interface": "Kortex API 2.8.0, the engine's copy, high-level actions only",
            },
        }

    def __init__(self, host: str, username: str = "admin", password: str = "admin") -> None:
        """``host``: the arm's address. ``username`` and ``password`` default to the factory login; the robot's
        settings keep them in plain text."""
        super().__init__()
        self.host = _text("host", host)
        self.username = _text("username", username)
        self.password = _text("password", password, empty_ok=True)
        self._link: link.KortexLink | None = None
        self._pb: Any = None
        self._handle: Any = None
        self._lost: str | None = None
        self._has_gripper = False
        self._brake = ""
        self._firmware = ""
        # Counted by every stop under _send_lock; a move that sees the count change ends with False.
        self._stops = 0
        # Set by every stop under _send_lock and cleared at connect; while set, a Lower sends nothing.
        self._stopped = False
        # Set by a user's stop and never cleared: no motion is sent after it.
        self._latched = False
        # Set when a move was stopped for turning a joint the long way round; no motion is sent until connect.
        self._held_long_way = False
        self._send_lock = threading.Lock()
        self._move_lock = threading.Lock()
        self._grip_lock = threading.Lock()
        self._waiter: _Waiter | None = None
        # Set when a Stop ended a move whose end or abort notice is still due, so that notice is dropped. Used under
        # _notice_lock, never _send_lock: notices come on the copy's receiving thread, which also brings Stop's answer.
        self._notice_lock = threading.Lock()
        self._owed: threading.Event | None = None
        self._moving = False
        self._gripping = False
        self._gripper_warned = False
        self._finger: float | None = None
        self._finger_read_at = 0.0
        self._finger_warned = False
        # Why the last move did not get there (see _lower_end_words), and a refusal's sub error code and words.
        self._ended: str | None = None
        self._refusal: tuple[str | None, str] = (None, "")
        # Why the last connect or Lower failed, in the window's words.
        self.lower_words: str | None = None
        self.motors_unreachable = False
        self.partly_released = False

    def _api_port(self) -> int:
        return link.API_PORT

    def _model_words(self) -> str:
        return f"{self.MODEL.name} at {self.host}"

    def _on_lost(self) -> None:
        self._lost = "the arm stopped answering"

    def _refuse(self, words: str, window_words: str) -> bool:
        logger.error("%s: %s", self._model_words(), words)
        self.lower_words = window_words
        return False

    def _session_words(self, exc: link.KortexError) -> str:
        if exc.sub_code in LOGIN_REFUSED:
            return WORDS_LOGIN if (self.username, self.password) == FACTORY_LOGIN else WORDS_LOGIN_SET
        if isinstance(exc.__cause__, ImportError):
            from monorobot.install_hints import missing

            return missing("kinova_gen3", why="Protobuf is not installed", checkout=WORDS_NO_PROTOBUF, end=".")
        if isinstance(exc.__cause__, OSError):
            return WORDS_NO_ANSWER
        return WORDS_SESSION_REFUSED

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        self.lower_words = None
        if self._latched:
            return self._refuse("stopped by the user: this driver does not start it again (start a new one)",
                                WORDS_LATCHED)
        # Forget an earlier stop under _send_lock and before closing the old session (which can wait on a dead arm),
        # so a stop that comes while this connects is kept.
        with self._send_lock:
            self._stopped = False
            self._held_long_way = False
        self._close()
        with self._notice_lock:
            self._owed = None
        session = link.KortexLink(self.host, self.username, self.password, port=self._api_port(),
                                  on_lost=self._on_lost)
        try:
            session.open()
        except link.KortexError as exc:
            words = self._session_words(exc)
            return self._refuse(f"{exc}; {LOG_LOGIN}" if words == WORDS_LOGIN else str(exc), words)
        try:
            ok = self._check(session)
        except Exception as exc:  # noqa: BLE001 - any failed read is a failed connect, said in words
            ok = self._refuse(f"reading the arm failed: {link.error_words(exc, session.pb)}", WORDS_UNREAD_AT_CONNECT)
        if not ok:
            session.close()
            return False
        self._link, self._pb, self._lost = session, session.pb, None
        self._finger, self._finger_read_at, self._finger_warned = None, 0.0, False
        logger.info("%s connected: firmware %s, %s, gripper %s", self._model_words(), self._firmware, self._brake,
                    "fitted" if self._has_gripper else "none")
        return True

    def _check(self, session: link.KortexLink) -> bool:
        """The checks of connect: each only reads, and nothing here moves the arm."""
        pb, base, options = session.pb, session.base, session.options()
        config = base.GetProductConfiguration(options=options)
        model = pb.Product.ModelId.Name(config.model) if config.model in pb.Product.ModelId.values() \
            else str(config.model)
        if model == MODEL_LITE:
            return self._refuse("this is a Gen3 lite, and the Gen3 lite is not supported yet", WORDS_LITE)
        if model != MODEL_GEN3:
            return self._refuse(f"this arm reports the model {model}, not a Gen3", WORDS_NOT_GEN3)
        if config.degree_of_freedom != self.MODEL.dof:
            other = f"kinova_gen3_{config.degree_of_freedom}dof"
            fix = f": add it as {other}." if other in (GEN3_6DOF.slug, GEN3_7DOF.slug) else "."
            return self._refuse(f"this Gen3 has {config.degree_of_freedom} joints, not {self.MODEL.dof}: add it as "
                                f"{other}", f"This Gen3 does not have {self.MODEL.dof} joints{fix}")
        bundle = base.GetFirmwareBundleVersions(options=options).main_bundle_version
        version = firmware_version(bundle)
        if version is None:
            return self._refuse(f"the arm's firmware version {bundle!r} could not be read: update the arm to "
                                f"firmware 2.8", WORDS_FIRMWARE_UNREAD)
        if version < LOWEST_FIRMWARE:
            return self._refuse(f"the arm runs firmware {bundle}: update the arm to firmware 2.8", WORDS_FIRMWARE_OLD)
        mode = pb.Base.ServoingMode.Name(base.GetServoingMode(options=options).servoing_mode)
        if mode != SERVOING_HIGH_LEVEL:
            return self._refuse(f"the arm is in {mode}; this driver needs single-level servoing (the arm's own "
                                f"high-level control). Set it in the maker's web app; the driver never changes it",
                                WORDS_SERVOING)
        state = pb.Common.ArmState.Name(base.GetArmState(options=options).active_state)
        if state == "ARMSTATE_IN_FAULT":
            return self._refuse("the arm reports a fault. Find its cause, then clear it with "
                                "scripts/check_kinova.py, which asks first; the driver never clears a fault",
                                WORDS_FAULT)
        if state != READY:
            return self._refuse(f"the arm is not ready to move ({state})", WORDS_NOT_READY)
        brake = pb.Product.BrakeType.Name(config.brake_type) if config.brake_type in pb.Product.BrakeType.values() \
            else str(config.brake_type)
        self._brake = f"brake type {brake}: {BRAKE_WORDS.get(brake, 'a brake type this driver does not know')}"
        logger.warning("%s reports %s", self._model_words(), self._brake)
        self._has_gripper = int(config.end_effector_type) in TWO_FINGER_GRIPPERS
        self._firmware = bundle
        self._handle = base.OnNotificationActionTopic(
            self._on_action, pb.Common.NotificationOptions(type=pb.Common.NOTIFICATION_TYPE_EVENT), options=options)
        angles = base.GetMeasuredJointAngles(options=options)
        if len(angles.joint_angles) != self.MODEL.dof:
            return self._refuse(f"the arm reported {len(angles.joint_angles)} joint angles, not {self.MODEL.dof}",
                                f"The arm did not report its {self.MODEL.dof} joint angles.")
        return True

    def _close(self) -> None:
        session, handle = self._link, self._handle
        self._link = None
        self._handle = None
        if session is None:
            return
        if handle is not None and session.base is not None:
            try:
                session.base.Unsubscribe(handle, options=session.options(link.CLOSE_S))
            except Exception as exc:  # noqa: BLE001 - closing goes on
                logger.debug("%s: unsubscribing: %s", self._model_words(), exc)
        session.close()

    def _do_disconnect(self) -> None:
        """Stop a running move or gripper command of this driver's, then close the session. Nothing else moves."""
        if self._link is None:
            return
        if self._moving or self._gripping:
            self.emergency_stop()
        self._close()

    def is_connected(self) -> bool:
        return self._link is not None and self._lost is None

    def emergency_stop(self) -> None:
        """Send the arm's ``Stop``: the move ends and the arm holds where it is on its own controller. Safe from any
        thread; a running move or gripper command returns False. The maker does not say whether ``Stop`` ends a
        gripper command, so a running one is also sent a speed of 0."""
        self._stop()

    def _stop(self) -> str:
        gripper_problem = None
        with self._send_lock:
            self._stops += 1
            self._stopped = True
            session = self._link
            if session is None or session.base is None:
                return "unanswered"
            waiter = self._waiter
            if self._moving and (waiter is None or waiter.outcome is None):
                self._owe_notice()
            outcome, problem = self._send_stop(session)
            # _gripping is set and cleared under this lock, so a gripper command already sent is always seen here
            # and one not yet sent sees the new count and is not sent.
            if self._gripping and self._has_gripper:
                try:
                    session.base.SendGripperCommand(self._gripper_still(), options=session.options(STOP_ANSWER_S))
                except Exception as exc:  # noqa: BLE001 - said below; the stop must not raise
                    gripper_problem = link.error_words(exc, self._pb)
            waiter = self._waiter
        if waiter is not None:
            waiter.done.set()
        if gripper_problem is not None:
            logger.error("%s: the gripper's stop was not answered (%s). Use the arm's own emergency stop.",
                         self._model_words(), gripper_problem)
        if outcome == "refused":
            logger.error("%s: the arm refused its Stop (%s). Use the arm's own emergency stop.", self._model_words(),
                         problem)
        elif outcome == "unanswered":
            logger.error("%s: the arm's Stop was not answered (%s). Use the arm's own emergency stop.",
                         self._model_words(), problem)
        else:
            logger.warning("%s: stopped; the arm holds where it is", self._model_words())
        return outcome

    def _send_stop(self, session: link.KortexLink) -> tuple[str, str | None]:
        """Send ``Stop`` and wait for its answer; the caller holds the send lock. Returns ``"answered"``, ``"refused"``
        (the arm answered with an error) or ``"unanswered"``, with the error's words."""
        try:
            session.base.Stop(options=session.options(STOP_ANSWER_S))
        except Exception as exc:  # noqa: BLE001 - the caller says it; a stop must not raise
            return ("refused" if _answered_by_the_arm(exc) else "unanswered"), link.error_words(exc, self._pb)
        return "answered", None

    def _owe_notice(self) -> None:
        with self._notice_lock:
            self._owed = threading.Event()

    def _owed_notice(self, stops: int) -> None:
        """Wait up to ``NOTICE_WAIT_S`` for the notice a stopped move still owes, so it does not end the next move."""
        with self._notice_lock:
            owed = self._owed
        if owed is None:
            return
        give_up = time.monotonic() + NOTICE_WAIT_S
        while not owed.wait(POLL_S):
            if self._latched or self._stops != stops:
                return
            if time.monotonic() >= give_up:
                break
        with self._notice_lock:
            if self._owed is owed:
                self._owed = None
                logger.debug("%s: the stopped move's notice did not come within %.1f s", self._model_words(),
                             NOTICE_WAIT_S)

    def _gripper_still(self) -> Any:
        """A speed-mode gripper command at speed 0, which should hold the fingers where they are (not confirmed)."""
        pb = self._pb
        command = pb.Base.GripperCommand(mode=pb.Base.GRIPPER_SPEED)
        command.gripper.finger.add(finger_identifier=1, value=0.0)
        return command

    def _hold_gripper(self, session: link.KortexLink) -> bool:
        """Send the gripper a speed of 0; True only when the arm answered it without error within ``STOP_ANSWER_S``."""
        from concurrent.futures import TimeoutError as NoAnswer

        with self._send_lock:
            if self._link is not session or session.base is None:
                return False
            answer = self._request(session, "SendGripperCommand", self._gripper_still())
        try:
            answer.result(timeout=STOP_ANSWER_S)
        except NoAnswer:
            return False
        except Exception as exc:  # noqa: BLE001 - said in the log; the caller says the gripper may still move
            logger.error("%s: the gripper's speed of 0 failed: %s", self._model_words(),
                         link.error_words(exc, self._pb))
            return False
        return True

    def _stop_and_latch(self) -> None:
        """Latch, then stop: from then on no motion is sent and connect is refused. Nothing unlatches."""
        self._latched = True
        self.emergency_stop()

    def _ready(self) -> link.KortexLink:
        session = self._link
        if session is None or session.base is None or self._lost is not None:
            why = f" ({self._lost})" if self._lost else ""
            raise RuntimeError(f"{self.MODEL.name} is not connected{why}; call connect() first")
        return session

    def _read(self, what: str, read: Callable[[Any, Any], Any]) -> Any:
        session = self._ready()
        try:
            return read(session.base, session.options())
        except Exception as exc:  # noqa: BLE001 - the copy's own classes, raised again as one
            raise RuntimeError(f"{self.MODEL.name}: reading {what} failed: {link.error_words(exc, self._pb)}") \
                from exc

    def get_joint_positions(self) -> list[float]:
        """Each joint's angle in radians in (-pi, pi]; the arm reports degrees from 0 to 360."""
        return [to_turn(v) for v in self._read_degrees()]

    def _read_degrees(self) -> list[float]:
        """Each joint's angle in degrees as the arm reports it, 0 to 360."""
        angles = self._read("the joints", lambda base, options: base.GetMeasuredJointAngles(options=options))
        by_id = {int(a.joint_identifier): float(a.value) for a in angles.joint_angles}
        if sorted(by_id) != list(range(self.MODEL.dof)):
            raise RuntimeError(f"{self.MODEL.name}: the arm reported joints {sorted(by_id)}, not 0 to "
                               f"{self.MODEL.dof - 1}")
        return [by_id[i] for i in range(self.MODEL.dof)]

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The flange's position (m) and quaternion (qx, qy, qz, qw) in the base frame, by forward kinematics of the
        maker's description (the flange, not a gripper's fingertips)."""
        from monorobot.hal.kinematics import xyz_quat_from_pose

        position, quaternion = xyz_quat_from_pose(kinematics(self.MODEL).fk(self.get_joint_positions()))
        return np.asarray(position, dtype=float), np.asarray(quaternion, dtype=float)

    def get_arm_state(self) -> str:
        """The arm's state as the maker names it (``ARMSTATE_SERVOING_READY``, ``ARMSTATE_IN_FAULT``, ...)."""
        info = self._read("the arm's state", lambda base, options: base.GetArmState(options=options))
        return str(self._pb.Common.ArmState.Name(info.active_state))

    def get_servoing_mode(self) -> str:
        """The arm's servoing mode as the maker names it; this driver needs ``SINGLE_LEVEL_SERVOING``."""
        info = self._read("the servoing mode", lambda base, options: base.GetServoingMode(options=options))
        return str(self._pb.Base.ServoingMode.Name(info.servoing_mode))

    def get_firmware(self) -> str:
        """The arm's firmware bundle version, as read at connect."""
        self._ready()
        return self._firmware

    def get_brake_type(self) -> str:
        """The brake type the arm reported at connect, in words."""
        self._ready()
        return self._brake

    def has_gripper(self) -> bool:
        """True when the arm reports one of the maker's two-finger grippers fitted."""
        self._ready()
        return self._has_gripper

    def _finger_position(self, fresh: bool = False) -> float:
        """The gripper's position, 0 open to 1 closed, cached for ``GRIPPER_READ_EVERY_S`` unless ``fresh``. A failed
        read returns the cached value, or raises when there is none or ``fresh`` is set."""
        now = time.monotonic()
        kept = self._finger
        if kept is not None and not fresh and now - self._finger_read_at < GRIPPER_READ_EVERY_S:
            return kept
        try:
            read = self._read_finger()
        except RuntimeError as exc:
            if fresh or kept is None:
                raise
            if not self._finger_warned:
                self._finger_warned = True
                logger.warning("%s: reading the gripper failed (%s); the last position read is kept",
                               self._model_words(), exc)
            return kept
        self._finger, self._finger_read_at = read, now
        return read

    def _read_finger(self) -> float:
        pb = self._pb
        gripper = self._read("the gripper", lambda base, options: base.GetMeasuredGripperMovement(
            pb.Base.GripperRequest(mode=pb.Base.GRIPPER_POSITION), options=options))
        if not gripper.finger:
            raise RuntimeError(f"{self.MODEL.name}: the arm reported no finger for the gripper")
        return min(1.0, max(0.0, float(gripper.finger[0].value)))

    def get_telemetry(self) -> TelemetryFrame:
        joints = self.get_joint_positions()
        from monorobot.hal.kinematics import xyz_quat_from_pose

        position, quaternion = xyz_quat_from_pose(kinematics(self.MODEL).fk(joints))
        closed = self._finger_position() if self._has_gripper else 0.0
        return TelemetryFrame(ts=time.time(), robot=self.MODEL.slug, joints=joints,
                              pose=[*map(float, position), *map(float, quaternion)], gripper=closed,
                              is_moving=self._moving or self._gripping)

    def _on_action(self, note: Any) -> None:
        """The arm's action notification, on the copy's receiving thread. The first end or abort after a Stop ended a
        move belongs to that move and is dropped."""
        if self._pb is None:
            return
        event = self._pb.Base.ActionEvent.Name(note.action_event)
        if event not in ("ACTION_END", "ACTION_ABORT"):
            return
        with self._notice_lock:
            owed, self._owed = self._owed, None
        if owed is not None:
            owed.set()
            return
        waiter = self._waiter
        if waiter is None:
            return
        if event == "ACTION_END":
            waiter.outcome = "end"
        elif event == "ACTION_ABORT":
            waiter.outcome = "abort"
            try:
                waiter.reason = self._pb.Errors.SubErrorCodes.Name(note.abort_details)
            except ValueError:
                waiter.reason = str(note.abort_details)
        waiter.done.set()

    def _refused_by_latch(self, what: str) -> bool:
        if self._latched:
            logger.warning("%s: %s not sent: the arm was stopped by the user", self.MODEL.name, what)
            return True
        if self._held_long_way:
            logger.warning("%s: %s not sent: %s", self.MODEL.name, what, WORDS_WRONG_WAY)
            return True
        return False

    def _one(self, lock: threading.Lock, what: str) -> threading.Lock:
        if not lock.acquire(blocking=False):
            raise RuntimeError(f"{self.MODEL.name} is already moving its {what}: one move at a time")
        return lock

    def _joint_target(self, joints: Any, what: str = "joints") -> tuple[float, ...]:
        """The goal checked against the limited joints' limits; a continuous joint takes any angle, normalised into
        (-pi, pi]."""
        target = tuple(normalised(v) if i in self.MODEL.continuous else v
                       for i, v in enumerate(_finite(joints, self.MODEL.dof, what)))
        for i, (value, (lo, hi)) in enumerate(zip(target, self.MODEL.limits, strict=True)):
            if i not in self.MODEL.continuous and not lo <= value <= hi:
                raise ValueError(f"{what}: joint {i} ({self.MODEL.joint_names[i]}) at {value:.4f} rad is outside "
                                 f"{lo:.4f}..{hi:.4f}")
        return target

    def _command_degrees(self, goal: Sequence[float], reading: Sequence[float]) -> list[float]:
        """The angles a ReachJointAngles is sent, in degrees 0 to 360, from the goal (radians) and the arm's fresh
        ``reading`` (degrees, as reported). A continuous joint within ``SAME_ANGLE_DEG`` of its reading is sent the
        reading itself, so it does not move at all; any other goes to reading plus the short way round."""
        out = []
        for i, value in enumerate(goal):
            if i not in self.MODEL.continuous:
                out.append(to_degrees(value))
                continue
            short = short_way_deg(reading[i], math.degrees(value))
            out.append(float(reading[i]) if abs(short) < SAME_ANGLE_DEG else wrap_deg(reading[i] + short))
        return out

    def _action(self, degrees: Sequence[float], seconds: float) -> Any:
        pb = self._pb
        action = pb.Base.Action(name="monorobot reach joint angles")
        reach = action.reach_joint_angles
        for i, value in enumerate(degrees):
            reach.joint_angles.joint_angles.add(joint_identifier=i, value=float(value))
        # A duration, not a speed: the maker's .proto gives the speed constraint in metres per second.
        reach.constraint.type = pb.Base.JOINT_CONSTRAINT_DURATION
        reach.constraint.value = float(seconds)
        return action

    def _request(self, session: link.KortexLink, call: str, message: Any) -> Any:
        """Write one request and return its answer's future without waiting, as the copy's ``ExecuteAction`` and
        ``SendGripperCommand`` do through ``router.send``. A failed write gives a failed future."""
        from concurrent.futures import Future

        from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.client_stubs.BaseClientRpc import BaseFunctionUid

        try:
            base = session.base
            return base.router.send(message.SerializeToString(), base.serviceVersion, BaseFunctionUid[f"uid{call}"],
                                    0, session.options())
        except Exception as exc:  # noqa: BLE001 - the caller says it, as an answer that failed
            failed: Future[Any] = Future()
            failed.set_exception(exc)
            return failed

    def _answer(self, answer: Any, stops: int,
                told: threading.Event | None = None) -> tuple[str, BaseException | None]:
        """Wait, outside the send lock, for the answer to a request just written: ``"taken"`` (or ``told`` is set),
        ``"stopped"``, ``"refused"`` with the error, or ``"unanswered"`` after ``link.ANSWER_S``."""
        from concurrent.futures import wait

        give_up = time.monotonic() + link.ANSWER_S
        while not answer.done():
            if self._latched or self._stops != stops:
                return "stopped", None
            if told is not None and told.is_set():
                return "taken", None
            if time.monotonic() >= give_up:
                return "unanswered", None
            wait([answer], timeout=POLL_S)
        error = answer.exception()
        return ("taken", None) if error is None else ("refused", error)

    def _run(self, goal: Sequence[float], seconds: float, stops: int,
             reading: Sequence[float] | None = None) -> bool:
        """Send one ReachJointAngles unless a stop came since ``stops`` and wait for its end. True when the arm reads
        at the goal. ``reading``: the arm's joints in degrees as just read, or None to read them here.

        Which way round the arm takes a continuous joint to its target is not in the maker's documents (the Kortex
        API says only "Position (in degrees)"; the maker's ROS simulator, as read, wraps each goal into -180..180 and
        keeps the joint's turn count, which would cross 180 degrees the long way). So the driver sends the target as
        the reading plus the short way round, and watches every continuous joint while the arm moves: one that goes
        ``WRONG_WAY_RAD`` the wrong way, or past its goal, is taking the long way, and the arm is sent its Stop."""
        if reading is None:
            try:
                reading = self._read_degrees()
            except RuntimeError as exc:
                logger.error("%s: %s", self._model_words(), exc)
                self._ended = "unread"
                return False
        degrees = self._command_degrees(goal, reading)
        start = [to_turn(v) for v in reading]
        ways = {i: math.radians(short_way_deg(reading[i], degrees[i])) for i in self.MODEL.continuous}
        waiter = _Waiter()
        action = self._action(degrees, seconds)
        self._ended, self._refusal = "stopped", (None, "")
        self._owed_notice(stops)
        try:
            with self._send_lock:
                session = self._link
                if self._latched or self._held_long_way or self._stops != stops or session is None or \
                        session.base is None:
                    return False
                self._waiter = waiter
                # Marked before the send, so a disconnect while the arm takes the goal stops it.
                self._moving = True
                # Only the write is under the lock, so a Stop never waits for the arm's answer to the move.
                answer = self._request(session, "ExecuteAction", action)
            taken, error = self._answer(answer, stops, waiter.done)
            if taken == "stopped":
                return False
            if taken == "unanswered":
                # The arm may have taken the move all the same, so it is sent its Stop.
                logger.error("%s: the arm did not answer the move; stopping it", self._model_words())
                self._ended = _after_the_stop("unanswered", self._stop())
                return False
            if error is not None:
                problem = link.error_words(error, self._pb)
                if not _answered_by_the_arm(error):
                    logger.error("%s: the move could not be sent: %s", self._model_words(), problem)
                    self._ended = "unsent"
                    return False
                self._refusal = (link.sub_code_name(error, self._pb), problem)
                logger.error("%s: the arm refused the move: %s", self._model_words(), problem)
                self._ended = "refused"
                return False
            deadline = time.monotonic() + min(1.5 * seconds + 5.0, LONGEST_WAIT_S)
            while not waiter.done.wait(POLL_S):
                if self._latched or self._stops != stops:
                    return False
                if self._lost is not None or self._link is not session:
                    logger.error("%s: %s during the move", self._model_words(), self._lost or "the session closed")
                    self._ended = "lost"
                    return False
                if time.monotonic() > deadline:
                    logger.error("%s: the move took too long; stopping it", self._model_words())
                    self._ended = _after_the_stop("late", self._stop())
                    return False
                wrong = self._wrong_way(start, ways)
                if wrong is not None:
                    # Held before the Stop, so an app that tries the move again cannot creep the joint round.
                    self._held_long_way = True
                    logger.error("%s: joint %d is turning the long way round (%s); stopping it and holding it until "
                                 "it is connected again", self._model_words(), wrong[0] + 1, wrong[1])
                    self._ended = _after_the_stop("wrong_way", self._stop_after_notice())
                    return False
            if self._latched or self._stops != stops:
                return False
            if waiter.outcome != "end":
                logger.error("%s: the arm aborted the move (%s)", self._model_words(), waiter.reason or "no reason")
                # The notice may be a late one for an earlier stopped move while the arm goes on with this one.
                self._ended = _after_the_stop("abort", self._stop_after_notice())
                self._refusal = (waiter.reason or None, waiter.reason or "no reason")
                return False
        finally:
            self._moving = False
            with self._send_lock:
                if self._waiter is waiter:
                    self._waiter = None
        there = self.get_joint_positions()
        off = max(abs(math.remainder(a - b, 2 * math.pi)) for a, b in zip(goal, there, strict=True))
        if off > JOINT_TOLERANCE_RAD:
            logger.error("%s: the move ended %.3f rad away from its goal", self._model_words(), off)
            self._ended = _after_the_stop("off", self._stop_after_notice())
            return False
        self._ended = None
        return True

    @property
    def stopped_the_long_way(self) -> bool:
        """True when a move was stopped because a continuous joint began to turn the long way round: no motion is
        sent until the next connect."""
        return self._held_long_way

    def _wrong_way(self, start: Sequence[float], ways: dict[int, float]) -> tuple[int, str] | None:
        """The first continuous joint read the wrong way from ``start`` (radians) on its planned short ``ways``
        (radians, signed), with words for the log; None when all are on their way or the read failed. Only a way
        within ``WRONG_WAY_RAD`` of half a turn is not watched: either way round is then about as long."""
        try:
            now = self.get_joint_positions()
        except RuntimeError as exc:
            logger.debug("%s: a read during the move failed: %s", self._model_words(), exc)
            return None
        for i, way in ways.items():
            if abs(way) > math.pi - WRONG_WAY_RAD:
                continue
            gone = math.remainder(now[i] - start[i], 2 * math.pi)
            sign = 1.0 if way >= 0 else -1.0
            if sign * gone < -WRONG_WAY_RAD or sign * (gone - way) > WRONG_WAY_RAD:
                return i, (f"planned {math.degrees(way):+.1f} degrees, it has turned {math.degrees(gone):+.1f}")
        return None

    def _stop_after_notice(self) -> str:
        """Send the arm its ``Stop`` after a move ended False on a notice; returns as ``_send_stop`` does.

        The answer to ``ExecuteAction`` carries no handle, so a notice cannot be tied to its move: this one may be a
        late one for an earlier stopped move. This Stop is not a user's: it is not counted and a Lower may still run."""
        with self._send_lock:
            session = self._link
            if session is None or session.base is None:
                return "unanswered"
            self._owe_notice()
            outcome, problem = self._send_stop(session)
            waiter = self._waiter
        if waiter is not None:
            waiter.done.set()
        if outcome == "refused":
            logger.error("%s: the arm refused the Stop sent after the notice (%s)", self._model_words(), problem)
        elif outcome == "unanswered":
            logger.error("%s: the arm's Stop was not answered (%s). Use the arm's own emergency stop.",
                         self._model_words(), problem)
        return outcome

    def _seconds(self, seconds: float) -> float:
        if seconds > MAX_MOVE_S:
            raise ValueError(f"this move would take about {seconds:.0f} s, more than {MAX_MOVE_S:.0f} s: raise speed "
                             f"or move a shorter way")
        return max(SHORTEST_MOVE_S, seconds)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move every joint to ``joints`` (radians) with one ``ReachJointAngles``. ``speed``: 0..1 of the joint speed
        cap (half the maker's 0.8727 rad/s). Blocks until there (True) or stopped or aborted (False)."""
        target = self._joint_target(joints)
        share = _number("speed", speed, 0.0, 1.0)
        if self._refused_by_latch("move_joints"):
            return False
        # Counted before anything is read, so a stop during the read ends this move too.
        stops = self._stops
        lock = self._one(self._move_lock, "arm")
        try:
            # The fresh reading both times the move and is what a continuous joint barely moving is sent.
            reading = self._read_degrees()
            start = [to_turn(v) for v in reading]
            seconds = self._seconds(joint_seconds(self.MODEL, start, target, share))
            return self._run(target, seconds, stops, reading)
        finally:
            lock.release()

    def move_to_home(self) -> bool:
        """``move_joints`` to every joint at 0 (the arm upright) at half speed."""
        return self.move_joints([0.0] * self.MODEL.dof, speed=0.5)

    def solve(self, position: Sequence[float], orientation: Sequence[float] | None,
              start: Sequence[float]) -> list[float]:
        """The joints that put the flange at ``position`` (and ``orientation``), solved from ``start`` within the
        limits. Raises ValueError when there is none."""
        from monorobot.hal.kinematics import pose_from_xyz_quat

        chain = kinematics(self.MODEL)
        # The solver must start strictly inside the limits.
        first = [min(max(v, lo + 1e-6), hi - 1e-6) for v, (lo, hi) in zip(start, self.MODEL.limits, strict=True)]
        target = pose_from_xyz_quat(position, orientation)
        joints, _, error = chain.ik_converge(target, first, orientation_weight=1.0 if orientation is not None else 0.0,
                                             pos_tol_m=POSE_TOLERANCE_M)
        joints = [float(v) for v in joints]
        if error > POSE_TOLERANCE_M:
            raise ValueError(f"{self.MODEL.name} cannot reach {tuple(position)} within its joint limits (off by "
                             f"{error:.3f} m)")
        if orientation is not None:
            reached = chain.fk(joints)[:3, :3]
            turn = float(np.arccos(np.clip((np.trace(reached.T @ target[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
            if turn > ORIENTATION_TOLERANCE_RAD:
                raise ValueError(f"{self.MODEL.name} cannot reach that orientation at {tuple(position)} within its "
                                 f"joint limits (off by {turn:.3f} rad)")
        for i, (value, (lo, hi)) in enumerate(zip(joints, self.MODEL.limits, strict=True)):
            if i in self.MODEL.continuous:
                joints[i] = normalised(value)
            elif not lo <= value <= hi:
                raise ValueError(f"the solution puts joint {i} at {value:.4f} rad, outside {lo:.4f}..{hi:.4f}")
        return joints

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float = 0.1,
    ) -> bool:
        """Move the flange to ``position`` (metres, base frame) and ``orientation`` (qx, qy, qz, qw; None for position
        only): the joints are solved on the maker's description and sent as one ``ReachJointAngles`` with a
        duration. ``speed``: the tip's top speed in m/s, at most 0.25 m/s. The tip's path is not a straight line."""
        xyz = _finite(position, 3, "position")
        quat = None if orientation is None else _finite(orientation, 4, "orientation")
        if quat is not None:
            norm = math.sqrt(sum(v * v for v in quat))
            if norm < 1e-9:
                raise ValueError("orientation is not a rotation: its quaternion is all zeros")
            quat = tuple(v / norm for v in quat)
        tip = min(_number("speed", speed, 0.0, math.inf), TIP_SPEED_CAP_M_S)
        distance = math.dist((0.0, 0.0, 0.0), xyz)
        if distance > self.MODEL.max_reach_m:
            raise ValueError(f"{xyz} is {distance:.3f} m from the base, past the {self.MODEL.name}'s reach")
        if xyz[2] < 0.0:
            raise ValueError(f"z = {xyz[2]:.3f} m is below the plane the base stands on")
        if self._refused_by_latch("move_to_pose"):
            return False
        stops = self._stops
        lock = self._one(self._move_lock, "arm")
        try:
            reading = self._read_degrees()
            start = [to_turn(v) for v in reading]
            goal = self.solve(xyz, quat, start)
            seconds = self._seconds(max(joint_seconds(self.MODEL, start, goal, 1.0),
                                        tip_seconds(self.MODEL, start, goal, tip)))
            if not self._run(goal, seconds, stops, reading):
                return False
            reached = kinematics(self.MODEL).fk(self.get_joint_positions())[:3, 3]
            if math.dist(xyz, reached) > POSE_TOLERANCE_M + JOINT_TOLERANCE_RAD * self.MODEL.max_reach_m:
                logger.error("%s: the move ended away from the pose", self._model_words())
                return False
            return True
        finally:
            lock.release()

    def plan_lower(self, start: Sequence[float]) -> list[tuple[float, ...]]:
        """The joint goals of a Lower from ``start`` to Retract, checked both ways round every endless joint: the
        driver stops a joint that starts the long way, but only a few degrees in, so a Lower whose long way is blocked
        is refused all the same. Raises ``RestPathBlocked`` when the
        way is blocked."""
        path = plan_rest_path(kinematics(self.MODEL), start, self.MODEL.retract, frames=self.MODEL.lower_frames,
                              limits=self.MODEL.limits, endless=self.MODEL.continuous,
                              clearance_m=self.LOWER_CLEARANCE_M)
        return [tuple(float(v) for v in goal) for goal in path]

    def lower_to_rest(self) -> bool:
        """Move slowly to the maker's Retract pose, where the arm's controller holds it while it has power. True at
        Retract; False with ``lower_words`` otherwise. A Stop since connect means nothing is sent. The session is
        always closed afterwards."""
        self.lower_words = None
        try:
            return self._lower()
        finally:
            self._close()

    def _lower_failed(self, words: str) -> bool:
        self.lower_words = words
        logger.error("%s: no Lower: %s", self._model_words(), words)
        return False

    def _lower(self) -> bool:
        # Read under _send_lock in one step, so a Stop either shows here or changes the count the move checks.
        with self._send_lock:
            stopped = self._stopped or self._latched
            held = self._held_long_way
            stops = self._stops
        if held:
            return self._lower_failed(WORDS_WRONG_WAY)
        if stopped:
            logger.warning("%s: a Stop came before the Lower began, so nothing is sent", self._model_words())
            return self._lower_failed(WORDS_STOPPED)
        lock = self._one(self._move_lock, "arm")
        try:
            try:
                reading = self._read_degrees()
            except RuntimeError as exc:
                logger.error("%s: %s", self._model_words(), exc)
                return self._lower_failed(WORDS_UNREAD)
            start = [to_turn(v) for v in reading]
            try:
                path = self.plan_lower(start)
            except RestPathBlocked as blocked:
                logger.error("%s: %s", self._model_words(), blocked)
                return self._lower_failed(sentence(blocked.words))
            here: Sequence[float] = start
            for count, goal in enumerate(path):
                seconds = self._seconds(joint_seconds(self.MODEL, here, goal, LOWER_SHARE))
                if not self._run(goal, seconds, stops, reading if count == 0 else None):
                    return self._lower_failed(self._lower_end_words(first=count == 0))
                here = goal
            logger.info("%s: lowered to Retract; its controller holds it there", self._model_words())
            return True
        finally:
            lock.release()

    def _lower_end_words(self, first: bool) -> str:
        ended = self._ended
        sub, _ = self._refusal
        # Another session in control (its web app or a gamepad) shows only as this refusal of the first move.
        if ended in ("refused", "abort", "stop_refused") and sub == "SESSION_NOT_IN_CONTROL" and first:
            return WORDS_ANOTHER_SESSION
        return {"refused": WORDS_REFUSED, "abort": WORDS_ABORT, "unanswered": WORDS_UNANSWERED, "lost": WORDS_LOST,
                "late": WORDS_LATE, "off": WORDS_OFF, "unsent": WORDS_NOT_SENT, "unread": WORDS_UNREAD,
                "wrong_way": WORDS_WRONG_WAY,
                "stop_refused": WORDS_STOP_REFUSED}.get(ended or "", WORDS_STOPPED)

    def _no_gripper(self) -> bool:
        if not self._gripper_warned:
            self._gripper_warned = True
            logger.warning("%s: the arm reports no gripper fitted: gripper calls do nothing and return False",
                           self._model_words())
        return False

    def _grip(self, what: str, goal: float) -> bool:
        """Send one position command; True when the fingers reach ``goal`` or stay still on something."""
        if self._refused_by_latch(what):
            return False
        stops = self._stops
        self._ready()
        if not self._has_gripper:
            return self._no_gripper()
        lock = self._one(self._grip_lock, "gripper")
        pb = self._pb
        try:
            with self._send_lock:
                session = self._link
                if self._latched or self._stops != stops or session is None or session.base is None:
                    return False
                command = pb.Base.GripperCommand(mode=pb.Base.GRIPPER_POSITION)
                command.gripper.finger.add(finger_identifier=1, value=goal)
                self._gripping = True
                # Only the write is under the lock, as in _run.
                answer = self._request(session, "SendGripperCommand", command)
            taken, error = self._answer(answer, stops)
            if taken == "stopped":
                return False
            if taken == "unanswered":
                # The arm may have taken the command all the same, so the fingers are sent a speed of 0.
                if self._hold_gripper(session):
                    logger.error("%s: the arm did not answer %s, so the gripper was sent a speed of 0 and holds where "
                                 "it is", self._model_words(), what)
                else:
                    logger.error("%s: the arm did not answer %s, nor the gripper's speed of 0 sent after it: the "
                                 "fingers may still move. Use the arm's own emergency stop.", self._model_words(), what)
                return False
            if error is not None:
                logger.error("%s: %s was not sent: %s", self._model_words(), what, link.error_words(error, pb))
                return False
            sent = time.monotonic()
            last, still_since = None, sent
            while True:
                if self._latched or self._stops != stops or self._link is not session:
                    return False
                now = time.monotonic()
                position = self._finger_position(fresh=True)
                if abs(position - goal) <= GRIPPER_TOLERANCE:
                    return True
                if last is None or abs(position - last) > GRIPPER_TOLERANCE / 5:
                    last, still_since = position, now
                elif now - sent >= GRIPPER_START_S and now - still_since >= GRIPPER_STILL_S:
                    return True
                if now - sent > GRIPPER_WAIT_S:
                    logger.error("%s: %s took more than %.0f s", self._model_words(), what, GRIPPER_WAIT_S)
                    return False
                time.sleep(POLL_S)
        finally:
            # Cleared under the send lock, so a stop that has counted still finds this command running.
            with self._send_lock:
                self._gripping = False
            lock.release()

    def gripper_open(self, width: float | None = None) -> bool:
        """Open the gripper fully. ``width`` must be None: the gripper's stroke is not known here."""
        if width is not None:
            if isinstance(width, bool) or not isinstance(width, (int, float)) or not math.isfinite(width):
                raise ValueError(f"width must be None or a number, not {width!r}")
            raise ValueError("this driver opens the gripper fully only: call gripper_open() with no width")
        return self._grip("gripper_open", 0.0)

    def gripper_close(self, force: float = 10.0) -> bool:
        """Close until shut or the fingers stop on something. ``force`` is checked but not sent: position mode closes
        with the gripper's own force."""
        _number("force", force, 0.0, math.inf)
        return self._grip("gripper_close", 1.0)

    def gripper_get_width(self) -> float:
        """The opening, 0.0 closed to 1.0 open. RuntimeError with no gripper fitted."""
        self._ready()
        if not self._has_gripper:
            raise RuntimeError(f"{self.MODEL.name}: the arm reports no gripper fitted")
        return 1.0 - self._finger_position(fresh=True)


class KinovaGen3Adapter(_KinovaGen3):
    """A Kinova Gen3 with 7 joints. Preview: not yet run on a real robot."""

    MODEL = GEN3_7DOF
    CAPABILITIES: ClassVar[dict[str, Any]] = _KinovaGen3.capabilities_for(GEN3_7DOF)


class KinovaGen3SixAdapter(_KinovaGen3):
    """A Kinova Gen3 with 6 joints. Preview: not yet run on a real robot."""

    MODEL = GEN3_6DOF
    CAPABILITIES: ClassVar[dict[str, Any]] = _KinovaGen3.capabilities_for(GEN3_6DOF)


__all__ = [
    "CONTINUOUS_6DOF", "CONTINUOUS_7DOF", "GEN3_6DOF", "GEN3_7DOF", "JOINT_SPEED_CAP_RAD_S", "JOINT_SPEED_LIMIT_RAD_S",
    "KinovaGen3Adapter", "KinovaGen3SixAdapter", "LOWER_FRAMES_6DOF", "LOWER_FRAMES_7DOF", "MARGIN_RAD", "Model",
    "PEAK_OVER_AVERAGE", "RETRACT_6DOF_RAD", "RETRACT_7DOF_RAD", "TIP_SPEED_CAP_M_S", "URDF_6DOF_RAD", "URDF_7DOF_RAD",
    "firmware_version", "inside", "joint_lines", "joint_seconds", "kinematics", "normalised", "sentence",
    "short_way_deg", "tip_seconds", "to_degrees", "to_turn", "wrap_deg",
]
