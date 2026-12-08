"""SoftBank Pepper 1.8 wheeled-humanoid adapter, driven through NAOqi (LibQi ``qi`` bindings).

NAOqi hands use 0 for closed and 1 for open; ``TelemetryFrame.gripper`` is the inverse.
"""

from __future__ import annotations

import functools
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from monorobot.hal.base import ManipulatorMixin, WheeledHumanoidRobot
from monorobot.hal.protocol import TelemetryFrame
from monorobot.install_hints import install_hint

logger = logging.getLogger(__name__)

HEAD_JOINTS = ["HeadYaw", "HeadPitch"]
LEFT_ARM_JOINTS = ["LShoulderPitch", "LShoulderRoll", "LElbowYaw", "LElbowRoll", "LWristYaw"]
RIGHT_ARM_JOINTS = ["RShoulderPitch", "RShoulderRoll", "RElbowYaw", "RElbowRoll", "RWristYaw"]
HAND_JOINTS = ["LHand", "RHand"]
LEG_JOINTS = ["HipRoll", "HipPitch", "KneePitch"]

# The wheels are velocity-only, so they are not listed.
ALL_BODY_JOINTS = (
    HEAD_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS + HAND_JOINTS + LEG_JOINTS
)

TELEMETRY_JOINTS = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS

# Read from a live Pepper with ALMotion.getLimits. Radians; hands are 0 to 1.
JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "HeadYaw": (-2.0857, 2.0857),
    "HeadPitch": (-0.7069, 0.4451),
    "LShoulderPitch": (-2.0857, 2.0857),
    "LShoulderRoll": (0.0087, 1.5621),
    "LElbowYaw": (-2.0857, 2.0857),
    "LElbowRoll": (-1.5621, -0.0087),
    "LWristYaw": (-1.8239, 1.8239),
    "LHand": (0.0200, 0.9800),
    "HipRoll": (-0.5149, 0.5149),
    "HipPitch": (-1.0385, 1.0385),
    "KneePitch": (-0.5149, 0.5149),
    "RShoulderPitch": (-2.0857, 2.0857),
    "RShoulderRoll": (-1.5621, -0.0087),
    "RElbowYaw": (-2.0857, 2.0857),
    "RElbowRoll": (0.0087, 1.5621),
    "RWristYaw": (-1.8239, 1.8239),
    "RHand": (0.0200, 0.9800),
}

TELEMETRY_LIMITS_LO = [JOINT_LIMITS[j][0] for j in TELEMETRY_JOINTS]
TELEMETRY_LIMITS_HI = [JOINT_LIMITS[j][1] for j in TELEMETRY_JOINTS]

ARM_LIMITS: dict[str, dict[str, list[float]]] = {
    side: {
        "joint_limits_lo": [JOINT_LIMITS[j][0] for j in joints],
        "joint_limits_hi": [JOINT_LIMITS[j][1] for j in joints],
    }
    for side, joints in (("left", LEFT_ARM_JOINTS), ("right", RIGHT_ARM_JOINTS))
}

# Limits from the Pepper 1.8 spec sheet.
MAX_BASE_SPEED_M_S = 0.35
MAX_BASE_YAW_RAD_S = 1.0
DEFAULT_JOINT_SPEED = 0.2        # fraction of max velocity (NAOqi units)

FRAME_TORSO = 0

# ALVideoDevice camera ids, resolutions and colour space.
CAMERA_TOP = 0
CAMERA_BOTTOM = 1
CAMERA_DEPTH = 2
RESOLUTION_QVGA = 1    # 320x240
RESOLUTION_VGA = 2     # 640x480
COLOR_SPACE_RGB = 11

# Stays under the 30 s call timeout of an isolated robot, so a long sentence never marks it stalled.
_SAY_WAIT_MAX_S = 25.0

# Each gesture is the NAOqi 2.5 default animation tag of the same name.
GESTURES: dict[str, str] = {
    name: name
    for name in ("hello", "yes", "no", "explain", "you", "me", "here", "there", "think", "show", "happy", "bow")
}
EYE_COLORS: dict[str, tuple[float, float, float]] = {
    "off": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
    "blue": (0.0, 0.3, 1.0),
    "green": (0.0, 1.0, 0.2),
    "yellow": (1.0, 0.85, 0.0),
    "orange": (1.0, 0.45, 0.0),
    "red": (1.0, 0.0, 0.0),
    "purple": (0.6, 0.0, 1.0),
}
# Keyed by the sensor names ALTouch.getStatus() gives.
TOUCH_SENSORS: dict[str, str] = {
    "Head/Touch/Front": "head_front",
    "Head/Touch/Middle": "head_middle",
    "Head/Touch/Rear": "head_rear",
    "LHand/Touch/Back": "hand_left",
    "RHand/Touch/Back": "hand_right",
    "Bumper/Back": "bumper_back",
}
WATCHER_NAME = "monorobot"
PEOPLE_EXTRACTORS = ("ALPeoplePerception", "ALEngagementZones", "ALGazeAnalysis")
ZONE1_DISTANCE_M = 1.2
MAX_SAY_CHARS = 500
HEAD_SPEED_MIN, HEAD_SPEED_MAX = 0.05, 0.3


class PepperServiceMissing(RuntimeError):
    def __init__(self, service: str) -> None:
        super().__init__(f"Pepper has no {service} service, so this can't be done on this robot")
        self.service = service


def _speech_text(text: str) -> str:
    """Strip ``^`` and ``\\``, which start NAOqi tags."""
    return str(text).replace("^", "").replace("\\", "").strip()[:MAX_SAY_CHARS]


def _clip_speed(speed: float | None, default: float) -> float:
    return float(np.clip(speed if speed is not None else default, 0.0, 1.0))


class PepperAdapter(WheeledHumanoidRobot):
    """Pepper 1.8. The ManipulatorMixin methods drive the left arm; ``get_right_arm()`` drives the right.

    ``ip``: press the button behind Pepper's head to hear it. ``disable_autolife`` turns ALAutonomousLife off
    on connect, since its behaviours override commands. ``joint_speed`` and ``posture_speed`` are 0 to 1.
    """

    CAPABILITIES: dict[str, Any] = {
        "max_reach_m": 0.60,
        "min_z_m": 0.0,
        "dof": 10,
        "has_gripper": True,
        "position_feedback": True,

        "max_base_speed_m_s": MAX_BASE_SPEED_M_S,
        "max_vyaw_rad_s": MAX_BASE_YAW_RAD_S,

        "joint_limits_lo": TELEMETRY_LIMITS_LO,
        "joint_limits_hi": TELEMETRY_LIMITS_HI,
        "arms": ARM_LIMITS,
        "main_arm": "left",

        "extras": {
            "robot_model": "Pepper 1.8",
            "sensors": ["cameras_top_bottom_depth", "touch_head_hands", "sonar", "laser", "battery"],
            "speech": True,
            "tablet": True,
            "leds": True,
            "wheels": 3,
            "autonomous_life_disabled_on_connect": True,
        },
    }

    # wakeUp() and rest() are whole-body posture changes. Estimates, not timed on a robot.
    READY_TIMEOUT_S = 40.0
    DISCONNECT_TIMEOUT_S = 15.0
    # Each telemetry reading is four NAOqi calls over Wi-Fi.
    TELEMETRY_HZ = 10.0

    def __init__(
        self,
        ip: str,
        port: int = 9559,
        disable_autolife: bool = True,
        joint_speed: float = DEFAULT_JOINT_SPEED,
        posture_speed: float = 0.5,
        max_linear_speed_m_s: float = MAX_BASE_SPEED_M_S,
        max_yaw_speed_rad_s: float = MAX_BASE_YAW_RAD_S,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.ip = ip
        self.port = port
        self.disable_autolife = disable_autolife
        self.joint_speed = float(np.clip(joint_speed, 0.0, 1.0))
        self.posture_speed = float(np.clip(posture_speed, 0.0, 1.0))
        self.max_linear_speed_m_s = float(np.clip(max_linear_speed_m_s, 0.0, MAX_BASE_SPEED_M_S))
        self.max_yaw_speed_rad_s = float(np.clip(max_yaw_speed_rad_s, 0.0, MAX_BASE_YAW_RAD_S))
        self._connected = False
        self._session: Any = None
        self._motion: Any = None
        self._posture: Any = None
        self._tts: Any = None
        self._video: Any = None
        self._memory: Any = None
        self._autolife: Any = None
        self._video_subscriber_id: str | None = None
        self._stop_count = 0
        # Differs from _stop_count once a stop has left Pepper limp since the last wake-up.
        self._stops_at_wake = 0
        # Set by a Stop and never cleared: no motion command is sent from then on.
        self._latched = False
        self._services: dict[str, Any] = {}
        self._services_lock = threading.Lock()
        self._speech: Any = None
        self._animation: Any = None
        self._watching = False

    def _do_connect(self) -> bool:
        if self._connected:
            logger.warning("PepperAdapter.connect() called but already connected")
            return True
        if self._latched:
            logger.error("Pepper was stopped by the user: this adapter doesn't wake it again (start a new one)")
            return False
        try:
            import qi
        except ImportError:
            logger.error(
                "qi (LibQi) is not installed.  " + install_hint("softbank_pepper")
            )
            return False

        try:
            self._session = qi.Session()
            self._session.connect(f"tcp://{self.ip}:{self.port}")
        except Exception as e:
            logger.error(
                "Could not connect to Pepper at %s:%d — %s\n"
                "Checklist:\n"
                "  1. Is Pepper powered on and fully booted? (eyes fully open, blue)\n"
                "  2. Are you on the same WiFi network as Pepper?\n"
                "  3. Press the button behind Pepper's head to hear its IP.\n"
                "  4. Try `ping %s` from this machine.",
                self.ip, self.port, e, self.ip,
            )
            self._session = None
            return False

        try:
            self._motion = self._session.service("ALMotion")
            self._posture = self._session.service("ALRobotPosture")
            self._tts = self._session.service("ALTextToSpeech")
            self._video = self._session.service("ALVideoDevice")
            self._memory = self._session.service("ALMemory")
            self._autolife = self._session.service("ALAutonomousLife")
        except Exception:
            logger.exception("Failed to load NAOqi services")
            self._drop_services()
            return False

        if self.disable_autolife:
            try:
                state = self._autolife.getState()
                if state != "disabled":
                    logger.info("Disabling ALAutonomousLife (was %s)", state)
                    self._autolife.setState("disabled")
            except Exception:
                logger.warning("Could not disable ALAutonomousLife", exc_info=True)

        try:
            self._motion.wakeUp()
            self._motion.setStiffnesses("Body", 1.0)
        except Exception:
            logger.exception("Could not wake up / set stiffness")
            try:
                self._motion.setStiffnesses("Body", 0.0)
            except Exception:
                logger.debug("Could not reset stiffness on rollback", exc_info=True)
            self._drop_services()
            return False

        self._stops_at_wake = self._stop_count
        self._connected = True
        logger.info("PepperAdapter connected to %s:%d", self.ip, self.port)
        return True

    def _do_disconnect(self) -> None:
        if not self._connected:
            return
        try:
            if self._video_subscriber_id is not None:
                try:
                    self._video.unsubscribe(self._video_subscriber_id)
                except Exception:
                    logger.debug("Camera unsubscribe failed", exc_info=True)
                self._video_subscriber_id = None
            if self._motion is not None:
                self._rest_unless_stopped()
        except Exception:
            logger.exception("Error during disconnect")
        finally:
            self._connected = False
            self._session = None
            logger.info("PepperAdapter disconnected")

    def _rest_unless_stopped(self) -> None:
        """``rest()`` stiffens and moves the body, so after a stop only stiffness 0 goes out again."""
        stops = self._stop_count
        if self._latched or stops != self._stops_at_wake:
            logger.warning(
                "Pepper was stopped, so it stays as the stop left it, stiffness off: no move to rest."
            )
            self._motion.setStiffnesses("Body", 0.0)
            return
        self._send_motion("rest()", self._motion.rest, blocking=True, stops=stops)

    def emergency_stop(self) -> None:
        """Stop all motion and drop stiffness: Pepper goes limp where it is.

        Safe while another call runs, since NAOqi serves both at once. ``disconnect()`` then moves nothing
        until ``wake_up()`` or the next ``connect()``.
        """
        self._require_connected()
        # Counted before the stop's commands go out, so a call in flight sees it at once.
        self._stop_count += 1
        self._stop_motion()

    def _stop_and_latch(self) -> None:
        """Latch for good, then stop: no motion command or ``wake_up()`` goes out afterwards."""
        self._latched = True
        self.emergency_stop()

    def _stop_motion(self) -> None:
        try:
            self._motion.stopMove()
            self._motion.killAll()
            self._motion.setStiffnesses("Body", 0.0)
            logger.warning("EMERGENCY STOP: all motion killed, stiffness 0")
        except Exception:
            logger.exception("emergency_stop failed")
        self._quiet()

    def _quiet(self) -> None:
        for what, stop in (("speech", self._stop_speech_now), ("the gesture", self._stop_animation_now),
                           ("tracking", self._stop_tracking_now)):
            try:
                stop()
            except Exception:
                logger.exception("Pepper: could not stop %s", what)

    def _stopped_since(self, stops: int) -> bool:
        return self._latched or self._stop_count != stops

    def _send_motion(
        self,
        what: str,
        send: Callable[..., Any],
        *args: Any,
        blocking: bool = False,
        stops: int | None = None,
    ) -> tuple[bool, Any]:
        """Send one command that moves or stiffens Pepper, unless latched. Returns ``(sent, result)``.

        Every motion command goes through here. A stop that arrives during the send is sent again
        afterwards, so a stop is always the last command. Blocking calls go out with ``_async=True``
        so the check follows the send. Nothing here may wait for a lock a stop takes.
        """
        if stops is None:
            stops = self._stop_count
        if self._latched:
            logger.warning("Pepper was stopped by the user: %s not sent", what)
            return False, None
        try:
            result = send(*args, _async=True) if blocking else send(*args)
            if blocking and not self._stopped_since(stops):
                result = result.value()
        except Exception:
            if not self._stopped_since(stops):
                raise
            result = None
        if self._stopped_since(stops):
            logger.warning("Pepper: a stop came during %s; stopping again", what)
            self._stop_motion()
            return False, None
        return True, result

    def wake_up(self) -> bool:
        """Stiffen Pepper again after a stop; it rises into its awake posture.

        Refused once latched. Returns False if a stop comes during the wake-up.
        """
        self._require_connected()
        stops = self._stop_count
        if self._latched:
            logger.warning("Pepper was stopped by the user: wake_up() refused")
            return False
        try:
            woke, _ = self._send_motion("wakeUp()", self._motion.wakeUp, blocking=True, stops=stops)
            stiff = woke and self._send_motion(
                "setStiffnesses(1.0)", self._motion.setStiffnesses, "Body", 1.0, stops=stops,
            )[0]
        except Exception:
            logger.exception("wake_up failed")
            try:
                self._motion.setStiffnesses("Body", 0.0)
            except Exception:
                logger.debug("Could not reset stiffness after a failed wake-up", exc_info=True)
            return False
        if not stiff or self._stopped_since(stops):
            logger.warning("wake_up: a stop came during the wake-up, so Pepper stays stopped")
            return False
        self._stops_at_wake = stops
        return True

    def is_connected(self) -> bool:
        return self._connected and self._session is not None

    def get_joint_positions(self) -> list[float]:
        """Left-arm then right-arm joint angles: 10 values in radians."""
        self._require_connected()
        try:
            return list(self._motion.getAngles(TELEMETRY_JOINTS, True))
        except Exception:
            logger.exception("get_joint_positions failed")
            return [0.0] * len(TELEMETRY_JOINTS)

    def get_telemetry(self) -> TelemetryFrame:
        self._require_connected()
        joints = self.get_joint_positions()
        try:
            # NAOqi returns [x, y, z, wx, wy, wz].
            pose_6d = self._motion.getPosition("LArm", FRAME_TORSO, True)
            x, y, z = pose_6d[0], pose_6d[1], pose_6d[2]
            # The Euler orientation is not converted.
            pose = [x, y, z, 0.0, 0.0, 0.0, 1.0]
        except Exception:
            logger.debug("Could not read LArm pose", exc_info=True)
            pose = [0.0] * 7

        try:
            l_hand = float(self._motion.getAngles(["LHand"], True)[0])
            gripper = float(np.clip(1.0 - l_hand, 0.0, 1.0))
        except Exception:
            gripper = 0.0

        base_velocity = None
        is_moving = False
        try:
            vx, vy, vyaw = self._motion.getRobotVelocity()
            base_velocity = [float(vx), float(vy), float(vyaw)]
            is_moving = any(abs(v) > 1e-3 for v in base_velocity)
        except Exception:
            logger.debug("Could not read base velocity", exc_info=True)

        return TelemetryFrame(
            ts=time.time(),
            robot="softbank_pepper",
            joints=joints,
            pose=pose,
            gripper=gripper,
            is_moving=is_moving,
            base_velocity=base_velocity,
        )

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float | None = None,
    ) -> bool:
        """Move the left hand to ``position`` in the torso frame.

        ``orientation`` is ignored: NAOqi takes Euler angles, not quaternions.
        """
        self._require_connected()
        if orientation is not None:
            logger.warning(
                "move_to_pose: orientation quaternion is currently ignored "
                "by PepperAdapter (position-only IK)"
            )
        effective_speed = _clip_speed(speed, self.joint_speed)
        try:
            # NAOqi axis mask 7 means position only.
            wx, wy, wz = 0.0, 0.0, 0.0
            target = [float(position[0]), float(position[1]), float(position[2]), wx, wy, wz]
            sent, _ = self._send_motion(
                "setPositions()", self._motion.setPositions, "LArm", FRAME_TORSO, target, effective_speed, 7,
            )
            return sent
        except Exception:
            logger.exception("move_to_pose failed")
            return False

    def move_joints(self, joints: list[float], speed: float | None = None) -> bool:
        """Command the 5 left-arm joints in radians. For the right arm use ``get_right_arm()``."""
        self._require_connected()
        if len(joints) != len(LEFT_ARM_JOINTS):
            logger.error(
                "move_joints expects %d values (left arm), got %d",
                len(LEFT_ARM_JOINTS), len(joints),
            )
            return False
        effective_speed = _clip_speed(speed, self.joint_speed)
        try:
            clipped = [
                float(np.clip(a, JOINT_LIMITS[n][0], JOINT_LIMITS[n][1]))
                for a, n in zip(joints, LEFT_ARM_JOINTS)
            ]
            sent, _ = self._send_motion(
                "setAngles()", self._motion.setAngles, LEFT_ARM_JOINTS, clipped, effective_speed,
            )
            return sent
        except Exception:
            logger.exception("move_joints failed")
            return False

    def move_to_home(self, speed: float | None = None) -> bool:
        """Go to NAOqi's ``StandInit`` posture: upright, arms neutral."""
        self._require_connected()
        effective_speed = _clip_speed(speed, self.posture_speed)
        try:
            sent, reached = self._send_motion(
                "goToPosture()", self._posture.goToPosture, "StandInit", effective_speed, blocking=True,
            )
            return sent and bool(reached)
        except Exception:
            logger.exception("move_to_home failed")
            return False

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The left hand position in the torso frame, with an identity quaternion."""
        self._require_connected()
        try:
            pose_6d = self._motion.getPosition("LArm", FRAME_TORSO, True)
            pos = np.array(pose_6d[:3])
            quat = np.array([0.0, 0.0, 0.0, 1.0])
            return pos, quat
        except Exception:
            logger.exception("get_end_effector_pose failed")
            return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def gripper_open(self, width: float | None = None) -> bool:
        self._require_connected()
        try:
            return self._send_motion("openHand()", self._motion.openHand, "LHand", blocking=True)[0]
        except Exception:
            logger.exception("gripper_open failed")
            return False

    def gripper_close(self, force: float = 10.0) -> bool:
        """``force`` is ignored: Pepper's hands are not force-controlled."""
        self._require_connected()
        try:
            return self._send_motion("closeHand()", self._motion.closeHand, "LHand", blocking=True)[0]
        except Exception:
            logger.exception("gripper_close failed")
            return False

    def gripper_get_width(self) -> float:
        """The left-hand opening: 0.0 is closed, 1.0 is open."""
        self._require_connected()
        try:
            val = float(self._motion.getAngles(["LHand"], True)[0])
            return float(np.clip(val, 0.0, 1.0))
        except Exception:
            logger.exception("gripper_get_width failed")
            return 0.0

    def move_base(self, vx: float, vy: float, vyaw: float) -> None:
        self._require_connected()
        vx = float(np.clip(vx, -self.max_linear_speed_m_s, self.max_linear_speed_m_s))
        vy = float(np.clip(vy, -self.max_linear_speed_m_s, self.max_linear_speed_m_s))
        vyaw = float(np.clip(vyaw, -self.max_yaw_speed_rad_s, self.max_yaw_speed_rad_s))
        try:
            self._send_motion("move()", self._motion.move, vx, vy, vyaw)
        except Exception:
            logger.exception("move_base failed")

    def navigate_to(self, x: float, y: float, theta: float = 0.0) -> bool:
        """Blocking move to (x, y, theta) in the robot frame: dead reckoning, no obstacle avoidance.

        Returns False if the move fails or a stop comes during it.
        """
        self._require_connected()
        try:
            sent, _ = self._send_motion(
                "moveTo()", self._motion.moveTo, float(x), float(y), float(theta), blocking=True,
            )
        except Exception:
            logger.exception("navigate_to failed")
            return False
        if not sent:
            logger.warning("navigate_to: stopped, so the move ended or never began")
        return sent

    def stop_base(self) -> None:
        """Stop the base smoothly, with deceleration."""
        self._require_connected()
        try:
            self._motion.stopMove()
        except Exception:
            logger.exception("stop_base failed")

    def get_left_arm(self) -> ManipulatorMixin:
        return _PepperArmView(self, side="left")

    def get_right_arm(self) -> ManipulatorMixin:
        return _PepperArmView(self, side="right")

    def _service(self, name: str) -> Any:
        """A NAOqi service loaded on first use, so a Pepper without it still connects."""
        with self._services_lock:
            found = self._services.get(name)
            if found is not None:
                return found
        try:
            service = self._session.service(name)
        except Exception as exc:
            raise PepperServiceMissing(name) from exc
        if service is None:
            raise PepperServiceMissing(name)
        with self._services_lock:
            return self._services.setdefault(name, service)

    def _loaded(self, name: str) -> Any:
        with self._services_lock:
            return self._services.get(name)

    def say(self, text: str, *, animated: bool = False, gesture: str | None = None,
            language: str | None = None, wait: bool = True) -> bool:
        """Say ``text``; True when it was said (``wait``) or started (``wait=False``, then poll ``is_speaking()``).

        ``^`` and ``\\`` are removed and at most 500 characters said. ``animated`` moves the arms as Pepper
        speaks; ``gesture`` (one of ``GESTURES``) plays with the words. A sentence still being said is stopped
        first. Nothing is said once Pepper was stopped by the user.
        """
        self._require_connected()
        if gesture is not None and gesture not in GESTURES:
            raise ValueError(f"{gesture!r} is not a gesture; the gestures are {', '.join(GESTURES)}")
        words = _speech_text(text)
        if not words:
            return False
        if self._latched:
            logger.warning("Pepper was stopped by the user: say() not sent")
            return False
        if self.is_speaking():
            self.stop_speech()
        try:
            if wait and not animated and gesture is None:
                if language:
                    self._tts.say(words, language)
                else:
                    self._tts.say(words)
                return True
            if animated or gesture is not None:
                if gesture is not None:
                    words = f"^startTag({GESTURES[gesture]}) {words}"
                speech = self._service("ALAnimatedSpeech")
                send = functools.partial(speech.say, words, {"bodyLanguageMode": "contextual"}, _async=True)
                sent, future = self._send_motion("ALAnimatedSpeech.say()", send)
                if not sent:
                    return False
            elif language:
                future = self._tts.say(words, language, _async=True)
            else:
                future = self._tts.say(words, _async=True)
        except PepperServiceMissing:
            raise
        except Exception:
            logger.exception("say failed")
            return False
        self._speech = future
        if wait:
            deadline = time.monotonic() + min(_SAY_WAIT_MAX_S, 3.0 + 0.1 * len(words))
            while self.is_speaking() and not self._latched and time.monotonic() < deadline:
                time.sleep(0.05)
        return True

    def is_speaking(self) -> bool:
        future = self._speech
        if future is None:
            return False
        try:
            return bool(future.isRunning())
        except Exception:
            return False

    def stop_speech(self) -> None:
        """Stop what Pepper is saying. It moves nothing, so it also runs after a stop."""
        self._require_connected()
        self._stop_speech_now()

    def _stop_speech_now(self) -> None:
        future, self._speech = self._speech, None
        if self._tts is not None:
            self._tts.stopAll()
        if future is not None:
            try:
                future.cancel()
            except Exception:
                logger.debug("Pepper: the sentence's future could not be cancelled", exc_info=True)

    def _stop_animation_now(self) -> None:
        future, self._animation = self._animation, None
        if future is not None:
            future.cancel()

    def run_animation(self, name: str) -> bool:
        """Play one of ``GESTURES``; returns at once, True when it started. It moves the arms and the head."""
        self._require_connected()
        if name not in GESTURES:
            raise ValueError(f"{name!r} is not a gesture; the gestures are {', '.join(GESTURES)}")
        player = self._service("ALAnimationPlayer")
        try:
            sent, future = self._send_motion(
                f"runTag({name})", functools.partial(player.runTag, GESTURES[name], _async=True))
        except Exception:
            logger.exception("run_animation failed")
            return False
        if sent:
            self._animation = future
        return sent

    def track_face(self, on: bool, *, face_width_m: float = 0.1) -> bool:
        """Turn the head (never the base) to follow the nearest face; ``on=False`` stops it."""
        self._require_connected()
        if not on:
            self.stop_tracking()
            return True
        if not 0.05 <= float(face_width_m) <= 0.5:
            raise ValueError("face_width_m is 0.05 to 0.5 metres")
        tracker = self._service("ALTracker")
        try:
            for what, send in (
                ("registerTarget(Face)", functools.partial(tracker.registerTarget, "Face", float(face_width_m))),
                ("setMode(Head)", functools.partial(tracker.setMode, "Head")),
                ("track(Face)", functools.partial(tracker.track, "Face")),
            ):
                sent, _ = self._send_motion(what, send)
                if not sent:
                    self._stop_tracking_now()
                    return False
        except Exception:
            logger.exception("track_face failed")
            return False
        return True

    def stop_tracking(self) -> None:
        """Stop following a face. It moves nothing, so it also runs after a stop."""
        self._require_connected()
        self._stop_tracking_now()

    def _stop_tracking_now(self) -> None:
        tracker = self._loaded("ALTracker")
        if tracker is None:
            return
        tracker.stopTracker()
        tracker.unregisterAllTargets()

    def move_head(self, yaw_rad: float, pitch_rad: float, *, speed: float = 0.1) -> bool:
        """Turn the head to ``yaw_rad``, ``pitch_rad`` (clipped to its limits), at ``speed`` (0.05 to 0.3)."""
        self._require_connected()
        yaw = float(np.clip(yaw_rad, *JOINT_LIMITS["HeadYaw"]))
        pitch = float(np.clip(pitch_rad, *JOINT_LIMITS["HeadPitch"]))
        fraction = float(np.clip(speed, HEAD_SPEED_MIN, HEAD_SPEED_MAX))
        try:
            return self._send_motion("setAngles(head)", self._motion.setAngles, list(HEAD_JOINTS), [yaw, pitch],
                                     fraction)[0]
        except Exception:
            logger.exception("move_head failed")
            return False

    def set_breathing(self, on: bool) -> bool:
        """Turn Pepper's idle breathing on or off. Turning it on moves the body, so it is refused once latched."""
        self._require_connected()
        try:
            if on:
                return self._send_motion("setBreathEnabled(on)", self._motion.setBreathEnabled, "Body", True)[0]
            self._motion.setBreathEnabled("Body", False)
            return True
        except Exception:
            logger.exception("set_breathing failed")
            return False

    def watch_people(self, on: bool) -> bool:
        """Start Pepper's people, engagement-zone and gaze extractors (zone 1 out to 1.2 m); ``on=False`` stops."""
        self._require_connected()
        if not on:
            self.stop_watching()
            return True
        services = [self._service(name) for name in PEOPLE_EXTRACTORS]
        try:
            for service in services:
                service.subscribe(WATCHER_NAME)
            self._watching = True
            self._service("ALEngagementZones").setFirstLimitDistance(ZONE1_DISTANCE_M)
        except Exception:
            logger.exception("watch_people failed")
            return False
        return True

    def stop_watching(self) -> None:
        self._require_connected()
        if not self._watching:
            return
        self._watching = False
        for name in PEOPLE_EXTRACTORS:
            service = self._loaded(name)
            if service is None:
                continue
            try:
                service.unsubscribe(WATCHER_NAME)
            except Exception:
                logger.warning("Pepper: could not stop %s", name, exc_info=True)

    def get_people(self) -> list[dict[str, Any]]:
        """The people Pepper perceives, nearest first: ``id``, ``distance_m``, ``yaw_rad``, ``pitch_rad``,
        ``looking`` (at Pepper) and ``in_zone1`` (within 1.2 m). Never waits behind a sentence."""
        self._require_connected()
        memory = self._memory
        try:
            ids = memory.getData("PeoplePerception/PeopleList") or []
        except Exception:
            logger.debug("Pepper: no people list", exc_info=True)
            return []
        try:
            zone1 = set(memory.getData("EngagementZones/PeopleInZone1") or [])
        except Exception:
            zone1 = set()
        people = []
        for person in ids:
            base = f"PeoplePerception/Person/{person}"
            try:
                distance = float(memory.getData(f"{base}/Distance"))
                yaw, pitch = (float(v) for v in memory.getData(f"{base}/AnglesYawPitch")[:2])
                looking = bool(memory.getData(f"{base}/IsLookingAtRobot"))
            except Exception:
                # The person left between two reads.
                continue
            people.append({"id": int(person), "distance_m": distance, "yaw_rad": yaw, "pitch_rad": pitch,
                           "looking": looking, "in_zone1": person in zone1})
        return sorted(people, key=lambda p: p["distance_m"])

    def get_touch(self) -> dict[str, bool]:
        """Which of the head, hand and back-bumper sensors are touched now. Never waits behind a sentence."""
        self._require_connected()
        status = self._service("ALTouch").getStatus() or []
        touched = dict.fromkeys(TOUCH_SENSORS.values(), False)
        for entry in status:
            try:
                name, on = entry[0], entry[1]
            except (TypeError, IndexError):
                continue
            key = TOUCH_SENSORS.get(str(name))
            if key is not None:
                touched[key] = bool(on)
        return touched

    def set_eyes(self, color: str, *, duration_s: float = 0.2) -> bool:
        """Fade the eyes to ``color`` (one of ``EYE_COLORS``). It moves nothing, so it also runs after a stop."""
        self._require_connected()
        if color not in EYE_COLORS:
            raise ValueError(f"{color!r} is not an eye colour; the colours are {', '.join(EYE_COLORS)}")
        red, green, blue = EYE_COLORS[color]
        self._service("ALLeds").fadeRGB("FaceLeds", red, green, blue, float(np.clip(duration_s, 0.0, 5.0)),
                                        _async=True)
        return True

    def capture_image(
        self,
        camera: int = CAMERA_TOP,
        resolution: int = RESOLUTION_QVGA,
    ) -> np.ndarray | None:
        """One RGB frame as an ``H x W x 3`` uint8 array, or ``None`` on failure."""
        self._require_connected()
        name = f"monorobot_{camera}_{resolution}_{time.time_ns()}"
        sub_id = None
        try:
            sub_id = self._video.subscribeCamera(name, camera, resolution, COLOR_SPACE_RGB, 10)
            img = self._video.getImageRemote(sub_id)
            if img is None:
                return None
            w, h = img[0], img[1]
            raw = img[6]
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))
            return arr
        except Exception:
            logger.exception("capture_image failed")
            return None
        finally:
            # Pepper's camera subscription pool is limited.
            if sub_id is not None:
                try:
                    self._video.unsubscribe(sub_id)
                except Exception:
                    logger.debug("Camera unsubscribe failed", exc_info=True)

    def get_battery(self) -> float:
        """Battery charge as a fraction, 0.0 to 1.0."""
        self._require_connected()
        try:
            val = self._memory.getData("Device/SubDeviceList/Battery/Charge/Sensor/Value")
            return float(val)
        except Exception:
            logger.exception("get_battery failed")
            return 0.0

    def _require_connected(self) -> None:
        if not self._connected or self._session is None:
            raise RuntimeError("PepperAdapter is not connected: call connect() first")

    def _drop_services(self) -> None:
        with self._services_lock:
            self._services = {}
        self._session = None
        self._motion = None
        self._posture = None
        self._tts = None
        self._video = None
        self._memory = None
        self._autolife = None


class _PepperArmView(ManipulatorMixin):
    def __init__(self, parent: PepperAdapter, side: str) -> None:
        assert side in ("left", "right")
        self._parent = parent
        self._side = side
        self._joints = LEFT_ARM_JOINTS if side == "left" else RIGHT_ARM_JOINTS
        self._hand = "LHand" if side == "left" else "RHand"
        self._effector = "LArm" if side == "left" else "RArm"

    def move_to_pose(
        self,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float] | None = None,
        speed: float | None = None,
    ) -> bool:
        self._parent._require_connected()
        effective_speed = _clip_speed(speed, self._parent.joint_speed)
        try:
            target = [float(position[0]), float(position[1]), float(position[2]), 0.0, 0.0, 0.0]
            sent, _ = self._parent._send_motion(
                "setPositions()", self._parent._motion.setPositions, self._effector, FRAME_TORSO, target,
                effective_speed, 7,
            )
            return sent
        except Exception:
            logger.exception("%s arm move_to_pose failed", self._side)
            return False

    def move_joints(self, joints: list[float], speed: float | None = None) -> bool:
        self._parent._require_connected()
        if len(joints) != len(self._joints):
            logger.error(
                "%s arm move_joints expects %d values, got %d",
                self._side, len(self._joints), len(joints),
            )
            return False
        effective_speed = _clip_speed(speed, self._parent.joint_speed)
        try:
            clipped = [
                float(np.clip(a, JOINT_LIMITS[n][0], JOINT_LIMITS[n][1]))
                for a, n in zip(joints, self._joints)
            ]
            sent, _ = self._parent._send_motion(
                "setAngles()", self._parent._motion.setAngles, self._joints, clipped, effective_speed,
            )
            return sent
        except Exception:
            logger.exception("%s arm move_joints failed", self._side)
            return False

    def move_to_home(self) -> bool:
        return self._parent.move_to_home()

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        self._parent._require_connected()
        try:
            pose_6d = self._parent._motion.getPosition(self._effector, FRAME_TORSO, True)
            return np.array(pose_6d[:3]), np.array([0.0, 0.0, 0.0, 1.0])
        except Exception:
            return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def gripper_open(self, width: float | None = None) -> bool:
        self._parent._require_connected()
        try:
            return self._parent._send_motion(
                "openHand()", self._parent._motion.openHand, self._hand, blocking=True,
            )[0]
        except Exception:
            return False

    def gripper_close(self, force: float = 10.0) -> bool:
        self._parent._require_connected()
        try:
            return self._parent._send_motion(
                "closeHand()", self._parent._motion.closeHand, self._hand, blocking=True,
            )[0]
        except Exception:
            return False

    def gripper_get_width(self) -> float:
        self._parent._require_connected()
        try:
            val = float(self._parent._motion.getAngles([self._hand], True)[0])
            return float(np.clip(val, 0.0, 1.0))
        except Exception:
            return 0.0
