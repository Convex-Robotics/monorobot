"""NAO 6 by Aldebaran, on NAOqi 2.8, walking under the maker's own balance controller, through LibQi (``qi``).

Preview: not yet run on a real robot. That the Python 3 ``qi`` 3.1.5 talks to NAOqi 2.8 is not confirmed: the
maker's 2.8 guide documents the Python 2.7 bindings only. Keep a person within reach during every run.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, ClassVar

from monorobot.hal.base import LeggedHumanoidRobot
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

MODEL = "NAO 6"
SLUG = "aldebaran_nao6"

LEFT_ARM_JOINTS = ("LShoulderPitch", "LShoulderRoll", "LElbowYaw", "LElbowRoll", "LWristYaw")
RIGHT_ARM_JOINTS = ("RShoulderPitch", "RShoulderRoll", "RElbowYaw", "RElbowRoll", "RWristYaw")
ARM_JOINTS = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
SIDES = {"left": LEFT_ARM_JOINTS, "right": RIGHT_ARM_JOINTS}
LEG_JOINTS = ("LHipYawPitch", "LHipRoll", "LHipPitch", "LKneePitch", "LAnklePitch", "LAnkleRoll",
              "RHipYawPitch", "RHipRoll", "RHipPitch", "RKneePitch", "RAnklePitch", "RAnkleRoll")

# From the maker's NAO 6 joint page, radians.
JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "LShoulderPitch": (-2.0857, 2.0857),
    "LShoulderRoll": (-0.3142, 1.3265),
    "LElbowYaw": (-2.0857, 2.0857),
    "LElbowRoll": (-1.5446, -0.0349),
    "LWristYaw": (-1.8238, 1.8238),
    "RShoulderPitch": (-2.0857, 2.0857),
    "RShoulderRoll": (-1.3265, 0.3142),
    "RElbowYaw": (-2.0857, 2.0857),
    "RElbowRoll": (0.0349, 1.5446),
    "RWristYaw": (-1.8238, 1.8238),
}

# Our estimates, not measured on a NAO: the maker gives step sizes but no top speed in m/s.
WALK: dict[str, list[float]] = {"vx": [-0.05, 0.08], "vy": [-0.04, 0.04], "vyaw": [-0.5, 0.5],
                                "navigate_m": [0.05, 2.0]}

# Only ``Stand/Gestures`` names read in a maker source: nothing that sits, lies or moves away.
# Whether standing gestures move the legs is not confirmed.
GESTURES: dict[str, str] = {
    "hello": "animations/Stand/Gestures/Hey_1",
}

# Not Standing: turning Autonomous Life off on a standing NAO makes it go to rest by itself.
CONNECT_FROM = ("Sitting", "Crouching")
STANDING = "Standing"
# The maker's walk refuses a leg joint at this stiffness or below.
MIN_LEG_STIFFNESS = 0.6

# goToPosture's speed, a fraction of the top speed.
STAND_SPEED = 0.5
STATE_FRESH_S = 1.0
GESTURE_MAX_S = 15.0
ANIMATION_END_S = 10.0
STOP_JOIN_S = 2.0
MOVE_END_S = 2.0
STOP_WAIT_S = 5.0
REST_WAIT_S = 15.0
POLL_S = 0.05

LONGEST_WALK_S = WALK["navigate_m"][1] / (LeggedHumanoidRobot.NAVIGATE_SPEED_SHARE * WALK["vx"][1])

# Tests replace this clock.
_monotonic = time.monotonic


def _arm_caps() -> dict[str, Any]:
    arms = {side: {"joint_limits_lo": [JOINT_LIMITS[j][0] for j in joints],
                   "joint_limits_hi": [JOINT_LIMITS[j][1] for j in joints]}
            for side, joints in SIDES.items()}
    return {
        "kind": "humanoid",
        "dof": len(ARM_JOINTS),
        "has_gripper": False,
        "joint_limits_lo": [JOINT_LIMITS[j][0] for j in ARM_JOINTS],
        "joint_limits_hi": [JOINT_LIMITS[j][1] for j in ARM_JOINTS],
        "arms": arms,
        "walk": WALK,
        "max_base_speed_m_s": max(abs(v) for key in ("vx", "vy") for v in WALK[key]),
        "max_vyaw_rad_s": max(abs(v) for v in WALK["vyaw"]),
        "extras": {"gestures": list(GESTURES), "robot_model": MODEL},
    }


def _finished(future: Any) -> bool:
    try:
        return bool(future.isFinished())
    except Exception:  # noqa: BLE001 - a future that cannot say counts as finished
        return True


def _error_of(future: Any) -> str | None:
    try:
        if future.hasError():
            return str(future.error()) or "an error with no words"
    except Exception as exc:  # noqa: BLE001 - said in words
        return f"its result could not be read ({exc})"
    return None


class NaoAdapter(LeggedHumanoidRobot):
    """NAO 6 on NAOqi 2.8."""

    CAPABILITIES: ClassVar[dict[str, Any]] = _arm_caps()
    # Estimates for wakeUp(), StandInit and rest(), not timed on a NAO.
    READY_TIMEOUT_S = 40.0
    DISCONNECT_TIMEOUT_S = 40.0
    TELEMETRY_HZ = 10.0
    # navigate_to blocks for the whole walk, so the RPC timeout covers the longest one.
    RPC_TIMEOUT_S = LONGEST_WALK_S + 30.0

    def __init__(self, ip: str, port: int = 9559) -> None:
        super().__init__()
        if not isinstance(ip, str) or not ip.strip():
            raise ValueError(f"{MODEL}: give NAO's address (press its chest button to hear it), not {ip!r}")
        if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
            raise ValueError(f"{MODEL}: port must be an integer from 1 to 65535, not {port!r}")
        self.ip = ip.strip()
        self.port = port
        self._connected = False
        self._session: Any = None
        self._motion: Any = None
        self._posture: Any = None
        self._player: Any = None
        self._extras: dict[str, Any] = {}
        self._extras_lock = threading.Lock()
        self._animation: Any = None
        self._walk: Any = None
        self._walk_sent_at = -math.inf
        self._last_walk_at = -math.inf
        self._state_ok = False
        self._state_at = -math.inf
        self._family: str | None = None
        self._woke = False
        self._halt_cv = threading.Condition()
        self._halt_wanted = False
        self._halt_quit = False
        self._halt_thread: threading.Thread | None = None

    def _do_connect(self) -> bool:
        if self._connected:
            return True
        try:
            import qi
        except ImportError as exc:
            from monorobot.install_hints import missing

            why = f"LibQi cannot load ({exc})"
            logger.error("%s: %s", MODEL, missing(
                "aldebaran_nao", why=why, end=".",
                checkout=f"{why}. Install monorobot's aldebaran_nao extra; qi 3.1.5 has wheels for macOS 13 or later "
                         "on Apple silicon and Linux x86_64, Python 3.12 at most."))
            return False
        stops = self._stops
        try:
            session = qi.Session()
            session.connect(f"tcp://{self.ip}:{self.port}")
        except Exception as exc:  # noqa: BLE001 - LibQi raises RuntimeError; said in words
            logger.error("%s: could not reach NAOqi at %s:%d (%s). Is NAO on and on this network? Press its chest "
                         "button to hear its address.", MODEL, self.ip, self.port, exc)
            return False
        self._session = session
        self._woke = False
        try:
            self._motion = session.service("ALMotion")
            self._posture = session.service("ALRobotPosture")
            self._player = session.service("ALAnimationPlayer")
            if not self._is_nao(session) or not self._check_posture_and_prepare():
                self._close()
                return False
            if not self._wake(stops):
                self._crouch("connect did not finish")
                self._close()
                return False
        except Exception as exc:  # noqa: BLE001 - every NAOqi failure fails the connect in words
            logger.error("%s: connect failed: %s", MODEL, exc)
            if self._woke:
                self._crouch("connect failed")
            self._close()
            return False
        self._start_halt_thread()
        self._state_at = -math.inf
        self._connected = True
        logger.info("%s connected at %s:%d", MODEL, self.ip, self.port)
        return True

    def _is_nao(self, session: Any) -> bool:
        kind = str(session.service("ALRobotModel").getRobotType())
        if kind.lower() in ("juliette", "pepper"):
            logger.error("%s: this is a Pepper: use the Pepper type (softbank_pepper). Refused, nothing was sent",
                         MODEL)
            return False
        if kind.lower() != "nao":
            logger.error("%s: the robot says it is %r, not a NAO. Refused, nothing was sent", MODEL, kind)
            return False
        try:
            version = str(session.service("ALSystem").systemVersion())
        except Exception as exc:  # noqa: BLE001 - only logged
            logger.warning("%s: NAOqi's version could not be read (%s)", MODEL, exc)
        else:
            if version.startswith("2.8"):
                logger.info("%s: NAOqi %s", MODEL, version)
            else:
                logger.warning("%s: NAOqi %s; this driver was written for NAOqi 2.8", MODEL, version)
        return True

    def _check_posture_and_prepare(self) -> bool:
        family = str(self._posture.getPostureFamily())
        self._family = family
        if family not in CONNECT_FROM:
            logger.error("%s is %s: sit or crouch NAO first, then connect. Refused, nothing was sent", MODEL,
                         family or "in no posture NAOqi names")
            return False
        if not bool(self._motion.getFallManagerEnabled()):
            logger.warning("%s: its fall manager is off, so walking and gestures are refused. This driver never "
                           "turns it on or off", MODEL)
        life = self._extra("ALAutonomousLife")
        state = str(life.getState())
        if state != "disabled":
            logger.info("%s: turning Autonomous Life off (was %s)", MODEL, state)
            life.setState("disabled")
        self._motion.setMoveArmsEnabled(False, False)
        return True

    def _wake(self, stops: int) -> bool:
        self._woke = True
        self._motion.wakeUp()
        if self._stopped_since(stops):
            logger.warning("%s: a stop came while NAO woke up", MODEL)
            return False
        family = str(self._posture.getPostureFamily())
        if family != STANDING:
            if not bool(self._posture.goToPosture("StandInit", STAND_SPEED)):
                logger.error("%s: NAO did not reach StandInit", MODEL)
                return False
            if self._stopped_since(stops):
                logger.warning("%s: a stop came while NAO stood up", MODEL)
                return False
        self._family = str(self._posture.getPostureFamily())
        logger.info("%s: awake, %s", MODEL, self._family)
        return True

    def _extra(self, name: str) -> Any:
        with self._extras_lock:
            found = self._extras.get(name)
        if found is not None:
            return found
        session = self._session
        if session is None:
            raise RuntimeError(f"{MODEL} is not connected. Call connect() first.")
        service = session.service(name)
        with self._extras_lock:
            return self._extras.setdefault(name, service)

    def _close(self) -> None:
        session, self._session = self._session, None
        self._motion = self._posture = self._player = None
        with self._extras_lock:
            self._extras = {}
        if session is not None:
            try:
                session.close()
            except Exception:  # noqa: BLE001 - closing what may be gone
                logger.debug("%s: the session did not close cleanly", MODEL, exc_info=True)

    def _do_disconnect(self) -> None:
        """Counts as a stop, then waits for a move on another thread and a gesture still playing to end before its
        own ``stopMove()`` and ``rest()``, after a Stop too, so NAO is not left standing."""
        with self._stop_cond:
            self._stops += 1
            self._stop_cond.notify_all()
        quiet = self._move_lock.acquire(timeout=MOVE_END_S)
        if not quiet:
            logger.warning("%s: a move did not end within %g s of the disconnect", MODEL, MOVE_END_S)
        try:
            self._end_halt_thread()
            if self._motion is None:
                return
            self._let_gesture_end()
            self._call_and_wait_ok(self._motion.stopMove, "stopMove()", STOP_WAIT_S)
            self._crouch("the app ended")
            self._close()
        finally:
            self._connected = False
            if quiet:
                self._move_lock.release()

    def _let_gesture_end(self) -> None:
        future = self._animation
        if future is None:
            return
        deadline = _monotonic() + ANIMATION_END_S
        while not _finished(future) and _monotonic() < deadline:
            time.sleep(POLL_S)
        if not _finished(future):
            logger.warning("%s: a gesture still plays %g s after the disconnect; NAO rests now anyway", MODEL,
                           ANIMATION_END_S)

    def _crouch(self, why: str) -> None:
        """The maker's rest move: NAO crouches, then its stiffness goes off."""
        logger.warning("%s: %s: NAO crouches now", MODEL, why)
        if not self._call_and_wait_ok(self._motion.rest, "rest()", REST_WAIT_S):
            logger.error("%s: NAO did not crouch: it may still stand, stiff. Crouch it by hand, holding it", MODEL)

    def _call_and_wait_ok(self, call: Any, what: str, seconds: float) -> bool:
        try:
            future = call(_async=True)
            future.wait(int(seconds * 1000))
        except Exception as exc:  # noqa: BLE001 - said in words
            logger.error("%s: %s failed: %s", MODEL, what, exc)
            return False
        if not _finished(future):
            logger.error("%s: %s did not end within %g s", MODEL, what, seconds)
            return False
        error = _error_of(future)
        if error is not None:
            logger.error("%s: %s failed: %s", MODEL, what, error)
            return False
        return True

    def is_connected(self) -> bool:
        return self._connected and self._session is not None

    def _read_state(self) -> bool:
        motion, posture = self._motion, self._posture
        if motion is None or posture is None:
            return False
        try:
            family = str(posture.getPostureFamily())
            fall_manager = bool(motion.getFallManagerEnabled())
            stiffness = [float(v) for v in motion.getStiffnesses(list(LEG_JOINTS))]
            level, joints = self._extra("ALBodyTemperature").getTemperatureDiagnosis()[:2]
        except Exception as exc:  # noqa: BLE001 - a failed read refuses the walk
            logger.warning("%s: its state could not be read (%s), so nothing is sent", MODEL, exc)
            return False
        if family != self._family:
            logger.info("%s: %s", MODEL, family)
            self._family = family
        hot = [str(j) for j in (joints or []) if str(j) in LEG_JOINTS] if int(level) > 0 else []
        why = []
        if family != STANDING:
            why.append(f"NAO is {family}, not standing")
        if not fall_manager:
            why.append("its fall manager is off")
        if len(stiffness) != len(LEG_JOINTS) or min(stiffness) <= MIN_LEG_STIFFNESS:
            why.append(f"a leg joint's stiffness is {MIN_LEG_STIFFNESS} or below")
        if hot:
            why.append(f"these leg joints report a temperature problem: {', '.join(hot)}")
        if why:
            logger.warning("%s: walking and gestures refused: %s", MODEL, "; ".join(why))
            return False
        return True

    def _walking_allowed(self) -> bool:
        if not self._connected:
            return False
        if _monotonic() - self._state_at > STATE_FRESH_S:
            self._state_ok = self._read_state()
            self._state_at = _monotonic()
        return self._state_ok

    def get_posture_family(self) -> str:
        """NAO's posture family, as NAOqi names it (``Standing``, ``Crouching``, ``Sitting``...)."""
        self._require_connected()
        return str(self._posture.getPostureFamily())

    def get_battery(self) -> float | None:
        """The battery's charge in percent, or None when it could not be read."""
        self._require_connected()
        try:
            return float(self._extra("ALBattery").getBatteryCharge())
        except Exception as exc:  # noqa: BLE001 - None in words, never 0
            logger.warning("%s: the battery could not be read (%s)", MODEL, exc)
            return None

    def get_state(self) -> dict[str, Any]:
        """Whether walking calls are taken now, and the battery. NAO has no state machine id or mode: both None."""
        self._state_at = -math.inf
        allowed = self._walking_allowed()
        return {"fsm_id": None, "fsm_mode": None, "walking_allowed": allowed, "battery_pct": self.get_battery()}

    def _do_walk(self, vx: float, vy: float, vyaw: float, duration: float) -> None:
        """NAOqi's ``moveTo`` goal replaces the goal under way, so each call sends only the walk since the last send,
        a tick at most; a full tick per call would multiply the speed by the call rate."""
        self._no_gesture_playing("move_base")
        seconds = max(0.0, min(float(duration), self.WALK_TICK_S, _monotonic() - self._walk_sent_at))
        self._send_walk(vx * seconds, vy * seconds, vyaw * seconds)

    def _walk_for(self, vx: float, vy: float, seconds: float, stops: int) -> bool:
        self._no_gesture_playing("navigate_to")
        deadline = _monotonic() + seconds
        budget = float(seconds)
        try:
            while True:
                if self._stopped_since(stops):
                    return False
                step = min(deadline - _monotonic(), budget, self.WALK_TICK_S)
                if step <= 0:
                    return True
                budget -= step
                self._send_walk(vx * step, vy * step, 0.0)
                if not self._wait(step, stops):
                    return False
        finally:
            self._do_stop()

    def _send_walk(self, dx: float, dy: float, dyaw: float) -> None:
        motion = self._motion
        if motion is None:
            raise RuntimeError(f"{MODEL} is not connected. Call connect() first.")
        last = self._walk
        if last is not None and _finished(last):
            error = _error_of(last)
            if error is not None:
                self._walk = None
                raise RuntimeError(f"{MODEL}: the last walk was refused: {error}")
        # One bounded step: if the driver dies, NAO walks at most this far, then stands.
        self._walk = motion.moveTo(dx, dy, dyaw, _async=True)
        self._walk_sent_at = _monotonic()
        if any((dx, dy, dyaw)):
            self._last_walk_at = self._walk_sent_at

    def _no_gesture_playing(self, what: str) -> None:
        """A walk or a gesture sent while a gesture plays makes NAOqi end that gesture midway."""
        future = self._animation
        if future is not None and not _finished(future):
            raise RuntimeError(f"{MODEL}: {what} refused, nothing was sent: a gesture is still playing. "
                               "Wait for it to end")

    def _do_gesture(self, name: str, stops: int) -> bool:
        if self._stopped_since(stops):
            return False
        self._no_gesture_playing("gesture")
        future = self._player.run(GESTURES[name], _async=True)
        self._animation = future
        deadline = _monotonic() + GESTURE_MAX_S
        while not _finished(future):
            if not self._wait(POLL_S, stops):
                logger.warning("%s: a stop came during %s: the gesture already playing finishes", MODEL, name)
                return False
            if _monotonic() > deadline:
                logger.warning("%s: %s still plays after %g s", MODEL, name, GESTURE_MAX_S)
                return False
        error = _error_of(future)
        if error is not None:
            raise RuntimeError(f"{MODEL}: gesture {name!r} failed: {error}")
        return not self._stopped_since(stops)

    def _do_stop(self) -> None:
        """Hands a ``stopMove()`` to the stop thread and returns at once."""
        with self._halt_cv:
            if self._motion is None or self._halt_thread is None:
                logger.warning("%s: stop; not connected, so nothing was sent", MODEL)
                return
            self._halt_wanted = True
            self._halt_cv.notify_all()

    def _start_halt_thread(self) -> None:
        with self._halt_cv:
            self._halt_quit = False
            self._halt_wanted = False
            self._halt_thread = threading.Thread(target=self._halt_loop, daemon=True, name=f"{SLUG}-stop")
            self._halt_thread.start()

    def _end_halt_thread(self) -> None:
        with self._halt_cv:
            thread = self._halt_thread
            self._halt_quit = True
            self._halt_cv.notify_all()
        if thread is not None and thread is not threading.current_thread():
            thread.join(STOP_JOIN_S)
        with self._halt_cv:
            self._halt_thread = None

    def _halt_loop(self) -> None:
        while True:
            with self._halt_cv:
                self._halt_cv.wait_for(lambda: self._halt_wanted or self._halt_quit)
                if not self._halt_wanted:
                    return
                self._halt_wanted = False
                motion = self._motion
            if motion is not None:
                self._send_halt(motion)

    def _send_halt(self, motion: Any) -> None:
        """``stopMove()`` alone, the maker's safe stop: it returns once both feet are down and NAO stays standing."""
        try:
            result = motion.stopMove()
        except Exception as exc:  # noqa: BLE001 - said in words; nothing more is sent
            logger.error("%s: stopMove() failed (%s): nothing more was sent. Keep a hand near NAO", MODEL, exc)
            return
        if result is False:
            logger.error("%s: stopMove() answered False: nothing more was sent. Keep a hand near NAO", MODEL)
            return
        logger.warning("%s: stop: stopped walking; NAO stays standing", MODEL)

    def _angles(self, joints: tuple[str, ...]) -> list[float]:
        self._require_connected()
        try:
            values = [float(v) for v in self._motion.getAngles(list(joints), True)]
        except Exception as exc:  # noqa: BLE001 - raised in words, never zeros
            raise RuntimeError(f"{MODEL}: the arm joints could not be read: {exc}") from exc
        if len(values) != len(joints):
            raise RuntimeError(f"{MODEL}: NAOqi gave {len(values)} angles for {len(joints)} joints")
        return values

    def _arm_joints(self, side: str) -> list[float]:
        return self._angles(SIDES[side])

    def get_joint_positions(self) -> list[float]:
        """Both arms' joints in radians, left then right, from NAO's sensors."""
        return self._angles(ARM_JOINTS)

    def get_telemetry(self) -> TelemetryFrame:
        """``joints`` are both arms'. There is no measured base velocity, no pose and no gripper."""
        moving = self._move_lock.locked() or _monotonic() - self._last_walk_at < self.WALK_TICK_S
        return TelemetryFrame(ts=time.time(), robot=SLUG, joints=self.get_joint_positions(),
                              pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], gripper=0.0, is_moving=moving)

    def _require_connected(self) -> None:
        if not self._connected or self._session is None:
            raise RuntimeError(f"{MODEL} is not connected. Call connect() first.")
