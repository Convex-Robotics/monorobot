"""The Unitree Go2 EDU and Go2-W, over Ethernet through the maker's high-level sport service.

Preview: not yet run on a real robot. Tested against a stand-in for the sport service with the maker's Python SDK
at 814556d on cyclonedds 11.0.1, which has wheels for macOS and Linux x86_64 on Python 3.12 and 3.13 only.
The SDK copy is imported inside ``connect()``, so this module imports without cyclonedds.

The sport service's own balance controller moves the legs; no joint command is sent and ``rt/lowstate`` is only
read. One Unitree robot per network: the maker's services answer every client on the robots' DDS domain.
"""

from __future__ import annotations

import logging
import math
import platform
import socket
import threading
import time
import types
from typing import Any, ClassVar

from monorobot.hal.base import QuadrupedRobot
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

SDK = "monorobot.hal.adapters.unitree_sdk.unitree_sdk2py"
SDK_COMMIT = "814556d15970dd2ecf1c9984e845ca02ab07e206"

NUM_JOINTS = 12
JOINT_NAMES: tuple[str, ...] = tuple(
    f"{leg}_{part}" for leg in ("fr", "fl", "rr", "rl") for part in ("hip", "thigh", "calf")
)

# Radians, from the maker's URDF robots/go2_description/urdf/go2_description.urdf (see description/SOURCE.txt).
_HIP = (-1.0472, 1.0472)
_FRONT_THIGH = (-1.5708, 3.4907)
_REAR_THIGH = (-0.5236, 4.5379)
_CALF = (-2.7227, -0.83776)
GO2_LIMITS: tuple[tuple[float, float], ...] = (
    _HIP, _FRONT_THIGH, _CALF,
    _HIP, _FRONT_THIGH, _CALF,
    _HIP, _REAR_THIGH, _CALF,
    _HIP, _REAR_THIGH, _CALF,
)
JOINT_LIMITS_LO: list[float] = [lo for lo, _ in GO2_LIMITS]
JOINT_LIMITS_HI: list[float] = [hi for _, hi in GO2_LIMITS]

# The maker's Go2-W URDF (robots/go2w_description/urdf/go2w_description.urdf) has the same legs, but writes the
# front thighs' lower limit as -pi/2 in full.
_W_FRONT_THIGH = (-1.5707963267948966, 3.4907)
GO2W_LIMITS: tuple[tuple[float, float], ...] = (
    _HIP, _W_FRONT_THIGH, _CALF,
    _HIP, _W_FRONT_THIGH, _CALF,
    _HIP, _REAR_THIGH, _CALF,
    _HIP, _REAR_THIGH, _CALF,
)
# The Go2-W's wheel motors in rt/lowstate, after the twelve legs. Not confirmed on a real Go2-W.
GO2W_WHEELS: tuple[str, ...] = ("wheel_fr", "wheel_fl", "wheel_rr", "wheel_rl")

# The SDK's return codes (rpc/internal.py of the copy).
RC_OK = 0
RC_CLIENT_SEND = 3102
RC_API_NOT_REG = 3103
RC_API_TIMEOUT = 3104
"""No answer within the client's timeout. For a long action, such as a dance, the robot is still running it."""
RC_API_NOT_IMPL = 3203

_OK_CODES = {RC_OK, RC_API_TIMEOUT}

MOTION_TIMEOUT_S = 10.0
STOP_TIMEOUT_S = 1.0          # a StopMove unanswered within this is followed by Damp()
STOP_CHECK_S = 0.5
STILL_SPEED_M_S = 0.05        # faster than this STOP_CHECK_S after StopMove, the dog is damped
WATCHDOG_S = 0.5              # no move_base for this long after one that moves: StopMove
WATCHDOG_TICK_S = 0.05
DISCOVERY_WAIT_S = 3.0        # DDS needs time to find the robot after the factory starts
STATE_WAIT_S = 10.0
STOP_JOIN_S = 5.0
NAVIGATE_SPEED_M_S = 0.3
NAVIGATE_TICK_S = 0.1

LOCAL_NETWORK = ("On a Mac, allow this app under System Settings, Privacy and Security, Local Network, then try "
                 "again.")
NOTHING_CAME = f"Nothing came from the robot. {LOCAL_NETWORK}"

# Tests replace these.
_monotonic = time.monotonic
_sleep = time.sleep


def _wait(event: threading.Event, seconds: float) -> None:
    event.wait(seconds)


def local_address_for(host: str) -> str:
    """This computer's address toward ``host``. No packet is sent: a UDP socket's ``connect`` only picks the route."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((host, 9))
        return str(probe.getsockname()[0])


def _import_sdk() -> types.SimpleNamespace:
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.core.channel import ChannelFactory, ChannelSubscriber
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.go2.sport.sport_client import SportClient
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.go2.video.video_client import VideoClient
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, SportModeState_

    return types.SimpleNamespace(
        ChannelFactory=ChannelFactory, ChannelSubscriber=ChannelSubscriber, SportClient=SportClient,
        VideoClient=VideoClient, LowState_=LowState_, SportModeState_=SportModeState_,
    )


def _code_words(code: Any) -> str:
    if code is None:
        return "raised instead of answering"
    if code == RC_API_TIMEOUT:
        return "did not answer in time"
    if code == RC_CLIENT_SEND:
        return "could not be sent"
    return f"returned {code}"


class Go2Adapter(QuadrupedRobot):
    """The Unitree Go2 EDU, through the maker's sport service."""

    SLUG: ClassVar[str] = "unitree_go2"
    MODEL: ClassVar[str] = "Go2 EDU"
    READY_TIMEOUT_S = 40.0
    DISCONNECT_TIMEOUT_S = 8.0

    # EconomicGait has no call in the SDK. ClassicWalk takes a bool, so it is a toggle.
    GAITS: ClassVar[dict[str, str]] = {"walk": "StaticWalk", "trot": "TrotRun", "free": "FreeWalk"}
    TRICKS: ClassVar[dict[str, str]] = {
        "hello": "Hello", "stretch": "Stretch", "heart": "Heart", "dance1": "Dance1", "dance2": "Dance2",
        "sit": "Sit", "scrape": "Scrape",
    }
    TOGGLE_TRICKS: ClassVar[dict[str, str]] = {"pose": "Pose", "classic_walk": "ClassicWalk",
                                                "free_avoid": "FreeAvoid"}
    LIMITS: ClassVar[tuple[tuple[float, float], ...]] = GO2_LIMITS
    WHEELS: ClassVar[tuple[str, ...]] = ()

    CAPABILITIES: ClassVar[dict[str, Any]] = {
        "dof": NUM_JOINTS,
        "max_reach_m": 0.0,
        "max_base_speed_m_s": 3.7,
        "max_vyaw_rad_s": 3.5,
        "has_gripper": False,
        "joint_limits_lo": JOINT_LIMITS_LO,
        "joint_limits_hi": JOINT_LIMITS_HI,
        "max_gripper_force_n": 0.0,
        "inference": "edge_or_offboard",
        "extras": {
            "gaits": ["free"],
            "tricks": sorted(TRICKS),
            "toggle_tricks": sorted(TOGGLE_TRICKS),
            "sensors": ["front_camera"],
        },
    }

    def __init__(
        self,
        host: str | None = None,
        interface: str | None = None,
        *,
        connect_retries: int = 3,
        connect_retry_delay: float = 2.0,
        dds_domain: int = 0,
    ) -> None:
        """``host`` is the robot's address (192.168.123.161 over Ethernet), ``interface`` this computer's network
        interface wired to it; one is needed, and ``interface`` wins. ``dds_domain`` is 0 on every Unitree robot."""
        super().__init__()
        for name, value in (("host", host), ("interface", interface)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{self.MODEL}: {name} must be a non-empty string, not {value!r}")
        if host is None and interface is None:
            raise ValueError(f"{self.MODEL}: give the robot's host (its address, 192.168.123.161 over Ethernet) "
                             "or the interface wired to it")
        if not isinstance(connect_retries, int) or isinstance(connect_retries, bool) or connect_retries < 1:
            raise ValueError(f"{self.MODEL}: connect_retries must be 1 or more, not {connect_retries!r}")
        if not isinstance(connect_retry_delay, (int, float)) or not math.isfinite(connect_retry_delay) \
                or connect_retry_delay < 0:
            raise ValueError(f"{self.MODEL}: connect_retry_delay must be 0 or more seconds, not "
                             f"{connect_retry_delay!r}")
        if not isinstance(dds_domain, int) or isinstance(dds_domain, bool) or not 0 <= dds_domain <= 232:
            raise ValueError(f"{self.MODEL}: dds_domain must be an integer from 0 to 232, not {dds_domain!r}")
        self.host = host
        self.interface = interface
        self.dds_domain = dds_domain
        self._connect_retries = connect_retries
        self._connect_retry_delay = float(connect_retry_delay)
        self._connected = False

        # Stops go through their own client, with the short STOP_TIMEOUT_S.
        self._sport: Any = None
        self._stop_client: Any = None
        self._video_client: Any = None
        self._subscribers: list[Any] = []
        self._sport_state: Any = None
        self._low_state: Any = None
        self._state_lock = threading.Lock()
        self._state_came = threading.Event()

        self._stop_count = 0
        # Never cleared: once set, nothing that moves the dog is sent.
        self._latched = False
        # Every command that moves the dog goes out under this lock, with _in_flight set while it is sent.
        self._move_lock = threading.Lock()
        self._in_flight = False
        self._motion_sent = 0
        # One stop thread at a time; it sends StopMove again for every stop asked, so no stop is dropped.
        self._stop_thread: threading.Thread | None = None
        self._stop_running = False
        self._stop_asked = threading.Event()
        self._stop_in_flight = False

        self._watch_lock = threading.Lock()
        self._watch_armed = False
        self._last_move_at = 0.0
        self._watch_stop = threading.Event()
        self._watch_thread: threading.Thread | None = None

    def _do_connect(self) -> bool:
        if self._connected:
            return True
        if self._latched:
            logger.error("%s was stopped: this driver does not start it again (start a new one)", self.MODEL)
            return False
        try:
            sdk = _import_sdk()
        except ImportError as exc:
            from monorobot.install_hints import missing

            why = f"the Unitree SDK cannot load ({exc})"
            logger.error("%s: %s", self.MODEL, missing(
                "unitree_go2", why=why, end=".",
                checkout=f"{why}. Install monorobot's unitree_go2 extra; cyclonedds has wheels for macOS and Linux "
                         "x86_64 on Python 3.12 and 3.13 only."))
            return False
        if not self._start_dds(sdk):
            return False
        for attempt in range(1, self._connect_retries + 1):
            try:
                self._open_clients(sdk)
                if self._state_came.wait(STATE_WAIT_S):
                    break
                raise TimeoutError(f"no rt/sportmodestate within {STATE_WAIT_S:.0f} s")
            except Exception as exc:  # noqa: BLE001 - the SDK raises plain Exception; each is a failed attempt
                self._close_clients()
                logger.warning("%s: connect attempt %d of %d failed: %s", self.MODEL, attempt,
                               self._connect_retries, exc)
                if attempt == self._connect_retries:
                    self._say_nothing_came()
                    return False
                _sleep(self._connect_retry_delay)
        self._start_watchdog()
        self._connected = True
        logger.info("%s connected through %s", self.MODEL, self._where())
        return True

    def _where(self) -> str:
        return f"interface {self.interface}" if self.interface is not None else f"host {self.host}"

    def _say_nothing_came(self) -> None:
        if platform.system() == "Darwin":
            logger.error("%s at %s: %s", self.MODEL, self._where(), NOTHING_CAME)
        else:
            logger.error("%s at %s: nothing came from the robot. Is it on, and wired to this computer?",
                         self.MODEL, self._where())

    def _start_dds(self, sdk: types.SimpleNamespace) -> bool:
        """The SDK's DDS factory is one per process: a second robot in the same process shares it."""
        address = None
        if self.interface is None:
            try:
                address = local_address_for(str(self.host))
            except OSError as exc:
                extra = f" {LOCAL_NETWORK}" if platform.system() == "Darwin" else ""
                logger.error("%s: no route from this computer to %s (%s). Is the computer on the robot's network "
                             "(192.168.123.x over Ethernet)?%s", self.MODEL, self.host, exc, extra)
                return False
        try:
            if address is not None:
                ok = sdk.ChannelFactory().Init(self.dds_domain, networkAddress=address)
            else:
                ok = sdk.ChannelFactory().Init(self.dds_domain, self.interface)
        except Exception as exc:  # noqa: BLE001 - said below
            logger.error("%s: DDS did not start on %s: %s", self.MODEL, address or self.interface, exc)
            return False
        if not ok:
            logger.error("%s: DDS did not start on %s", self.MODEL, address or self.interface)
            return False
        logger.info("%s: DDS started on %s", self.MODEL,
                    f"this computer's address {address}" if address else f"interface {self.interface}")
        _sleep(DISCOVERY_WAIT_S)
        return True

    def _open_clients(self, sdk: types.SimpleNamespace) -> None:
        self._state_came.clear()
        sport = sdk.SportClient()
        sport.SetTimeout(MOTION_TIMEOUT_S)
        sport.Init()
        stop = sdk.SportClient()
        stop.SetTimeout(STOP_TIMEOUT_S)
        stop.Init()
        self._sport, self._stop_client = sport, stop
        state = sdk.ChannelSubscriber("rt/sportmodestate", sdk.SportModeState_)
        state.Init(self._on_sport_state, 10)
        self._subscribers.append(state)
        low = sdk.ChannelSubscriber("rt/lowstate", sdk.LowState_)
        low.Init(self._on_low_state, 10)
        self._subscribers.append(low)
        try:
            video = sdk.VideoClient()
            video.SetTimeout(3.0)
            video.Init()
            self._video_client = video
        except Exception as exc:  # noqa: BLE001 - the camera is optional
            logger.warning("%s: no front camera client: %s", self.MODEL, exc)
            self._video_client = None

    def _close_clients(self) -> None:
        for subscriber in self._subscribers:
            try:
                subscriber.Close()
            except Exception:  # noqa: BLE001 - closing what may never have opened
                pass
        self._subscribers = []
        self._sport = self._stop_client = self._video_client = None

    def _do_disconnect(self) -> None:
        """Let a running stop end, then ``Damp()``: the dog lies down where it stands."""
        self._stop_watchdog()
        thread = self._stop_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(STOP_JOIN_S)
        if self._stop_client is not None:
            code = self._call(self._stop_client, "Damp")
            if code == RC_OK:
                logger.info("%s: Damp sent at disconnect: the dog lies down", self.MODEL)
            else:
                logger.error("%s: Damp at disconnect %s: use the maker's remote", self.MODEL, _code_words(code))
        self._close_clients()
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def emergency_stop(self) -> None:
        """Send ``StopMove`` on a thread of its own and return at once; the dog stays standing.

        ``Damp`` follows only if ``StopMove`` fails or the dog still moves ``STOP_CHECK_S`` later: damping a
        walking dog could tip it over. A walk or a wait in progress returns False.
        """
        self._stop(latch=False)

    def _stop_and_latch(self) -> None:
        """Latch, then stop: nothing moves the dog again and connect is refused; only a new driver starts unlatched."""
        self._stop(latch=True)

    def _stop(self, latch: bool) -> None:
        if latch:
            self._latched = True
        with self._watch_lock:
            self._stop_count += 1
            self._watch_armed = False
        # Read after the count and the latch are set: a motion call sets _in_flight before it reads them, so either
        # it sees them and sends nothing, or this sees it in flight and the stop sends StopMove again after it.
        in_flight = self._in_flight
        with self._watch_lock:
            if self._stop_client is None:
                logger.warning("%s: stop%s; not connected, so nothing was sent", self.MODEL,
                               " and latch" if latch else "")
                return
            # The watchdog is disarmed, so this stop needs its own StopMove after any Move before it.
            self._stop_in_flight = self._stop_in_flight or in_flight
            self._stop_asked.set()
            if not self._stop_running:
                self._stop_running = True
                self._stop_thread = threading.Thread(target=self._stop_sequence, daemon=True, name="go2-stop")
                self._stop_thread.start()
        logger.warning("%s: stop%s: stopping the walk", self.MODEL, " and latch" if latch else "")

    def _stop_sequence(self) -> None:
        """Ends under the lock ``_stop`` starts it under, so a stop that comes as it ends starts a new thread."""
        while True:
            with self._watch_lock:
                client = self._stop_client
                if not self._stop_asked.is_set() or client is None:
                    self._stop_running = False
                    return
                self._stop_asked.clear()
                in_flight, self._stop_in_flight = self._stop_in_flight, False
            try:
                self._stop_once(client, in_flight)
            except Exception:  # noqa: BLE001 - the next stop asked must still run
                logger.exception("%s: stop: the stop failed; use the maker's remote if the dog still moves",
                                 self.MODEL)

    def _stop_once(self, client: Any, in_flight: bool) -> None:
        code = self._call(client, "StopMove")
        if code == RC_OK:
            logger.warning("%s: stop: StopMove sent", self.MODEL)
        else:
            logger.error("%s: stop: StopMove %s", self.MODEL, _code_words(code))
        if in_flight:
            got = self._move_lock.acquire(timeout=STOP_TIMEOUT_S)
            if got:
                self._move_lock.release()
            again = self._call(client, "StopMove")
            logger.warning("%s: stop: StopMove sent again after the command in flight (%s)", self.MODEL,
                           "answered" if again == RC_OK else _code_words(again))
            if code == RC_OK:
                code = again
        sent = self._motion_sent
        if code != RC_OK:
            self._damp(client, "StopMove did not work")
            return
        _wait(self._stop_asked, STOP_CHECK_S)
        if self._stop_asked.is_set():
            logger.warning("%s: stop: another stop came during the check, so StopMove is sent again", self.MODEL)
            return
        if self._motion_sent != sent:
            logger.warning("%s: stop: a new command came after the stop, so the speed is not checked", self.MODEL)
            return
        speed = self._speed()
        if speed is None:
            logger.warning("%s: stop: no state from the robot to check that it stopped", self.MODEL)
        elif speed > STILL_SPEED_M_S:
            self._damp(client, f"the dog still moves at {speed:.2f} m/s {STOP_CHECK_S} s after StopMove")
        else:
            logger.warning("%s: stop: the dog stopped and stays standing", self.MODEL)

    def _damp(self, client: Any, why: str) -> None:
        logger.error("%s: stop: %s; sending Damp (the dog lies down)", self.MODEL, why)
        code = self._call(client, "Damp")
        if code == RC_OK:
            logger.warning("%s: stop: Damp sent; the dog lies down", self.MODEL)
        else:
            logger.error("%s: the dog did not answer the stop: use the maker's remote now (Damp %s)", self.MODEL,
                         _code_words(code))

    def _call(self, client: Any, name: str, *args: Any) -> int | None:
        try:
            return int(getattr(client, name)(*args))
        except Exception as exc:  # noqa: BLE001 - said by the caller in words
            logger.error("%s: %s raised: %s", self.MODEL, name, exc)
            return None

    def _speed(self) -> float | None:
        with self._state_lock:
            state = self._sport_state
        if state is None:
            return None
        return math.hypot(float(state.velocity[0]), float(state.velocity[1]))

    def _start_watchdog(self) -> None:
        self._watch_stop.clear()
        with self._watch_lock:
            self._watch_armed = False
        self._watch_thread = threading.Thread(target=self._watch, daemon=True, name="go2-watchdog")
        self._watch_thread.start()

    def _stop_watchdog(self) -> None:
        self._watch_stop.set()
        thread = self._watch_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(1.0)
        self._watch_thread = None

    def _watch(self) -> None:
        while not self._watch_stop.wait(WATCHDOG_TICK_S):
            self._watchdog_check()

    def _feed(self, moving: bool) -> None:
        with self._watch_lock:
            self._watch_armed = moving
            self._last_move_at = _monotonic()

    def _watchdog_check(self) -> bool:
        with self._watch_lock:
            if not self._watch_armed or _monotonic() - self._last_move_at < WATCHDOG_S:
                return False
            self._watch_armed = False
            client = self._stop_client
        if client is None:
            return False
        code = self._call(client, "StopMove")
        logger.warning("%s: no move_base for %.1f s: StopMove sent (%s)", self.MODEL, WATCHDOG_S,
                       "answered" if code == RC_OK else _code_words(code))
        return True

    def _on_sport_state(self, msg: Any) -> None:
        with self._state_lock:
            self._sport_state = msg
        self._state_came.set()

    def _on_low_state(self, msg: Any) -> None:
        with self._state_lock:
            self._low_state = msg

    def get_joint_positions(self) -> list[float]:
        """The 12 joint angles in radians, from ``rt/lowstate``; zeros before the first message."""
        with self._state_lock:
            low = self._low_state
        if low is None:
            return [0.0] * NUM_JOINTS
        return [float(low.motor_state[i].q) for i in range(NUM_JOINTS)]

    def get_telemetry(self) -> TelemetryFrame:
        """``imu`` is [roll, pitch, yaw] in radians and ``base_velocity`` is [vx, vy, vyaw]. ``pose`` is identity."""
        joints = self.get_joint_positions()
        base_vel = [0.0, 0.0, 0.0]
        imu_rpy = [0.0, 0.0, 0.0]
        is_moving = False
        battery_pct = None
        extra = None
        with self._state_lock:
            state, low = self._sport_state, self._low_state
        if state is not None:
            base_vel = [float(state.velocity[0]), float(state.velocity[1]), float(state.yaw_speed)]
            imu_rpy = [float(v) for v in state.imu_state.rpy[:3]]
            is_moving = math.hypot(base_vel[0], base_vel[1]) > 0.01
        if low is not None:
            battery_pct = float(low.bms_state.soc)
            if self.WHEELS:
                extra = {name: float(low.motor_state[NUM_JOINTS + i].dq) for i, name in enumerate(self.WHEELS)}
        return TelemetryFrame(
            ts=time.time(), robot=self.SLUG, joints=joints, pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], gripper=0.0,
            is_moving=is_moving, base_velocity=base_vel, imu=imu_rpy, battery_pct=battery_pct, extra=extra,
        )

    def _ensure_connected(self) -> None:
        if not self._connected:
            raise RuntimeError(f"{self.MODEL} adapter not connected. Call connect() first.")

    def _send(self, what: str, call: Any, stop_count: int | None = None) -> Any:
        """Send a motion command unless latched or a stop came since the ``stop_count`` snapshot. None when not sent."""
        with self._move_lock:
            self._in_flight = True
            try:
                if self._latched or (stop_count is not None and self._stop_count != stop_count):
                    logger.warning("%s: %s not sent: the dog was stopped", self.MODEL, what)
                    return None
                self._motion_sent += 1
                return call()
            finally:
                self._in_flight = False

    def move_base(self, vx: float, vy: float, vyaw: float) -> None:
        """One ``Move``; call it about every 0.1 s. 0.5 s after the last one that moves, the driver sends
        ``StopMove``; if the driver's process dies, only the robot's own timeout or the maker's remote stops it."""
        self._ensure_connected()
        moving = any(v != 0.0 for v in (vx, vy, vyaw))
        if self._latched:
            logger.warning("%s: move_base not sent: the dog was stopped", self.MODEL)
            return
        # Fed before the call too, so a slow answer does not trip the watchdog.
        self._feed(moving)
        result = self._send("move_base", lambda: self._sport.Move(vx, vy, vyaw))
        self._feed(moving and result is not None)
        logger.debug("Move(%s, %s, %s) -> %s", vx, vy, vyaw, result)

    def navigate_to(self, x: float, y: float, theta: float = 0.0) -> bool:
        """Walk open-loop toward (x, y) metres at up to 0.3 m/s, then stop.

        No odometry feedback; ``theta`` is ignored. Returns False if a stop comes during the walk.
        """
        self._ensure_connected()
        stop_count = self._stop_count
        if self._latched:
            logger.warning("%s: navigate_to not sent: the dog was stopped", self.MODEL)
            return False
        logger.warning("navigate_to is open-loop: use move_base for precise control")
        distance = math.hypot(x, y)
        if distance < 0.05:
            return True
        speed = min(NAVIGATE_SPEED_M_S, distance)
        duration = distance / speed
        heading = math.atan2(y, x)
        vx, vy = speed * math.cos(heading), speed * math.sin(heading)
        end_time = time.monotonic() + duration
        while time.monotonic() < end_time:
            if self._stop_count != stop_count or self._latched:
                return False
            self._feed(True)
            if self._send("navigate_to", lambda: self._sport.Move(vx, vy, 0.0), stop_count) is None:
                self._feed(False)
                return False
            time.sleep(NAVIGATE_TICK_S)
        if self._stop_count != stop_count or self._latched:
            return False
        self._feed(False)
        self._sport.StopMove()
        return True

    def stop_base(self) -> None:
        """Stop walking. The balance controller keeps the robot standing."""
        self._ensure_connected()
        self._feed(False)
        self._sport.StopMove()
        logger.info("Base movement stopped")

    def _command(self, what: str, name: str, *args: Any) -> bool:
        self._ensure_connected()
        result = self._send(what, lambda: getattr(self._sport, name)(*args))
        if result is None:
            return False
        logger.info("%s(%s) -> %s", name, ", ".join(map(str, args)), result)
        return result in _OK_CODES

    def stand(self) -> bool:
        """Uses ``RecoveryStand()``, which works from any position, unlike ``StandUp()``."""
        return self._command("stand", "RecoveryStand")

    def sit(self) -> bool:
        return self._command("sit", "StandDown")

    def recover(self) -> bool:
        return self.stand()

    def set_gait(self, gait: str) -> bool:
        """``gait`` is one of ``GAITS``. Raises ``ValueError`` for any other name."""
        self._ensure_connected()
        if gait not in self.GAITS:
            raise ValueError(f"Unknown gait: {gait!r}. Supported: {list(self.GAITS)}")
        return self._command(f"set_gait({gait!r})", self.GAITS[gait])

    def _do_trick(self, name: str) -> bool:
        return self._command(f"trick {name!r}", self.TRICKS[name])

    def _do_toggle_trick(self, name: str, activate: bool) -> bool:
        return self._command(f"toggle trick {name!r}", self.TOGGLE_TRICKS[name], activate)

    def wait_for_action(self, timeout: float = 40.0, poll_hz: float = 10.0) -> bool:
        """Block until the current action, such as a dance, finishes.

        An action is done when ``SportModeState_.progress`` rises above zero and then returns to about 0.
        Returns False on timeout or when a stop comes while it waits.
        """
        stop_count = self._stop_count
        deadline = time.monotonic() + timeout
        interval = 1.0 / poll_hz
        saw_progress = False
        time.sleep(0.5)
        while time.monotonic() < deadline:
            if self._stop_count != stop_count:
                logger.warning("Stop while waiting for the action")
                return False
            with self._state_lock:
                state = self._sport_state
            if state is not None:
                progress = getattr(state, "progress", 0.0)
                if progress > 0.01:
                    saw_progress = True
                elif saw_progress:
                    logger.info("Action completed (progress returned to 0)")
                    return True
            time.sleep(interval)
        logger.warning("Action wait timed out after %ss", timeout)
        return False

    def body_pose(self, roll: float, pitch: float, yaw: float) -> bool:
        """Tilt the body while standing. Angles are in radians."""
        return self._command("body_pose", "Euler", roll, pitch, yaw)

    def capture_image(self) -> Any:
        """One front-camera frame as a BGR ``np.ndarray`` (H, W, 3), or ``None`` on failure."""
        self._ensure_connected()
        if self._video_client is None:
            logger.warning("VideoClient not available: cannot capture image")
            return None
        try:
            import numpy as np

            from monorobot.opencv import load_cv2

            cv2 = load_cv2()
            code, data = self._video_client.GetImageSample()
            if code != 0:
                logger.warning("GetImageSample failed with code %s", code)
                return None
            frame = cv2.imdecode(np.frombuffer(bytes(data), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                logger.warning("cv2.imdecode returned None")
                return None
            return frame
        except Exception as e:  # noqa: BLE001 - a frame that fails is None
            logger.warning("Image capture failed: %s", e)
            return None

    def save_image(self, path: str) -> bool:
        frame = self.capture_image()
        if frame is None:
            return False
        try:
            from monorobot.opencv import load_cv2

            load_cv2().imwrite(path, frame)
            return True
        except Exception as e:  # noqa: BLE001 - said below
            logger.error("Failed to save image: %s", e)
            return False


class Go2WAdapter(Go2Adapter):
    """The Unitree Go2-W: the Go2's legs with a wheel on each foot, through the same sport service.

    Gaits ``walk`` and ``trot``; no tricks, since which ones the Go2-W refuses is not confirmed. Wheel speeds (rad/s),
    if ``rt/lowstate`` carries them after the legs, go in the telemetry ``extra``, not in ``joints``.
    """

    SLUG: ClassVar[str] = "unitree_go2w"
    MODEL: ClassVar[str] = "Go2-W"
    GAITS: ClassVar[dict[str, str]] = {"walk": "StaticWalk", "trot": "TrotRun"}
    TRICKS: ClassVar[dict[str, str]] = {}
    TOGGLE_TRICKS: ClassVar[dict[str, str]] = {}
    LIMITS: ClassVar[tuple[tuple[float, float], ...]] = GO2W_LIMITS
    WHEELS: ClassVar[tuple[str, ...]] = GO2W_WHEELS

    CAPABILITIES: ClassVar[dict[str, Any]] = {
        **Go2Adapter.CAPABILITIES,
        "joint_limits_lo": [lo for lo, _ in GO2W_LIMITS],
        "joint_limits_hi": [hi for _, hi in GO2W_LIMITS],
        "extras": {"gaits": [], "tricks": [], "toggle_tricks": [], "sensors": ["front_camera"]},
    }
