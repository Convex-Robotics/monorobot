"""The Unitree G1 EDU (29 or 23 joints) and R1 EDU, walking under the maker's own balance controller.

Preview: not yet run on a real robot; tested against a stand-in, through the maker's Python SDK at 814556d.

Hold the maker's remote during every run. The app's Stop stops walking and keeps the robot standing. To make it go
limp, use the remote's damping (L2+B): a standing robot falls when damped.

The robot is at 192.168.123.x over Ethernet with no DHCP: give this computer a free address there. The maker's
services answer every client on the DDS domain, so run one Unitree robot per network. cyclonedds has wheels only for
macOS and Linux x86_64, on Python 3.12 and 3.13.
"""

from __future__ import annotations

import json
import logging
import math
import platform
import threading
import time
import types
from pathlib import Path
from typing import Any, ClassVar

from monorobot.hal.adapters.unitree_go2.adapter import LOCAL_NETWORK, NOTHING_CAME, local_address_for
from monorobot.hal.base import LeggedHumanoidRobot
from monorobot.hal.limits import urdf_joint_limits
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

SDK = "monorobot.hal.adapters.unitree_sdk.unitree_sdk2py"
SDK_COMMIT = "814556d15970dd2ecf1c9984e845ca02ab07e206"
DESCRIPTION = Path(__file__).resolve().parent / "description"

# The maker's API ids (g1/loco/g1_loco_api.py and r1/loco/r1_loco_api.py in the SDK copy).
API_GET_FSM_ID = 7001
API_GET_FSM_MODE = 7002
# ExecuteAction(99) releases a held arm gesture; the robot also lowers the arms by itself within 20 s.
RELEASE_ARMS = 99
# The Python SDK registers 7107 only; 7108 and 7113 come from the C++ SDK's g1_arm_action_api.hpp.
API_GET_ACTION_LIST = 7107
API_EXECUTE_CUSTOM_ACTION = 7108
API_STOP_CUSTOM_ACTION = 7113
TAUGHT = "taught/"
# The arm action state is JSON text {"holding", "id", "name"}; every taught motion has id 100 (the C++ header).
ARM_STATE_TOPIC = "rt/arm/action/state"
TAUGHT_ACTION_ID = 100

GESTURE_S = 4.0
STOP_TIMEOUT_S = 0.2
STOP_TICK_S = 1.0
STATE_WAIT_S = 5.0
FSM_FRESH_S = 1.0
FSM_ASKS = 3
STOP_JOIN_S = 2.0
MOVE_END_S = 2.0
TAUGHT_CALL_S = 10.0
TAUGHT_S = 30.0
TAUGHT_SEEN_S = 1.0
TAUGHT_NAME_MAX = 64
TAUGHT_MAX = 64

HELD_WORDS = ("the arms are holding a gesture: lower them with the maker's remote, or run the owner's checklist "
              "with --release; the robot lowers them by itself within 20 seconds, so the arms may move with no app "
              "running")

# The maker's return codes (rpc/internal.py in the SDK copy, and the maker's G1 service pages).
CODE_WORDS: dict[int, str] = {
    3102: "could not send",
    3104: "no answer in time",
    7301: "walking state not available",
    7302: "the robot is not in a state that walks",
    7303: "unknown task",
    7400: "another program drives the arms",
    7401: HELD_WORDS,
    7402: "unknown gesture",
    7404: "the robot is not in a state that plays gestures",
}

# FSM ids as each robot's SDK client names them; one id can differ per robot (702). The driver never sets the FSM.
G1_FSM_WORDS: dict[int, str] = {0: "zero torque", 1: "damped", 3: "sitting", 500: "started", 702: "lie to stand",
                                706: "squat and stand"}
R1_FSM_WORDS: dict[int, str] = {0: "zero torque", 1: "damped", 4: "stance", 701: "lie to stand", 702: "stand to lie",
                                811: "started"}

# Tests replace this clock.
_monotonic = time.monotonic


def code_words(code: int | None) -> str:
    if code is None:
        return "raised instead of answering"
    if code == 0:
        return "done"
    words = CODE_WORDS.get(int(code))
    return f"{words} (code {code})" if words else f"answered code {code}"


def fsm_words(fsm_id: int | None, fsm_mode: int | None = None, *, names: dict[int, str]) -> str:
    if fsm_id is None:
        return "FSM not read"
    name = names.get(fsm_id)
    text = f"FSM {fsm_id}" + (f" ({name})" if name else "")
    return text + (f", FSM mode {fsm_mode}" if fsm_mode is not None else "")


def taught_names(answer: Any) -> list[str] | None:
    """The taught motion names in a ``GetActionList`` answer, or None when its shape is not one this reads.

    The maker does not document the shape: this reads a JSON list, maybe under ``"data"``, of names or of objects
    with a ``"name"``. Objects with an ``"id"`` other than 100 are the maker's own actions and are left out."""
    if isinstance(answer, (str, bytes)):
        try:
            answer = json.loads(answer)
        except ValueError:
            return None
    for _ in range(2):
        if isinstance(answer, dict) and "data" in answer:
            answer = answer["data"]
            if isinstance(answer, (str, bytes)):
                try:
                    answer = json.loads(answer)
                except ValueError:
                    return None
    if not isinstance(answer, list):
        return None
    names: list[str] = []
    for item in answer:
        if isinstance(item, dict):
            number = item.get("id")
            if isinstance(number, int) and not isinstance(number, bool) and number != TAUGHT_ACTION_ID:
                continue
            item = item.get("name")
        if not isinstance(item, str):
            continue
        name = item.strip()
        if (not name or len(name) > TAUGHT_NAME_MAX or not name.isprintable() or name in names
                or name in MAKER_ACTION_NAMES):
            continue
        names.append(name)
        if len(names) == TAUGHT_MAX:
            break
    return names


def _arm_caps(urdf: str, joints: tuple[str, ...], walk: dict[str, list[float]],
              gestures: list[str]) -> dict[str, Any]:
    limits = urdf_joint_limits(DESCRIPTION / urdf, [f"{name}_joint" for name in joints])
    half = len(joints) // 2
    arms = {side: {"joint_limits_lo": [lo for lo, _ in part], "joint_limits_hi": [hi for _, hi in part]}
            for side, part in (("left", limits[:half]), ("right", limits[half:]))}
    return {
        "kind": "humanoid",
        "dof": len(joints),
        "has_gripper": False,
        "joint_limits_lo": [lo for lo, _ in limits],
        "joint_limits_hi": [hi for _, hi in limits],
        "arms": arms,
        "walk": walk,
        "max_base_speed_m_s": max(abs(v) for key in ("vx", "vy") for v in walk[key]),
        "max_vyaw_rad_s": max(abs(v) for v in walk["vyaw"]),
        "extras": {"gestures": gestures},
    }


def _import_sdk(robot: str) -> types.SimpleNamespace:
    """Imports cyclonedds, so only connect() calls it and the module imports without it."""
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.core.channel import ChannelFactory, ChannelSubscriber
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    if robot == "g1":
        from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient
        from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
    else:
        from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.r1.loco.r1_loco_client import LocoClient
        G1ArmActionClient = None  # noqa: N806 - the R1 has no arm action service
        String_ = None  # noqa: N806 - nor its state
    return types.SimpleNamespace(ChannelFactory=ChannelFactory, ChannelSubscriber=ChannelSubscriber,
                                 LowState_=LowState_, LocoClient=LocoClient, ArmClient=G1ArmActionClient,
                                 String_=String_)


G1_ARM_JOINTS: tuple[str, ...] = tuple(
    f"{side}_{joint}" for side in ("left", "right")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch",
                  "wrist_yaw")
)
FIVE_ARM_JOINTS: tuple[str, ...] = tuple(
    f"{side}_{joint}" for side in ("left", "right")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")
)

# Walk ranges are our own preview numbers: the maker publishes none.
G1_WALK: dict[str, list[float]] = {"vx": [-0.3, 0.5], "vy": [-0.3, 0.3], "vyaw": [-0.6, 0.6], "navigate_m": [0.05, 3.0]}
R1_WALK: dict[str, list[float]] = {"vx": [-0.2, 0.3], "vy": [-0.2, 0.2], "vyaw": [-0.5, 0.5], "navigate_m": [0.05, 2.0]}

# "wave" is task 0 of the walking service; the rest are ids from g1/arm/g1_arm_action_client.py in the SDK copy.
# Task 1, "wave and turn", turns the body and is left out.
G1_GESTURES: dict[str, tuple[str, int]] = {
    "wave": ("task", 0), "two_hand_kiss": ("action", 11), "left_kiss": ("action", 12),
    "right_kiss": ("action", 13), "hands_up": ("action", 15), "clap": ("action", 17), "high_five": ("action", 18),
    "hug": ("action", 19), "heart": ("action", 20), "right_heart": ("action", 21), "reject": ("action", 22),
    "right_hand_up": ("action", 23), "x_ray": ("action", 24), "face_wave": ("action", 25),
    "high_wave": ("action", 26), "shake_hand": ("action", 27),
}
MAKER_ACTION_NAMES = frozenset(
    {"release arm", "release_arm", "two-hand kiss", "left kiss", "right kiss", "hands up", "clap", "high five", "hug",
     "heart", "right heart", "reject", "right hand up", "x-ray", "face wave", "high wave", "shake hand"}
    | set(G1_GESTURES)
)
# The R1's hand shake is two tasks (2 offers the hand, 3 ends), so one call would leave the hand out.
R1_GESTURES: dict[str, tuple[str, int]] = {"wave": ("task", 0)}

# mode_machine of each G1 build (robots/g1_description/README.md:11-28 of the maker's unitree_ros at 725b59b).
G1_29_MODES = frozenset({5, 6, 11, 12, 13, 14, 15, 16, 18})
G1_23_MODES = frozenset({4, 10})
G1_PLUS_MODE = 23

# Arm slots of rt/lowstate: the SDK examples' G1JointIndex (g1) and joint_idx_in_idl (r1).
G1_29_SLOTS = {"left": (15, 16, 17, 18, 19, 20, 21), "right": (22, 23, 24, 25, 26, 27, 28)}
FIVE_SLOTS = {"left": (15, 16, 17, 18, 19), "right": (22, 23, 24, 25, 26)}


class UnitreeHumanoid(LeggedHumanoidRobot):
    SLUG: ClassVar[str] = ""
    MODEL: ClassVar[str] = ""
    SDK_ROBOT: ClassVar[str] = "g1"
    SLOTS: ClassVar[dict[str, tuple[int, ...]]] = {}
    GESTURES: ClassVar[dict[str, tuple[str, int]]] = {}
    READY_TIMEOUT_S = 30.0
    DISCONNECT_TIMEOUT_S = 5.0
    CAPABILITIES: ClassVar[dict[str, Any]] = {}

    def __init__(self, host: str, interface: str | None = None, *, dds_domain: int = 0) -> None:
        """``host`` is the robot's address; ``interface``, when given, is this computer's network interface wired to
        it and is used instead. ``dds_domain`` is 0 on every Unitree robot."""
        super().__init__()
        if not isinstance(host, str) or not host.strip():
            raise ValueError(f"{self.MODEL}: give the robot's host, its address over Ethernet (192.168.123.x), "
                             f"not {host!r}")
        if interface is not None and (not isinstance(interface, str) or not interface.strip()):
            raise ValueError(f"{self.MODEL}: interface must be a non-empty string, not {interface!r}")
        if not isinstance(dds_domain, int) or isinstance(dds_domain, bool) or not 0 <= dds_domain <= 232:
            raise ValueError(f"{self.MODEL}: dds_domain must be an integer from 0 to 232, not {dds_domain!r}")
        self.host = host
        self.interface = interface
        self.dds_domain = dds_domain
        self._connected = False
        self._loco: Any = None
        self._arm: Any = None
        self._stop_client: Any = None
        self._subscribers: list[Any] = []
        self._low_state: Any = None
        self._state_lock = threading.Lock()
        self._state_came = threading.Event()
        self._fsm: tuple[int | None, int | None] = (None, None)
        self._fsm_at = -math.inf
        self._mode_machine: int | None = None
        self._held: str | None = None
        self._taught_client: Any = None
        self._arm_stop: Any = None
        self._taught: list[str] = []
        self._taught_playing: str | None = None
        self._taught_until = math.inf
        self._taught_lock = threading.Lock()
        self._taught_sending = False
        self._taught_stopped = False
        self._arm_state: dict[str, Any] | None = None
        self._last_walk_at = -math.inf
        self._halt_cv = threading.Condition()
        self._halt_wanted = False
        self._halt_quit = False
        self._halt_thread: threading.Thread | None = None

    def _do_connect(self) -> bool:
        if self._connected:
            return True
        try:
            sdk = _import_sdk(self.SDK_ROBOT)
        except ImportError as exc:
            from monorobot.install_hints import missing

            why = f"the Unitree SDK cannot load ({exc})"
            logger.error("%s: %s", self.MODEL, missing(
                "unitree_humanoid", why=why, end=".",
                checkout=f"{why}. Install monorobot's unitree_humanoid extra; cyclonedds has wheels for macOS and "
                         "Linux x86_64 on Python 3.12 and 3.13 only."))
            return False
        if not self._start_dds(sdk):
            return False
        try:
            self._open(sdk)
            if not self._state_came.wait(STATE_WAIT_S):
                self._say_nothing_came()
                self._close()
                return False
            if not self._check_build() or not self._first_fsm():
                self._close()
                return False
            self._read_taught()
        except Exception as exc:  # noqa: BLE001 - the SDK raises plain Exception; connect fails in words
            logger.error("%s: connect failed: %s", self.MODEL, exc)
            self._close()
            return False
        self._start_halt_thread()
        self._connected = True
        logger.info("%s connected through %s; %s", self.MODEL, self._where(), self.fsm_words(*self._fsm))
        return True

    def _where(self) -> str:
        return f"interface {self.interface}" if self.interface is not None else f"host {self.host}"

    def _say_nothing_came(self) -> None:
        if platform.system() == "Darwin":
            logger.error("%s at %s: no rt/lowstate within %g s. %s", self.MODEL, self._where(), STATE_WAIT_S,
                         NOTHING_CAME)
        else:
            logger.error("%s at %s: no rt/lowstate within %g s: nothing came from the robot. Is it on, and wired to "
                         "this computer?", self.MODEL, self._where(), STATE_WAIT_S)

    def _start_dds(self, sdk: types.SimpleNamespace) -> bool:
        """The SDK's DDS factory is one per process: a second robot in the same process shares it."""
        address = None
        if self.interface is None:
            try:
                address = local_address_for(self.host)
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
        return True

    def _open(self, sdk: types.SimpleNamespace) -> None:
        self._state_came.clear()
        low = sdk.ChannelSubscriber("rt/lowstate", sdk.LowState_)
        low.Init(self._on_low_state, 10)
        self._subscribers.append(low)
        # The loco and arm clients keep the SDK's 1.0 s timeout; stops and taught motions get clients of their own.
        loco = sdk.LocoClient()
        loco.Init()
        stop = sdk.LocoClient()
        stop.SetTimeout(STOP_TIMEOUT_S)
        stop.Init()
        self._loco, self._stop_client = loco, stop
        if sdk.ArmClient is not None:
            arm = sdk.ArmClient()
            arm.Init()
            taught = sdk.ArmClient()
            taught.SetTimeout(TAUGHT_CALL_S)
            taught.Init()
            taught._RegistApi(API_EXECUTE_CUSTOM_ACTION, 0)
            arm_stop = sdk.ArmClient()
            arm_stop.SetTimeout(STOP_TIMEOUT_S)
            arm_stop.Init()
            arm_stop._RegistApi(API_STOP_CUSTOM_ACTION, 0)
            self._arm, self._taught_client, self._arm_stop = arm, taught, arm_stop
            state = sdk.ChannelSubscriber(ARM_STATE_TOPIC, sdk.String_)
            state.Init(self._on_arm_state, 10)
            self._subscribers.append(state)

    def _close(self) -> None:
        for subscriber in self._subscribers:
            try:
                subscriber.Close()
            except Exception:  # noqa: BLE001 - closing what may never have opened
                pass
        self._subscribers = []
        self._loco = self._arm = self._stop_client = self._taught_client = self._arm_stop = None
        self._taught = []
        with self._state_lock:
            self._arm_state = None

    def _check_build(self) -> bool:
        with self._state_lock:
            low = self._low_state
        self._mode_machine = int(low.mode_machine)
        logger.info("%s: the robot reports mode_machine %d", self.MODEL, self._mode_machine)
        return self._check_mode_machine(self._mode_machine)

    def _check_mode_machine(self, mode: int) -> bool:
        return True

    def _first_fsm(self) -> bool:
        for _ in range(FSM_ASKS):
            code, fsm = self._read_fsm()
            if code == 0:
                logger.info("%s: %s", self.MODEL, self.fsm_words(*fsm))
                return True
        logger.error("%s: the robot's walking service did not tell its state (%s): is the robot started with the "
                     "maker's remote?", self.MODEL, code_words(code))
        return False

    def _read_taught(self) -> None:
        if self._arm is None:
            return
        code, data = self._rpc(self._arm, API_GET_ACTION_LIST, "{}")
        if code != 0:
            logger.warning("%s: the arm action service did not list its taught motions (%s), so none are offered",
                           self.MODEL, code_words(code))
            return
        names = taught_names(data)
        if names is None:
            logger.warning("%s: the arm action service listed its actions as %.200r, which this driver does not read, "
                           "so no taught motion is offered", self.MODEL, data)
            return
        self._taught = names
        if names:
            logger.info("%s: taught motions on this robot: %s", self.MODEL, ", ".join(names))
        else:
            logger.info("%s: no taught motion on this robot", self.MODEL)

    def _gesture_names(self) -> list[str]:
        return super()._gesture_names() + [TAUGHT + name for name in self._taught]

    def _do_disconnect(self) -> None:
        """Stop walking and close; the robot stays standing. The zero velocity must be the last command sent."""
        with self._stop_cond:
            self._stops += 1
            self._stop_cond.notify_all()
        # A taught motion may start only when its call answers, up to TAUGHT_CALL_S later.
        with self._taught_lock:
            wait = MOVE_END_S + (TAUGHT_CALL_S if self._taught_sending else 0.0)
        quiet = self._move_lock.acquire(timeout=wait)
        if not quiet:
            logger.warning("%s: a move did not end within %g s of the disconnect", self.MODEL, wait)
        try:
            self._end_halt_thread()
            self._stop_taught("at disconnect")
            client = self._stop_client
            if client is not None:
                self._send_halt(client, "at disconnect")
            if self._held is not None:
                logger.warning("%s: %s still: %s", self.MODEL, self._held, HELD_WORDS)
            self._close()
            self._connected = False
        finally:
            if quiet:
                self._move_lock.release()

    def is_connected(self) -> bool:
        return self._connected

    def _ask_fsm_id(self, client: Any) -> tuple[int | None, Any]:
        try:
            code, value = client.GetFsmId()
        except Exception as exc:  # noqa: BLE001 - a failed read
            logger.error("%s: GetFsmId raised: %s", self.MODEL, exc)
            return None, None
        return int(code), value

    def _ask_fsm_mode(self, client: Any) -> tuple[int | None, Any]:
        """API 7002: the SDK's G1 client registers it without a method."""
        return self._rpc_data(client, API_GET_FSM_MODE)

    def _rpc(self, client: Any, api: int, parameter: str) -> tuple[int | None, Any]:
        try:
            code, data = client._Call(api, parameter)
        except Exception as exc:  # noqa: BLE001 - said by the caller in words
            logger.error("%s: API %d raised: %s", self.MODEL, api, exc)
            return None, None
        return int(code), (data if code == 0 else None)

    def _rpc_data(self, client: Any, api: int) -> tuple[int | None, Any]:
        code, data = self._rpc(client, api, "{}")
        if code != 0:
            return code, None
        try:
            return 0, json.loads(data).get("data")
        except (TypeError, ValueError, AttributeError):
            logger.error("%s: API %d answered %r, not the maker's JSON", self.MODEL, api, data)
            return None, None

    def _read_fsm(self) -> tuple[int | None, tuple[int | None, int | None]]:
        client = self._loco
        if client is None:
            return None, (None, None)
        code, fsm_id = self._ask_fsm_id(client)
        if code != 0 or not isinstance(fsm_id, int):
            self._fsm, self._fsm_at = (None, None), _monotonic()
            return (code if code != 0 else None), self._fsm
        mode_code, fsm_mode = self._ask_fsm_mode(client)
        if mode_code != 0 or not isinstance(fsm_mode, int):
            fsm_mode = None
        self._fsm, self._fsm_at = (fsm_id, fsm_mode), _monotonic()
        return 0, self._fsm

    def _walks_in(self, fsm_id: int | None, fsm_mode: int | None) -> bool:
        raise NotImplementedError

    def _walking_allowed(self) -> bool:
        if not self._connected:
            return False
        if _monotonic() - self._fsm_at > FSM_FRESH_S:
            code, _ = self._read_fsm()
            if code != 0:
                logger.warning("%s: the FSM could not be read (%s), so nothing is sent", self.MODEL,
                               code_words(code))
                return False
        if self._walks_in(*self._fsm):
            return True
        logger.warning("%s: the robot is in %s, where this driver does not walk it (%s)", self.MODEL,
                       self.fsm_words(*self._fsm), self.WALKS_IN_WORDS)
        return False

    WALKS_IN_WORDS: ClassVar[str] = ""
    FSM_NAMES: ClassVar[dict[int, str]] = {}

    def fsm_words(self, fsm_id: int | None, fsm_mode: int | None = None) -> str:
        return fsm_words(fsm_id, fsm_mode, names=self.FSM_NAMES)

    def _call(self, client: Any, name: str, *args: Any) -> int | None:
        try:
            return int(getattr(client, name)(*args))
        except Exception as exc:  # noqa: BLE001 - said by the caller in words
            logger.error("%s: %s raised: %s", self.MODEL, name, exc)
            return None

    def _do_walk(self, vx: float, vy: float, vyaw: float, duration: float) -> None:
        client = self._loco
        if client is None:
            raise RuntimeError(f"{self.MODEL} is not connected. Call connect() first.")
        # Never longer than one tick: the robot stops by itself when the calls stop.
        code = self._call(client, "SetVelocity", vx, vy, vyaw, min(float(duration), self.WALK_TICK_S))
        if any((vx, vy, vyaw)):
            self._last_walk_at = _monotonic()
        if code != 0:
            raise RuntimeError(f"{self.MODEL}: SetVelocity({vx:.3f}, {vy:.3f}, {vyaw:.3f}) refused: "
                               f"{code_words(code)}")

    def _do_gesture(self, name: str, stops: int) -> bool:
        if name.startswith(TAUGHT):
            return self._play_taught(name[len(TAUGHT):], stops)
        kind, number = self.GESTURES[name]
        if self._stopped_since(stops):
            return False
        if kind == "task":
            code = self._call(self._loco, "SetTaskId", number)
        else:
            code = self._call(self._arm, "ExecuteAction", number)
        if code != 0:
            raise RuntimeError(f"{self.MODEL}: gesture {name!r} refused: {code_words(code)}")
        if kind == "action":
            self._held = name
        # No release after a stop: a release moves the arms.
        if not self._wait(GESTURE_S, stops) or self._stopped_since(stops):
            if self._held is not None:
                logger.warning("%s: stopped during %s: the arms are still holding %s. %s", self.MODEL, name,
                               self._held, HELD_WORDS)
            return False
        if kind == "action":
            code = self._call(self._arm, "ExecuteAction", RELEASE_ARMS)
            if code != 0:
                raise RuntimeError(f"{self.MODEL}: the release after {name!r} {code_words(code)}: the arms are "
                                   f"still holding {name}. {HELD_WORDS}")
            self._held = None
        return True

    def _play_taught(self, motion: str, stops: int) -> bool:
        """Play ``motion`` (API 7108) and wait until the arm action state names it, then names something else."""
        client = self._taught_client
        if client is None:
            raise RuntimeError(f"{self.MODEL} is not connected. Call connect() first.")
        # Mark it before sending, so a stop that comes during the call sees it.
        with self._taught_lock:
            self._taught_playing, self._taught_until = motion, math.inf
            self._taught_sending, self._taught_stopped = True, False
        if self._stopped_since(stops):
            with self._taught_lock:
                self._taught_playing, self._taught_sending = None, False
            return False
        started = time.monotonic()
        try:
            code, _ = self._rpc(client, API_EXECUTE_CUSTOM_ACTION, json.dumps({"action_name": motion}))
        finally:
            with self._taught_lock:
                self._taught_sending = False
                stopped_while_sent = self._taught_stopped
                self._taught_playing = motion
        if self._stopped_since(stops) or stopped_while_sent:
            # The motion may have started after the stop, so stop it again.
            self._do_stop()
            return False
        if code != 0:
            if code in (None, 3104):
                self._do_stop()
                raise RuntimeError(f"{self.MODEL}: taught motion {motion!r}: {code_words(code)}; it may have "
                                   "started, so a stop was sent")
            self._end_taught(motion)
            raise RuntimeError(f"{self.MODEL}: taught motion {motion!r} refused: {code_words(code)}")
        answered = time.monotonic()
        seen = False
        while True:
            with self._state_lock:
                state = self._arm_state
            named = isinstance(state, dict) and state.get("name") == motion
            seen = seen or named
            now = time.monotonic()
            if seen and not named:
                self._end_taught(motion)
                return True
            if not seen and now - answered >= TAUGHT_SEEN_S:
                with self._taught_lock:
                    if self._taught_playing == motion:
                        self._taught_until = started + TAUGHT_S
                logger.info("%s: the arm action state never named taught motion %r: it counts as done when the "
                            "robot answered, and a stop within %g s of its start still stops it", self.MODEL, motion,
                            TAUGHT_S)
                return True
            if now - started >= TAUGHT_S:
                logger.warning("%s: taught motion %r is still named after %g s: it counts as done, and the next "
                               "stop stops it", self.MODEL, motion, TAUGHT_S)
                return True
            if not self._wait(0.02, stops):
                return False

    def _do_stop(self) -> None:
        """Hand a zero velocity to the stop thread; never waits on the robot."""
        with self._halt_cv:
            if self._stop_client is None or self._halt_thread is None:
                logger.warning("%s: stop; not connected, so nothing was sent", self.MODEL)
                return
            self._halt_wanted = True
            self._halt_cv.notify_all()

    def _start_halt_thread(self) -> None:
        with self._halt_cv:
            self._halt_quit = False
            self._halt_wanted = False
            self._halt_thread = threading.Thread(target=self._halt_loop, daemon=True,
                                                 name=f"{self.SLUG}-stop")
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
                client = self._stop_client
            if client is None:
                continue
            try:
                self._stop_taught("stop")
            except Exception:  # noqa: BLE001 - the walking stop must still go
                logger.exception("%s: stopping the taught motion failed: use the maker's remote now", self.MODEL)
            try:
                self._send_halt(client, "stop")
            except Exception:  # noqa: BLE001 - the next stop asked must still run
                logger.exception("%s: the stop failed: use the maker's remote now", self.MODEL)

    def _end_taught(self, motion: str) -> None:
        with self._taught_lock:
            if self._taught_playing == motion:
                self._taught_playing = None

    def _stop_taught(self, when: str) -> bool:
        with self._taught_lock:
            motion, client = self._taught_playing, self._arm_stop
            if motion is not None and time.monotonic() >= self._taught_until:
                self._taught_playing = motion = None
        if motion is None or client is None:
            return True
        for attempt in (1, 2):
            # The C++ SDK sends StopCustomAction with no parameter.
            code, _ = self._rpc(client, API_STOP_CUSTOM_ACTION, "")
            if code == 0:
                with self._taught_lock:
                    if self._taught_sending:
                        self._taught_stopped = True
                    elif self._taught_playing == motion:
                        self._taught_playing = None
                logger.warning("%s: %s: stopped taught motion %r; the arms may move back to their resting pose",
                               self.MODEL, when, motion)
                return True
            logger.error("%s: %s: StopCustomAction %s%s", self.MODEL, when, code_words(code),
                         "; trying once more" if attempt == 1 else "")
        logger.error("%s: the robot did not answer the stop of taught motion %r: use the maker's remote now",
                     self.MODEL, motion)
        return False

    def _send_halt(self, client: Any, when: str) -> bool:
        for attempt in (1, 2):
            code = self._call(client, "SetVelocity", 0.0, 0.0, 0.0, STOP_TICK_S)
            if code == 0:
                logger.warning("%s: %s: stopped walking; the robot stays standing", self.MODEL, when)
                if self._held is not None and when == "stop":
                    logger.warning("%s: the arms are still holding %s. %s", self.MODEL, self._held, HELD_WORDS)
                return True
            logger.error("%s: %s: SetVelocity(0, 0, 0) %s%s", self.MODEL, when, code_words(code),
                         "; trying once more" if attempt == 1 else "")
        logger.error("%s: the robot did not answer the stop: use the maker's remote now", self.MODEL)
        return False

    def _on_low_state(self, msg: Any) -> None:
        with self._state_lock:
            self._low_state = msg
        self._state_came.set()

    def _on_arm_state(self, msg: Any) -> None:
        try:
            state = json.loads(msg.data)
        except (AttributeError, TypeError, ValueError):
            return
        if isinstance(state, dict):
            with self._state_lock:
                self._arm_state = state

    def _arm_joints(self, side: str) -> list[float]:
        with self._state_lock:
            low = self._low_state
        slots = self.SLOTS[side]
        if low is None:
            return [0.0] * len(slots)
        return [float(low.motor_state[i].q) for i in slots]

    def get_joint_positions(self) -> list[float]:
        """Both arms' joints in radians, left then right, from ``rt/lowstate``; zeros before the first message."""
        return self._arm_joints("left") + self._arm_joints("right")

    def get_state(self) -> dict[str, Any]:
        """The FSM id and mode as last read and whether walking is allowed now. ``rt/lowstate`` carries no battery."""
        allowed = self._walking_allowed()
        fsm_id, fsm_mode = self._fsm
        return {"fsm_id": fsm_id, "fsm_mode": fsm_mode, "walking_allowed": allowed, "battery_pct": None}

    def get_telemetry(self) -> TelemetryFrame:
        """``joints`` are both arms'; ``imu`` is [roll, pitch, yaw] in radians; ``extra`` holds ``fsm_id``,
        ``fsm_mode`` and ``mode_machine`` once read."""
        with self._state_lock:
            low = self._low_state
        imu = [float(v) for v in low.imu_state.rpy[:3]] if low is not None else None
        fsm_id, fsm_mode = self._fsm
        moving = self._move_lock.locked() or _monotonic() - self._last_walk_at < self.WALK_TICK_S
        read = {"fsm_id": fsm_id, "fsm_mode": fsm_mode, "mode_machine": self._mode_machine}
        return TelemetryFrame(
            ts=time.time(), robot=self.SLUG, joints=self.get_joint_positions(),
            pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], gripper=0.0, is_moving=moving, imu=imu,
            extra={key: float(value) for key, value in read.items() if value is not None} or None,
        )


class G1Adapter(UnitreeHumanoid):
    """The Unitree G1 EDU with 29 joints (7 per arm), through the maker's walking and arm action services."""

    SLUG: ClassVar[str] = "unitree_g1_29dof"
    MODEL: ClassVar[str] = "G1 EDU 29-DoF"
    URDF: ClassVar[str] = "g1_29dof_joints.urdf"
    SLOTS: ClassVar[dict[str, tuple[int, ...]]] = G1_29_SLOTS
    GESTURES: ClassVar[dict[str, tuple[str, int]]] = G1_GESTURES
    MODES: ClassVar[frozenset[int]] = G1_29_MODES
    OTHER: ClassVar[tuple[frozenset[int], int, str]] = (G1_23_MODES, 23, "G1 EDU 23-DoF")
    WALKS_IN_WORDS: ClassVar[str] = "it walks in FSM 500 or 501, or 801 with FSM mode 0 or 3"
    FSM_NAMES: ClassVar[dict[int, str]] = G1_FSM_WORDS
    CAPABILITIES: ClassVar[dict[str, Any]] = _arm_caps("g1_29dof_joints.urdf", G1_ARM_JOINTS, G1_WALK,
                                                       list(G1_GESTURES))

    def _check_mode_machine(self, mode: int) -> bool:
        if mode in self.MODES:
            return True
        others, joints, name = self.OTHER
        if mode in others:
            logger.error("%s: mode_machine %d: this is a G1 with %d joints: use the type %s. Refused, nothing was "
                         "sent", self.MODEL, mode, joints, name)
        elif mode == G1_PLUS_MODE:
            logger.error("%s: mode_machine %d is a G1+, which this driver does not drive. Refused, nothing was "
                         "sent", self.MODEL, mode)
        else:
            logger.error("%s: mode_machine %d is not a G1 build this driver knows (it knows %s). Refused, nothing "
                         "was sent", self.MODEL, mode, ", ".join(map(str, sorted(self.MODES))))
        return False

    def _walks_in(self, fsm_id: int | None, fsm_mode: int | None) -> bool:
        # 802 is left out: no real robot has shown that it walks there.
        return fsm_id in (500, 501) or (fsm_id == 801 and fsm_mode in (0, 3))


class G1Adapter23(G1Adapter):
    """The Unitree G1 EDU with 23 joints (5 per arm)."""

    SLUG: ClassVar[str] = "unitree_g1_23dof"
    MODEL: ClassVar[str] = "G1 EDU 23-DoF"
    URDF: ClassVar[str] = "g1_23dof_joints.urdf"
    SLOTS: ClassVar[dict[str, tuple[int, ...]]] = FIVE_SLOTS
    MODES: ClassVar[frozenset[int]] = G1_23_MODES
    OTHER: ClassVar[tuple[frozenset[int], int, str]] = (G1_29_MODES, 29, "G1 EDU 29-DoF")
    CAPABILITIES: ClassVar[dict[str, Any]] = _arm_caps("g1_23dof_joints.urdf", FIVE_ARM_JOINTS, G1_WALK,
                                                       list(G1_GESTURES))


class R1Adapter(UnitreeHumanoid):
    """The Unitree R1 EDU (5 joints per arm), through the maker's walking service. Its one gesture is ``wave``."""

    SLUG: ClassVar[str] = "unitree_r1"
    MODEL: ClassVar[str] = "R1 EDU"
    SDK_ROBOT: ClassVar[str] = "r1"
    URDF: ClassVar[str] = "r1_joints.urdf"
    SLOTS: ClassVar[dict[str, tuple[int, ...]]] = FIVE_SLOTS
    GESTURES: ClassVar[dict[str, tuple[str, int]]] = R1_GESTURES
    WALKS_IN_WORDS: ClassVar[str] = "it walks in FSM 811"
    FSM_NAMES: ClassVar[dict[int, str]] = R1_FSM_WORDS
    CAPABILITIES: ClassVar[dict[str, Any]] = _arm_caps("r1_joints.urdf", FIVE_ARM_JOINTS, R1_WALK,
                                                       list(R1_GESTURES))

    def _ask_fsm_id(self, client: Any) -> tuple[int | None, Any]:
        """API 7001: the SDK's R1 client registers it without a method."""
        return self._rpc_data(client, API_GET_FSM_ID)

    def _ask_fsm_mode(self, client: Any) -> tuple[int | None, Any]:
        """The SDK's R1 client has no FSM mode call; it is not read."""
        return None, None

    def _walks_in(self, fsm_id: int | None, fsm_mode: int | None) -> bool:
        return fsm_id == 811
