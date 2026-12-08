"""The robots serve knows: the ``Robot`` object of the API, its live state, and the ``robots`` events.

Under the sim-only interlock, everything that would reach a port or the network answers
``409 robot_not_runnable`` before anything is opened.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, TypedDict

from monorobot import switches
from monorobot.detect import so101
from monorobot.detect.access import DENIED, NOT_READY_MS, access_fix, denied_message, port_access
from monorobot.detect.ports import Port, list_ports, port_busy, read_ports
from monorobot.detect.serial_open import PortDenied, PortError
from monorobot.detect.so101 import ProbeResult
from monorobot.detect.store import (
    RobotStore,
    StoredRobot,
    default_robot_name,
    net_robot_id,
    set_robot_id,
    usb_robot_id,
)
from monorobot.detect.types import robot_type
from monorobot.detect.watcher import detection
from monorobot.serve.api import ApiError
from monorobot.serve.body import refuse
from monorobot.serve.deps import ServeDeps
from monorobot.serve.events import EventBus
from monorobot.serve.sim import is_plugged_in, is_powered
from monorobot.serve.topics import ROBOTS
from monorobot.words import this_computer

if TYPE_CHECKING:
    from monorobot.detect.watcher import UsbWatcher
    from monorobot.serve.jobs import JobManager
    from monorobot.serve.sim import SimService

log = logging.getLogger("monorobot.serve")

SIM_ONLY = "sim only"
NAME_MAX = 40
CAMERAS_MAX = 16
CAMERA_INDEX_MAX = 99
CAMERA_NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")
HOST_RE = re.compile(r"(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?")
CONNECT_TIMEOUT_S = 1.0
ROLES = ("follower", "leader")
# Unicode categories: control characters, line breaks and paragraph breaks.
_NOT_IN_NAMES = frozenset({"Cc", "Zl", "Zp"})

TOPIC = ROBOTS
EVENTS = ("found", "lost", "changed", "removed")
STATES = (
    "ready", "offline", "needs_setup", "busy", "starting", "running", "guiding", "stopping", "holding",
    "lowering", "calibrating", "hold_unknown",
)
HOLD_STATES = ("holding", "hold_unknown")
RELEASED_HOW = ("lowered_by_hand", "power_off")
CALIBRATION_STATES = ("calibrated", "default", "missing", "none")
SETUP_REASONS = ("access", "role", "calibration", "driver", "in_set")
# The two-arm sets: one robot with one board per arm (``StoredRobot.devices``). XLeRobot also has two device
# settings and is not a set.
SET_TYPES = ("hf_so101_bimanual", "hf_so101_bimanual_leader")
SET_ARM_TYPES = {"hf_so101_bimanual": "hf_so101_follower", "hf_so101_bimanual_leader": "hf_so101_leader"}
# The board key of a robot with one board.
ONE = ""
RUN_STATES = ("starting", "running", "stopping")
JOB_STATES = {"calibrate": "calibrating", "park": "lowering"}
ROBOT_FIELDS = (
    "id", "type", "name", "via", "port", "host", "net_port", "usb", "calibration", "cameras", "role_source",
    "detection", "added_at", "last_seen_at", "connected", "runnable", "state", "state_since", "kept",
    "run_id", "job_id", "setup", "hold_unknown", "at_rest", "devices",
)
DEVICE_FIELDS = ("setting", "port", "usb", "connected", "busy", "access", "calibration")
# The worst calibration wins for a set's robot-level answer.
_CALIBRATION_RANK = {"missing": 0, "default": 1, "calibrated": 2, "none": 3}
REFRESH_INTERVAL_S = 1.0

# Where lerobot keeps the calibration, the default the adapter ships, and another model's default. The board
# answers an SO-100 as an SO-101, so an SO-100 can find the SO-101's packaged copy in its file: the adapter refuses
# it, and it reads "missing".
_SO101_CALIBRATION: dict[str, tuple[tuple[str, str], str | None, str | None]] = {
    "hf_so101_follower": (("robots", "so_follower"), "follower_default.json", None),
    "hf_so101_leader": (("teleoperators", "so_leader"), "leader_default.json", None),
    "hf_so100_follower": (("robots", "so_follower"), None, "follower_default.json"),
    "hf_so100_leader": (("teleoperators", "so_leader"), None, "leader_default.json"),
}
# Found without importing the adapter, which imports numpy and more.
_PACKAGED_CALIBRATIONS = Path(__file__).resolve().parent.parent / "hal" / "adapters" / "hf_so101" / "calibrations"


def lerobot_calibration_root() -> Path:
    """lerobot's calibration folder, found as lerobot 0.6 does, without importing it.

    ``$HF_LEROBOT_CALIBRATION``, else ``$HF_LEROBOT_HOME/calibration``, else ``$HF_HOME/lerobot/calibration``.
    A test keeps it in step with the SO-101 adapters' ``_lerobot_calibration_root``.
    """
    cache = os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache"))
    hf_home = os.path.expandvars(os.path.expanduser(os.getenv("HF_HOME", os.path.join(cache, "huggingface"))))
    lerobot_home = Path(os.getenv("HF_LEROBOT_HOME", Path(hf_home) / "lerobot")).expanduser()
    return Path(os.getenv("HF_LEROBOT_CALIBRATION", lerobot_home / "calibration")).expanduser()


def calibration_file(robot: StoredRobot) -> Path | None:
    spec = _SO101_CALIBRATION.get(robot.type)
    if spec is None:
        return None
    folders, _default, _other = spec
    return lerobot_calibration_root().joinpath(*folders, f"{robot.calibration_id}.json")


_CALIBRATION_READ_MAX = 64 * 1024


class _FileStamp(NamedTuple):
    mtime_ns: int
    size: int


class _PackagedCheck(NamedTuple):
    stamp: _FileStamp
    is_packaged_default: bool


_packaged_copies: dict[tuple[str, str], _PackagedCheck] = {}
_packaged_copies_lock = threading.Lock()


def _read_calibration(path: Path) -> Any:
    try:
        with path.open("rb") as handle:
            data = handle.read(_CALIBRATION_READ_MAX + 1)
    except OSError:
        return None
    if len(data) > _CALIBRATION_READ_MAX:
        return None
    try:
        return json.loads(data)
    except ValueError:
        return None


def _is_packaged_copy(path: Path, info: os.stat_result, packaged: Path) -> bool:
    """The SO-101 adapter copies the packaged default under the arm's calibration id on a first run with
    ``use_default_calibration``. That copy is still the approximate one, so the arm reads ``default``."""
    key = (str(path), str(packaged))
    stamp = _FileStamp(info.st_mtime_ns, info.st_size)
    with _packaged_copies_lock:
        known = _packaged_copies.get(key)
    if known is not None and known.stamp == stamp:
        return known.is_packaged_default
    if info.st_size > _CALIBRATION_READ_MAX:
        same = False
    else:
        mine = _read_calibration(path)
        same = mine is not None and mine == _read_calibration(packaged)
    with _packaged_copies_lock:
        _packaged_copies[key] = _PackagedCheck(stamp, same)
    return same


def usb_ports(robot: StoredRobot) -> list[str | None]:
    if robot.devices is not None:
        return [entry.get("port") for entry in robot.devices]
    return [robot.port]


def arm_word(setting: str) -> str:
    return setting.removesuffix("_port")


def arm_view(robot: StoredRobot, setting: str) -> StoredRobot:
    """One arm of a set as the single SO-101 it is, with no rest pose and no cameras. Its id is its calibration id.
    Raises ``KeyError`` for a setting the set has not."""
    entry = robot.device(setting)
    arm_type = SET_ARM_TYPES.get(robot.type)
    if entry is None or arm_type is None:
        raise KeyError(setting)
    return StoredRobot(
        id=entry["calibration_id"], type=arm_type, name=f"{robot.name}, {arm_word(setting)} arm", via="usb",
        usb=dict(entry["usb"]), port=entry.get("port"), calibration_id=entry["calibration_id"], role_source="type",
        state=robot.state, state_since=robot.state_since, added_at=robot.added_at, last_seen_at=robot.last_seen_at,
    )


@dataclass(frozen=True)
class ServeUse:
    job_id: str | None
    run_id: str | None


def is_simulated(robot: StoredRobot) -> bool:
    """A real arm's type saved ``via: sim`` (a hand-edited robots.json) is a real robot: the sim-only interlock
    refuses it, and no real adapter is built for it in serve's own process."""
    rt = robot_type(robot.type)
    return robot.via == "sim" and rt is not None and rt.simulated


def not_runnable_sim_only(robot_id: str | None = None) -> ApiError:
    info = {"robot_id": robot_id} if robot_id is not None else None
    return ApiError(409, "robot_not_runnable", "Only simulated robots can be used now.", SIM_ONLY, info=info)


def port_denied(robot: StoredRobot | None, detail: str, device: str | None = None) -> ApiError:
    device = device if device is not None else (robot.port if robot is not None else None)
    info: dict[str, Any] = access_fix(device).info()
    if robot is not None:
        info = {"robot_id": robot.id, **info}
    return ApiError(409, "port_denied", denied_message(robot.name if robot is not None else None), detail,
                    info=info)


def robot_in_use(robot: StoredRobot, use: ServeUse, what: str) -> ApiError:
    doing = " and ".join(
        f"{kind} {ident}" for kind, ident in (("run", use.run_id), ("job", use.job_id)) if ident is not None
    )
    return ApiError(409, "robot_in_use", f"{robot.name} is busy. Wait for it to finish, then try again.",
                    f"{what}: {robot.id} is in use by {doing or 'serve'}",
                    info={"job_id": use.job_id, "run_id": use.run_id})


def holding_refusal(robot: StoredRobot, *, by_process: bool = False) -> ApiError:
    if by_process:
        return ApiError(409, "robot_holding", f"Lower or release {robot.name} first.",
                        f"{robot.id} is held by its driver")
    if robot.state == "hold_unknown":
        return ApiError(
            409, "robot_hold_unknown",
            f"Robot App Store can't reach {robot.name}'s motors. Support the arm, then lower it by hand or switch "
            "its power off, and say so.",
            f"{robot.id}: its motors stopped answering, so whether it holds can't be told",
            info={"robot_id": robot.id},
        )
    rt = robot_type(robot.type)
    if robot.state == "holding" and robot.at_rest and rt is not None and rt.lower == "hold":
        return ApiError(409, "robot_holding",
                        f"{robot.name} is folded but still powered. Support the wrist, switch it off, then press "
                        "I've put it down.",
                        f"{robot.id} is holding its position at its rest pose: a Lower folded it, and its controller "
                        "holds it while it has power")
    return ApiError(409, "robot_holding", f"Lower and release {robot.name} first.",
                    f"{robot.id} is holding its position")


def motors_answer(robot: StoredRobot, detail: str) -> ApiError:
    return ApiError(
        409, "motors_answer",
        f"{robot.name}'s motors answer, so Robot App Store can lower it: use Lower and release.",
        detail, info={"robot_id": robot.id},
    )


def robot_offline(robot: StoredRobot, detail: str, setting: str | None = None) -> ApiError:
    info: dict[str, Any] = {"robot_id": robot.id}
    if setting is not None:
        info["setting"] = setting
    return ApiError(409, "robot_offline",
                    f"{robot.name} is offline. Plug it in so Robot App Store can check its motors.", detail, info=info)


def motors_unreachable(robot: StoredRobot, detail: str) -> ApiError:
    return ApiError(
        409, "motors_unreachable",
        f"Robot App Store can't reach {robot.name}'s motors. Check its power supply and its cable.",
        detail, info={"robot_id": robot.id},
    )


@dataclass(frozen=True)
class RobotActivity:
    state: str
    run_id: str
    role: str = "main"


class RunLookup(Protocol):
    def robot_activity(self, robot_id: str) -> RobotActivity | None: ...


class DriverNeeded(TypedDict):
    reason: Literal["driver"]
    job_id: str | None


DriverSetup = Callable[[StoredRobot], DriverNeeded | None]


class _LiveState(NamedTuple):
    state: str
    since: int


def _read_sim_state(robot_id: str) -> dict[str, Any] | None:
    # Imported here: it brings the adapters with it.
    from monorobot.hal.sim import state as _state

    try:
        return _state.read_state(_state.state_path(robot_id))
    except ValueError:
        return None


def clean_name(value: str) -> str:
    name = value.strip()
    if not name or len(name) > NAME_MAX:
        raise refuse("name", f"1 to {NAME_MAX} characters")
    if any(unicodedata.category(ch) in _NOT_IN_NAMES for ch in name):
        raise refuse("name", "no control characters")
    return name


CameraLabel = Callable[[int, "str | None"], "str | None"]


def clean_cameras(value: Any, label_for: CameraLabel | None = None) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise refuse("cameras", "expected a list")
    if len(value) > CAMERAS_MAX:
        raise refuse("cameras", f"at most {CAMERAS_MAX} cameras")
    out: list[dict[str, Any]] = []
    for position, entry in enumerate(value):
        where = f"cameras[{position}]"
        if not isinstance(entry, dict):
            raise refuse(where, "expected an object")
        name = entry.get("name")
        if not isinstance(name, str) or not CAMERA_NAME_RE.fullmatch(name):
            raise refuse(f"{where}.name", "a lowercase word of letters, digits and _, starting with a letter")
        if any(camera["name"] == name for camera in out):
            raise refuse(f"{where}.name", f"{name} is used twice")
        index = entry.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index <= CAMERA_INDEX_MAX:
            raise refuse(f"{where}.index", f"expected a camera slot from 0 to {CAMERA_INDEX_MAX}")
        unique_id = entry.get("unique_id")
        if unique_id is not None and (not isinstance(unique_id, str) or not unique_id or len(unique_id) > 200):
            raise refuse(f"{where}.unique_id", "expected a string or null")
        label = label_for(index, unique_id) if label_for is not None else None
        out.append({"name": name, "index": index, "unique_id": unique_id, "label": label})
    return out


class RobotsService:
    def __init__(
        self,
        bus: EventBus,
        store: RobotStore | None = None,
        deps: ServeDeps | None = None,
        *,
        jobs: JobManager | None = None,
        runs: Callable[[], RunLookup | None] | None = None,
        interval: float = REFRESH_INTERVAL_S,
    ) -> None:
        self.bus = bus
        self.store = store if store is not None else RobotStore()
        self._deps = deps or ServeDeps()
        self._clock_ms = self._deps.clock_ms
        self.watcher: UsbWatcher | None = None
        self.sim: SimService | None = None
        self._jobs = jobs
        self._runs = runs or (lambda: None)
        self._interval = interval
        self._lock = threading.RLock()
        # Per board: (robot id, setting), the setting ``ONE`` for a robot with one board.
        self._connected: set[tuple[str, str]] = set()
        self._busy: set[tuple[str, str]] = set()
        self._denied: set[tuple[str, str]] = set()
        self._listed_since: dict[str, int] = {}
        self._live: dict[str, _LiveState] = {}
        self._sent: dict[str, dict[str, Any]] = {}
        self.driver_setup: DriverSetup | None = None
        self.scanned_at: int = self._clock_ms()
        self._lost_listeners: list[Callable[[str], None]] = []
        self._port_locks: dict[str, threading.Lock] = {}
        self._claims = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._hold_keeper: Any = None

    def set_hold_keeper(self, keeper: Any) -> None:
        self._hold_keeper = keeper

    def held_by_process(self, robot_id: str) -> bool:
        keeper = self._hold_keeper
        return keeper is not None and keeper.held(robot_id) is not None

    @property
    def claims(self) -> threading.RLock:
        """Held while serve checks that nothing of its own uses a robot and then takes it.

        Taken before any other lock, never while holding one.
        """
        return self._claims

    def _boards(self, robot_id: str, setting: str | None = None) -> list[tuple[str, str]]:
        if setting is not None:
            return [(robot_id, setting)]
        robot = self.store.get(robot_id)
        if robot is None or robot.devices is None:
            return [(robot_id, ONE)]
        return [(robot_id, str(entry["setting"])) for entry in robot.devices]

    @staticmethod
    def _flag(table: set[tuple[str, str]], keys: list[tuple[str, str]], on: bool) -> bool:
        before = [key in table for key in keys]
        for key in keys:
            if on:
                table.add(key)
            else:
                table.discard(key)
        return before != [on] * len(keys)

    def set_connected(self, robot_id: str, connected: bool, setting: str | None = None) -> None:
        """``setting`` None means every board of the robot. Call ``refresh`` or ``publish`` after."""
        with self._lock:
            self._flag(self._connected, self._boards(robot_id, setting), connected)

    def set_busy(self, robot_id: str, busy: bool, setting: str | None = None) -> None:
        with self._lock:
            self._flag(self._busy, self._boards(robot_id, setting), busy)

    def set_denied(self, robot_id: str, denied: bool, setting: str | None = None) -> bool:
        """True when that changed. Call ``refresh`` or ``publish`` after."""
        with self._lock:
            return self._flag(self._denied, self._boards(robot_id, setting), denied)

    def board_connected(self, robot_id: str, setting: str = ONE) -> bool:
        with self._lock:
            return (robot_id, setting) in self._connected

    def _forget_boards(self, robot_id: str) -> None:
        """Called with the lock held."""
        for table in (self._connected, self._busy, self._denied):
            for key in [key for key in table if key[0] == robot_id]:
                table.discard(key)

    def mark_scanned(self) -> None:
        with self._lock:
            self.scanned_at = self._clock_ms()

    def is_connected(self, robot_id: str) -> bool:
        with self._lock:
            return all(key in self._connected for key in self._boards(robot_id))

    def on_lost(self, listener: Callable[[str], None]) -> None:
        """Listeners run on the thread that noticed, after the ``lost`` event went out."""
        with self._lock:
            self._lost_listeners.append(listener)

    def lost(self, robot_id: str) -> dict[str, Any] | None:
        """The caller has already made the robot read offline."""
        robot = self.store.get(robot_id)
        if robot is None:
            return None
        payload = self.publish("lost", robot)
        self.tell_lost(robot_id)
        return payload

    def tell_lost(self, robot_id: str) -> None:
        """Never call it with the robots' lock held: a listener may stop a run, which takes time."""
        with self._lock:
            listeners = list(self._lost_listeners)
        for listener in listeners:
            try:
                listener(robot_id)
            except Exception:  # noqa: BLE001 — one broken listener must not keep the others from hearing
                log.exception("a listener for lost robot %s failed", robot_id)

    @property
    def lock(self) -> threading.RLock:
        """A change made while holding it and the event that says so go out before the ticker looks."""
        return self._lock

    def serve_use(self, robot_id: str) -> ServeUse | None:
        robot = self.store.get(robot_id)
        if robot is None:
            return None
        with self._lock:
            job = self._job(robot)
            activity = self._activity(robot)
        if job is None and activity is None:
            return None
        return ServeUse(job_id=job[1] if job else None, run_id=activity.run_id if activity else None)

    def serve_ports(self) -> set[str]:
        return {
            port for robot in self.store.list()
            if robot.via == "usb" and self.serve_use(robot.id) is not None
            for port in usb_ports(robot) if port
        }

    def port_lock(self, device: str) -> threading.Lock:
        with self._lock:
            return self._port_locks.setdefault(device, threading.Lock())

    def ports(self) -> list[Port]:
        """A port first seen less than a second ago reads ``access: "ok"``: udev's rule may not have landed yet."""
        now = self._clock_ms()
        ports = list_ports(
            self._deps.comports, port_busy, self.serve_ports(), robot_for=self._robot_on,
            young=lambda port: self._young_left_ms(port.device, now) > 0,
        )
        with self._lock:
            listed = {port.device for port in ports}
            for device in list(self._listed_since):
                if device not in listed:
                    del self._listed_since[device]
        return ports

    def _young_left_ms(self, device: str, now: int | None = None) -> int:
        now = self._clock_ms() if now is None else now
        with self._lock:
            since = self._listed_since.setdefault(device, now)
        if self.watcher is not None:
            seen = self.watcher.first_seen(device)
            if seen is not None:
                since = min(since, seen)
        return max(0, since + NOT_READY_MS - now)

    def _refuse_denied(self, port: Port) -> None:
        if port_access(port.device) != DENIED:
            return
        wait_ms = self._young_left_ms(port.device)
        if wait_ms > 0:
            # On a port under a second old, udev's permission rule may not have landed yet.
            time.sleep(wait_ms / 1000)
            if port_access(port.device) != DENIED:
                return
        raise port_denied(None, f"{port.device}: this account may not open it", port.device)

    def _robot_on(self, port: Port) -> str | None:
        robot = self.store.find_usb(port.serial_number, port.location)
        return robot.id if robot is not None else None

    def setting_on(self, port: Port) -> str | None:
        robot = self.store.find_usb(port.serial_number, port.location)
        if robot is None or robot.devices is None:
            return None
        return self.store.board_of(robot.id, port.serial_number, port.location)

    def _listed(self, device: str) -> Port:
        for port in read_ports(self._deps.comports):
            if port.device == device:
                return port
        raise ApiError(404, "port_gone", "That USB port is gone. Plug the robot in again.", f"{device} is not listed")

    def refuse_sim_only(self, robot_id: str | None = None) -> None:
        if switches.sim_only():
            raise not_runnable_sim_only(robot_id)

    def _refuse_serve_port(self, port: Port) -> None:
        if port.device in self.serve_ports():
            raise ApiError(409, "port_busy", "Another program is using this USB port.",
                           f"{port.device} is in use by a run or a job of this engine")

    def probe(self, device: str, type_slug: str | None = None) -> ProbeResult:
        """Reads only. A type with no probe answers ``ok: null``."""
        self.refuse_sim_only()
        if type_slug is not None and robot_type(type_slug) is None:
            raise refuse("type", f"unknown robot type {type_slug!r}")
        port = self._listed(device)
        self._refuse_serve_port(port)
        result = self._probe(port, type_slug)
        if result.ok is True and self.watcher is not None:
            self.watcher.forget_result(port)
        return result

    def _probe(self, port: Port, type_slug: str | None) -> ProbeResult:
        """A port that refuses in its first second gets that second, then one more try."""
        try:
            with self.port_lock(port.device):
                return so101.probe(port.device, type=type_slug, open_serial=self._deps.open_serial)
        except PortDenied:
            wait_ms = self._young_left_ms(port.device)
            if wait_ms <= 0:
                raise
        time.sleep(wait_ms / 1000)
        with self.port_lock(port.device):
            return so101.probe(port.device, type=type_slug, open_serial=self._deps.open_serial)

    def add_usb(
        self, device: str, type_slug: str, *, name: str | None = None, force: bool = False,
    ) -> tuple[dict[str, Any], ProbeResult | None]:
        """Saved with the user's type (``role_source: "type"``), so the watcher never probes it again."""
        self.refuse_sim_only()
        self.addable(type_slug, "usb")
        port = self._listed(device)
        robot_id = self._new_usb_id(port)
        self._refuse_serve_port(port)
        result: ProbeResult | None = None
        if so101.has_probe(type_slug):
            result = self._probe(port, type_slug)
            if result.ok is False and not force:
                raise ApiError(
                    422, "probe_failed", "It did not answer like that robot.",
                    f"{device}: {result.reason}",
                    info={"reason": result.reason, "missing": list(result.missing), "models": list(result.models)},
                )
        else:
            self._refuse_denied(port)
            if port_busy(device):
                raise ApiError(409, "port_busy", "Another program is using this USB port.", f"{device} is locked")
        now = self._clock_ms()
        holding = result is not None and any(m.torque for m in result.motors)
        robot = StoredRobot(
            id=robot_id, type=type_slug, name=name or default_robot_name(type_slug), via="usb",
            usb=port.usb(), port=port.device, role_source="type",
            detection=detection(port, result) if result is not None else None,
            state="holding" if holding else "rest", state_since=now, added_at=now, last_seen_at=now,
        )
        with self._lock:
            # Called again for its ``robot_exists`` refusal: the watcher may have found the board meanwhile.
            self._new_usb_id(port)
            self.store.put(robot)
            self.set_connected(robot_id, True)
        if self.watcher is not None:
            self.watcher.added_by_hand(port)
        log.info("added %s on %s as %s", robot_id, device, type_slug)
        return self.publish("found", robot), result

    def add_set(
        self, type_slug: str, ports: Mapping[str, str], *, absorb: list[str] | None = None, name: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, ProbeResult]]:
        """``absorb`` names the single arms already in My robots on those boards: they leave My robots, and each arm
        keeps its calibration id. Every check runs before anything is saved."""
        self.refuse_sim_only()
        rt = robot_type(type_slug)
        if rt is None or type_slug not in SET_TYPES:
            raise refuse("ports", "only a two-arm set is added with ports")
        names = list(rt.device_kwargs)
        if sorted(ports) != sorted(names):
            raise refuse("ports", f"expected exactly {', '.join(names)}")
        absorbed_ids = list(absorb or [])
        if len(set(absorbed_ids)) != len(absorbed_ids):
            raise refuse("absorb", "each robot once")
        arm_type = SET_ARM_TYPES[type_slug]
        listed: dict[str, Port] = {}
        for setting in names:
            try:
                listed[setting] = self._listed(ports[setting])
            except ApiError as exc:
                raise ApiError(exc.status, exc.code, exc.message, exc.detail, info={"setting": setting}) from exc
        self._refuse_same_board(listed)
        serve_own = self.serve_ports()
        for setting, port in listed.items():
            if port.device in serve_own:
                raise ApiError(409, "port_busy", "Another program is using this USB port.",
                               f"{port.device} is in use by a run or a job of this engine", info={"setting": setting})
        singles: dict[str, StoredRobot] = {}
        for setting, port in listed.items():
            try:
                usb_robot_id(port.serial_number, port.location)
            except ValueError as exc:
                raise refuse(f"ports.{setting}", "not a USB board with a serial number or a place on the bus") from exc
            existing = self.store.find_usb(port.serial_number, port.location)
            if existing is None:
                continue
            if existing.id not in absorbed_ids:
                raise ApiError(409, "robot_exists", f"This robot is already in My robots as {existing.name}.",
                               f"{port.device} is robot {existing.id}",
                               info={"robot_id": existing.id, "setting": setting})
            singles[setting] = existing
        for robot_id in absorbed_ids:
            if robot_id not in self.store:
                raise self.unknown(robot_id)
        on_boards = {robot.id: setting for setting, robot in singles.items()}
        for robot_id in absorbed_ids:
            robot = self._robot(robot_id)
            setting = on_boards.get(robot_id)
            use = self.serve_use(robot_id)
            if use is not None:
                error = robot_in_use(robot, use, "set")
                raise ApiError(error.status, error.code, error.message, error.detail,
                               info={**(error.info or {}), "robot_id": robot_id, "setting": setting})
            if robot.state in HOLD_STATES or self.held_by_process(robot_id):
                raise ApiError(409, "robot_holding", f"Lower and release {robot.name} first.",
                               f"{robot_id} is stored {robot.state}", info={"robot_id": robot_id, "setting": setting})
        for robot_id in absorbed_ids:
            robot = self._robot(robot_id)
            setting = on_boards.get(robot_id)
            if setting is not None and robot.type == arm_type and robot.devices is None:
                continue
            raise ApiError(409, "not_this_arm", f"{robot.name} can't be an arm of a {rt.name}.",
                           f"{robot_id} is a {robot.type}" + ("" if setting else ", on neither board"),
                           info={"robot_id": robot_id, "setting": setting})
        results: dict[str, ProbeResult] = {}
        for setting, port in listed.items():
            try:
                result = self._probe(port, arm_type)
            except PortError as exc:
                raise _with_setting(exc, setting) from exc
            if result.ok is not True:
                raise ApiError(
                    422, "probe_failed", "It did not answer like that robot.", f"{port.device}: {result.reason}",
                    info={"reason": result.reason, "missing": list(result.missing), "models": list(result.models),
                          "setting": setting},
                )
            results[setting] = result
        role = robot_type(arm_type).role if robot_type(arm_type) is not None else None
        for setting, result in results.items():
            if result.role != role:
                raise ApiError(
                    409, "robot_needs_setup",
                    f"The {arm_word(setting)} arm doesn't answer as a {role}. Check which arm is plugged in there.",
                    f"{listed[setting].device} answers as {result.role} ({result.rule}), not {role}",
                    info={"reason": "role", "setting": setting},
                )
        left = listed[names[0]]
        set_id = set_robot_id(left.serial_number, left.location)
        now = self._clock_ms()
        devices = []
        for setting, port in listed.items():
            single = singles.get(setting)
            devices.append({
                "setting": setting, "port": port.device, "usb": port.usb(),
                "calibration_id": single.calibration_id if single is not None else usb_robot_id(
                    port.serial_number, port.location),
            })
        holding = any(m.torque for result in results.values() for m in result.motors)
        robot = StoredRobot(
            id=set_id, type=type_slug, name=name or default_robot_name(type_slug), via="usb", role_source="type",
            devices=devices, state="holding" if holding else "rest", state_since=now, added_at=now, last_seen_at=now,
        )
        removed: list[dict[str, Any]] = []
        with self.claims, self._lock:
            # Again under the claim, from the store: a run or a job may have taken an arm since the checks above,
            # and a run that ended since may have left it holding.
            for setting, single in singles.items():
                use = self.serve_use(single.id)
                if use is not None:
                    raise robot_in_use(single, use, "set")
                now_stored = self.store.get(single.id)
                if now_stored is None:
                    raise self.unknown(single.id)
                if now_stored.state in HOLD_STATES or self.held_by_process(single.id):
                    raise ApiError(409, "robot_holding", f"Lower and release {now_stored.name} first.",
                                   f"{single.id} is stored {now_stored.state}",
                                   info={"robot_id": single.id, "setting": setting})
            if set_id in self.store:
                existing = self._robot(set_id)
                raise ApiError(409, "robot_exists", f"This robot is already in My robots as {existing.name}.",
                               f"{set_id} is already saved", info={"robot_id": set_id})
            for single in singles.values():
                payload = self._payload(single)
                self.store.remove(single.id)
                removed.append(payload)
            self.store.put(robot)
            self.set_connected(set_id, True)
            for payload in removed:
                self.publish("removed", payload)
        if self.watcher is not None:
            for port in listed.values():
                self.watcher.added_by_hand(port)
        log.info("made the set %s (%s) from %s, absorbing %s", set_id, type_slug,
                 ", ".join(f"{s} {p.device}" for s, p in listed.items()), ", ".join(absorbed_ids) or "nothing")
        return self.publish("found", robot), results

    @staticmethod
    def _refuse_same_board(listed: Mapping[str, Port]) -> None:
        """Two settings on one board: the same board key, or one device once links and macOS's tty./cu. pair are
        followed."""
        seen: dict[str, str] = {}
        for setting, port in listed.items():
            device = os.path.realpath(port.device)
            if device.startswith("/dev/tty."):
                device = "/dev/cu." + device[len("/dev/tty."):]
            for key in (port.board, f"device:{device}"):
                if key in seen:
                    raise ApiError(422, "same_board", "Each arm needs its own board.",
                                   f"{seen[key]} and {setting} are one board ({port.device})",
                                   info={"setting": setting})
                seen[key] = setting

    def swap_sides(self, robot_id: str) -> dict[str, Any]:
        robot = self._robot(robot_id)
        if robot.devices is None or len(robot.devices) != 2:
            raise refuse("swap_sides", "only a two-arm set has sides to swap")
        self._refuse_in_use(robot, jobs=True, what="swap_sides")
        if robot.state in HOLD_STATES or self.held_by_process(robot_id):
            raise holding_refusal(robot, by_process=self.held_by_process(robot_id))
        with self.claims, self._lock:
            self._refuse_in_use(robot, jobs=True, what="swap_sides")
            first, second = robot.devices
            keys = ("port", "usb", "calibration_id")
            swapped = [
                {**first, **{key: second.get(key) for key in keys}},
                {**second, **{key: first.get(key) for key in keys}},
            ]
            live = {s: (self.board_connected(robot_id, s), (robot_id, s) in self._busy, (robot_id, s) in self._denied)
                    for s in (str(first["setting"]), str(second["setting"]))}
            try:
                updated = self.store.update(robot_id, devices=swapped)
            except KeyError as exc:
                raise self.unknown(robot_id) from exc
            for setting, other in ((str(first["setting"]), str(second["setting"])),
                                   (str(second["setting"]), str(first["setting"]))):
                connected, busy, denied = live[other]
                self._flag(self._connected, [(robot_id, setting)], connected)
                self._flag(self._busy, [(robot_id, setting)], busy)
                self._flag(self._denied, [(robot_id, setting)], denied)
            log.info("robot %s: its sides are swapped", robot_id)
            return self.publish("changed", updated)

    def _new_usb_id(self, port: Port) -> str:
        existing = self.store.find_usb(port.serial_number, port.location)
        try:
            robot_id = usb_robot_id(port.serial_number, port.location)
        except ValueError as exc:
            raise refuse("port", "not a USB board with a serial number or a place on the bus") from exc
        if existing is None and robot_id in self.store:
            existing = self.store.get(robot_id)
        if existing is not None:
            raise ApiError(409, "robot_exists", f"This robot is already in My robots as {existing.name}.",
                           f"{port.device} is robot {existing.id}", info={"robot_id": existing.id})
        return robot_id

    def add_address(
        self, host: str, type_slug: str, *, net_port: int | None = None, name: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Returns the payload and whether a connection was tried."""
        self.refuse_sim_only()
        rt = self.addable(type_slug, "address")
        if net_port is not None and rt.address_kwargs is not None and len(rt.address_kwargs) == 1:
            raise refuse("net_port", f"a {rt.name} is added by its address alone")
        host = host.strip()
        if not host:
            raise ApiError(400, "bad_address", "Type an address.", "$.host: empty")
        if not HOST_RE.fullmatch(host):
            raise ApiError(400, "bad_address", "That does not look like an address.",
                           "$.host: use letters, numbers, dots and dashes")
        robot_id = net_robot_id(host)
        existing = self.store.get(robot_id)
        if existing is not None:
            raise ApiError(409, "robot_exists", f"This robot is already in My robots as {existing.name}.",
                           f"{host} is robot {existing.id}", info={"robot_id": existing.id})
        port = net_port if net_port is not None else rt.default_net_port
        checked = port is not None
        if port is not None:
            try:
                self._deps.tcp_connect(host, port, CONNECT_TIMEOUT_S)
            except OSError as exc:
                raise ApiError(422, "no_answer", f"Nothing answered at {host}.", f"{host}:{port}: {exc}") from exc
        now = self._clock_ms()
        robot = StoredRobot(
            id=robot_id, type=type_slug, name=name or default_robot_name(type_slug), via="address",
            host=host, net_port=net_port, role_source="type", state_since=now, added_at=now, last_seen_at=now,
        )
        with self._lock:
            if robot_id in self.store:
                raise ApiError(409, "robot_exists", "This robot is already in My robots.", f"{host} was just added",
                               info={"robot_id": robot_id})
            self.store.put(robot)
        log.info("added %s by its address as %s (%s)", robot_id, type_slug, "answered" if checked else "not tried")
        return self.publish("found", robot), checked

    @staticmethod
    def addable(type_slug: str, via: str) -> Any:
        rt = robot_type(type_slug)
        if rt is None:
            raise refuse("type", f"unknown robot type {type_slug!r}")
        if via not in rt.add_by_hand:
            raise refuse("type", f"a {rt.name} is not added by {via}")
        return rt

    @staticmethod
    def unknown(robot_id: str) -> ApiError:
        return ApiError(404, "robot_unknown", f"This robot isn't on {this_computer()} anymore.", f"no robot {robot_id}")

    def _robot(self, robot_id: str) -> StoredRobot:
        robot = self.store.get(robot_id)
        if robot is None:
            raise self.unknown(robot_id)
        return robot

    def _refuse_in_use(self, robot: StoredRobot, *, jobs: bool, what: str) -> None:
        use = self.serve_use(robot.id)
        if use is None or (use.run_id is None and not jobs):
            return
        raise robot_in_use(robot, use, what)

    def patch(
        self,
        robot_id: str,
        *,
        name: str | None = None,
        role: str | None = None,
        cameras: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        robot = self._robot(robot_id)
        changes: dict[str, Any] = {}
        if name is not None:
            changes["name"] = name
        if role is not None:
            rt = robot_type(robot.type)
            if rt is None or rt.family != so101.FAMILY:
                raise refuse("role", "only an SO-101 arm is a follower or a leader")
            if robot.devices is not None:
                raise refuse("role", "a two-arm set's role is its type")
            self._refuse_in_use(robot, jobs=True, what="role")
            new_type = so101.role_type("follower" if role == "follower" else "leader", robot.type)
            changes.update(type=new_type, role_source="user")
            if name is None and robot.name == default_robot_name(robot.type):
                changes["name"] = default_robot_name(new_type)
        if cameras is not None:
            self._refuse_in_use(robot, jobs=False, what="cameras")
            changes["cameras"] = cameras
        if not changes:
            return self.payload_of(robot)
        try:
            updated = self.store.update(robot_id, **changes)
        except KeyError as exc:
            raise self.unknown(robot_id) from exc
        if updated.to_dict() == robot.to_dict():
            return self.payload_of(updated)
        return self.publish("changed", updated)

    def keep_holding(self, robot_id: str) -> dict[str, Any]:
        robot = self._robot(robot_id)
        # The check, the change and its event together: the ticker can't come between.
        with self._lock:
            payload = self._payload(robot)
            if payload["state"] != "holding":
                raise ApiError(409, "not_holding", f"{robot.name} isn't holding its position.",
                               f"{robot_id} is {payload['state']}")
            if robot.kept:
                return payload
            try:
                updated = self.store.update(robot_id, kept=True)
            except KeyError as exc:
                raise self.unknown(robot_id) from exc
            log.info("keeping %s holding, as asked", robot_id)
            return self.publish("changed", updated)

    def released_by_hand(self, robot_id: str, *, how: str = "lowered_by_hand") -> dict[str, Any]:
        """Clear a hold nothing can lower because the motors don't answer. Nothing is sent to the arm.

        Refused with ``409 motors_answer`` when every motor answers.
        """
        if how not in RELEASED_HOW:
            raise refuse("how", f"expected one of {', '.join(RELEASED_HOW)}")
        robot = self._robot(robot_id)
        if not is_simulated(robot):
            self.refuse_sim_only(robot_id)
        self._refuse_in_use(robot, jobs=True, what="released_by_hand")
        if robot.state not in HOLD_STATES:
            raise ApiError(409, "not_holding", f"{robot.name} isn't holding its position.",
                           f"{robot_id} is stored {robot.state}")
        if not self.payload_of(robot)["connected"]:
            out = next((str(d["setting"]) for d in robot.devices or ()
                        if not self.board_connected(robot.id, str(d["setting"]))), None)
            raise robot_offline(robot, f"{robot_id} is not connected" + (f": its {out} is out" if out else ""), out)
        silent = self.motors_silent(robot)
        # No run or job takes the robot between the checks and the change.
        with self.claims:
            self._refuse_in_use(robot, jobs=True, what="released_by_hand")
            with self._lock:
                try:
                    updated = self.store.update(robot_id, state="rest", state_since=self._clock_ms(), kept=False,
                                                hold_unknown=None)
                except KeyError as exc:
                    raise self.unknown(robot_id) from exc
                payload = self.publish("changed", updated)
        words = {"lowered_by_hand": "it is lowered by hand", "power_off": "its power is off"}[how]
        log.warning(
            "robot %s (%s): the person at %s confirmed in Robot App Store that %s (%s, was stored %s, motors: %s); "
            "its hold is cleared and nothing was sent to the arm",
            robot_id, robot.name, this_computer(), words,
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self._clock_ms() / 1000)), robot.state, silent,
        )
        return payload

    def motors_silent(self, robot: StoredRobot) -> str:
        """Why the robot's motors don't answer, read only. Raises ``409 motors_answer`` when every one answers.

        A type with no probe, or a robot reached by its address, counts as silent. A set is silent only when both
        arms are.
        """
        if is_simulated(robot):
            if is_powered(self._sim_state(robot)):
                raise motors_answer(robot, f"{robot.id}: its simulated motors have power")
            return "no answer (simulated: their power is off)"
        if robot.devices is not None:
            answers: list[str] = []
            for entry in robot.devices:
                setting = str(entry["setting"])
                arm = arm_view(robot, setting) if robot.type in SET_ARM_TYPES else None
                why = self._silent_on(robot, entry.get("port"), arm.type if arm else robot.type, setting)
                answers.append(f"{arm_word(setting)} arm: {why}")
            return "; ".join(answers)
        if not robot.port:
            if robot.via == "usb":
                # Never silent: a USB arm nobody can ask may still hold.
                raise robot_offline(robot, f"{robot.id}: no USB port saved to ask its motors")
            return "no port to ask"
        return self._silent_on(robot, robot.port, robot.type)

    def _silent_on(self, robot: StoredRobot, device: str | None, type_slug: str, setting: str | None = None) -> str:
        from monorobot.detect.serial_open import PortBusy, PortError, PortGone

        info: dict[str, Any] = {"robot_id": robot.id}
        if setting is not None:
            info["setting"] = setting
        if not device:
            raise robot_offline(robot, f"{robot.id}: no USB port saved for its {setting}", setting)
        try:
            port = self._listed(device)
            result = self._probe(port, type_slug)
        except ApiError as exc:
            if exc.code == "port_gone":
                raise robot_offline(robot, exc.detail, setting) from exc
            raise
        except PortDenied as exc:
            denied = port_denied(robot, str(exc), device)
            raise ApiError(denied.status, denied.code, denied.message, denied.detail,
                           info={**(denied.info or {}), **info}) from exc
        except PortBusy as exc:
            raise ApiError(409, "port_busy", "Another program is using this USB port.", str(exc), info=info) from exc
        except PortGone as exc:
            raise robot_offline(robot, str(exc), setting) from exc
        except PortError as exc:
            raise ApiError(409, "port_busy", "Another program is using this USB port.", str(exc), info=info) from exc
        if result.ok is True:
            if setting is not None:
                raise ApiError(
                    409, "motors_answer",
                    f"{robot.name}'s {arm_word(setting)} arm still has power. Switch it off first, then press "
                    "I've put it down.",
                    f"{device}: motors 1 to 6 of its {setting} answer", info=info,
                )
            raise motors_answer(robot, f"{device}: motors 1 to 6 answer")
        if result.ok is None:
            return "its type has no probe"
        missing = ", ".join(str(m) for m in result.missing)
        return f"{result.reason}" + (f", motors {missing} silent" if missing else "")

    def remove(self, robot_id: str) -> str:
        """A robot that holds its position while plugged in is lowered first. An offline one can always be forgotten."""
        robot = self._robot(robot_id)
        self._refuse_in_use(robot, jobs=True, what="forget")
        payload = self.payload_of(robot)
        if robot.state in HOLD_STATES and payload["connected"]:
            raise holding_refusal(robot, by_process=self.held_by_process(robot.id))
        if self.store.remove(robot_id) is None:
            raise self.unknown(robot_id)
        if robot.via == "sim" and self.sim is not None:
            self.sim.forget(robot_id)
        self.publish("removed", payload)
        log.info("forgot robot %s", robot_id)
        return robot_id

    def get(self, robot_id: str) -> StoredRobot | None:
        return self.store.get(robot_id)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._payload(robot) for robot in self.store.list()]

    def payload(self, robot_id: str) -> dict[str, Any] | None:
        robot = self.store.get(robot_id)
        if robot is None:
            return None
        with self._lock:
            return self._payload(robot)

    def payload_of(self, robot: StoredRobot) -> dict[str, Any]:
        with self._lock:
            return self._payload(robot)

    def setup_reason(self, robot_id: str) -> str | None:
        """Why the robot needs setting up, even when another state (say ``holding``) hides ``setup`` in the payload."""
        robot = self.store.get(robot_id)
        if robot is None:
            return None
        setup = self._setup(robot, self._calibration(robot, self._sim_state(robot)))
        return setup["reason"] if setup is not None else None

    def _sim_state(self, robot: StoredRobot) -> dict[str, Any] | None:
        if robot.via != "sim":
            return None
        if self.sim is not None:
            return self.sim.state(robot.id)
        return _read_sim_state(robot.id)

    @staticmethod
    def _keys_of(robot: StoredRobot) -> list[tuple[str, str]]:
        if robot.devices is None:
            return [(robot.id, ONE)]
        return [(robot.id, str(entry["setting"])) for entry in robot.devices]

    def _is_connected(self, robot: StoredRobot, sim_state: Mapping[str, Any] | None) -> bool:
        if robot.via == "sim":
            return is_plugged_in(sim_state)
        if switches.sim_only():
            return False
        if robot.via == "usb":
            if robot.devices is None and self.store.set_claiming(robot) is not None:
                # Its board is a set's arm now.
                return False
            return all(key in self._connected for key in self._keys_of(robot))
        # By address: nothing checks it live.
        return True

    @staticmethod
    def _is_runnable(robot: StoredRobot) -> bool:
        rt = robot_type(robot.type)
        if robot.via == "address":
            return rt is not None and rt.address_kwargs is not None and rt.works_on() and not switches.sim_only()
        if rt is not None and not rt.works_on():
            return False
        return robot.via == "sim" or not switches.sim_only()

    @classmethod
    def _arm_calibrations(cls, robot: StoredRobot) -> list[tuple[str, dict[str, Any]]]:
        if robot.type not in SET_ARM_TYPES:
            return []
        return [
            (str(entry["setting"]), cls._calibration(arm_view(robot, str(entry["setting"])), None))
            for entry in robot.devices or ()
        ]

    @classmethod
    def _calibration(cls, robot: StoredRobot, sim_state: Mapping[str, Any] | None) -> dict[str, Any]:
        if robot.devices is not None:
            arms = cls._arm_calibrations(robot)
            if not arms or robot.type not in SET_ARM_TYPES:
                return {"id": None, "state": "missing", "at": None}
            worst = min((cal for _setting, cal in arms), key=lambda cal: _CALIBRATION_RANK[cal["state"]])
            return {"id": None, "state": worst["state"], "at": worst["at"]}
        cal_id = robot.calibration_id
        rt = robot_type(robot.type)
        if rt is not None and rt.simulated:
            # A twin is calibrated as the arm it stands in for is: a twin of an arm with no calibration has none.
            if rt.stands_in_for is None or _SO101_CALIBRATION.get(rt.stands_in_for) is None:
                return {"id": cal_id, "state": "none", "at": None}
            at = (sim_state or {}).get("calibrated_at")
            if isinstance(at, int) and not isinstance(at, bool):
                return {"id": cal_id, "state": "calibrated", "at": at}
            return {"id": cal_id, "state": "default", "at": None}
        spec = _SO101_CALIBRATION.get(robot.type)
        if spec is None:
            return {"id": cal_id, "state": "none", "at": None}
        path = calibration_file(robot)
        assert path is not None
        packaged = None if spec[1] is None else _PACKAGED_CALIBRATIONS / spec[1]
        try:
            info = path.stat()
        except OSError:
            info = None
        other = None if spec[2] is None else _PACKAGED_CALIBRATIONS / spec[2]
        if info is not None and other is not None and _is_packaged_copy(path, info, other):
            # Another model's default, which the adapter refuses.
            return {"id": cal_id, "state": "missing", "at": None}
        if info is not None and (packaged is None or not _is_packaged_copy(path, info, packaged)):
            return {"id": cal_id, "state": "calibrated", "at": int(info.st_mtime * 1000)}
        if packaged is not None and packaged.is_file():
            return {"id": cal_id, "state": "default", "at": None}
        return {"id": cal_id, "state": "missing", "at": None}

    def _setup(self, robot: StoredRobot, calibration: Mapping[str, Any]) -> dict[str, Any] | None:
        claimed = self.store.set_claiming(robot)
        if claimed is not None:
            # Listed again by an older engine: its board is an arm of a set, so it never runs.
            return {"reason": "in_set", "job_id": None, "robot_id": claimed.id}
        if robot.via == "usb":
            for (_robot_id, setting), entry in zip(self._keys_of(robot), robot.devices or [None], strict=True):
                if (robot.id, setting) not in self._denied:
                    continue
                if entry is None:
                    return {"reason": "access", "job_id": None, **access_fix(robot.port).info()}
                return {"reason": "access", "job_id": None, **access_fix(entry.get("port")).info(),
                        "setting": setting}
        detection = robot.detection or {}
        if robot.role_source == "probe" and detection.get("role") == "unsure":
            return {"reason": "role", "job_id": None}
        if calibration.get("state") == "missing":
            if robot.devices is not None:
                setting = next((s for s, cal in self._arm_calibrations(robot) if cal["state"] == "missing"), None)
                return {"reason": "calibration", "job_id": None, "setting": setting}
            return {"reason": "calibration", "job_id": None}
        if self.driver_setup is not None:
            try:
                driver = self.driver_setup(robot)
            except Exception:  # noqa: BLE001 — a broken hook must not hide the robot
                log.exception("the driver check for robot %s failed", robot.id)
                driver = None
            if driver is not None:
                return {"reason": "driver", "job_id": driver.get("job_id")}
        return None

    def _job(self, robot: StoredRobot) -> tuple[str, str] | None:
        if self._jobs is None:
            return None
        for job in self._jobs.list_jobs(active=True):
            if job.get("target") == robot.id and job.get("kind") in JOB_STATES:
                return JOB_STATES[job["kind"]], job["id"]
        return None

    def _activity(self, robot: StoredRobot) -> RobotActivity | None:
        lookup = getattr(self._runs(), "robot_activity", None)
        if lookup is None:
            return None
        try:
            found = lookup(robot.id)
        except Exception:  # noqa: BLE001 — a broken hook must not hide the robot
            log.exception("the run manager could not say what robot %s is doing", robot.id)
            return None
        if found is None:
            return None
        return RobotActivity(
            state=str(found.state), run_id=str(found.run_id), role=str(getattr(found, "role", "main")),
        )

    @staticmethod
    def _run_state(robot: StoredRobot, activity: RobotActivity) -> str:
        if activity.state in ("starting", "stopping"):
            return activity.state
        rt = robot_type(robot.type)
        return "guiding" if rt is not None and rt.role == "leader" else "running"

    def _payload(self, robot: StoredRobot) -> dict[str, Any]:
        """Called with the lock held."""
        sim_state = self._sim_state(robot)
        connected = self._is_connected(robot, sim_state)
        calibration = self._calibration(robot, sim_state)
        setup = self._setup(robot, calibration)
        job = self._job(robot)
        activity = self._activity(robot)
        run_id = activity.run_id if activity is not None else None
        job_id = job[1] if job is not None else None
        busy = any(key in self._busy for key in self._keys_of(robot))
        if not connected:
            state = "offline"
        elif busy:
            state = "busy"
        elif job is not None:
            state = job[0]
        elif activity is not None:
            state = self._run_state(robot, activity)
        elif robot.state in HOLD_STATES:
            state = robot.state
        elif setup is not None:
            state = "needs_setup"
        else:
            state = "ready"
        payload = {
            "id": robot.id, "type": robot.type, "name": robot.name, "via": robot.via,
            "port": robot.port, "host": robot.host, "net_port": robot.net_port, "usb": robot.usb,
            "calibration": calibration, "cameras": robot.cameras, "role_source": robot.role_source,
            "detection": robot.detection, "added_at": robot.added_at, "last_seen_at": robot.last_seen_at,
            "connected": connected, "runnable": self._is_runnable(robot),
            "state": state, "state_since": self._since(robot, state), "kept": robot.kept,
            "run_id": run_id, "job_id": job_id,
            "setup": setup if state == "needs_setup" or (setup or {}).get("reason") == "in_set" else None,
            "hold_unknown": dict(robot.hold_unknown or {}) or None if state == "hold_unknown" else None,
            "at_rest": robot.at_rest and state == "holding",
            "devices": self._devices(robot),
        }
        if self.held_by_process(robot.id):
            # Only while a live driver holds it, right after "kept": absent for every other robot.
            keys = list(payload)
            at = keys.index("kept") + 1
            payload = {**{key: payload[key] for key in keys[:at]}, "hold_needs_the_process": True,
                       **{key: payload[key] for key in keys[at:]}}
        return payload

    def _devices(self, robot: StoredRobot) -> list[dict[str, Any]] | None:
        """Called with the lock held."""
        if robot.devices is None:
            return None
        calibrations = dict(self._arm_calibrations(robot))
        out: list[dict[str, Any]] = []
        for entry in robot.devices:
            setting = str(entry["setting"])
            key = (robot.id, setting)
            out.append({
                "setting": setting, "port": entry.get("port"), "usb": dict(entry["usb"]),
                "connected": key in self._connected, "busy": key in self._busy,
                "access": DENIED if key in self._denied else "ok",
                "calibration": calibrations.get(setting),
            })
        return out

    def _since(self, robot: StoredRobot, state: str) -> int:
        """Called with the lock held."""
        known = self._live.get(robot.id)
        if known is not None and known.state == state:
            return known.since
        if known is None and state == "offline":
            since = robot.last_seen_at or robot.added_at
        elif known is None and state in HOLD_STATES:
            since = robot.state_since or self._clock_ms()
        else:
            since = self._clock_ms()
        self._live[robot.id] = _LiveState(state, since)
        return since

    def publish(self, event: str, robot: StoredRobot | Mapping[str, Any]) -> dict[str, Any]:
        """``robot`` is a stored robot, or a payload already built (for ``removed``, before the robot was forgotten)."""
        if event not in EVENTS:
            raise ValueError(f"a robots event is one of {', '.join(EVENTS)}, not {event!r}")
        with self._lock:
            payload = self._payload(robot) if isinstance(robot, StoredRobot) else dict(robot)
            robot_id = payload["id"]
            if event == "removed":
                self._sent.pop(robot_id, None)
                self._live.pop(robot_id, None)
                self._forget_boards(robot_id)
            else:
                self._sent[robot_id] = _signature(payload)
            self.bus.publish(TOPIC, {"event": event, "robot": payload})
            return payload

    def refresh(self, robot_id: str | None = None) -> list[str]:
        """Returns the ids published. A robot never published before is only remembered: whoever adds it announces
        it (``found``)."""
        changed: list[str] = []
        with self._lock:
            if robot_id is None:
                robots = self.store.list()
            else:
                one = self.store.get(robot_id)
                robots = [one] if one is not None else []
            for robot in robots:
                payload = self._payload(robot)
                signature = _signature(payload)
                before = self._sent.get(robot.id)
                self._sent[robot.id] = signature
                if before is not None and before != signature:
                    self.bus.publish(TOPIC, {"event": "changed", "robot": payload})
                    changed.append(robot.id)
            if robot_id is None:
                for gone in set(self._sent) - set(self.store.ids()):
                    self._sent.pop(gone, None)
                    self._live.pop(gone, None)
        return changed

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self.refresh()
        self._thread = threading.Thread(target=self._tick, daemon=True, name="serve-robots")
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def _tick(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.refresh()
            except Exception:  # noqa: BLE001 — the ticker must keep going
                log.exception("refreshing the robots failed")


def _with_setting(exc: PortError, setting: str) -> ApiError:
    from monorobot.detect.serial_open import PortBusy, PortGone

    info: dict[str, Any] = {"setting": setting}
    if isinstance(exc, PortDenied):
        return ApiError(409, "port_denied", denied_message(None), str(exc),
                        info={**access_fix(exc.port).info(), **info})
    if isinstance(exc, PortGone):
        return ApiError(404, "port_gone", "That USB port is gone. Plug the robot in again.", str(exc), info=info)
    if isinstance(exc, PortBusy):
        return ApiError(409, "port_busy", "Another program is using this USB port.", str(exc), info=info)
    return ApiError(409, "port_busy", "Another program is using this USB port.", str(exc), info=info)


def _signature(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items() if k != "last_seen_at"}


__all__ = [
    "CALIBRATION_STATES",
    "DEVICE_FIELDS",
    "HOLD_STATES",
    "ONE",
    "SET_ARM_TYPES",
    "SET_TYPES",
    "RELEASED_HOW",
    "CAMERAS_MAX",
    "NAME_MAX",
    "EVENTS",
    "JOB_STATES",
    "ROBOT_FIELDS",
    "RUN_STATES",
    "SETUP_REASONS",
    "STATES",
    "TOPIC",
    "RobotActivity",
    "RobotsService",
    "RunLookup",
    "ServeUse",
    "arm_view",
    "arm_word",
    "calibration_file",
    "clean_cameras",
    "clean_name",
    "holding_refusal",
    "is_simulated",
    "lerobot_calibration_root",
    "motors_answer",
    "motors_unreachable",
    "not_runnable_sim_only",
    "port_denied",
    "robot_in_use",
    "robot_offline",
    "usb_ports",
]
