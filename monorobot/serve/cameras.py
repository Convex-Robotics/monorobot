"""The cameras serve knows: ``GET /v0/cameras``, the ``cameras`` events and the ``cameras_scan`` job.

``GET /v0/cameras`` answers a cache and never opens a camera: only a scan opens them. Watching for cameras never
holds a lock a run or the Stop path takes for longer than a copy of a short list.
"""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Protocol

from monorobot.devices.camera import synthetic
from monorobot.devices.camera_names import camera_kind, display_name
from monorobot.serve.api import ApiError
from monorobot.serve.deps import ServeDeps
from monorobot.serve.jobs import Job, JobContext, JobManager
from monorobot.serve.topics import CAMERAS

log = logging.getLogger("monorobot.serve")

JOB_KIND = "cameras_scan"
EXCLUSIVE_KEY = "cameras"
STEPS = ["scan"]
KINDS = ("builtin", "usb", "realsense")
VIEWS = ("color", "depth", "infrared")
PICTURES = ("color", "gray")
CAMERA_FIELDS = (
    "index", "name", "model_id", "unique_id", "vid", "pid", "kind", "view", "width", "height", "fps", "picture",
    "present", "usb_only", "in_use_by", "attached_to",
)
_LIVE_FIELDS = ("in_use_by", "attached_to")
NAMES_MAX_AGE_MS = 2_000
WATCH_INTERVAL_S = 2.0
FRESH_RECHECK_MS = 60_000


class CameraUsers(Protocol):
    def cameras_in_use(self) -> Mapping[int, str]: ...


def _get(item: Any, key: str, default: Any = None) -> Any:
    return item.get(key, default) if isinstance(item, Mapping) else getattr(item, key, default)


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _picture(kind: Any) -> str | None:
    return kind if kind in PICTURES else None


def _fps(value: Any) -> int | None:
    try:
        fps = float(value)
    except (TypeError, ValueError):
        return None
    return round(fps) if fps > 0 else None


def _kind(name_kind: Any, name: str) -> str:
    if name_kind in KINDS:
        return str(name_kind)
    return "realsense" if "realsense" in name.lower() else "usb"


def _view(view: Any) -> str | None:
    return view if view in VIEWS else None


def name_slot(name: Any) -> int | None:
    slot = _get(name, "slot")
    return slot if isinstance(slot, int) and not isinstance(slot, bool) and slot >= 0 else None


def name_entry(name: Any) -> dict[str, Any]:
    """A camera known by name only. ``slot`` is what its name says (Linux), ``at`` where it is now: both stay
    inside serve, with ``named`` and ``scanned``."""
    label = _text(_get(name, "name")) or "Camera"
    return {
        "index": None, "name": label, "model_id": _text(_get(name, "model_id")),
        "unique_id": _text(_get(name, "unique_id")), "vid": _text(_get(name, "vid")),
        "pid": _text(_get(name, "pid")), "kind": _kind(_get(name, "kind"), label), "view": _view(_get(name, "view")),
        "width": None, "height": None, "fps": None, "picture": None, "present": True,
        "slot": name_slot(name), "at": None, "named": True, "scanned": False,
    }


def _by_slot(names: list[Any]) -> dict[int, Any]:
    """Each name at its slot. A Linux name carries its ``/dev/videoN``; the macOS list is in OpenCV's slot order
    (AVFoundation's cameras sorted by unique id)."""
    if any(name_slot(name) is not None for name in names):
        return {slot: name for name in names if (slot := name_slot(name)) is not None}
    return dict(enumerate(names))


def merge(slots: Iterable[Any], names: Iterable[Any]) -> list[dict[str, Any]]:
    """The scan's slots with the system's names: slot ``n`` gets name ``n``, never the next name left."""
    names = _by_slot(list(names))
    cameras: list[dict[str, Any]] = []
    for slot in slots:
        index = int(_get(slot, "index"))
        if index in names:
            entry = name_entry(names[index])
        else:
            label = _text(_get(slot, "name")) or f"Camera {index + 1}"   # Linux names its slots
            entry = {**name_entry({"name": label}), "named": False, "node": index}
        width, height = _get(slot, "width"), _get(slot, "height")
        entry.update(
            index=index,
            width=int(width) if width else None,
            height=int(height) if height else None,
            fps=_fps(_get(slot, "fps")),
            picture=_picture(_get(slot, "picture")),
            at=index, scanned=True,
        )
        cameras.append(entry)
    return cameras


def _listed(names: list[Any]) -> list[tuple[dict[str, Any], int]]:
    says = any(name_slot(name) is not None for name in names)
    found = []
    for position, name in enumerate(names):
        slot = name_slot(name) if says else position
        if slot is not None:
            found.append(({**name_entry(name), "at": slot}, slot))
    return found


def _same(camera: Mapping[str, Any], listed: Mapping[str, Any]) -> bool:
    camera_id = _text(camera.get("unique_id"))
    if camera_id is not None:
        return _text(listed.get("unique_id")) == camera_id
    return (_text(listed.get("unique_id")) is None and listed.get("name") == camera.get("name")
            and listed.get("at") == _here(camera))


def _here(camera: Mapping[str, Any]) -> int | None:
    return camera.get("at") if camera.get("at") is not None else camera.get("index")


NAME_FIELDS = ("name", "model_id", "unique_id", "vid", "pid", "kind", "view", "slot")


def _mac_list() -> bool:
    return sys.platform == "darwin" and not synthetic.only_synthetic()


def _usb_same(camera: Mapping[str, Any], device: Any) -> bool:
    """The same id as AVFoundation gives the camera, else the same vendor and product ids: a camera plugged into
    another port, or one of its functions."""
    device_id = _text(_get(device, "unique_id"))
    if device_id is not None and _text(camera.get("unique_id")) == device_id:
        return True
    vid, pid = _text(_get(device, "vid")), _text(_get(device, "pid"))
    return vid is not None and pid is not None and camera.get("vid") == vid and camera.get("pid") == pid


def usb_entry(device: Any) -> dict[str, Any]:
    """A camera on USB that macOS doesn't list: ``present`` stays false, so nothing opens it."""
    raw = _text(_get(device, "name")) or "Camera"
    vid = _text(_get(device, "vid"))
    label = display_name(raw) or "Camera"
    return {
        **name_entry({"name": label, "unique_id": _get(device, "unique_id"), "vid": vid, "pid": _get(device, "pid"),
                      "kind": camera_kind(raw, vid, built_in=False)}),
        "present": False, "usb_only": True, "from_usb": True,
    }


def mark_usb(cameras: Iterable[Mapping[str, Any]], usb: Iterable[Any]) -> list[dict[str, Any]]:
    """Marks ``usb_only`` each camera macOS doesn't list while it is on USB: plugged in, but macOS isn't offering
    its picture. A USB camera that matches no cached camera joins at the end."""
    devices = list(usb)
    out = [dict(camera) for camera in cameras]
    present = [camera for camera in out if camera.get("present", True)]
    kept: list[dict[str, Any]] = []
    for camera in out:
        if camera.get("present", True):
            camera["usb_only"] = False
            camera.pop("from_usb", None)
            kept.append(camera)
            continue
        seen = [device for device in devices if _usb_same(camera, device)]
        offered = any(_usb_same(other, device) for other in present for device in seen)
        if camera.get("from_usb") and (not seen or offered):
            continue
        camera["usb_only"] = bool(seen) and not offered
        kept.append(camera)
    kept.extend(usb_entry(device) for device in devices if not any(_usb_same(camera, device) for camera in kept))
    return kept


def follow(
    cameras: Iterable[Mapping[str, Any]], names: Iterable[Any], *,
    video_node_exists: Callable[[int], bool] | None = None,
) -> list[dict[str, Any]]:
    """The cached ``cameras`` as the system lists them now (``names``).

    Cameras still at their own slot are matched first, so two that share an id each keep their own.
    ``video_node_exists(slot)`` says whether ``/dev/video<slot>`` exists (Linux): a scanned slot with no listed
    name is plugged in while it does.
    """
    listed = _listed(list(names))
    out = [dict(camera) for camera in cameras]
    matched: dict[int, int] = {}
    for same_slot in (True, False):
        for k, entry in enumerate(out):
            if k in matched or not entry.get("named", True):
                continue
            taken = set(matched.values())
            found = next((i for i, (name, slot) in enumerate(listed)
                          if i not in taken and _same(entry, name) and (slot == _here(entry)) == same_slot), None)
            if found is not None:
                matched[k] = found
    for k, entry in enumerate(out):
        if not entry.get("named", True):
            at = entry.get("node")
            if video_node_exists is not None and isinstance(at, int):
                present = bool(video_node_exists(at))
                entry.update(present=present, at=at if present else None, index=at if present else None)
        elif k in matched:
            name, slot = listed[matched[k]]
            entry.update({key: name[key] for key in NAME_FIELDS}, present=True, at=slot,
                         index=slot if entry.get("scanned") else None)
        else:
            entry.update(present=False, slot=None, at=None, index=None)
    taken = set(matched.values())
    out.extend(name for i, (name, _) in enumerate(listed) if i not in taken)
    return out


def probe_line(probe: Any, names: list[Any]) -> str:
    index = int(_get(probe, "index"))
    parts = ["found" if _get(probe, "found") else "not found"]
    reason = _text(_get(probe, "reason"))
    if reason:
        parts.append(reason)
    backend = _text(_get(probe, "backend"))
    if backend:
        parts.append(f"backend {backend}")
    pixel_format = _text(_get(probe, "pixel_format"))
    if pixel_format:
        parts.append(f"format {pixel_format}")
    size = _get(probe, "frame_size")
    if size:
        parts.append(f"first frame {int(size[0])}x{int(size[1])}")
    attempts = int(_get(probe, "attempts", 1) or 1)
    parts.append(f"{float(_get(probe, 'seconds', 0.0) or 0.0):.2f} s, {attempts} {'try' if attempts == 1 else 'tries'}")
    name = _by_slot(names).get(index)
    if name is not None:
        named = f'name "{_text(_get(name, "name")) or "Camera"}"'
        unique_id = _text(_get(name, "unique_id"))
        named += f" ({unique_id})" if unique_id else ""
    else:
        named = "no listed name"
    return f"camera scan: slot {index}: {', '.join(parts)}; {named}"


def stored_slot(entry: Mapping[str, Any]) -> int | None:
    index = entry.get("index")
    return index if isinstance(index, int) and not isinstance(index, bool) and index >= 0 else None


def _names_say_slots() -> bool:
    return sys.platform.startswith("linux")


def pick(items: Iterable[Any], wanted: Mapping[str, Any], slot: Callable[[Any], int | None]) -> Any:
    """The one of ``items`` a robot's camera entry means, or None.

    When several share the ``unique_id``, the one at the entry's stored slot, or None: never the first of them.
    """
    found = [item for item in items if matches(item, wanted, slot)]
    if len(found) == 1:
        return found[0]
    stored = stored_slot(wanted)
    at_stored = [item for item in found if stored is not None and slot(item) == stored]
    return at_stored[0] if len(at_stored) == 1 else None


def _camera_slot(camera: Mapping[str, Any]) -> int | None:
    index = camera.get("index")
    return index if index is not None else camera.get("slot")


def matches(
    camera: Mapping[str, Any], wanted: Mapping[str, Any], slot: Callable[[Any], int | None] | None = None,
) -> bool:
    wanted_id, camera_id = _text(wanted.get("unique_id")), _text(_get(camera, "unique_id"))
    if wanted_id and camera_id:
        return wanted_id == camera_id
    index = wanted.get("index")
    at = slot(camera) if slot is not None else _get(camera, "index")
    return at is not None and isinstance(index, int) and not isinstance(index, bool) and index == at


class CameraService:
    """The cache behind ``GET /v0/cameras``, the watcher that keeps it live, and the scan job that fills it."""

    def __init__(
        self,
        deps: ServeDeps | None = None,
        *,
        jobs: JobManager,
        robots: Any = None,
        runs: Callable[[], Any] | None = None,
        watch_interval: float = WATCH_INTERVAL_S,
    ) -> None:
        self._deps = deps or ServeDeps()
        self._jobs = jobs
        self._robots = robots
        self._runs = runs or (lambda: None)
        self._lock = threading.Lock()
        self._cameras: list[dict[str, Any]] | None = None
        self._names_only = True
        self._scanned_at: int = 0
        self._names_at: int | None = None
        self.watch_interval = watch_interval
        self._bus: Any = None
        self._announce_lock = threading.Lock()
        self._announced: Any = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._none_listed = False
        self._restart_needed = False
        self._fresh_lock = threading.Lock()
        self._fresh_at: int | None = None
        self._fresh_seen = False

    def list(self) -> dict[str, Any]:
        cameras, scanned_at, names_only = self._cached()
        with self._lock:
            flags = {"none_listed": self._none_listed, "restart_needed": self._restart_needed}
        return {"cameras": self._live(cameras), "scanned_at": scanned_at, "names_only": names_only, **flags}

    def find(self, *, index: int | None = None, unique_id: str | None = None) -> dict[str, Any] | None:
        wanted = {"index": index, "unique_id": unique_id}
        return pick(self._cached()[0], wanted, _camera_slot)

    def slot_of(self, entry: Mapping[str, Any]) -> int | None:
        """The slot to open for a robot's camera entry, or None when the camera isn't here.

        By ``unique_id`` when the entry has one. On macOS that is its place in the names list, OpenCV's slot
        order, which moves when another camera comes or goes. On Linux it is the slot its name says now, so a
        replug to another node is followed. An id this computer doesn't list is None, never another camera's slot.
        """
        unique_id = _text(entry.get("unique_id"))
        if unique_id is None:
            return stored_slot(entry)
        wanted = {"index": stored_slot(entry), "unique_id": unique_id}
        if _names_say_slots():
            found = pick([n for n in self._names(fresh=True) or [] if _text(_get(n, "unique_id"))], wanted, name_slot)
            return name_slot(found) if found is not None else None
        cameras, _, _ = self._cached()
        known = [camera for camera in cameras
                 if camera.get("present") and camera.get("named", True) and camera.get("unique_id")
                 and camera.get("at") is not None]
        found = pick(known, wanted, lambda camera: camera["at"])
        return found["at"] if found is not None else None

    def _cached(self) -> tuple[list[dict[str, Any]], int, bool]:
        now = self._deps.clock_ms()
        with self._lock:
            due = self._cameras is None or self._names_at is None or now - self._names_at >= NAMES_MAX_AGE_MS
        if due:
            self._follow(self._names(fresh=True), now)
        with self._lock:
            return [dict(c) for c in self._cameras or []], self._scanned_at, self._names_only

    def _follow(self, names: list[Any] | None, now: int) -> bool:
        video_node_exists = self._deps.video_node if _names_say_slots() else None
        usb, none_listed, restart = self._why_absent(names, now)
        with self._lock:
            if names is None:
                if self._cameras is None:
                    self._cameras, self._names_only, self._scanned_at = [], True, now
                return False
            first = self._cameras is None
            before = [_shown(camera) for camera in self._cameras or []]
            flags = (self._none_listed, self._restart_needed)
            if first:
                self._cameras = follow([], names)
            else:
                self._cameras = follow(self._cameras or [], names, video_node_exists=video_node_exists)
            if usb is not None:
                self._cameras = mark_usb(self._cameras, usb)
            self._none_listed, self._restart_needed = none_listed, restart
            if first:
                self._names_only, self._scanned_at, self._names_at = True, now, now
                return True
            self._names_at = now
            changed = before != [_shown(camera) for camera in self._cameras] or flags != (none_listed, restart)
            if changed and self._names_only:
                self._scanned_at = now
            return changed

    def _why_absent(
        self, names: list[Any] | None, now: int, *, cameras: list[dict[str, Any]] | None = None, recheck: bool = False,
    ) -> tuple[list[Any] | None, bool, bool]:
        """macOS only: ``(usb, none_listed, restart_needed)``. Never called under the lock: it reads USB and may
        ask a new process."""
        if names is None or not _mac_list():
            return None, False, False
        if cameras is None:
            with self._lock:
                cached = [dict(camera) for camera in self._cameras or []]
            cameras = follow(cached, names)
        missing = recheck or not names or any(not camera.get("present", True) for camera in cameras)
        usb: list[Any] | None = []
        if missing:
            try:
                usb = self._deps.usb_cameras()
            except Exception:  # noqa: BLE001 - USB that can't be read says nothing
                log.exception("could not list the cameras on USB")
                usb = None
        if names:
            with self._fresh_lock:
                self._fresh_at, self._fresh_seen = None, False
            return usb, False, False
        return usb, True, self._fresh_sees(now, recheck=recheck)

    def _fresh_sees(self, now: int, *, recheck: bool = False) -> bool:
        """Whether a new process sees cameras while this one's list is empty (macOS): this process's view of the
        camera service is then stale, and only a restart refreshes it."""
        if not self._fresh_lock.acquire(blocking=False):
            return self._fresh_seen
        try:
            due = recheck or self._fresh_at is None or now - self._fresh_at >= FRESH_RECHECK_MS
            if due:
                try:
                    seen = self._deps.fresh_camera_names()
                except Exception:  # noqa: BLE001 - no answer is not a restart to ask for
                    log.exception("could not ask a new process for the cameras")
                    seen = None
                self._fresh_at, self._fresh_seen = now, bool(seen)
                if seen:
                    log.warning("macOS lists no camera to this engine, while a new process sees %d: the engine's view "
                                "of the camera service is stale, and Robot App Store needs a restart", len(seen))
            return self._fresh_seen
        finally:
            self._fresh_lock.release()

    def in_use(self) -> dict[int, str]:
        lookup = getattr(self._runs(), "cameras_in_use", None)
        if lookup is None:
            return {}
        try:
            return {int(index): str(run_id) for index, run_id in dict(lookup()).items()}
        except Exception:  # noqa: BLE001 — a broken hook must not hide the cameras
            log.exception("the run manager could not say which cameras are in use")
            return {}

    def _names(self, *, fresh: bool = False) -> list[Any] | None:
        """None when the system's list can't be read: then nothing is taken as unplugged."""
        try:
            return list(self._deps.camera_names(fresh=True) if fresh else self._deps.camera_names())
        except Exception:  # noqa: BLE001 — no names is no answer, not a failed one
            log.exception("could not list the cameras' names")
            return None

    def _live(self, cameras: list[dict[str, Any]]) -> list[dict[str, Any]]:
        in_use = self.in_use()
        robots = self._robots.store.list() if self._robots is not None else []
        attached: dict[int, list[dict[str, Any]]] = {}
        for robot in robots:
            for entry in robot.cameras:
                found = pick(cameras, entry, _camera_slot) if isinstance(entry, Mapping) else None
                if found is not None:
                    named = {"robot_id": robot.id, "name": str(entry.get("name", ""))}
                    attached.setdefault(id(found), []).append(named)
        out = []
        for camera in cameras:
            at = _here(camera) if camera.get("present", True) else None
            camera["in_use_by"] = in_use.get(at) if at is not None else None
            camera["attached_to"] = attached.get(id(camera), [])
            camera["present"] = bool(camera.get("present", True))
            camera["usb_only"] = bool(camera.get("usb_only")) and not camera["present"]
            out.append({key: camera.get(key) for key in CAMERA_FIELDS})
        return out

    def watch_bus(self, bus: Any) -> None:
        """Sends the ``cameras`` events on ``bus`` from now on."""
        self._bus = bus

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._watch, daemon=True, name="serve-camera-watcher")
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def _watch(self) -> None:
        while not self._stop.is_set():
            try:
                if self._listening():
                    self.look()
            except Exception:  # noqa: BLE001 — the watcher must keep going
                log.exception("looking at the cameras failed")
            if self._stop.wait(self.watch_interval):
                return

    def _listening(self) -> bool:
        listening = getattr(self._bus, "listening", None)
        return bool(listening(CAMERAS)) if listening is not None else False

    def look(self) -> bool:
        """True when the answer changed. The first look keeps the answer a client read before it listened, to
        compare with."""
        with self._announce_lock:
            first = self._announced is None
        if first:
            self._cached()
            self.announce()
        self._follow(self._names(fresh=True), self._deps.clock_ms())
        return self.announce()

    def announce(self, *, changed: bool = False) -> bool:
        with self._announce_lock:   # one at a time, so an older answer never goes out after a newer one
            with self._lock:
                cameras = [dict(c) for c in self._cameras or []]
                scanned_at, names_only = self._scanned_at, self._names_only
                flags = {"none_listed": self._none_listed, "restart_needed": self._restart_needed}
            answer = {"cameras": self._live(cameras), "scanned_at": scanned_at, "names_only": names_only, **flags}
            first, same = self._announced is None, self._announced == answer
            self._announced = answer
            if same or (first and not changed) or self._bus is None:
                return False
            self._bus.publish(CAMERAS, {"event": "changed", **answer})
        return True

    def start_scan(self) -> Job:
        busy = self.in_use()
        if busy:
            runs = ", ".join(sorted(set(busy.values())))
            raise ApiError(
                409, "camera_in_use", "A running app is using a camera. Stop it to look for cameras.",
                f"camera {', '.join(str(i) for i in sorted(busy))} is in use by {runs}",
            )
        return self._jobs.start(JOB_KIND, "", self._scan, steps=list(STEPS), exclusive_key=EXCLUSIVE_KEY)

    def _scan(self, ctx: JobContext) -> dict[str, Any]:
        ctx.step("scan", "Looking for cameras")
        # Read before the scan: a listed camera that doesn't open is tried again.
        names = list(self._deps.camera_names(fresh=True))
        probes: list[Any] = []
        listed = max(_by_slot(names), default=-1) + 1
        slots = list(self._deps.camera_scan(listed=listed, on_probe=probes.append))
        for probe in probes:
            log.info("%s", probe_line(probe, names))
        ctx.check()   # cancelled meanwhile: the cache keeps what it had
        cameras = merge(slots, names)
        opened = {camera["index"] for camera in cameras}
        cameras += [name for name, slot in _listed(names) if slot not in opened]
        cameras.sort(key=lambda camera: camera["at"])
        ctx.check()
        now = self._deps.clock_ms()
        usb, none_listed, restart = self._why_absent(names, now, cameras=cameras, recheck=True)
        if usb is not None:
            cameras = mark_usb(cameras, usb)
        with self._lock:
            self._cameras = cameras
            self._names_only = False
            self._scanned_at = self._names_at = now
            self._none_listed, self._restart_needed = none_listed, restart
        for camera in cameras:
            if camera["scanned"]:
                ctx.log(f"camera {camera['index']}: {camera['name']} ({camera['kind']}, {camera['width']}x"
                        f"{camera['height']}, {camera['picture'] or 'no picture'})")
        found = len(slots)
        ctx.message(f"Found {found} camera{'' if found == 1 else 's'}")
        self.announce(changed=True)
        return {"count": found}


def _shown(camera: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(camera.get(key) for key in CAMERA_FIELDS if key not in _LIVE_FIELDS) + (camera.get("at"),)


__all__ = [
    "CAMERA_FIELDS",
    "EXCLUSIVE_KEY",
    "JOB_KIND",
    "KINDS",
    "NAMES_MAX_AGE_MS",
    "PICTURES",
    "STEPS",
    "VIEWS",
    "WATCH_INTERVAL_S",
    "CameraService",
    "CameraUsers",
    "follow",
    "matches",
    "merge",
    "name_entry",
    "pick",
    "probe_line",
    "stored_slot",
]
