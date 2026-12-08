"""The cameras this computer knows, by name and in OpenCV's slot order, without opening any.

macOS asks AVFoundation, or ``system_profiler`` when that fails. Linux reads ``/sys/class/video4linux``,
where OpenCV's slot ``N`` is ``/dev/videoN``.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from monorobot import proc
from monorobot.devices import avfoundation
from monorobot.devices.camera import synthetic

log = logging.getLogger(__name__)

SYSTEM_PROFILER = "/usr/sbin/system_profiler"
SYSFS = Path("/sys")
TIMEOUT_S = 3.0
CACHE_S = 60.0
KINDS = ("builtin", "usb", "realsense")

REALSENSE_VENDOR = "8086"   # Intel

_ID_RE = {
    "vid": re.compile(r"VendorID_(0x[0-9A-Fa-f]+|[0-9]+)"),
    "pid": re.compile(r"ProductID_(0x[0-9A-Fa-f]+|[0-9]+)"),
}
_MARKS_RE = re.compile(r"\((?:R|TM|C)\)|[®™©]", re.IGNORECASE)
_SPACES_RE = re.compile(r"\s+")
_HEX_RE = re.compile(r"[0-9A-Fa-f]{1,2}")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
# A USB serial in an id is cleaned as udev cleans /dev/v4l/by-id names.
_SERIAL_UNSAFE_RE = re.compile(r"[^0-9A-Za-z#+\-.:=@_]")
SERIAL_MAX = 64
# "Intel RealSense Depth Camera 435i RGB" (marks taken out): Intel sells it as the D435i.
_REALSENSE_RE = re.compile(r"^Intel RealSense Depth Camera (\d{3}[A-Za-z]?)\b", re.IGNORECASE)
# V4L2 keeps a node's own name in 32 bytes, the last a NUL: a name this long was likely cut off.
CARD_MAX = 31

# A stream's formats are the fourccs in its USB descriptors. Intel's D4xx: Z16 is depth; GREY, Y8, Y8I, Y12I
# and Y16 are infrared; YUY2 is color.
VIEWS = ("color", "depth", "infrared")
DEPTH_FORMATS = frozenset({"Z16 ", "Z16H", "INVZ", "INVR", "INZI"})
INFRARED_FORMATS = frozenset({"GREY", "Y8  ", "Y800", "Y8I ", "Y12I", "Y16 ", "Y10 ", "Y12 ", "INVI"})
COLOR_FORMATS = frozenset({"YUY2", "YUYV", "MJPG", "NV12", "M420", "I420", "RGB3", "BGR3", "H264"})
VIEW_SEPARATOR = " \u00b7 "
COLOR_WORDS = frozenset({"rgb", "color", "colour"})
INFRARED_WORDS = frozenset({"infrared", "ir"})


@dataclass(frozen=True)
class CameraName:
    """One camera as the system lists it, before anything opens it."""

    name: str
    model_id: str | None
    unique_id: str | None
    # 4 lower-case hex digits, or None when the camera is not on USB.
    vid: str | None
    pid: str | None
    kind: str
    # Linux: N of /dev/videoN. None on macOS, where the list's order is the slot order.
    slot: int | None = None
    view: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "model_id": self.model_id, "unique_id": self.unique_id,
            "vid": self.vid, "pid": self.pid, "kind": self.kind, "view": self.view,
        }


def _hex4(text: str) -> str:
    value = int(text, 16) if text.lower().startswith("0x") else int(text)
    return f"{value:04x}"


def usb_ids(model_id: str | None) -> tuple[str | None, str | None]:
    """``(vid, pid)`` as 4 hex digits from a model id such as ``UVC Camera VendorID_32902 ProductID_2874``."""
    found: dict[str, str | None] = {}
    for key, pattern in _ID_RE.items():
        match = pattern.search(model_id or "")
        found[key] = _hex4(match.group(1)) if match else None
    return found["vid"], found["pid"]


def display_name(raw: str) -> str:
    """The name to show: no trademark marks or control characters, single spaces, Intel's depth cameras as D4xx."""
    name = _CONTROL_RE.sub("", _SPACES_RE.sub(" ", _MARKS_RE.sub("", raw))).strip()
    realsense = _REALSENSE_RE.match(name)
    if realsense:
        return f"Intel RealSense D{realsense.group(1)}"
    return name


def named_view(raw: str) -> str | None:
    """The view a depth camera's own macOS name says it shows, or None when it says none.

    macOS names each function of a D435i: "Intel(R) RealSense(TM) Depth Camera 435i RGB" is its color view.
    """
    name = _CONTROL_RE.sub("", _SPACES_RE.sub(" ", _MARKS_RE.sub("", raw))).strip()
    realsense = _REALSENSE_RE.match(name)
    if not realsense:
        return None
    words = [word.lower() for word in re.findall(r"[A-Za-z]+", name[realsense.end():])]
    if not words:
        return None
    if words[-1] in COLOR_WORDS:
        return "color"
    if any(word in INFRARED_WORDS for word in words):
        return "infrared"
    return "depth" if "depth" in words else None


def with_view(name: str, view: str | None) -> str:
    """``name`` with the view it shows after it: "Intel RealSense D435i · color"."""
    return f"{name}{VIEW_SEPARATOR}{view}" if view else name


def camera_kind(name: str, vid: str | None, built_in: bool | None = None) -> str:
    """``realsense`` for Intel's vendor id, ``builtin`` for the computer's own camera, else ``usb``.

    ``built_in`` is what the system says. When it is None, a FaceTime camera or a camera with no USB
    vendor id is the computer's own.
    """
    if vid == REALSENSE_VENDOR:
        return "realsense"
    if built_in is not None:
        return "builtin" if built_in else "usb"
    if "facetime" in name.lower() or vid is None:
        return "builtin"
    return "usb"


def parse_system_profiler(data: Any) -> list[CameraName]:
    """The cameras in ``system_profiler SPCameraDataType -json``'s answer, in its order."""
    entries = data.get("SPCameraDataType") if isinstance(data, Mapping) else None
    if not isinstance(entries, list):
        return []
    names: list[CameraName] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        raw = entry.get("_name")
        if not isinstance(raw, str) or not raw.strip():
            continue
        model_id = entry.get("spcamera_model-id")
        unique_id = entry.get("spcamera_unique-id")
        model_id = model_id if isinstance(model_id, str) and model_id else None
        unique_id = unique_id if isinstance(unique_id, str) and unique_id else None
        vid, pid = usb_ids(model_id)
        kind = camera_kind(raw, vid)
        view = named_view(raw) if kind == "realsense" else None
        names.append(CameraName(
            name=with_view(display_name(raw), view), model_id=model_id, unique_id=unique_id, vid=vid, pid=pid,
            kind=kind, view=view,
        ))
    return names


def from_device(device: avfoundation.CaptureDevice) -> CameraName:
    vid, pid = usb_ids(device.model_id)
    kind = camera_kind(device.name, vid, device.built_in)
    view = named_view(device.name) if kind == "realsense" else None
    return CameraName(
        name=with_view(display_name(device.name) or "Camera", view), model_id=device.model_id,
        unique_id=device.unique_id, vid=vid, pid=pid, kind=kind, view=view,
    )


def _read(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    return text or None


def _number(node: Path) -> int:
    digits = node.name.removeprefix("video")
    return int(digits) if digits.isdigit() else -1


def whole_name(own: str) -> str:
    """A node's own name, less its last word when the name is as long as V4L2 keeps: that word is likely cut."""
    own = own.strip()
    if len(own.encode("utf-8")) < CARD_MAX:
        return own
    head, _, _ = own.rpartition(" ")
    return head.rstrip(" :-,")


@dataclass(frozen=True)
class _Node:
    """A video node as sysfs describes it, before its id is settled."""

    slot: int
    device: Path | None
    own: str
    vid: str | None = None
    pid: str | None = None
    function: str = ""
    number: str = "00"
    serial: str | None = None
    product: str = ""
    removable: str | None = None
    index: int = 0
    view: str | None = None


def _v4l_node(node: Path) -> _Node | None:
    slot = _number(node)
    index = _read(node / "index")
    if slot < 0 or (index is not None and not index.isdigit()):
        return None
    try:
        interface = (node / "device").resolve(strict=True)
    except OSError:
        return None
    usb = interface.parent
    vid, pid, number = _read(usb / "idVendor"), _read(usb / "idProduct"), _read(interface / "bInterfaceNumber")
    # Not on USB: a board's own camera.
    if not (vid and pid and number):
        return _Node(slot=slot, device=None, own=_read(node / "name") or "", index=int(index or 0))
    serial = _read(usb / "serial")
    return _Node(
        slot=slot, device=usb, own=_read(node / "name") or "", vid=vid.lower(), pid=pid.lower(),
        function=_read(interface / "interface") or "", number=number,
        serial=_SERIAL_UNSAFE_RE.sub("_", serial)[:SERIAL_MAX] if serial else None,
        product=_read(usb / "product") or "", removable=_read(usb / "removable"), index=int(index or 0),
    )


# USB Video Class descriptor constants (UVC 1.5, section 3).
_INTERFACE, _CS_INTERFACE, _CONFIGURATION = 0x04, 0x24, 0x02
_VIDEO_CLASS, _VIDEO_CONTROL, _VIDEO_STREAMING = 0x0E, 0x01, 0x02
_VC_HEADER, _VC_INPUT_TERMINAL, _VC_OUTPUT_TERMINAL = 0x01, 0x02, 0x03
_VS_INPUT_HEADER = 0x01
# VS_FORMAT_UNCOMPRESSED and VS_FORMAT_FRAME_BASED carry a GUID at byte 5.
_VS_GUID_FORMATS = (0x04, 0x10)
_VS_NAMED_FORMATS = {0x06: "MJPG", 0x13: "H264", 0x16: "VP80"}
_TT_STREAMING = 0x0101


def usb_streams(raw: bytes) -> dict[int, list[frozenset[str]]] | None:
    """Each video function's streams in a USB device's descriptors, by the number of its VideoControl interface.

    Streams come in the order uvcvideo gives them nodes (streaming output terminals, in descriptor order),
    each as the fourccs its streaming interface offers. Only the first configuration is read. None when
    the bytes are not a device's descriptors, or when a function streams video out.
    """
    if len(raw) < 18 or raw[0] != 18 or raw[1] != 0x01:
        return None
    terminals: dict[int, list[int]] = {}
    collection: dict[int, list[int]] = {}
    links: dict[int, int] = {}
    formats: dict[int, set[str]] = {}
    interface = alternate = subclass = None
    video = False
    configurations = 0
    pos = 0
    while pos < len(raw):
        length = raw[pos]
        if length < 2 or pos + length > len(raw):
            return None
        d = raw[pos:pos + length]
        pos += length
        kind = d[1]
        if kind == _CONFIGURATION:
            configurations += 1
            if configurations > 1:
                break
        elif kind == _INTERFACE and length >= 9:
            interface, alternate, video, subclass = d[2], d[3], d[5] == _VIDEO_CLASS, d[6]
        elif kind == _CS_INTERFACE and video and alternate == 0 and interface is not None and length >= 3:
            subtype = d[2]
            if subclass == _VIDEO_CONTROL:
                streaming = length >= 8 and int.from_bytes(d[4:6], "little") == _TT_STREAMING
                if subtype == _VC_HEADER and length >= 12:
                    collection[interface] = list(d[12:12 + d[11]])
                    terminals.setdefault(interface, [])
                elif subtype == _VC_OUTPUT_TERMINAL and length >= 9 and streaming:
                    terminals.setdefault(interface, []).append(d[3])
                elif subtype == _VC_INPUT_TERMINAL and streaming:
                    # The function streams video out, so its nodes would pair differently.
                    return None
            elif subclass == _VIDEO_STREAMING:
                if subtype == _VS_INPUT_HEADER and length >= 9:
                    links[interface] = d[8]
                elif subtype in _VS_GUID_FORMATS and length >= 21:
                    formats.setdefault(interface, set()).add(d[5:9].decode("latin-1"))
                elif subtype in _VS_NAMED_FORMATS:
                    formats.setdefault(interface, set()).add(_VS_NAMED_FORMATS[subtype])
    streams: dict[int, list[frozenset[str]]] = {}
    for control, outputs in terminals.items():
        mine = collection.get(control, [])
        streams[control] = [
            frozenset(formats.get(streaming[0], set()))
            for terminal in outputs
            if (streaming := [s for s in mine if links.get(s) == terminal])
        ]
    return streams


def view_of(formats: Iterable[str]) -> str:
    """What a depth camera's stream shows, from its formats: ``depth``, ``infrared`` or ``color`` (VIEWS)."""
    offered = set(formats)
    if offered & DEPTH_FORMATS:
        return "depth"
    if offered & INFRARED_FORMATS and not offered & COLOR_FORMATS:
        return "infrared"
    return "color"


def _paired(nodes: list[_Node], streams: list[frozenset[str]]) -> dict[int, frozenset[str]] | None:
    """One interface's streams' formats, by the slot of each stream's capture node; None when they do not pair.

    uvcvideo numbers an interface's nodes 0, 1, 2 (``index``): per stream a capture node and then, on a
    kernel with metadata nodes, its metadata node.
    """
    ordered = sorted(nodes, key=lambda found: found.index)
    if not streams or [found.index for found in ordered] != list(range(len(ordered))):
        return None
    if len(ordered) == 2 * len(streams):
        captures = ordered[0::2]
    elif len(ordered) == len(streams):
        captures = ordered
    else:
        return None
    return {found.slot: formats for found, formats in zip(captures, streams, strict=True)}


def _views(nodes: list[_Node]) -> list[_Node]:
    """The cameras among ``nodes``: each plain camera's first node, and each view of a depth camera."""
    by_device: dict[Path, list[_Node]] = {}
    for found in nodes:
        if found.device is not None:
            by_device.setdefault(found.device, []).append(found)
    viewed: dict[int, str] = {}
    for device, mine in by_device.items():
        try:
            streams = usb_streams((device / "descriptors").read_bytes())
        except OSError:
            streams = None
        if not streams or not any(fmt & DEPTH_FORMATS for listed in streams.values() for fmt in listed):
            continue
        by_interface: dict[str, list[_Node]] = {}
        for found in mine:
            by_interface.setdefault(found.number, []).append(found)
        pairs: dict[int, frozenset[str]] = {}
        for number, interface_nodes in by_interface.items():
            paired = _paired(interface_nodes, streams.get(int(number, 16), []) if _HEX_RE.fullmatch(number) else [])
            if paired is None:
                break
            pairs.update(paired)
        else:
            viewed.update({slot: view_of(formats) for slot, formats in pairs.items()})
    depth_cameras = {found.device for found in nodes if found.slot in viewed}
    listed = [
        dataclasses.replace(found, view=viewed[found.slot]) if found.slot in viewed else found
        for found in nodes
        if found.slot in viewed or (found.index == 0 and (found.device is None or found.device not in depth_cameras))
    ]
    return _plain_cameras(listed)


def _plain_cameras(nodes: list[_Node]) -> list[_Node]:
    """``nodes`` with each Intel depth camera whose views are unknown cut down to its color function.

    That is the function labelled "RGB", else the one with the highest interface number: the color
    function comes last on the D4xx.
    """
    by_device: dict[Path, list[_Node]] = {}
    for found in nodes:
        if found.vid == REALSENSE_VENDOR and found.device is not None and found.view is None:
            by_device.setdefault(found.device, []).append(found)
    dropped: set[int] = set()
    for functions in by_device.values():
        color = [f for f in functions if f.function.endswith("RGB")]
        if color:
            keep = color[0]
        elif len(functions) > 1:
            keep = max(functions, key=lambda f: int(f.number, 16) if _HEX_RE.fullmatch(f.number) else -1)
        else:
            keep = None if functions[0].function.endswith("Depth") else functions[0]
        dropped.update(f.slot for f in functions if f is not keep)
    return [found for found in nodes if found.slot not in dropped]


def _camera_name(found: _Node, unique_id: str | None) -> CameraName:
    own = whole_name(found.own)
    if found.device is None:
        return CameraName(name=display_name(own) or f"Camera {found.slot + 1}", model_id=None, unique_id=None,
                          vid=None, pid=None, kind=camera_kind(found.own, None), slot=found.slot)
    raw = (found.product or found.function or own) if found.view else (found.function or found.product or own)
    name = display_name(raw) or f"Camera {found.slot + 1}"
    return CameraName(
        name=f"{name}{VIEW_SEPARATOR}{found.view}" if found.view else name,
        model_id=f"UVC Camera VendorID_{int(found.vid or '0', 16)} ProductID_{int(found.pid or '0', 16)}",
        unique_id=unique_id, vid=found.vid, pid=found.pid,
        kind=camera_kind(raw, found.vid, {"fixed": True, "removable": False}.get(found.removable or "")),
        slot=found.slot, view=found.view,
    )


# A serial that firmware sends on every unit of a model counts as none: a version ("01.00.00"), zeros, a
# small counter ("SN0001"), a build date, a run of one character, a word, or under four characters.
_PLACEHOLDER_SERIAL_RE = re.compile(
    r"0+|[0-9]+(?:\.[0-9]+)+|(?:sn)?0*[1-9]|(.)\1{3,}|0?12345(?:6(?:7(?:8(?:9(?:0)?)?)?)?)?"
    r"|20[0-2][0-9](?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])[0-9]{4}"
    r"|none|null|n[/_]?a|unknown|default|serial|sn|0x0+"
    r"|[^0-9A-Za-z]*|.{1,3}",
    re.IGNORECASE,
)
SERIALS_FILE = "camera-serials.json"
_SERIALS_SCHEMA = "monorobot-camera-serials/1"
_shared: set[str] | None = None
_shared_lock = threading.Lock()


def trusted_serial(serial: str | None) -> bool:
    """Whether ``serial`` (cleaned) names one camera: present, and not a placeholder firmware sends on every unit."""
    return bool(serial) and _PLACEHOLDER_SERIAL_RE.fullmatch(serial or "") is None


def forget_serials_in_memory() -> None:
    """Read the remembered shared serials from their file again at the next look. For tests."""
    global _shared
    with _shared_lock:
        _shared = None


def _serials_path() -> Path:
    from monorobot.paths import monorobot_home

    return monorobot_home() / SERIALS_FILE


def _shared_serials(new: frozenset[str] | set[str] = frozenset()) -> set[str]:
    """The serials once seen on two cameras at the same time (``vid:pid:serial``), with ``new`` added and kept."""
    global _shared
    with _shared_lock:
        if _shared is None:
            try:
                data = json.loads(_serials_path().read_text(encoding="utf-8"))
                listed = data.get("shared") if isinstance(data, dict) else None
                _shared = {s for s in listed if isinstance(s, str)} if isinstance(listed, list) else set()
            except (OSError, ValueError):
                _shared = set()
        if new - _shared:
            _shared |= new
            try:
                from monorobot.fileio import write_private_atomic
                from monorobot.paths import ensure_private_dir, monorobot_home

                ensure_private_dir(monorobot_home())
                body = {"schema": _SERIALS_SCHEMA, "shared": sorted(_shared)}
                write_private_atomic(_serials_path(), json.dumps(body, indent=2) + "\n")
            except OSError as exc:
                log.warning("could not keep the camera serials seen twice: %s", exc)
        return set(_shared)


def _ids(nodes: list[_Node]) -> dict[int, str | None]:
    """Each USB node's unique id, by slot: from its serial when the serial names one camera, else from its port.

    A serial that two cameras send, now or once, gets the port added. An id that still repeats is None.
    """
    def key(found: _Node) -> str:
        return f"{found.vid}:{found.pid}:{found.serial}"

    def node(found: _Node) -> str:
        return f"-if{found.number}" + (f"-index{found.index}" if found.index else "")

    def by_serial(found: _Node) -> str:
        return f"usb-{found.vid}_{found.pid}_{found.serial}{node(found)}"

    def by_port(found: _Node, serial: bool) -> str:
        port = found.device.name if found.device is not None else ""
        return f"usb-{found.vid}_{found.pid}{f'_{found.serial}' if serial else ''}-{port}{node(found)}"

    usb = [found for found in nodes if found.device is not None]
    real = [found for found in usb if trusted_serial(found.serial)]
    counts = Counter(by_serial(found) for found in real)
    shared = _shared_serials({key(found) for found in real if counts[by_serial(found)] > 1})
    ids = {
        found.slot: (by_port(found, serial=False) if not trusted_serial(found.serial)
                     else by_port(found, serial=True) if key(found) in shared else by_serial(found))
        for found in usb
    }
    repeats = Counter(ids.values())
    return {slot: unique_id if repeats[unique_id] == 1 else None for slot, unique_id in ids.items()}


def read_v4l(root: Path | None = None) -> list[CameraName]:
    """The cameras Linux describes under ``root`` (``/sys``), by slot. Opens nothing."""
    folder = (SYSFS if root is None else root) / "class" / "video4linux"
    try:
        paths = sorted(folder.glob("video*"), key=_number)
    except OSError:
        return []
    nodes = _views([found for path in paths if (found := _v4l_node(path)) is not None])
    ids = _ids(nodes)
    return [_camera_name(found, ids.get(found.slot)) for found in nodes]


def opencv_order(names: Iterable[CameraName]) -> list[CameraName]:
    """The cameras in the order OpenCV numbers its slots on macOS: by unique id (``avfoundation.opencv_sort_key``)."""
    return sorted(names, key=lambda name: avfoundation.opencv_sort_key(name.unique_id))


def synthetic_names(count: int) -> list[CameraName]:
    return [
        CameraName(
            name=synthetic.camera_name(index), model_id=synthetic.MODEL_ID, unique_id=synthetic.unique_id(index),
            vid=None, pid=None, kind="usb", slot=index,
        )
        for index in range(count)
    ]


def _run_system_profiler() -> str | None:
    path = SYSTEM_PROFILER if os.path.exists(SYSTEM_PROFILER) else shutil.which("system_profiler")
    if path is None:
        return None
    try:
        out = proc.run([path, "SPCameraDataType", "-json"], env=proc.child_env(), timeout=TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("could not ask system_profiler for the cameras: %s", exc)
        return None
    if out.returncode != 0:
        log.warning("system_profiler could not list the cameras (exit code %d)", out.returncode)
        return None
    return out.stdout


# Tests replace this to stand in for AVFoundation.
_list_capture_devices: Callable[[], list[avfoundation.CaptureDevice]] = avfoundation.capture_devices


def _read_names() -> list[CameraName]:
    try:
        devices = _list_capture_devices()
    except Exception as exc:  # noqa: BLE001 — any failure falls back to system_profiler
        log.warning("could not ask AVFoundation for the cameras, asking system_profiler: %s", exc)
    else:
        return opencv_order(from_device(device) for device in devices)
    text = _run_system_profiler()
    if text is None:
        return []
    try:
        return opencv_order(parse_system_profiler(json.loads(text)))
    except ValueError as exc:
        log.warning("system_profiler's camera list is not JSON: %s", exc)
        return []


def fresh_names() -> list[CameraName] | None:
    """The cameras a new process sees now, in OpenCV's order (macOS), from ``system_profiler``.

    A long-running program can keep an empty view of macOS's camera service after the service recovers,
    while a new process sees the cameras again. None off macOS, under the test switches, and when
    ``system_profiler`` cannot answer.
    """
    if sys.platform != "darwin" or synthetic.only_synthetic():
        return None
    text = _run_system_profiler()
    if text is None:
        return None
    try:
        return opencv_order(parse_system_profiler(json.loads(text)))
    except ValueError as exc:
        log.warning("system_profiler's camera list is not JSON: %s", exc)
        return None


_cache: tuple[float, list[CameraName]] | None = None
_lock = threading.Lock()


def clear_cache() -> None:
    """Forget the names read so far; the next ``list_names()`` asks the system again. For tests."""
    global _cache
    with _lock:
        _cache = None


def list_names(*, fresh: bool = False, clock: Callable[[], float] = time.monotonic) -> list[CameraName]:
    """The cameras this computer knows, in OpenCV's order, read at most once a minute unless ``fresh``.

    Empty on systems other than macOS and Linux, and on macOS when both AVFoundation and
    ``system_profiler`` fail.
    """
    global _cache
    if synthetic.only_synthetic():
        return synthetic_names(synthetic.count())
    if sys.platform not in ("darwin", "linux"):
        return []
    with _lock:
        now = clock()
        if not fresh and _cache is not None and now - _cache[0] < CACHE_S:
            return list(_cache[1])
        names = _read_names() if sys.platform == "darwin" else read_v4l()
        _cache = (now, names)
        return list(names)


__all__ = [
    "CACHE_S",
    "KINDS",
    "REALSENSE_VENDOR",
    "SYSFS",
    "SYSTEM_PROFILER",
    "TIMEOUT_S",
    "CameraName",
    "camera_kind",
    "clear_cache",
    "display_name",
    "fresh_names",
    "from_device",
    "list_names",
    "named_view",
    "opencv_order",
    "parse_system_profiler",
    "SERIALS_FILE",
    "VIEWS",
    "forget_serials_in_memory",
    "read_v4l",
    "synthetic_names",
    "trusted_serial",
    "usb_ids",
    "usb_streams",
    "view_of",
    "whole_name",
    "with_view",
]
