"""Find the cameras, microphones and speakers on this computer, for ``monorobot device scan``.

Each camera slot is opened with OpenCV and asked for a frame. Audio devices come from PortAudio, which
on Linux opens each ALSA device for a moment while it lists them and leaves out a busy one.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import logging
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from monorobot.devices import camera_names, sound_server
from monorobot.devices.base import _module_available
from monorobot.devices.camera import synthetic
from monorobot.devices.camera.usb import _discovery_backend, discovery_slots
from monorobot.devices.microphone.usb import _discovery_rate as _microphone_rate
from monorobot.devices.speaker.usb import _discovery_rate as _speaker_rate
from monorobot.opencv import load_cv2

logger = logging.getLogger(__name__)

# Linux describes /dev/video<N> here, and OpenCV's slot N is that node.
_V4L_SYSFS = Path("/sys/class/video4linux")

# A camera that just opened can send black or dark frames while its exposure settles, about a second.
_WARMUP_READS = 30

# A frame bright enough to judge can still be washed out or dim, so a saved picture waits this long.
_SNAPSHOT_SETTLE_S = 1.0
_SNAPSHOT_MAX_READS = 150

# Tests replace these.
_now: Callable[[], float] = time.monotonic
_sleep: Callable[[float], None] = time.sleep

# OpenCV's AVFoundation read() gives up on a frame after a second, and a depth camera such as the D435i
# can take longer to send its first one.
_FIRST_FRAME_READS = 4
_FIRST_FRAME_WAIT_S = 4.0

# A camera can refuse to open for a moment, for instance right after another program let go of it.
_REOPEN_PAUSE_S = 0.5

_SCAN_BUDGET_S = 20.0

# A gray picture's channels can differ by a level or two after compression.
_GRAY_TOLERANCE = 2
_DARK_LEVEL = 24

class ScanUnavailable(Exception):
    """A scan can't run: its optional package is missing, fails to load, or can't list devices.

    ``extra`` names the ``monorobot[...]`` extra that fixes it, or is ``None`` when installing won't help.
    """

    def __init__(self, reason: str, extra: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.extra = extra

@dataclass(frozen=True)
class CameraSlot:
    """A camera slot that opened, with the mode it reports and what its picture looks like."""

    index: int
    width: int
    height: int
    fps: float
    # "color", "gray", "dark", "blank" (every pixel the same), or "" when no frame came.
    picture: str
    # Only on Linux, where the system names the slot reliably.
    name: str = ""
    snapshot: Path | None = None

@dataclass(frozen=True)
class SlotProbe:
    """How one camera slot's probe went, for the log.

    ``found`` is whether the scan reports the slot; ``reason`` says why not, or why it sent no frame.
    ``frame_size`` is the first frame's ``(width, height)``. ``pixel_format`` is V4L2's fourcc on Linux.
    """

    index: int
    found: bool
    reason: str = ""
    backend: str = ""
    frame_size: tuple[int, int] | None = None
    seconds: float = 0.0
    attempts: int = 1
    pixel_format: str = ""


@dataclass(frozen=True)
class AudioDevice:
    """A microphone or speaker as PortAudio lists it, or as the sound server does (Linux)."""

    index: int
    name: str
    channels: int
    # 0 when the device reports none.
    sample_rate: int
    is_default: bool
    # The sound server's source or sink name; "" for a PortAudio device.
    server_name: str = ""
    note: str = ""

MAY_BE_BUSY = "may be busy while a sound server holds its card"
# A raw ALSA device, as PortAudio names it: "<card>: <pcm> (hw:<card>,<device>)".
_ALSA_HW_RE = re.compile(r"\(hw:\d+,\d+\)$")

def picture_kind(frame: Any) -> str:
    """``"color"`` or ``"gray"`` for an OpenCV frame.

    ``"blank"`` when every pixel is the same, ``"dark"`` when it is too dark to tell.
    """
    img = np.asarray(frame)
    if img.size == 0 or img.max() == img.min():
        return "blank"
    # A sparse sample of pixels is enough, and keeps a full HD frame cheap.
    if np.percentile(img[::4, ::4], 99) < _DARK_LEVEL:
        return "dark"
    if img.ndim == 2 or img.shape[2] < 3:
        return "gray"
    channels = img[:, :, :3].astype(np.int16)
    spread = channels.max(axis=2) - channels.min(axis=2)
    return "gray" if int(spread.max()) <= _GRAY_TOLERANCE else "color"

def camera_name(index: int) -> str:
    """The name of ``/dev/video<index>`` on Linux, or ``""`` elsewhere: macOS does not map slots to names."""
    if not sys.platform.startswith("linux"):
        return ""
    for listed in camera_names.read_v4l(_V4L_SYSFS.parent.parent):
        if listed.slot == index:
            return listed.name
    try:
        text = (_V4L_SYSFS / f"video{index}" / "name").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return camera_names.display_name(camera_names.whole_name(text))

def scan_cameras(
    snapshot_dir: Path | None = None,
    *,
    log: Callable[[str], None] | None = None,
    listed: int | None = None,
    on_probe: Callable[[SlotProbe], None] | None = None,
) -> list[CameraSlot]:
    """Open each slot ``USBCamera.discover()`` probes and describe the ones that open.

    With ``snapshot_dir`` (an existing folder), saves one frame per camera there as ``camera-<slot>.png``.
    ``listed`` is how many cameras the system lists: slots below it that do not open are tried once more.
    ``on_probe`` hears how each slot's probe went. Every camera is released before this returns.
    Raises ``ScanUnavailable`` when OpenCV is not installed or fails to load.
    """
    if synthetic.only_synthetic():
        if log is not None:
            log(f"Using {synthetic.count()} test cameras. No real camera is opened")
        return _synthetic_slots(snapshot_dir, on_probe)
    cv2 = _import("cv2", "OpenCV", "camera")
    if log is not None:
        log("Looking for cameras. Each one opens briefly, so its light may turn on")
    backend = _discovery_backend(cv2)
    found = []
    started = _now()
    for index in discovery_slots(_V4L_SYSFS):
        in_budget = _now() - started < _SCAN_BUDGET_S
        tries = 2 if in_budget and listed is not None and index < listed else 1
        slot, probe = _probe_slot(cv2, index, backend, snapshot_dir, tries=tries,
                                  first_frame_s=_FIRST_FRAME_WAIT_S if in_budget else 0.0)
        if on_probe is not None:
            on_probe(probe)
        if slot is not None:
            found.append(slot)
    return found

def scan_audio() -> tuple[list[AudioDevice], list[AudioDevice]]:
    """Return ``(microphones, speakers)``. A device with input and output channels is in both lists.

    Raises ``ScanUnavailable`` when sounddevice is not installed, cannot load PortAudio, or cannot list devices.
    """
    sd = _import("sounddevice", "sounddevice", "audio")
    try:
        devices = list(sd.query_devices())
        default_input, default_output = _default_devices(sd)
    except Exception as exc:  # noqa: BLE001
        raise ScanUnavailable(f"could not list audio devices ({exc})") from exc
    if sys.platform.startswith("linux"):
        return _linux_audio(devices)
    microphones = [
        _audio_device(index, dev, "max_input_channels", default_input, _microphone_rate)
        for index, dev in enumerate(devices) if int(dev.get("max_input_channels", 0)) > 0
    ]
    speakers = [
        _audio_device(index, dev, "max_output_channels", default_output, _speaker_rate)
        for index, dev in enumerate(devices) if int(dev.get("max_output_channels", 0)) > 0
    ]
    return microphones, speakers

def _linux_audio(devices: list[Any]) -> tuple[list[AudioDevice], list[AudioDevice]]:
    """``scan_audio`` on Linux: the sound server's devices where it answers, else each card's raw ALSA devices."""
    pulse = sound_server.portaudio_index(devices)
    server = sound_server.read_server() if pulse is not None else None
    if pulse is not None and server is not None:
        sources, sinks = server
        return (
            [_server_device(pulse, source, _microphone_rate) for source in sources],
            [_server_device(pulse, sink, _speaker_rate) for sink in sinks],
        )
    raw = [(index, dev) for index, dev in enumerate(devices) if _ALSA_HW_RE.search(str(dev.get("name", "")))]
    return (
        [dataclasses.replace(_audio_device(index, dev, "max_input_channels", -1, _microphone_rate), note=MAY_BE_BUSY)
         for index, dev in raw if int(dev.get("max_input_channels", 0)) > 0],
        [dataclasses.replace(_audio_device(index, dev, "max_output_channels", -1, _speaker_rate), note=MAY_BE_BUSY)
         for index, dev in raw if int(dev.get("max_output_channels", 0)) > 0],
    )


def _server_device(pulse: int, found: sound_server.ServerDevice, snap_rate: Callable[[int], int]) -> AudioDevice:
    return AudioDevice(
        index=pulse, name=found.description, channels=found.channels,
        sample_rate=snap_rate(found.sample_rate) if found.sample_rate > 0 else 0,
        is_default=found.is_default, server_name=found.name,
    )


def _import(module: str, label: str, extra: str) -> Any:
    if not _module_available(module):
        raise ScanUnavailable(f"{label} is not installed", extra)
    try:
        return load_cv2() if module == "cv2" else importlib.import_module(module)
    # A broken install, or a missing system library such as PortAudio, which pip can't fix.
    except Exception as exc:  # noqa: BLE001
        raise ScanUnavailable(f"{label} failed to load ({exc})") from exc

def _probe_slot(
    cv2: Any, index: int, backend: int | None, snapshot_dir: Path | None, *, tries: int, first_frame_s: float,
) -> tuple[CameraSlot | None, SlotProbe]:
    started = _now()
    attempt = 0
    while True:
        attempt += 1
        native: list[str] = []
        with _native_stderr_captured(native):
            slot, probe, opened = _probe_camera(cv2, index, backend, snapshot_dir, first_frame_s=first_frame_s)
        if opened or attempt >= tries:
            break
        _sleep(_REOPEN_PAUSE_S)
    said = _opencv_says(native)
    reason = f"{probe.reason} ({said})" if probe.reason and said else probe.reason
    return slot, dataclasses.replace(probe, reason=reason, seconds=round(_now() - started, 2), attempts=attempt)


def _probe_camera(
    cv2: Any, index: int, backend: int | None, snapshot_dir: Path | None, *, first_frame_s: float = 0.0,
) -> tuple[CameraSlot | None, SlotProbe, bool]:
    started = _now()
    try:
        cap = cv2.VideoCapture(index) if backend is None else cv2.VideoCapture(index, backend)
    except Exception as exc:  # noqa: BLE001
        logger.debug("camera slot %d failed to open", index, exc_info=True)
        return None, SlotProbe(index=index, found=False, reason=f"error: {exc}"), False
    opened_with = pixel_format = ""
    try:
        if not cap.isOpened():
            return None, SlotProbe(index=index, found=False, reason="did not open"), False
        opened_with = _backend_name(cap)
        pixel_format = _pixel_format(cv2, cap)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        settle_s = _SNAPSHOT_SETTLE_S if snapshot_dir is not None else 0.0
        frame, picture = _first_picture(cap, index, settle_s=settle_s, first_frame_s=first_frame_s)
    except Exception as exc:  # noqa: BLE001
        logger.debug("camera slot %d failed", index, exc_info=True)
        return None, SlotProbe(index=index, found=False, reason=f"error after it opened: {exc}",
                               backend=opened_with, pixel_format=pixel_format), True
    finally:
        try:
            cap.release()
        except Exception:  # noqa: BLE001
            logger.debug("camera slot %d release() raised", index, exc_info=True)

    if frame is None:
        probe = SlotProbe(index=index, found=True, reason=f"timed out: no frame in {_now() - started:.1f} s",
                          backend=opened_with, pixel_format=pixel_format)
    else:
        probe = SlotProbe(index=index, found=True, backend=opened_with, pixel_format=pixel_format,
                          frame_size=(int(frame.shape[1]), int(frame.shape[0])))
        if not (width and height):
            height, width = frame.shape[:2]
    snapshot = None
    if frame is not None and snapshot_dir is not None:
        snapshot = _save_snapshot(cv2, frame, snapshot_dir / f"camera-{index}.png")
    return CameraSlot(
        index=index, width=width, height=height, fps=fps, picture=picture,
        name=camera_name(index), snapshot=snapshot,
    ), probe, True

def _pixel_format(cv2: Any, cap: Any) -> str:
    if not sys.platform.startswith("linux"):
        return ""
    try:
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
    except Exception:  # noqa: BLE001
        return ""
    text = code.to_bytes(4, "little").decode("latin-1") if 0 < code < 2**32 else ""
    return text.strip() if text.isprintable() else ""

def _backend_name(cap: Any) -> str:
    try:
        return str(cap.getBackendName())
    except Exception:  # noqa: BLE001
        return ""

def _first_picture(
    cap: Any, index: int, *, settle_s: float = 0.0, first_frame_s: float = 0.0,
) -> tuple[np.ndarray | None, str]:
    """Read frames until one is bright enough to judge and ``settle_s`` has passed; the last frame and its kind."""
    frame, picture = None, ""
    started = _now()
    reads = 0
    empty_reads = 0
    while True:
        settled = _now() - started >= settle_s
        if reads >= (_WARMUP_READS if settled else _SNAPSHOT_MAX_READS):
            break
        reads += 1
        try:
            ok, img = cap.read()
        except Exception:  # noqa: BLE001
            logger.debug("camera slot %d read() raised", index, exc_info=True)
            break
        if not ok or img is None:
            empty_reads += 1
            waiting = frame is None and empty_reads < _FIRST_FRAME_READS and _now() - started < first_frame_s
            if waiting:
                # Waiting for a first frame takes nothing from the warm-up reads.
                reads -= 1
                continue
            break
        frame, picture = img, picture_kind(img)
        if picture not in ("blank", "dark") and _now() - started >= settle_s:
            break
    return frame, picture

def _synthetic_slots(
    snapshot_dir: Path | None, on_probe: Callable[[SlotProbe], None] | None = None,
) -> list[CameraSlot]:
    width, height = synthetic.DEFAULT_RESOLUTION
    found = []
    for index in range(synthetic.count()):
        frame = synthetic.render(1, (width, height), index)
        snapshot = None
        if snapshot_dir is not None and _module_available("cv2"):
            bgr = np.ascontiguousarray(frame[:, :, ::-1])   # OpenCV writes BGR
            snapshot = _save_snapshot(load_cv2(), bgr, snapshot_dir / f"camera-{index}.png")
        found.append(CameraSlot(
            index=index, width=width, height=height, fps=synthetic.DEFAULT_FPS, picture=picture_kind(frame),
            name=synthetic.camera_name(index), snapshot=snapshot,
        ))
        if on_probe is not None:
            on_probe(SlotProbe(index=index, found=True, backend="synthetic", frame_size=(width, height)))
    return found

def _save_snapshot(cv2: Any, frame: np.ndarray, path: Path) -> Path | None:
    try:
        return path if cv2.imwrite(str(path), frame) else None
    except Exception:  # noqa: BLE001
        logger.debug("could not save %s", path, exc_info=True)
        return None

@contextlib.contextmanager
def _native_stderr_captured(lines: list[str]) -> Iterator[None]:
    """Capture what OpenCV's native code writes straight to stderr into ``lines``, off the terminal.

    An empty slot makes it print lines like "out device of bound", which mean nothing to the user.
    """
    try:
        sys.stderr.flush()
        saved = os.dup(2)
    except (OSError, ValueError):
        saved = None
    try:
        sink = tempfile.TemporaryFile()
    except OSError:
        sink = None
    if saved is None or sink is None:
        if saved is not None:
            os.close(saved)
        if sink is not None:
            sink.close()
        yield
        return
    with sink:
        try:
            os.dup2(sink.fileno(), 2)
            yield
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            sink.seek(0)
            lines.extend(sink.read(_NATIVE_MAX_BYTES).decode("utf-8", "replace").splitlines())


_NATIVE_MAX_BYTES = 4096


def _opencv_says(lines: list[str]) -> str:
    said = [line[line.index("OpenCV:"):].strip() for line in lines if "OpenCV:" in line]
    return "; ".join(said)[:300]

def _default_devices(sd: Any) -> tuple[int, int]:
    pair = sd.default.device
    return _as_index(pair[0]), _as_index(pair[1])

def _as_index(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1

def _audio_device(
    index: int, dev: Any, channels_key: str, default_index: int, snap_rate: Callable[[int], int],
) -> AudioDevice:
    rate = round(float(dev.get("default_samplerate") or 0))
    return AudioDevice(
        index=index,
        name=str(dev.get("name", "")),
        channels=int(dev.get(channels_key, 0)),
        sample_rate=snap_rate(rate) if rate > 0 else 0,
        is_default=index == default_index,
    )
