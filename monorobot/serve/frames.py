"""One picture source per camera, shared by everyone who wants its pictures.

Serve opens a camera itself only while no run uses it. During a run the hub reads the app's shared-memory ring.
A hub's thread alone touches the camera and the ring: everyone else changes the hub's mode under its lock.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol

import numpy as np

from monorobot.hal.shm_transport import SharedFrameBuffer, SharedFrameBufferSpec
from monorobot.opencv import load_cv2
from monorobot.serve.deps import ServeDeps

log = logging.getLogger("monorobot.serve")

FRAME_INTERVAL_S = 0.1
MAX_WIDTH = 640
JPEG_QUALITY = 70
# A frame this early still counts as on time, so a 30 fps camera gives exactly 10 pictures a second.
SLACK_S = 0.002
OPEN_WAIT_S = 5.0
RELEASE_TIMEOUT_S = 3.0
REOPEN_S = 3.0
RETRY_EVERY_S = 0.25
HELD_WAIT_S = 0.2
RING_POLL_S = 0.02
CLOSE_JOIN_S = 2.0
RING_DTYPES = ("uint8", "uint16")
RING_MAX_SIDE = 8192
RING_MAX_SLOTS = 64

Mode = Literal["idle", "held", "ring"]
Status = Literal["starting", "camera", "held", "ring", "failed", "stopped"]
IDLE: Final = "idle"
HELD: Final = "held"
RING: Final = "ring"


class OpenedCamera(Protocol):
    def get_frame(self) -> Any: ...

    def disconnect(self) -> Any: ...


class NoCamera(Exception):
    """The camera didn't open, stopped giving pictures, or serve is stopping."""


@dataclass(frozen=True)
class Frame:
    seq: int
    jpeg: bytes
    width: int
    height: int
    ts_ms: int
    source: str


class Throttle:
    """At most one picture every ``interval`` s, on a steady beat: an on-time frame keeps the beat, so small jitter
    never skips a picture."""

    def __init__(self, interval: float = FRAME_INTERVAL_S) -> None:
        self.interval = interval
        self._next: float | None = None

    def due(self, now: float) -> bool:
        if self._next is not None and now + SLACK_S < self._next:
            return False
        if self._next is None or now - self._next >= self.interval:
            self._next = now + self.interval
        else:
            self._next += self.interval
        return True

    def wait_s(self, now: float) -> float:
        return 0.0 if self._next is None else max(0.0, self._next - SLACK_S - now)

    def reset(self) -> None:
        self._next = None


def scaled_size(width: int, height: int, max_width: int = MAX_WIDTH) -> tuple[int, int]:
    if width <= max_width:
        return width, height
    return max_width, max(1, round(height * max_width / width))


def encode_jpeg(
    frame: np.ndarray[Any, Any], *, max_width: int = MAX_WIDTH, quality: int = JPEG_QUALITY,
) -> tuple[bytes, int, int]:
    """An RGB or gray frame as ``(jpeg, width, height)``. Device frames are RGB and OpenCV writes BGR. A frame that
    isn't 8 bits (a depth picture) is stretched to 0 to 255 first."""
    cv2 = load_cv2()

    picture = np.asarray(frame)
    if picture.ndim == 3 and picture.shape[2] == 1:
        picture = picture[:, :, 0]
    if picture.ndim not in (2, 3) or (picture.ndim == 3 and picture.shape[2] not in (3, 4)):
        raise ValueError(f"a camera frame of shape {picture.shape} is not a picture")
    if picture.dtype != np.uint8:
        low, high = float(picture.min()), float(picture.max())
        scale = 255.0 / (high - low) if high > low else 0.0
        picture = ((picture.astype(np.float32) - low) * scale).astype(np.uint8)
    if picture.ndim == 3:
        code = cv2.COLOR_RGB2BGR if picture.shape[2] == 3 else cv2.COLOR_RGBA2BGR
        picture = cv2.cvtColor(picture, code)
    height, width = picture.shape[:2]
    new_width, new_height = scaled_size(width, height, max_width)
    if (new_width, new_height) != (width, height):
        picture = cv2.resize(picture, (new_width, new_height), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("OpenCV could not encode the frame as JPEG")
    return data.tobytes(), new_width, new_height


def ring_spec(value: Any) -> SharedFrameBufferSpec | None:
    """A run report's ``devices.<name>.shm`` as a ring to attach to, or None when it isn't one."""
    if not isinstance(value, Mapping):
        return None
    name, shape, dtype, slots = (value.get(k) for k in ("shm_name", "slot_shape", "slot_dtype", "num_slots"))
    if not isinstance(name, str) or not 0 < len(name) <= 200:
        return None
    if not isinstance(shape, (list, tuple)) or len(shape) not in (2, 3) or not all(
        isinstance(side, int) and not isinstance(side, bool) and 0 < side <= RING_MAX_SIDE for side in shape
    ):
        return None
    if dtype not in RING_DTYPES:
        return None
    if isinstance(slots, bool) or not isinstance(slots, int) or not 0 < slots <= RING_MAX_SLOTS:
        return None
    return SharedFrameBufferSpec(shm_name=name, slot_shape=tuple(shape), slot_dtype=dtype, num_slots=slots)


def _attach_ring(spec: SharedFrameBufferSpec) -> SharedFrameBuffer:
    return SharedFrameBuffer.attach(spec)


class Subscription:
    """One subscriber of a hub. Close it when done: serve keeps the camera open while a hub has a subscriber."""

    def __init__(self, hub: FrameHub) -> None:
        self._hub = hub
        self.seen = 0
        self.ended = False
        self.reason = ""

    @property
    def index(self) -> int:
        return self._hub.index

    def next(self, timeout: float) -> Frame | None:
        return self._hub._next_for(self, timeout)

    def close(self) -> None:
        self._hub._unsubscribe(self)

    def __enter__(self) -> Subscription:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class FrameHub:
    """The pictures of camera slot ``index``. ``open_camera(index)`` returns a connected camera or None."""

    def __init__(
        self,
        index: int,
        *,
        open_camera: Callable[[int], OpenedCamera | None],
        attach_ring: Callable[[SharedFrameBufferSpec], Any] = _attach_ring,
        encode: Callable[[Any], tuple[bytes, int, int]] = encode_jpeg,
        clock: Callable[[], float] = time.monotonic,
        clock_ms: Callable[[], int] | None = None,
        interval_s: float = FRAME_INTERVAL_S,
        closing: threading.Event | None = None,
    ) -> None:
        self.index = index
        self._open_camera = open_camera
        self._attach_ring = attach_ring
        self._encode = encode
        self._clock = clock
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._throttle = Throttle(interval_s)
        self._closing = closing
        self._cond = threading.Condition()
        self._wake = threading.Event()
        self._subs: list[Subscription] = []
        self._holders: dict[str, SharedFrameBufferSpec | None] = {}
        self._latest: Frame | None = None
        self._seq = 0
        self._worker: threading.Thread | None = None
        self._holding_camera = False      # a thread has the camera open, or is opening or closing it
        self._status: Status = "stopped"
        self._closed = False

    @property
    def mode(self) -> Mode:
        with self._cond:
            return self._mode_locked()[0]

    @property
    def status(self) -> Status:
        with self._cond:
            return self._status

    @property
    def camera_open(self) -> bool:
        with self._cond:
            return self._holding_camera

    @property
    def subscribers(self) -> int:
        with self._cond:
            return len(self._subs)

    @property
    def pictures(self) -> int:
        with self._cond:
            return self._seq

    def _mode_locked(self) -> tuple[Mode, str | None, SharedFrameBufferSpec | None]:
        with_ring = [(run_id, spec) for run_id, spec in self._holders.items() if spec is not None]
        if with_ring:
            run_id, spec = with_ring[-1]
            return RING, run_id, spec
        if self._holders:
            return HELD, next(reversed(self._holders)), None
        return IDLE, None, None

    def _stopping(self) -> bool:
        return self._closed or (self._closing is not None and self._closing.is_set())

    def subscribe(self, *, wait_s: float = OPEN_WAIT_S) -> Subscription:
        sub = Subscription(self)
        deadline = time.monotonic() + wait_s
        with self._cond:
            if self._stopping():
                raise NoCamera("serve is stopping")
            self._subs.append(sub)
            if self._worker is None:
                self._start_worker_locked()
            while not sub.ended and self._status == "starting":
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            if sub.ended:
                if sub in self._subs:
                    self._subs.remove(sub)
                raise NoCamera(sub.reason or f"camera {self.index} didn't open")
        return sub

    def _next_for(self, sub: Subscription, timeout: float) -> Frame | None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                if sub.ended:
                    return None
                latest = self._latest
                if latest is not None and latest.seq > sub.seen:
                    sub.seen = latest.seq
                    return latest
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)

    def _unsubscribe(self, sub: Subscription) -> None:
        with self._cond:
            if sub in self._subs:
                self._subs.remove(sub)
            if not sub.ended:
                sub.ended, sub.reason = True, "closed"
            if not self._subs:
                self._wake.set()
            self._cond.notify_all()

    def _end_subscribers_locked(self, reason: str) -> None:
        for sub in self._subs:
            sub.ended, sub.reason = True, reason
        self._subs.clear()
        self._latest = None
        self._cond.notify_all()

    def release(self, run_id: str, *, timeout: float = RELEASE_TIMEOUT_S) -> bool:
        """A run is about to open this camera: serve closes its own. True once it is closed, False on a timeout.

        Until ``end_run(run_id)``, serve never opens the camera.
        """
        deadline = time.monotonic() + timeout
        with self._cond:
            self._holders.setdefault(run_id, None)
            self._latest = None           # nothing taken before the run is handed out as new
            self._wake.set()
            self._cond.notify_all()
            while self._holding_camera:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            released = not self._holding_camera
        if not released:
            log.warning("camera %d: still open %g s after a run asked for it", self.index, timeout)
        return released

    def use_ring(self, run_id: str, spec: SharedFrameBufferSpec | None) -> None:
        with self._cond:
            self._holders[run_id] = spec
            self._wake.set()
            self._cond.notify_all()

    def end_run(self, run_id: str) -> None:
        with self._cond:
            if run_id not in self._holders:
                return
            del self._holders[run_id]
            if not self._holders:
                self._latest = None
            self._wake.set()
            self._cond.notify_all()

    def close(self, *, timeout: float = CLOSE_JOIN_S) -> None:
        with self._cond:
            self._closed = True
            self._end_subscribers_locked("serve is stopping")
            worker, self._worker = self._worker, None
            self._wake.set()
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout)

    def _start_worker_locked(self) -> None:
        self._status = "starting"
        worker = threading.Thread(target=self._work, daemon=True, name=f"serve-camera-{self.index}")
        self._worker = worker
        worker.start()

    def _work(self) -> None:
        me = threading.current_thread()
        camera: Any = None
        ring: Any = None
        ring_run: str | None = None
        ring_seq = 0
        retry_until: float | None = None
        was: str | None = None
        try:
            while True:
                with self._cond:
                    if self._worker is not me:
                        return
                    if self._stopping() or not self._subs:
                        self._worker = None
                        self._status = "stopped"
                        self._latest = None
                        return
                    mode, run_id, spec = self._mode_locked()
                    self._wake.clear()
                    if mode != IDLE:
                        if self._status != mode:
                            self._status = mode
                            self._cond.notify_all()
                    elif camera is None:
                        if self._holding_camera:      # the thread before this one is still closing it
                            self._cond.wait(HELD_WAIT_S)
                            continue
                        self._holding_camera = True
                if mode != IDLE and camera is not None:
                    self._close_camera(camera)
                    camera = None
                if was is not None and was != IDLE and mode == IDLE:
                    retry_until = time.monotonic() + REOPEN_S     # the app may still be letting go of it
                    self._throttle.reset()
                was = mode
                if ring is not None and (mode != RING or ring_run != run_id):
                    _close_ring(ring)
                    ring, ring_run, ring_seq = None, None, 0
                    self._throttle.reset()

                if mode == IDLE:
                    if camera is None:
                        camera = self._open()
                        if camera is None:
                            if retry_until is not None and time.monotonic() < retry_until:
                                self._wake.wait(RETRY_EVERY_S)
                                continue
                            self._fail(me, f"camera {self.index} didn't open")
                            return
                        retry_until = None
                        with self._cond:
                            if self._worker is me:
                                self._status = "camera"
                            self._cond.notify_all()
                    try:
                        frame = camera.get_frame()
                    except Exception as exc:  # noqa: BLE001 - unplugged, or the driver failed: open it again
                        log.warning("camera %d stopped giving pictures: %s", self.index, exc)
                        self._close_camera(camera)
                        camera = None
                        retry_until = time.monotonic() + REOPEN_S
                        continue
                    if not self._offer(me, frame, "camera"):
                        return
                elif mode == RING:
                    if ring is None:
                        ring = self._attach(spec)
                        if ring is None:
                            self._wake.wait(HELD_WAIT_S)
                            continue
                        ring_run = run_id
                    wait = self._throttle.wait_s(self._clock())
                    if wait > 0:
                        self._wake.wait(wait)
                        continue                      # look at the mode again before reading
                    try:
                        frame, seq = ring.latest_copy()
                    except Exception as exc:  # noqa: BLE001 - a ring that doesn't read as its spec says
                        log.warning("camera %d: the run's frame ring can't be read: %s", self.index, exc)
                        _close_ring(ring)
                        ring, ring_seq = None, 0
                        self._wake.wait(HELD_WAIT_S)
                        continue
                    if frame is None or seq == ring_seq:
                        self._wake.wait(RING_POLL_S)
                        continue
                    ring_seq = seq
                    if not self._offer(me, frame, "ring"):
                        return
                else:
                    self._wake.wait(HELD_WAIT_S)
        except Exception:  # noqa: BLE001 - a bug here ends the pictures, never serve
            log.exception("camera %d: the picture thread failed", self.index)
            self._fail(me, f"camera {self.index} stopped giving pictures")
        finally:
            if camera is not None:
                self._close_camera(camera)
            if ring is not None:
                _close_ring(ring)

    def _open(self) -> OpenedCamera | None:
        """``_holding_camera`` is already set. It is cleared when the camera doesn't open."""
        try:
            camera = self._open_camera(self.index)
        except Exception as exc:  # noqa: BLE001 - a camera that can't open is "no camera"
            log.warning("camera %d didn't open: %s", self.index, exc)
            camera = None
        if camera is None:
            with self._cond:
                self._holding_camera = False
                self._cond.notify_all()
        return camera

    def _close_camera(self, camera: OpenedCamera) -> None:
        try:
            camera.disconnect()
        except Exception:  # noqa: BLE001 - closing is best effort; the flag must still clear
            log.exception("camera %d: closing it failed", self.index)
        with self._cond:
            self._holding_camera = False
            self._cond.notify_all()

    def _attach(self, spec: SharedFrameBufferSpec | None) -> Any:
        if spec is None:
            return None
        try:
            return self._attach_ring(spec)
        except Exception as exc:  # noqa: BLE001 - the app's device may be gone already
            log.debug("camera %d: the run's frame ring %s can't be opened: %s", self.index, spec.shm_name, exc)
            return None

    def _offer(self, me: threading.Thread, frame: Any, source: str) -> bool:
        """False when the hub failed: the frame doesn't encode."""
        if frame is None or not self._throttle.due(self._clock()):
            return True
        try:
            jpeg, width, height = self._encode(frame)
        except Exception as exc:  # noqa: BLE001 - OpenCV missing, or frames that aren't pictures
            log.warning("camera %d: a frame can't be made a JPEG: %s", self.index, exc)
            self._fail(me, f"camera {self.index}'s frames can't be shown: {exc}")
            return False
        with self._cond:
            if self._worker is not me:
                return True
            if (source == "camera") != (self._mode_locked()[0] == IDLE):
                return True                   # taken just before a run took the camera, or just after it ended
            self._seq += 1
            self._latest = Frame(seq=self._seq, jpeg=jpeg, width=width, height=height,
                                 ts_ms=self._clock_ms(), source=source)
            self._cond.notify_all()
        return True

    def _fail(self, me: threading.Thread, reason: str) -> None:
        with self._cond:
            if self._worker is not me:
                return
            self._worker = None
            self._status = "failed"
            self._end_subscribers_locked(reason)


def _close_ring(ring: Any) -> None:
    try:
        ring.close()
    except Exception:  # noqa: BLE001
        log.debug("closing a frame ring failed", exc_info=True)


class FrameHubs:
    def __init__(
        self,
        deps: ServeDeps | None = None,
        *,
        closing: threading.Event | None = None,
        attach_ring: Callable[[SharedFrameBufferSpec], Any] = _attach_ring,
        encode: Callable[[Any], tuple[bytes, int, int]] = encode_jpeg,
        clock: Callable[[], float] = time.monotonic,
        interval_s: float = FRAME_INTERVAL_S,
    ) -> None:
        self._deps = deps or ServeDeps()
        self._closing = closing
        self._attach_ring = attach_ring
        self._encode = encode
        self._clock = clock
        self._interval_s = interval_s
        self._lock = threading.Lock()
        self._hubs: dict[int, FrameHub] = {}

    def hub(self, index: int) -> FrameHub:
        with self._lock:
            hub = self._hubs.get(index)
            if hub is None:
                hub = FrameHub(
                    index, open_camera=self._deps.camera_source, attach_ring=self._attach_ring,
                    encode=self._encode, clock=self._clock, clock_ms=self._deps.clock_ms,
                    interval_s=self._interval_s, closing=self._closing,
                )
                self._hubs[index] = hub
            return hub

    def subscribe(self, index: int, *, wait_s: float = OPEN_WAIT_S) -> Subscription:
        return self.hub(index).subscribe(wait_s=wait_s)

    def release(self, index: int, run_id: str) -> bool:
        return self.hub(index).release(run_id)

    def use_ring(self, index: int, run_id: str, spec: SharedFrameBufferSpec | None) -> None:
        self.hub(index).use_ring(run_id, spec)

    def end_run(self, index: int, run_id: str) -> None:
        with self._lock:
            hub = self._hubs.get(index)
        if hub is not None:
            hub.end_run(run_id)

    def close(self) -> None:
        with self._lock:
            hubs = list(self._hubs.values())
        for hub in hubs:
            hub.close()

    def follow(self, runs: Any) -> None:
        runs.before_spawn(self.before_spawn)
        runs.on_report(self.reported)
        runs.on_end(self.ended)

    def before_spawn(self, run: Any) -> None:
        for use in run.plan.cameras:
            if self.release(use.index, run.id):
                log.debug("run %s: camera %d is the app's now", run.id, use.index)

    def reported(self, run: Any, report: Mapping[str, Any]) -> None:
        devices = report.get("devices")
        devices = devices if isinstance(devices, Mapping) else {}
        for use in run.plan.cameras:
            entry = devices.get(use.device)
            spec = ring_spec(entry.get("shm") if isinstance(entry, Mapping) else None)
            if spec is None:
                log.info("run %s: the app's camera %s has no frame ring, so its preview waits for the run's end",
                         run.id, use.device)
            self.use_ring(use.index, run.id, spec)

    def ended(self, run: Any) -> None:
        for use in run.plan.cameras:
            self.end_run(use.index, run.id)


__all__ = [
    "FRAME_INTERVAL_S",
    "HELD",
    "IDLE",
    "JPEG_QUALITY",
    "MAX_WIDTH",
    "RING",
    "Frame",
    "FrameHub",
    "FrameHubs",
    "NoCamera",
    "Subscription",
    "Throttle",
    "encode_jpeg",
    "ring_spec",
    "scaled_size",
]
