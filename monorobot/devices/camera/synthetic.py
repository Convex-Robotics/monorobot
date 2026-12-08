"""The synthetic camera: a moving test pattern with its frame number, so tests run with no camera.

``MONOROBOT_FAKE_CAMERAS=<n>`` gives ``n`` of them, at slots 0 to ``n - 1``. Under
``MONOROBOT_SIM_ONLY=1`` only synthetic cameras exist: a real camera is never listed or opened.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from monorobot import switches
from monorobot.devices.camera.base import Camera

logger = logging.getLogger(__name__)

MODEL_ID = "Test pattern"
DEFAULT_RESOLUTION = (640, 480)
DEFAULT_FPS = 30.0
BAR_WIDTH = 40
BAR_STEP = 8
DIGIT_SCALE = 8

_DIGITS = {
    "0": ("###", "#.#", "#.#", "#.#", "###"),
    "1": (".#.", "##.", ".#.", ".#.", "###"),
    "2": ("###", "..#", "###", "#..", "###"),
    "3": ("###", "..#", "###", "..#", "###"),
    "4": ("#.#", "#.#", "###", "..#", "..#"),
    "5": ("###", "#..", "###", "..#", "###"),
    "6": ("###", "#..", "###", "#.#", "###"),
    "7": ("###", "..#", "..#", "..#", "..#"),
    "8": ("###", "#.#", "###", "#.#", "###"),
    "9": ("###", "#.#", "###", "..#", "###"),
}
_GLYPHS = {d: np.array([[c == "#" for c in row] for row in rows], dtype=bool) for d, rows in _DIGITS.items()}


def count() -> int:
    """How many synthetic cameras there are (``MONOROBOT_FAKE_CAMERAS``, 0 to 8)."""
    return switches.fake_cameras()


def only_synthetic() -> bool:
    """True when no real camera may be listed or opened: under sim only, or with any synthetic camera."""
    return switches.sim_only() or switches.fake_cameras() > 0


def covers(device_index: int) -> bool:
    return 0 <= device_index < switches.fake_cameras()


def camera_name(device_index: int) -> str:
    return f"Test camera {device_index + 1}"


def unique_id(device_index: int) -> str:
    return f"test-camera-{device_index + 1}"


def _background(width: int, height: int, device_index: int) -> np.ndarray:
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    shift = (device_index * 0.37) % 1.0
    channels = [
        0.5 + 0.5 * np.sin(2 * np.pi * (x + shift)) * np.ones_like(y),
        0.5 + 0.5 * np.sin(2 * np.pi * (y + shift + 1 / 3)) * np.ones_like(x),
        0.5 + 0.5 * np.sin(2 * np.pi * (x + y + shift + 2 / 3)),
    ]
    rgb = np.stack(channels, axis=2)
    return (40 + 180 * rgb).astype(np.uint8)


def render(frame_number: int, resolution: tuple[int, int] = DEFAULT_RESOLUTION, device_index: int = 0,
           *, background: np.ndarray | None = None) -> np.ndarray:
    """Frame ``frame_number`` of slot ``device_index``: RGB ``uint8`` of shape ``(height, width, 3)``."""
    width, height = resolution
    frame = (background if background is not None else _background(width, height, device_index)).copy()
    left = (frame_number * BAR_STEP) % max(width, 1)
    frame[:, left:left + BAR_WIDTH] = 255
    _draw_number(frame, frame_number)
    return frame


def _draw_number(frame: np.ndarray, number: int) -> None:
    s = DIGIT_SCALE
    text = str(max(number, 0))
    box_w, box_h = (len(text) * 4 + 1) * s, 7 * s
    frame[:box_h, :box_w] = 255
    for i, digit in enumerate(text):
        cells = np.kron(_GLYPHS[digit], np.ones((s, s), dtype=bool))
        top, left = s, s + i * 4 * s
        region = frame[top:top + cells.shape[0], left:left + cells.shape[1]]
        region[cells[:region.shape[0], :region.shape[1]]] = 0


class SyntheticCamera(Camera):
    """A camera with no hardware behind it: the test pattern of slot ``device_index``.

    ``get_frame()`` waits for the next frame at ``fps``; with 0 or less it does not wait.
    """

    def __init__(
        self,
        *,
        device_index: int = 0,
        name: str | None = None,
        resolution: tuple[int, int] = DEFAULT_RESOLUTION,
        fps: float = DEFAULT_FPS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(
            name=name if name is not None else f"test_camera_{device_index}",
            resolution=(int(resolution[0]), int(resolution[1])),
            fps=fps,
        )
        self.device_index = device_index
        self.frames_sent = 0
        self._clock = clock
        self._sleep = sleep
        self._connected = False
        self._next_at = 0.0
        self._background: np.ndarray | None = None

    def connect(self) -> bool:
        width, height = self.resolution
        if width <= 0 or height <= 0:
            logger.error("SyntheticCamera %r: resolution must be positive, got %dx%d", self.name, width, height)
            return False
        self._background = _background(width, height, self.device_index)
        self.frames_sent = 0
        self._next_at = self._clock()
        self._connected = True
        logger.info("SyntheticCamera %r connected as test camera %d at %dx%d @ %.1f fps",
                    self.name, self.device_index + 1, width, height, self.fps)
        return True

    def disconnect(self) -> None:
        self._connected = False
        self._background = None

    def is_connected(self) -> bool:
        return self._connected

    def get_frame(self) -> np.ndarray:
        self._require_connected()
        if self.fps > 0:
            now = self._clock()
            if self._next_at > now:
                self._sleep(self._next_at - now)
                now = self._next_at
            self._next_at = max(self._next_at, now) + 1.0 / self.fps
        self.frames_sent += 1
        return render(self.frames_sent, self.resolution, self.device_index, background=self._background)

    @classmethod
    def discover(cls) -> list[SyntheticCamera]:
        return [cls(device_index=i) for i in range(count())]

    def get_metadata(self) -> dict[str, Any]:
        return {**super().get_metadata(), "device_index": self.device_index, "synthetic": True}


__all__ = [
    "DEFAULT_FPS",
    "DEFAULT_RESOLUTION",
    "MODEL_ID",
    "SyntheticCamera",
    "camera_name",
    "count",
    "covers",
    "only_synthetic",
    "render",
    "unique_id",
]
