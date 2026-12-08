"""``USBCamera``: any OS-visible webcam through OpenCV ``VideoCapture``. Needs the ``camera`` extra.

Under ``MONOROBOT_SIM_ONLY=1`` or ``MONOROBOT_FAKE_CAMERAS`` only synthetic cameras open, and OpenCV is never asked.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

from monorobot.devices.base import _module_available
from monorobot.devices.camera import synthetic
from monorobot.devices.camera.base import Camera
from monorobot.install_hints import install_hint
from monorobot.opencv import load_cv2

logger = logging.getLogger(__name__)

# Highest index discover() probes on macOS, where each failed open costs up to about 200 ms.
_DISCOVERY_MAX_INDEX = 10
# Linux lists every /dev/video<N> here. A camera takes two nodes and a D435i six, so a capture node is often above 10.
V4L_SYSFS = Path("/sys/class/video4linux")


def discovery_slots(v4l: Path | None = None) -> list[int]:
    if not sys.platform.startswith("linux"):
        return list(range(_DISCOVERY_MAX_INDEX + 1))
    try:
        names = [entry.name.removeprefix("video") for entry in (v4l or V4L_SYSFS).glob("video*")]
    except OSError:
        return []
    return sorted(int(n) for n in names if n.isdigit())

def _discovery_backend(cv2: Any) -> int | None:
    # macOS: AVFoundation avoids the sluggish default probe. Linux: V4L2, so slot N is /dev/videoN.
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_V4L2 if sys.platform.startswith("linux") else None

class USBCamera(Camera):
    """A USB webcam at OS camera index ``device_index``.

    ``api_preference`` is an OpenCV backend such as ``cv2.CAP_V4L2``; ``None`` lets OpenCV choose.
    """

    def __init__(
        self,
        *,
        device_index: int = 0,
        name: str | None = None,
        resolution: tuple[int, int] = (640, 480),
        fps: float = 30.0,
        api_preference: int | None = None,
    ) -> None:
        super().__init__(
            name=name if name is not None else f"usb_camera_{device_index}",
            resolution=resolution,
            fps=fps,
        )
        self.device_index = device_index
        self.api_preference = api_preference
        self._cap: Any | None = None
        self._synthetic: synthetic.SyntheticCamera | None = None

    def connect(self) -> bool:
        if synthetic.covers(self.device_index):
            return self._connect_synthetic()
        if synthetic.only_synthetic():
            logger.error(
                "USBCamera %r: device index %d is not a test camera, and only test cameras open here "
                "(MONOROBOT_SIM_ONLY or MONOROBOT_FAKE_CAMERAS is set)",
                self.name, self.device_index,
            )
            return False
        if not _module_available("cv2"):
            logger.error(
                "OpenCV is not installed. "
                + install_hint("camera", device="camera", connecting=True, lead="Run:")
            )
            return False
        cv2 = load_cv2()

        if self.api_preference is None:
            cap = cv2.VideoCapture(self.device_index)
        else:
            cap = cv2.VideoCapture(self.device_index, self.api_preference)

        if not cap.isOpened():
            logger.error(
                "USBCamera %r failed to open device index %d",
                self.name, self.device_index,
            )
            cap.release()
            return False

        # The device may silently substitute a supported mode, so read back what it applied.
        w_req, h_req = self.resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(w_req))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(h_req))
        cap.set(cv2.CAP_PROP_FPS, float(self.fps))
        w_actual = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_actual = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_actual = float(cap.get(cv2.CAP_PROP_FPS))
        if (w_actual, h_actual) != (w_req, h_req):
            logger.warning(
                "USBCamera %r resolution negotiated %dx%d (requested %dx%d)",
                self.name, w_actual, h_actual, w_req, h_req,
            )
            self.resolution = (w_actual, h_actual)
        if fps_actual > 0 and abs(fps_actual - self.fps) > 0.5:
            logger.warning(
                "USBCamera %r fps negotiated %.1f (requested %.1f)",
                self.name, fps_actual, self.fps,
            )
            self.fps = fps_actual

        self._cap = cap
        logger.info(
            "USBCamera %r connected on device index %d at %dx%d @ %.1f fps",
            self.name, self.device_index, *self.resolution, self.fps,
        )
        return True

    def _connect_synthetic(self) -> bool:
        camera = synthetic.SyntheticCamera(
            device_index=self.device_index, name=self.name, resolution=self.resolution, fps=self.fps,
        )
        if not camera.connect():
            return False
        self._synthetic = camera
        logger.info("USBCamera %r: device index %d is test camera %d", self.name, self.device_index,
                    self.device_index + 1)
        return True

    def disconnect(self) -> None:
        if self._synthetic is not None:
            self._synthetic.disconnect()
            self._synthetic = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:  # noqa: BLE001
                logger.debug("USBCamera %r release() raised", self.name, exc_info=True)
            self._cap = None

    def is_connected(self) -> bool:
        return self._cap is not None or self._synthetic is not None

    def get_frame(self) -> np.ndarray:
        self._require_connected()
        if self._synthetic is not None:
            return self._synthetic.get_frame()
        assert self._cap is not None
        ok, frame_bgr = self._cap.read()
        if not ok or frame_bgr is None:
            raise RuntimeError(
                f"USBCamera {self.name!r} failed to read a frame from device "
                f"{self.device_index}. Camera may have been unplugged."
            )
        # OpenCV returns BGR; Camera frames are RGB.
        cv2 = load_cv2()
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    @classmethod
    def discover(cls) -> list[USBCamera]:
        """Each probe opens the device (about 50 to 200 ms), so this can take a few seconds."""
        if synthetic.only_synthetic():
            return [cls(device_index=index) for index in range(synthetic.count())]
        if not _module_available("cv2"):
            logger.warning(
                "OpenCV is not installed, so USBCamera.discover() returns []. "
                + install_hint("camera", device="camera")
            )
            return []
        cv2 = load_cv2()

        preferred_backend = _discovery_backend(cv2)

        found: list[USBCamera] = []
        for index in discovery_slots():
            if preferred_backend is not None:
                cap = cv2.VideoCapture(index, preferred_backend)
            else:
                cap = cv2.VideoCapture(index)
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
                fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
                cap.release()
                found.append(
                    cls(
                        device_index=index,
                        name=f"usb_camera_{index}",
                        resolution=(w, h),
                        fps=fps,
                        api_preference=preferred_backend,
                    )
                )
            else:
                cap.release()
        return found

    def get_metadata(self) -> dict[str, Any]:
        return {
            **super().get_metadata(),
            "device_index": self.device_index,
            **({"synthetic": True} if self._synthetic is not None else {}),
        }
