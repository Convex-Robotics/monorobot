"""MotionDetectorModule: a stateful ``StreamingModule`` that scores frame-to-frame motion.

A background pump reads the source's latest frame; consumers poll ``latest_output()``.
The detector is deliberately simple (thresholded absolute diff against the previous frame);
real detectors would use background subtraction or optical flow.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from monorobot.sdk.module import StreamingModule


class MotionDetectorModule(StreamingModule):
    """Detect frame-to-frame motion in the background.

    Parameters
    ----------
    source :
        A device with a ``latest_frame()`` method (e.g. a USBCamera proxy or MockCamera).
    rate_hz : float
        Update rate. Default 10 Hz; 30 Hz is overkill for most apps and wastes CPU.
    threshold : int
        Per-pixel absolute-diff threshold (0-255); pixels below it are ignored. Default 20.
    """

    def __init__(
        self,
        *,
        source: Any,
        rate_hz: float = 10.0,
        threshold: int = 20,
        name: str | None = None,
    ) -> None:
        super().__init__(source=source, rate_hz=rate_hz, name=name)
        self.threshold = int(threshold)
        # Previous grayscale frame: the module's only state, kept out of the output.
        self._prev_gray: np.ndarray | None = None

    def on_setup(self) -> None:
        self._prev_gray = None

    def process(self, frame: np.ndarray) -> dict[str, Any]:
        # RGB -> luma with BT.601 weights; avoids an skimage / cv2 dependency.
        gray = (
            0.299 * frame[..., 0].astype(np.float32)
            + 0.587 * frame[..., 1].astype(np.float32)
            + 0.114 * frame[..., 2].astype(np.float32)
        ).astype(np.uint8)

        prev = self._prev_gray
        self._prev_gray = gray

        if prev is None:
            # First frame: nothing to diff against yet.
            return {
                "motion_score": 0.0,
                "pixel_fraction": 0.0,
                "threshold": self.threshold,
                "warmed_up": False,
            }

        diff = np.abs(gray.astype(np.int16) - prev.astype(np.int16))
        mask = diff > self.threshold
        return {
            "motion_score": float(diff[mask].mean()) if mask.any() else 0.0,
            "pixel_fraction": float(mask.mean()),
            "threshold": self.threshold,
            "warmed_up": True,
        }
