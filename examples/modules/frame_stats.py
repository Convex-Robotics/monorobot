"""FrameStatsModule: a minimal stateless ``Module`` that summarizes one RGB frame.

Cheap enough to call every tick from ``App.loop()``. Copy it when your transform is a pure
function of one frame.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from monorobot.sdk.module import Module


class FrameStatsModule(Module):
    """Compute mean brightness, per-channel means, and gradient magnitude.

    Input:  ``frame`` — numpy array shape ``(H, W, 3)`` dtype ``uint8`` (RGB).
    Output: ``dict`` with keys ``brightness``, ``channel_means``, ``gradient_mag``, ``shape``.

    Example::

        stats = FrameStatsModule()
        stats.setup()
        out = stats.process(frame)
        print(out["brightness"], out["gradient_mag"])
    """

    def setup(self) -> None:
        # Stateless: nothing to load.
        return

    def process(self, frame: np.ndarray) -> dict[str, Any]:
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"FrameStatsModule expects (H, W, 3), got {frame.shape}"
            )
        # Signed copy for the gradient: np.diff on uint8 wraps around.
        as_int = frame.astype(np.int16)
        return {
            "brightness": float(frame.mean()),
            "channel_means": [
                float(frame[..., 0].mean()),
                float(frame[..., 1].mean()),
                float(frame[..., 2].mean()),
            ],
            "gradient_mag": float(
                np.abs(np.diff(as_int, axis=0)).mean()
                + np.abs(np.diff(as_int, axis=1)).mean()
            ),
            "shape": list(frame.shape),
        }
