"""SceneAnalyzerModule: a ``StreamingModule`` composed of FrameStats and MotionDetector.

Usage in an app::

    class MyApp(App):
        def setup(self):
            cam = self.robot.devices["wrist_cam"]
            self.attach_module(
                "scene",
                SceneAnalyzerModule(camera=cam, rate_hz=10),
            )

        def loop(self):
            latest, seq = self.modules["scene"].latest_output()
            if latest and latest["motion"]["pixel_fraction"] > 0.05:
                ...  # something is moving in view
"""

from __future__ import annotations

from typing import Any

from monorobot.sdk.module import StreamingModule

from .frame_stats import FrameStatsModule
from .motion_detector import MotionDetectorModule


class SceneAnalyzerModule(StreamingModule):
    """Run FrameStats and MotionDetector on each new frame and merge their outputs::

        {
            "stats":  {"brightness": ..., "gradient_mag": ..., ...},
            "motion": {"motion_score": ..., "pixel_fraction": ..., ...},
        }
    """

    def __init__(
        self,
        *,
        camera: Any,
        rate_hz: float = 10.0,
        motion_threshold: int = 20,
        name: str | None = None,
    ) -> None:
        super().__init__(source=camera, rate_hz=rate_hz, name=name)
        # Children are built here but set up in on_setup(), inside the framework lifecycle.
        self._stats = FrameStatsModule(name=f"{self.name}.stats")
        self._motion = MotionDetectorModule(
            source=camera,          # not used — we drive process() manually
            rate_hz=rate_hz,        # ignored — process() called from our loop
            threshold=motion_threshold,
            name=f"{self.name}.motion",
        )

    def on_setup(self) -> None:
        # Children are internal: never attached to the App, so the framework never sees them.
        # MotionDetector.setup() would start its own pump thread; this module calls its
        # process() from our pump instead, so only reset its state and mark it set up.
        self._stats.setup()
        self._motion._prev_gray = None
        self._motion._is_setup = True

    def on_teardown(self) -> None:
        self._stats._framework_teardown()
        # The motion pump never started; just clear the flag.
        self._motion._is_setup = False

    def process(self, frame: Any) -> dict[str, Any]:
        return {
            "stats": self._stats.process(frame),
            "motion": self._motion.process(frame),
        }
