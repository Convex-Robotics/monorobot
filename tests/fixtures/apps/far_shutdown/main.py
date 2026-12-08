"""An app whose ``on_shutdown()`` swings the shoulder 90 degrees: a move a Stop must refuse.

Once a Stop latched the driver, the arm holds where it stopped instead of folding to rest.
"""

from __future__ import annotations

import logging
import math

from monorobot.sdk.app import App

log = logging.getLogger("far_shutdown")

WORK_DEG = [0.0, -40.0, 20.0, 20.0, 0.0]
FAR_DEG = [90.0, -40.0, 20.0, 20.0, 0.0]
LONGEST_S = 60.0


def _radians(pose: list[float]) -> list[float]:
    return [math.radians(v) for v in pose]


class FarShutdown(App):
    def setup(self) -> None:
        log.info("moving to the work pose")
        self.robot.move_joints(_radians(WORK_DEG), speed=1.0)
        log.info("at the work pose")

    def loop(self) -> None:
        if self.tick >= LONGEST_S * self.rate_hz:
            self.finish()

    def on_shutdown(self) -> None:
        log.info("on_shutdown: moving far")
        self.robot.move_joints(_radians(FAR_DEG), speed=1.0)
        log.info("on_shutdown: moved far")
