"""``far_shutdown`` with a run report that comes ``WAIT_S`` after the robot is up.

A Stop in that time finds the run still ``connecting``, so the app's stdin closing must latch the arm
before ``on_shutdown()`` tries its far move.
"""

from __future__ import annotations

import logging
import math
import time

from monorobot.sdk.app import App

log = logging.getLogger("far_late")

WAIT_S = 2.0
WORK_DEG = [0.0, -40.0, 20.0, 20.0, 0.0]
FAR_DEG = [90.0, -40.0, 20.0, 20.0, 0.0]
LONGEST_S = 60.0


def _radians(pose: list[float]) -> list[float]:
    return [math.radians(v) for v in pose]


class FarLate(App):
    def build_peers(self):
        log.info("waiting %.1f s before the run report", WAIT_S)
        time.sleep(WAIT_S)
        return super().build_peers()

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
