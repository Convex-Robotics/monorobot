"""An app whose follower is up but whose start is late: ``build_peers()`` waits until asked to stop.

After that start timeout, neither ``setup()`` nor ``on_shutdown()`` may move the arm.
"""

from __future__ import annotations

import logging
import math
import time

from monorobot.sdk.app import App

log = logging.getLogger("late_start")

LATE_S = 0.5
WORK_DEG = [0.0, -40.0, 20.0, 20.0, 0.0]
FAR_DEG = [90.0, -40.0, 20.0, 20.0, 0.0]
LONGEST_S = 60.0


def _radians(pose: list[float]) -> list[float]:
    return [math.radians(v) for v in pose]


class LateStart(App):
    def build_peers(self):
        log.info("the follower is up; the rest of the start is late")
        deadline = time.monotonic() + LONGEST_S
        while not (self._request_stop or App.stdin_closed.is_set()) and time.monotonic() < deadline:
            time.sleep(0.02)
        log.info("asked to stop; the start ends %.1f s later", LATE_S)
        time.sleep(LATE_S)
        return super().build_peers()

    def setup(self) -> None:
        log.info("setup() called: moving to the work pose")
        self.robot.move_joints(_radians(WORK_DEG), speed=1.0)

    def loop(self) -> None:
        if self.tick >= LONGEST_S * self.rate_hz:
            self.finish()

    def on_shutdown(self) -> None:
        log.info("on_shutdown: moving far")
        self.robot.move_joints(_radians(FAR_DEG), speed=1.0)
