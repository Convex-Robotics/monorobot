"""An app that sleeps ``SLEEP_S`` before it builds its robot, so a Stop can come before the robot is up.

The robot must then be latched as it connects, and ``setup()`` must never run.
"""

from __future__ import annotations

import logging
import time

from monorobot.sdk.app import App

log = logging.getLogger("slow_build")

SLEEP_S = 2.0
LONGEST_S = 60.0


class SlowBuild(App):
    def build_robot(self):
        log.info("sleeping %.1f s before building the robot", SLEEP_S)
        time.sleep(SLEEP_S)
        return super().build_robot()

    def setup(self) -> None:
        log.info("setup() called")

    def loop(self) -> None:
        if self.tick >= LONGEST_S * self.rate_hz:
            self.finish()
