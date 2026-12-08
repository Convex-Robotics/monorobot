"""A teleop app on the simulated pair that logs a line a second, until stopped or for a minute."""

from __future__ import annotations

import logging

from monorobot.sdk.app import App
from monorobot.sdk.teleop import TeleopBridge

log = logging.getLogger("teleop")

LONGEST_S = 60.0


class Teleop(App):
    def setup(self) -> None:
        self.bridge = TeleopBridge(leader=self.peers["leader"], follower=self.robot)
        log.info("following the leader")

    def loop(self) -> None:
        self.bridge.step(rate_hz=self.rate_hz)
        if self.tick % self.rate_hz == 0:
            log.info("tick %d", self.tick)
        if self.tick >= LONGEST_S * self.rate_hz:
            self.finish()
