"""A teleop app on the simulated pair: the follower copies the leader until stopped, or for a minute."""

from __future__ import annotations

import logging

from monorobot.sdk.app import App
from monorobot.sdk.teleop import TeleopBridge

log = logging.getLogger("follows")

LONGEST_S = 60.0


class Follows(App):
    def setup(self) -> None:
        self.bridge = TeleopBridge(leader=self.peers["leader"], follower=self.robot)
        log.info("following the leader")

    def loop(self) -> None:
        self.bridge.step(rate_hz=self.rate_hz)
        if self.tick >= LONGEST_S * self.rate_hz:
            self.finish()
