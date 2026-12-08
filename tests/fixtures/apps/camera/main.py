"""An app with a camera that holds the simulated follower still until it is stopped, or for a minute."""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("camera")

LONGEST_S = 60.0


class Camera(App):
    def setup(self) -> None:
        log.info("watching until stopped")

    def loop(self) -> None:
        if self.tick >= LONGEST_S * self.rate_hz:
            self.finish()
