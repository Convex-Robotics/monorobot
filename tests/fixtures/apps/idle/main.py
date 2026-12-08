"""An app that holds the simulated follower still until it is stopped, or for a minute."""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("idle")

LONGEST_S = 60.0


class Idle(App):
    def setup(self) -> None:
        log.info("idling until stopped")

    def loop(self) -> None:
        if self.tick >= LONGEST_S * self.rate_hz:
            self.finish()
