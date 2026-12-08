"""An app that runs a second on the simulated follower without moving it, then ends by itself (exit code 0)."""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("ends")

RUN_S = 1.0


class Ends(App):
    def setup(self) -> None:
        log.info("running for %.1f s", RUN_S)

    def loop(self) -> None:
        if self.tick + 1 >= RUN_S * self.rate_hz:
            log.info("done")
            self.finish()
