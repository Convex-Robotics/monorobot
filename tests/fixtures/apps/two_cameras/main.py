"""An app with a required ``wrist`` and an optional ``env`` camera role, idle until stopped or for a minute."""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("two_cameras")

LONGEST_S = 60.0


class TwoCameras(App):
    def setup(self) -> None:
        log.info("watching until stopped")

    def loop(self) -> None:
        if self.tick >= LONGEST_S * self.rate_hz:
            self.finish()
