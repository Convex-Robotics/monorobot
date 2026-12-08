"""An app whose loop raises after a few ticks, so the run ends ``failed`` with ``app_error`` (exit code 1)."""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("raises")

RAISE_AT_TICK = 5


class Raises(App):
    def loop(self) -> None:
        if self.tick >= RAISE_AT_TICK:
            raise RuntimeError("the raises fixture fails on purpose")
