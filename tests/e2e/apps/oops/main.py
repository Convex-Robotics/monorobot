"""Oops, an end-to-end fixture: raises an error after 20 ticks, so a run ends with an app error."""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("oops")
CRASH_AT_TICK = 20


class Oops(App):
    def setup(self) -> None:
        log.info("Starting, and about to fail.")

    def loop(self) -> None:
        if self.tick >= CRASH_AT_TICK:
            raise RuntimeError("e2e crash")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    Oops.from_config("robot.yaml").run()
