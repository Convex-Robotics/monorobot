"""An app whose module takes 4 s to import, so a Stop can come before ``App.run()``."""

from __future__ import annotations

import time

print("slow_import: importing heavy packages", flush=True)
time.sleep(4.0)

import logging  # noqa: E402

from monorobot.sdk.app import App  # noqa: E402

log = logging.getLogger("slow_import")


class SlowImport(App):
    def setup(self) -> None:
        log.info("setup() called")

    def loop(self) -> None:
        if self.tick >= 60 * self.rate_hz:
            self.finish()
