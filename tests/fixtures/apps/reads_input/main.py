"""An app that logs each message the person sends it; "done" ends it, "fail" makes it fail."""

from __future__ import annotations

import logging
import os

from monorobot.sdk.app import App

log = logging.getLogger("reads_input")

LONGEST_S = 60.0


class ReadsInput(App):
    def setup(self) -> None:
        named = "named" if os.environ.get("MONOROBOT_RUN_INPUT") else "not named"
        log.info("reading input from the %s file (%s by serve)", self.inbox.source, named)

    def loop(self) -> None:
        for message in self.inbox.poll():
            log.info("heard %d (%s): %s", message.seq, message.kind, message.text)
            if message.text == "done":
                self.finish()
            elif message.text == "fail":
                raise RuntimeError("asked to fail")
        if self.tick >= LONGEST_S * self.rate_hz:
            self.finish()
