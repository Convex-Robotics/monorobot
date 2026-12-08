"""An app that ignores SIGTERM, disables the SDK's own exit, and hangs in ``on_shutdown()``.

Only serve's SIGKILL ends it, and the arm must hold all the while.
"""

from __future__ import annotations

import logging
import signal
import time

import monorobot.sdk.app as sdk_app
from monorobot.sdk.app import App

log = logging.getLogger("stubborn")

LONGEST_S = 60.0


def _stay(code: int) -> None:
    log.info("not exiting with code %d", code)


class Stubborn(App):
    def setup(self) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        sdk_app._exit_process = _stay
        log.info("ignoring SIGTERM from now on")

    def loop(self) -> None:
        if self.tick >= LONGEST_S * self.rate_hz:
            self.finish()

    def on_shutdown(self) -> None:
        log.info("on_shutdown: hanging")
        time.sleep(LONGEST_S)
