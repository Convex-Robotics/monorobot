"""An app that logs its whole environment, names and values, then ends.

The test starts serve with tokens in its environment; the run's log must hold no token and no token's name.
"""

from __future__ import annotations

import logging
import os

from monorobot.sdk.app import App

log = logging.getLogger("prints_env")


class PrintsEnv(App):
    def setup(self) -> None:
        log.info("environment names: %s", " ".join(sorted(os.environ)))
        for name, value in sorted(os.environ.items()):
            log.info("env %s=%s", name, value)

    def loop(self) -> None:
        self.finish()
