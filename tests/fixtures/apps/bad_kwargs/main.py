"""An app whose ``robot.yaml`` gives the simulated follower a setting it doesn't take.

The driver fails to start, so the run ends ``failed`` with ``robot_failed`` and a hint; ``setup()`` never runs.
"""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("bad_kwargs")


class BadKwargs(App):
    def setup(self) -> None:
        log.info("setup() called")

    def loop(self) -> None:
        self.finish()
