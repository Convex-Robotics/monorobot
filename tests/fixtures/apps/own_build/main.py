"""An app that builds its robot itself, then raises in ``build_robot()`` with the driver up.

The driver must stop the arm where it is and hold it.
"""

from __future__ import annotations

import logging

from monorobot.hal.registry import load_adapter
from monorobot.sdk.app import App

log = logging.getLogger("own_build")


class OwnBuild(App):
    def build_robot(self):
        cfg = self.config
        self.mine = load_adapter(cfg.robot.type, isolate=cfg.robot.isolate, **cfg.robot.kwargs)
        log.info("robot up; adding my force sensor")
        raise RuntimeError("force sensor not found")

    def setup(self) -> None:
        log.info("setup() called")
