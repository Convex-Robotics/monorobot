"""An app that rebuilds its follower in ``on_component_died`` and sweeps it from side to side meanwhile."""

from __future__ import annotations

import logging
import math

from monorobot.sdk.app import App

log = logging.getLogger("restarts")

SIDE_DEG = 35.0
POSE_DEG = [0.0, -40.0, 20.0, 20.0, 0.0]
SPEED = 0.2
SWEEPS = 120


def _target(side: float) -> list[float]:
    return [math.radians(v) for v in [side, *POSE_DEG[1:]]]


class Restarts(App):
    def on_component_died(self, name: str, exc: Exception) -> None:
        log.warning("the %s driver died; bringing it back", name)
        if name == "robot":
            self.robot = self.build_robot()
            self.died = None
            log.warning("brought back, driver pid %s", self.robot.process_info().get("pid"))

    def loop(self) -> None:
        if self.tick >= SWEEPS:
            self.finish()
            return
        side = SIDE_DEG if self.tick % 2 == 0 else -SIDE_DEG
        log.info("sweep %d to %+.0f degrees", self.tick, side)
        try:
            self.robot.move_joints(_target(side), speed=SPEED)
        except Exception as exc:  # noqa: BLE001 - the dead driver's proxy, until it is brought back
            log.warning("move failed: %s", exc)
