"""An app that sweeps the simulated follower's shoulder from side to side until it is stopped.

Each sweep is a 70 degree move at ``speed=0.2`` (about 2 s), so a Stop lands mid-move.
"""

from __future__ import annotations

import logging
import math

from monorobot.sdk.app import App

log = logging.getLogger("sweeps")

SIDE_DEG = 35.0
POSE_DEG = [0.0, -40.0, 20.0, 20.0, 0.0]
SPEED = 0.2
SWEEPS = 30


def _target(side: float) -> list[float]:
    return [math.radians(v) for v in [side, *POSE_DEG[1:]]]


class Sweeps(App):
    def setup(self) -> None:
        log.info("sweeping")

    def loop(self) -> None:
        if self.tick >= SWEEPS:
            self.finish()
            return
        side = SIDE_DEG if self.tick % 2 == 0 else -SIDE_DEG
        log.info("sweep %d to %+.0f degrees", self.tick, side)
        self.robot.move_joints(_target(side), speed=SPEED)
