"""An app that nudges its arm, calls ``emergency_stop()``, then ``finish()``.

The stop is its last command, so the run ends ``exited`` and the robot reads ``holding``, not folded to rest.
"""

from __future__ import annotations

import logging
import math

from monorobot.sdk.app import App

log = logging.getLogger("stops_itself")

NUDGE_DEG = 10.0


class StopsItself(App):
    def setup(self) -> None:
        joints = list(self.robot.get_joint_positions())
        joints[1] += math.radians(NUDGE_DEG)
        self.robot.move_joints(joints, speed=1.0)
        log.info("moved; stopping the arm myself")
        self.robot.emergency_stop()
        self.finish()
