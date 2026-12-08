"""An app that asks the simulated follower to move far past its joint limits.

The SDK refuses with ``SafetyViolation`` and the run ends ``failed`` with ``safety_violation``.
"""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("past_limits")

FAR_RAD = [100.0, 0.0, 0.0, 0.0, 0.0]


class PastLimits(App):
    def loop(self) -> None:
        if self.tick == 3:
            log.info("asking for a pose far past the limits")
            self.robot.move_joints(FAR_RAD, speed=0.5)
