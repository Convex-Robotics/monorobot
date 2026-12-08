"""Sway, an end-to-end fixture: sways the base 10 degrees each way until it is stopped."""

from __future__ import annotations

import logging
import math

from monorobot.sdk.app import App

log = logging.getLogger("sway")
PERIOD_S = 4.0
AMPLITUDE = math.radians(10.0)


class Sway(App):
    def setup(self) -> None:
        self.start = list(self.robot.get_joint_positions())
        self.gripper = float(self.robot.gripper_get_width())
        log.info("Swaying.")

    def loop(self) -> None:
        t = self.tick / self.rate_hz
        target = list(self.start)
        target[0] += AMPLITUDE * math.sin(2 * math.pi * t / PERIOD_S)
        self.robot.send_teleop_action(target, self.gripper)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    Sway.from_config("robot.yaml").run()
