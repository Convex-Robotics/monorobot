"""Your robot app: setup() runs once, then loop() runs rate_hz times per second."""

from __future__ import annotations

import logging
import sys

from monorobot.sdk.app import App

log = logging.getLogger(__name__)


class MyRobotApp(App):
    def setup(self) -> None:
        """Runs once before the loop: load models, open files."""
        log.info("ready")

    def loop(self) -> None:
        """Runs rate_hz times per second (set in robot.yaml)."""
        # frame, _ = self.robot.devices["wrist_cam"].latest_frame()
        # joints = self.robot.get_joint_positions()
        # self.robot.move_joints(my_policy(frame, joints))
        if self.tick % (int(self.rate_hz) or 1) == 0:
            log.info("tick %d: write your control loop in main.py", self.tick)
        # self.finish()  # when the work is done: on_shutdown() runs, then the robot rests

    def on_shutdown(self) -> None:
        """Runs once when the app stops, before the robot disconnects."""
        log.info("stopped")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    sys.exit(MyRobotApp.from_config("robot.yaml").run())
