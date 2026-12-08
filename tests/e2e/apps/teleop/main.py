"""Teleop, an end-to-end fixture: the follower copies the leader arm until it is stopped.

It copies the leader with no glide on purpose: it tests the follower driver's start cut
(``hal.pacing.MAX_LEAD_DEG``) end to end, from a leader over 100 degrees away.
"""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("teleop")


class Teleop(App):
    def setup(self) -> None:
        self.leader = getattr(self, "peers", {}).get("leader")
        if self.leader is None:
            raise RuntimeError("Plug in the leader arm, then run Teleop again.")
        log.info("Copying the leader arm.")

    def loop(self) -> None:
        joints = list(self.leader.get_joint_positions())[:5]
        self.robot.send_teleop_action(joints, float(self.leader.gripper_get_width()))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    Teleop.from_config("robot.yaml").run()
