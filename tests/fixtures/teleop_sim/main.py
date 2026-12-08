"""A teleop app: the follower copies the leader for 2 s, then the app finishes and holds.

An isolated driver keeps its log to itself, so ``on_shutdown()`` logs what each one logged.
"""

from __future__ import annotations

import logging

from monorobot.sdk.app import App
from monorobot.sdk.teleop import TeleopBridge

log = logging.getLogger("teleop_sim")

RUN_S = 2.0


class TeleopSim(App):
    def setup(self) -> None:
        self.bridge = TeleopBridge(leader=self.peers["leader"], follower=self.robot)

    def loop(self) -> None:
        self.bridge.step(rate_hz=self.rate_hz)
        if self.tick + 1 >= RUN_S * self.rate_hz:
            self.finish()

    def on_shutdown(self) -> None:
        for name, robot in (("follower", self.robot), *self.peers.items()):
            supervisor = getattr(robot, "_supervisor", None)
            for line in supervisor.stderr_tail(200) if supervisor is not None else []:
                log.info("%s driver: %s", name, line)
