"""Wave hello, an end-to-end fixture: a small wave of the base for 2 seconds, then the app ends by itself."""

from __future__ import annotations

import logging
import math

from monorobot.sdk.app import App

log = logging.getLogger("wave-hello")
WAVE_S = 2.0
AMPLITUDE = math.radians(10.0)


def end(app: App) -> None:
    finish = getattr(app, "finish", None)
    if callable(finish):
        finish()
    else:
        app._request_stop = True


class WaveHello(App):
    def setup(self) -> None:
        self.start = list(self.robot.get_joint_positions())
        self.gripper = float(self.robot.gripper_get_width())
        log.info("Waving hello.")

    def loop(self) -> None:
        t = self.tick / self.rate_hz
        if t >= WAVE_S:
            log.info("Done waving.")
            end(self)
            return
        target = list(self.start)
        target[0] += AMPLITUDE * math.sin(2 * math.pi * t / WAVE_S)
        self.robot.send_teleop_action(target, self.gripper)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    WaveHello.from_config("robot.yaml").run()
