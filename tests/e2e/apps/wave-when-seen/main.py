"""Wave when seen, an end-to-end fixture: needs a camera, and holds still until it is stopped."""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("wave-when-seen")


class WaveWhenSeen(App):
    def setup(self) -> None:
        log.info("Watching for someone.")

    def loop(self) -> None:
        if self.tick and self.tick % int(self.rate_hz * 5) == 0:
            log.info("Still watching.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    WaveWhenSeen.from_config("robot.yaml").run()
