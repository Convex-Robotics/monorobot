"""An end-to-end fixture a maker publishes from a folder: holds still for a second, then ends by itself.

Its pyproject.toml has no description, so the check warns until one is saved.
"""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("publish-me")


class PublishMe(App):
    def loop(self) -> None:
        if self.tick >= self.rate_hz:
            log.info("Done.")
            self.finish()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    PublishMe.from_config("robot.yaml").run()
