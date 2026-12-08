"""An end-to-end fixture with a store page: an icon and two screenshots, listed under [tool.monorobot.store].

The images are not in the repo: the media stage writes them into its copy of this folder
(``store_fixture.make_png``) before it publishes. The app holds still for a second, then ends.
"""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("publish-media")


class PublishMedia(App):
    def loop(self) -> None:
        if self.tick >= self.rate_hz:
            log.info("Done.")
            self.finish()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    PublishMedia.from_config("robot.yaml").run()
