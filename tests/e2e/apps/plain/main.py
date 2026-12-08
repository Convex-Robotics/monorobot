"""A plain end-to-end fixture: holds still for a second, then ends by itself.

The store builder packs it under several names, each with its own defect in the package or the listing.
"""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("plain")


def end(app: App) -> None:
    finish = getattr(app, "finish", None)
    if callable(finish):
        finish()
    else:
        app._request_stop = True


class Plain(App):
    def loop(self) -> None:
        if self.tick >= self.rate_hz:
            log.info("Done.")
            end(self)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    Plain.from_config("robot.yaml").run()
