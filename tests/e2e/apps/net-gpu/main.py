"""Net GPU, an end-to-end fixture: declares the network and an optional GPU, holds still for a second, ends."""

from __future__ import annotations

import logging

from monorobot.sdk.app import App

log = logging.getLogger("net-gpu")


def end(app: App) -> None:
    finish = getattr(app, "finish", None)
    if callable(finish):
        finish()
    else:
        app._request_stop = True


class NetGpu(App):
    def loop(self) -> None:
        if self.tick >= self.rate_hz:
            log.info("Done.")
            end(self)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    NetGpu.from_config("robot.yaml").run()
