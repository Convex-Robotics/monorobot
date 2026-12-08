"""Bulky, an end-to-end fixture: a large package (the builder adds modules/blob.bin); ends at once."""

from __future__ import annotations

import logging
from pathlib import Path

from monorobot.sdk.app import App

log = logging.getLogger("bulky")


def end(app: App) -> None:
    finish = getattr(app, "finish", None)
    if callable(finish):
        finish()
    else:
        app._request_stop = True


class Bulky(App):
    def loop(self) -> None:
        blob = Path(__file__).with_name("modules") / "blob.bin"
        log.info("Carrying %d bytes.", blob.stat().st_size if blob.is_file() else 0)
        end(self)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    Bulky.from_config("robot.yaml").run()
