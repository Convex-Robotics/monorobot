"""Replay, an end-to-end fixture: writes e2e.txt in its own data folder, then the app ends by itself."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from monorobot.sdk.app import App

log = logging.getLogger("replay")


def end(app: App) -> None:
    finish = getattr(app, "finish", None)
    if callable(finish):
        finish()
    else:
        app._request_stop = True


def data_dir() -> Path:
    if os.environ.get("MONOROBOT_APP_DATA"):
        return Path(os.environ["MONOROBOT_APP_DATA"])
    home = os.environ.get("MONOROBOT_HOME") or str(Path.home() / ".monorobot")
    return Path(home) / "data" / "replay"


class Replay(App):
    def setup(self) -> None:
        leader = getattr(self, "peers", {}).get("leader")
        log.info("Leader arm %s.", "found" if leader is not None else "not used")

    def loop(self) -> None:
        folder = data_dir()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "e2e.txt").write_text(f"ran on {self.config.robot.type}\n", encoding="utf-8")
        log.info("Saved e2e.txt.")
        end(self)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    Replay.from_config("robot.yaml").run()
