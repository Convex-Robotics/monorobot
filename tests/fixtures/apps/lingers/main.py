"""An app that finishes, so its follower folds to rest, then its process stays a few seconds more.

A non-daemon thread keeps the process alive after ``run()`` returned, so a Stop can come after the fold.
"""

from __future__ import annotations

import logging
import threading
import time

from monorobot.sdk.app import App

log = logging.getLogger("lingers")

UPLOAD_S = 4.0


def _upload() -> None:
    time.sleep(UPLOAD_S)


class Lingers(App):
    def loop(self) -> None:
        if self.tick >= 15:
            threading.Thread(target=_upload, name="upload").start()   # non-daemon: the process waits for it
            log.info("finishing; uploading in the background")
            self.finish()
