"""An app that ends itself with ``sys.exit(3)`` from ``loop()``.

The SDK ends it as after ``finish()`` (the follower folds to rest), and the process exits with code 3.
"""

from __future__ import annotations

import logging
import sys

from monorobot.sdk.app import App

log = logging.getLogger("exits_nonzero")


class ExitsNonzero(App):
    def setup(self) -> None:
        log.info("working")

    def loop(self) -> None:
        if self.tick >= 15:
            log.info("giving up with exit code 3")
            sys.exit(3)
