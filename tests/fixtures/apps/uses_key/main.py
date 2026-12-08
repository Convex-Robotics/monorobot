"""An app that reads its API key with the SDK, says which service filled it, logs it once and ends.

The run's log must show ``[token]`` where the key was, and the optional slot it was not given reads as None.
"""

from __future__ import annotations

import logging

from monorobot.sdk import api_key, api_key_provider
from monorobot.sdk.app import App

log = logging.getLogger("uses_key")


class UsesKey(App):
    def setup(self) -> None:
        key = api_key("model")
        log.info("model key from %s, %d characters: %s", api_key_provider("model"), len(key or ""), key)
        log.info("speech key: %s", api_key("speech", required=False))

    def loop(self) -> None:
        self.finish()
