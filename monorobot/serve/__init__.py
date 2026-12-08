"""``monorobot serve``: the local engine service the Robot App Store desktop app talks to.

HTTP JSON and one WebSocket for events, on 127.0.0.1 only, with a token per launch.
See ``README.md`` in this folder for the API.
"""

from monorobot.serve.api import API_VERSION, ApiError
from monorobot.serve.runtime import READY_PREFIX, run
from monorobot.serve.server import DEFAULT_ORIGINS, EngineServer

__all__ = ["API_VERSION", "DEFAULT_ORIGINS", "READY_PREFIX", "ApiError", "EngineServer", "run"]
