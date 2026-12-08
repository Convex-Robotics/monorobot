"""OpenCV (``cv2``) for every part of the engine, imported under one lock.

``cv2``'s ``__init__`` takes itself out of ``sys.modules`` and imports ``cv2`` again, which Python's
import lock does not cover: a thread importing it meanwhile can get a "partially initialized module".
"""

from __future__ import annotations

import importlib
import threading
from types import ModuleType

_lock = threading.RLock()
_import = importlib.import_module      # tests replace it


def load_cv2() -> ModuleType:
    """The ``cv2`` module, imported under the engine's one lock. Raises what the import raises."""
    with _lock:
        return _import("cv2")


__all__ = ["load_cv2"]
