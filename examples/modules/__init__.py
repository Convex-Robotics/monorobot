"""Reference modules: starting points for the ``Module`` / ``StreamingModule`` patterns.

- ``FrameStatsModule``: stateless, synchronous ``Module``.
- ``MotionDetectorModule``: ``StreamingModule`` with internal state and a background pump.
- ``SceneAnalyzerModule``: a module composed of the two above.
"""

from examples.modules.frame_stats import FrameStatsModule
from examples.modules.motion_detector import MotionDetectorModule
from examples.modules.scene_analyzer import SceneAnalyzerModule

__all__ = [
    "FrameStatsModule",
    "MotionDetectorModule",
    "SceneAnalyzerModule",
]
