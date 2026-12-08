"""``Speaker`` base class.

Every driver takes samples as ``float32`` in ``[-1.0, 1.0]``, shaped ``(num_samples,)`` for mono or
``(num_samples, channels)`` for stereo.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

import numpy as np

from monorobot.devices.base import Actuator


class Speaker(Actuator):
    """Abstract speaker device. Buffers passed to ``play()`` must match ``sample_rate`` and ``channels``."""

    KIND = "speaker"

    def __init__(
        self,
        *,
        name: str,
        sample_rate: int = 22050,
        channels: int = 1,
    ) -> None:
        super().__init__(name=name)
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        if channels not in (1, 2):
            raise ValueError(f"channels must be 1 or 2, got {channels}")
        self.sample_rate = sample_rate
        self.channels = channels

    @abstractmethod
    def play(self, samples: np.ndarray, *, blocking: bool = True) -> None:
        """Play ``samples``; playback lasts ``len(samples) / sample_rate`` seconds.

        With ``blocking=False`` the call returns at once, and a later ``play()`` may cut off audio
        still playing, depending on the driver. Raises ``DeviceConnectionError`` if the speaker is
        not connected.
        """

    def send_command(self, command: np.ndarray) -> None:
        self.play(command, blocking=True)

    def get_metadata(self) -> dict[str, Any]:
        return {
            **super().get_metadata(),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
        }
