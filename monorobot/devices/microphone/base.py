"""``Microphone`` base class.

Every driver returns samples as ``float32`` in ``[-1.0, 1.0]``, shaped ``(num_samples,)`` for mono or
``(num_samples, channels)`` for stereo.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

import numpy as np

from monorobot.devices.base import Sensor


class Microphone(Sensor):
    """Abstract microphone device.

    ``chunk_duration_s`` is the length ``get_chunk()`` and ``get_reading()`` record when no sample
    count is given.
    """

    KIND = "microphone"

    def __init__(
        self,
        *,
        name: str,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_duration_s: float = 0.1,
    ) -> None:
        super().__init__(name=name)
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        if channels not in (1, 2):
            raise ValueError(f"channels must be 1 or 2, got {channels}")
        if chunk_duration_s <= 0:
            raise ValueError(
                f"chunk_duration_s must be > 0, got {chunk_duration_s}"
            )
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_duration_s = chunk_duration_s

    @abstractmethod
    def get_chunk(self, num_samples: int | None = None) -> np.ndarray:
        """Record and return ``num_samples`` samples, blocking for ``num_samples / sample_rate`` s.

        ``None`` records ``chunk_duration_s`` worth. Raises ``DeviceConnectionError`` if the
        microphone is not connected.
        """

    def get_reading(self) -> np.ndarray:
        return self.get_chunk()

    # A continuous stream, for apps that listen while they do other things. A driver that can stream overrides
    # these; ``read_stream()`` is then called every 50 to 100 ms.

    def start_stream(self, *, buffer_s: float = 30.0) -> None:
        """Start recording into a buffer that keeps the last ``buffer_s`` seconds (1 to 120)."""
        raise NotImplementedError("this microphone can't stream")

    def read_stream(self, max_samples: int | None = None) -> tuple[np.ndarray, int]:
        """The samples since the last read (``float32``, -1 to 1, mono, shape ``(n,)``; empty when nothing is new),
        and how many were dropped so far because the buffer was full. Raises ``RuntimeError`` when not streaming."""
        raise NotImplementedError("this microphone can't stream")

    def stop_stream(self) -> None:
        """Stop the stream; what was not read is dropped."""
        raise NotImplementedError("this microphone can't stream")

    def is_streaming(self) -> bool:
        return False

    def get_metadata(self) -> dict[str, Any]:
        return {
            **super().get_metadata(),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "chunk_duration_s": self.chunk_duration_s,
        }
