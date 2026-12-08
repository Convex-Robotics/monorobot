"""``USBMicrophone``: any audio input PortAudio can see, through ``sounddevice``. Needs the ``audio`` extra.

On Linux PortAudio comes from the system (``libportaudio2``).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

from monorobot.devices import sound_server
from monorobot.devices.base import _module_available
from monorobot.devices.microphone.base import Microphone
from monorobot.install_hints import install_hint

logger = logging.getLogger(__name__)

STREAM_MIN_S, STREAM_MAX_S = 1.0, 120.0

def _discovery_rate(default_samplerate: Any) -> int:
    rate = int(default_samplerate or 16000)
    # Some devices (e.g. macOS aggregate devices) report slightly-off rates.
    for common_sr in (16000, 22050, 44100, 48000):
        if abs(rate - common_sr) < 1000:
            return common_sr
    return rate

class USBMicrophone(Microphone):
    """A microphone at PortAudio index ``device_index``; ``None`` uses the OS default input.

    ``pulse_source`` names a Linux sound server source instead (``monorobot device scan`` lists them).
    """

    def __init__(
        self,
        *,
        device_index: int | None = None,
        pulse_source: str | None = None,
        name: str | None = None,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_duration_s: float = 0.1,
    ) -> None:
        if device_index is not None and pulse_source is not None:
            raise ValueError("name the microphone by device_index or pulse_source, not both")
        default_name = (
            f"usb_microphone_{device_index}"
            if device_index is not None
            else "usb_microphone_default"
        )
        super().__init__(
            name=name if name is not None else default_name,
            sample_rate=sample_rate,
            channels=channels,
            chunk_duration_s=chunk_duration_s,
        )
        self.device_index = device_index
        self.pulse_source = pulse_source
        self._device: int | None = device_index
        # sounddevice holds no open handle, so this only records that connect() validated the settings.
        self._connected: bool = False
        self._stream_lock = threading.Lock()
        self._stream: Any = None
        self._ring: np.ndarray | None = None
        self._written = 0
        self._consumed = 0
        self._dropped = 0

    def connect(self) -> bool:
        if not _module_available("sounddevice"):
            logger.error(
                "sounddevice is not installed. "
                + install_hint("audio", device="microphone", connecting=True, lead="Run:")
            )
            return False
        import sounddevice as sd

        if self.pulse_source is not None:
            self._device = sound_server.portaudio_index(list(sd.query_devices()))
            if self._device is None:
                logger.error(
                    "USBMicrophone %r: PortAudio has no `pulse` device, so the sound server's source %s can't "
                    "be opened (install libasound2-plugins)", self.name, self.pulse_source,
                )
                return False
            why = sound_server.known(self.pulse_source, "source") or sound_server.name_in_this_process(
                sound_server.SOURCE_ENV, self.pulse_source)
            if why:
                logger.error("USBMicrophone %r: %s", self.name, why)
                return False
        where = self.pulse_source or self.device_index
        try:
            sd.check_input_settings(
                device=self._device,
                channels=self.channels,
                samplerate=self.sample_rate,
                dtype="float32",
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "USBMicrophone %r cannot open device=%s @ %d Hz, %d ch: %s",
                self.name, where, self.sample_rate, self.channels, exc,
            )
            return False

        self._connected = True
        logger.info(
            "USBMicrophone %r ready on device=%s @ %d Hz, %d ch",
            self.name, where, self.sample_rate, self.channels,
        )
        return True

    def disconnect(self) -> None:
        if self.is_streaming():
            self.stop_stream()
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def get_chunk(self, num_samples: int | None = None) -> np.ndarray:
        self._require_connected()
        import sounddevice as sd

        n = num_samples if num_samples is not None else int(
            self.chunk_duration_s * self.sample_rate
        )
        if n <= 0:
            raise ValueError(f"num_samples must be > 0, got {n}")
        if self.is_streaming():
            raise RuntimeError("the microphone is streaming: read it with read_stream(), or stop_stream() first")

        rec = sd.rec(
            frames=n,
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            device=self._device,
            blocking=True,
        )
        # sounddevice always returns (n, channels); Microphone chunks are (n,) for mono.
        rec = np.asarray(rec, dtype=np.float32)
        if self.channels == 1 and rec.ndim == 2:
            rec = rec[:, 0]
        return rec

    def start_stream(self, *, buffer_s: float = 30.0) -> None:
        self._require_connected()
        if not STREAM_MIN_S <= float(buffer_s) <= STREAM_MAX_S:
            raise ValueError(f"buffer_s is {STREAM_MIN_S:g} to {STREAM_MAX_S:g} seconds, got {buffer_s}")
        if self.is_streaming():
            raise RuntimeError("the microphone is already streaming")
        import sounddevice as sd

        with self._stream_lock:
            self._ring = np.zeros(max(1, int(float(buffer_s) * self.sample_rate)), dtype=np.float32)
            self._written = self._consumed = self._dropped = 0
        stream = sd.InputStream(
            samplerate=self.sample_rate, channels=self.channels, dtype="float32", device=self._device,
            callback=self._on_audio,
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            with self._stream_lock:
                self._ring = None
            raise
        with self._stream_lock:
            self._stream = stream
        logger.info("USBMicrophone %r: streaming, keeping %g s", self.name, float(buffer_s))

    def _on_audio(self, indata: Any, frames: int, _time: Any, status: Any) -> None:
        """Runs on sounddevice's audio thread. When the ring is full the oldest unread samples are dropped."""
        data = np.asarray(indata, dtype=np.float32)
        mono = data.reshape(-1) if data.ndim == 1 else (data[:, 0] if data.shape[1] == 1 else data.mean(axis=1))
        with self._stream_lock:
            ring = self._ring
            if ring is None:
                return
            size = len(ring)
            if len(mono) > size:
                self._dropped += len(mono) - size
                self._consumed += len(mono) - size
                self._written += len(mono) - size
                mono = mono[-size:]
            n = len(mono)
            over = (self._written - self._consumed) + n - size
            if over > 0:
                self._dropped += over
                self._consumed += over
            start = self._written % size
            first = min(n, size - start)
            ring[start:start + first] = mono[:first]
            if first < n:
                ring[: n - first] = mono[first:]
            self._written += n

    def read_stream(self, max_samples: int | None = None) -> tuple[np.ndarray, int]:
        if max_samples is not None and max_samples < 0:
            raise ValueError("max_samples is 0 or more")
        with self._stream_lock:
            ring = self._ring
            if ring is None or self._stream is None:
                raise RuntimeError("the microphone is not streaming: call start_stream() first")
            unread = self._written - self._consumed
            n = unread if max_samples is None else min(unread, max_samples)
            size = len(ring)
            start = self._consumed % size
            first = min(n, size - start)
            out = np.empty(n, dtype=np.float32)
            out[:first] = ring[start:start + first]
            if first < n:
                out[first:] = ring[: n - first]
            self._consumed += n
            return out, self._dropped

    def stop_stream(self) -> None:
        with self._stream_lock:
            stream, self._stream = self._stream, None
            self._ring = None
        if stream is None:
            return
        try:
            stream.stop()
        finally:
            stream.close()
        logger.info("USBMicrophone %r: stream stopped", self.name)

    def is_streaming(self) -> bool:
        with self._stream_lock:
            return self._stream is not None

    @classmethod
    def discover(cls) -> list[USBMicrophone]:
        if not _module_available("sounddevice"):
            logger.warning(
                "sounddevice not installed — USBMicrophone.discover() returns []. "
                + install_hint("audio", device="microphone")
            )
            return []
        import sounddevice as sd

        found: list[USBMicrophone] = []
        for index, dev in enumerate(sd.query_devices()):
            max_in = int(dev.get("max_input_channels", 0))
            if max_in <= 0:
                continue
            found.append(
                cls(
                    device_index=index,
                    name=f"usb_microphone_{index}",
                    sample_rate=_discovery_rate(dev.get("default_samplerate")),
                    channels=1,
                )
            )
        return found

    def get_metadata(self) -> dict[str, Any]:
        return {
            **super().get_metadata(),
            "device_index": self.device_index,
            "pulse_source": self.pulse_source,
        }
