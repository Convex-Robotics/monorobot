"""``USBSpeaker``: any audio output PortAudio can see, through ``sounddevice``. Needs the ``audio`` extra.

On Linux PortAudio comes from the system (``libportaudio2``).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from monorobot.devices import sound_server
from monorobot.devices.base import _module_available
from monorobot.devices.speaker.base import Speaker
from monorobot.install_hints import install_hint

logger = logging.getLogger(__name__)

def _discovery_rate(default_samplerate: Any) -> int:
    rate = int(default_samplerate or 22050)
    # Some devices (e.g. macOS aggregate devices) report slightly-off rates.
    for common_sr in (22050, 44100, 48000):
        if abs(rate - common_sr) < 1000:
            return common_sr
    return rate

class USBSpeaker(Speaker):
    """A speaker at PortAudio index ``device_index``; ``None`` uses the OS default output.

    ``pulse_sink`` names a Linux sound server sink instead (``monorobot device scan`` lists them).
    """

    def __init__(
        self,
        *,
        device_index: int | None = None,
        pulse_sink: str | None = None,
        name: str | None = None,
        sample_rate: int = 22050,
        channels: int = 1,
    ) -> None:
        if device_index is not None and pulse_sink is not None:
            raise ValueError("name the speaker by device_index or pulse_sink, not both")
        default_name = (
            f"usb_speaker_{device_index}"
            if device_index is not None
            else "usb_speaker_default"
        )
        super().__init__(
            name=name if name is not None else default_name,
            sample_rate=sample_rate,
            channels=channels,
        )
        self.device_index = device_index
        self.pulse_sink = pulse_sink
        self._device: int | None = device_index
        self._connected: bool = False

    def connect(self) -> bool:
        if not _module_available("sounddevice"):
            logger.error(
                "sounddevice is not installed. "
                + install_hint("audio", device="speaker", connecting=True, lead="Run:")
            )
            return False
        import sounddevice as sd

        if self.pulse_sink is not None:
            self._device = sound_server.portaudio_index(list(sd.query_devices()))
            if self._device is None:
                logger.error(
                    "USBSpeaker %r: PortAudio has no `pulse` device, so the sound server's sink %s can't be "
                    "opened (install libasound2-plugins)", self.name, self.pulse_sink,
                )
                return False
            why = sound_server.known(self.pulse_sink, "sink") or sound_server.name_in_this_process(
                sound_server.SINK_ENV, self.pulse_sink)
            if why:
                logger.error("USBSpeaker %r: %s", self.name, why)
                return False
        where = self.pulse_sink or self.device_index
        try:
            sd.check_output_settings(
                device=self._device,
                channels=self.channels,
                samplerate=self.sample_rate,
                dtype="float32",
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "USBSpeaker %r cannot open device=%s @ %d Hz, %d ch: %s",
                self.name, where, self.sample_rate, self.channels, exc,
            )
            return False

        self._connected = True
        logger.info(
            "USBSpeaker %r ready on device=%s @ %d Hz, %d ch",
            self.name, where, self.sample_rate, self.channels,
        )
        return True

    def disconnect(self) -> None:
        if self._connected and _module_available("sounddevice"):
            import sounddevice as sd
            try:
                sd.stop()
            except Exception:  # noqa: BLE001
                logger.debug("USBSpeaker %r sd.stop() raised", self.name, exc_info=True)
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def play(self, samples: np.ndarray, *, blocking: bool = True) -> None:
        self._require_connected()
        import sounddevice as sd

        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim not in (1, 2):
            raise ValueError(
                f"samples must be 1D or 2D, got shape {samples.shape}"
            )
        if self.channels == 1 and samples.ndim == 2 and samples.shape[1] != 1:
            raise ValueError(
                f"Speaker configured for mono but got shape {samples.shape}"
            )
        if self.channels == 2 and (
            samples.ndim != 2 or samples.shape[1] != 2
        ):
            raise ValueError(
                f"Speaker configured for stereo (2 channels) but got shape {samples.shape}"
            )

        sd.play(
            samples,
            samplerate=self.sample_rate,
            device=self._device,
            blocking=False,
        )
        if blocking:
            sd.wait()

    @classmethod
    def discover(cls) -> list[USBSpeaker]:
        if not _module_available("sounddevice"):
            logger.warning(
                "sounddevice not installed — USBSpeaker.discover() returns []. "
                + install_hint("audio", device="speaker")
            )
            return []
        import sounddevice as sd

        found: list[USBSpeaker] = []
        for index, dev in enumerate(sd.query_devices()):
            max_out = int(dev.get("max_output_channels", 0))
            if max_out <= 0:
                continue
            found.append(
                cls(
                    device_index=index,
                    name=f"usb_speaker_{index}",
                    sample_rate=_discovery_rate(dev.get("default_samplerate")),
                    channels=1,
                )
            )
        return found

    def get_metadata(self) -> dict[str, Any]:
        return {
            **super().get_metadata(),
            "device_index": self.device_index,
            "pulse_sink": self.pulse_sink,
        }
