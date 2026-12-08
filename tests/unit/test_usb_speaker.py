"""Tests for USBSpeaker against a fake sounddevice."""

from __future__ import annotations

import importlib.machinery
import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

from monorobot.devices.base import DeviceConnectionError


def _install_fake_sounddevice(check_ok: bool = True):
    sd = types.ModuleType("sounddevice")
    sd.__spec__ = importlib.machinery.ModuleSpec("sounddevice", loader=None)  # type: ignore[attr-defined]
    if check_ok:
        sd.check_output_settings = MagicMock(return_value=None)  # type: ignore[attr-defined]
    else:
        sd.check_output_settings = MagicMock(  # type: ignore[attr-defined]
            side_effect=RuntimeError("device unavailable")
        )
    sd.check_input_settings = MagicMock(return_value=None)  # type: ignore[attr-defined]
    sd.play = MagicMock()  # type: ignore[attr-defined]
    sd.wait = MagicMock()  # type: ignore[attr-defined]
    sd.stop = MagicMock()  # type: ignore[attr-defined]
    sd.rec = MagicMock(return_value=np.zeros((1, 1), dtype=np.float32))  # type: ignore[attr-defined]
    sd.query_devices = MagicMock(return_value=[  # type: ignore[attr-defined]
        {"name": "Built-in Output", "max_input_channels": 0,
         "max_output_channels": 2, "default_samplerate": 48000.0},
        {"name": "USB Mic",         "max_input_channels": 1,
         "max_output_channels": 0, "default_samplerate": 16000.0},
        {"name": "HDMI Audio",      "max_input_channels": 0,
         "max_output_channels": 2, "default_samplerate": 44100.0},
    ])
    sys.modules["sounddevice"] = sd
    return sd

@pytest.fixture
def fake_sd():
    sd = _install_fake_sounddevice()
    yield sd
    sys.modules.pop("sounddevice", None)

def test_default_name_when_no_index(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    s = USBSpeaker()
    assert s.name == "usb_speaker_default"

def test_default_name_with_index(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    s = USBSpeaker(device_index=2)
    assert s.name == "usb_speaker_2"

def test_invalid_sample_rate_raises(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    with pytest.raises(ValueError, match="sample_rate"):
        USBSpeaker(sample_rate=-1)

def test_invalid_channels_raises(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    with pytest.raises(ValueError, match="channels"):
        USBSpeaker(channels=6)

def test_connect_success(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    s = USBSpeaker()
    assert s.connect() is True
    assert s.is_connected() is True

def test_connect_failure_when_device_unavailable():
    _install_fake_sounddevice(check_ok=False)
    try:
        from monorobot.devices.speaker import USBSpeaker
        s = USBSpeaker()
        assert s.connect() is False
        assert not s.is_connected()
    finally:
        sys.modules.pop("sounddevice", None)

def test_disconnect_is_idempotent(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    s = USBSpeaker()
    s.connect()
    s.disconnect()
    s.disconnect()
    assert not s.is_connected()

def test_play_requires_connect(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    s = USBSpeaker()
    with pytest.raises(DeviceConnectionError):
        s.play(np.zeros(100, dtype=np.float32))

def test_play_mono_1d_calls_sd_play_and_wait(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    s = USBSpeaker(sample_rate=22050)
    s.connect()
    samples = np.zeros(4410, dtype=np.float32)  # 200ms of silence
    s.play(samples, blocking=True)
    fake_sd.play.assert_called_once()
    fake_sd.wait.assert_called_once()

def test_play_nonblocking_skips_wait(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    s = USBSpeaker()
    s.connect()
    s.play(np.zeros(100, dtype=np.float32), blocking=False)
    fake_sd.play.assert_called_once()
    fake_sd.wait.assert_not_called()

def test_play_rejects_wrong_shape_for_mono(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    s = USBSpeaker(channels=1)
    s.connect()
    with pytest.raises(ValueError, match="mono"):
        s.play(np.zeros((100, 2), dtype=np.float32))

def test_play_rejects_wrong_shape_for_stereo(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    s = USBSpeaker(channels=2)
    s.connect()
    with pytest.raises(ValueError, match="stereo"):
        s.play(np.zeros(100, dtype=np.float32))

def test_play_accepts_stereo_2d(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    s = USBSpeaker(channels=2)
    s.connect()
    s.play(np.zeros((500, 2), dtype=np.float32), blocking=True)

def test_send_command_is_blocking_play(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    s = USBSpeaker()
    s.connect()
    s.send_command(np.zeros(100, dtype=np.float32))
    fake_sd.wait.assert_called()

def test_discover_finds_only_output_devices(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    speakers = USBSpeaker.discover()
    assert len(speakers) == 2  # devices 0 and 2 are output-capable
    assert {s.device_index for s in speakers} == {0, 2}
    for s in speakers:
        assert not s.is_connected()

def test_discover_returns_empty_when_no_sounddevice(monkeypatch):
    sys.modules.pop("sounddevice", None)
    import importlib.util as u
    real_find_spec = u.find_spec

    def _no_sd(name, *args, **kwargs):
        if name == "sounddevice":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(u, "find_spec", _no_sd)

    from monorobot.devices.speaker import USBSpeaker
    assert USBSpeaker.discover() == []

def test_metadata_shape(fake_sd):
    from monorobot.devices.speaker import USBSpeaker
    s = USBSpeaker(device_index=0, sample_rate=44100, channels=2)
    md = s.get_metadata()
    assert md["kind"] == "speaker"
    assert md["driver"] == "USBSpeaker"
    assert md["device_index"] == 0
    assert md["sample_rate"] == 44100
    assert md["channels"] == 2
