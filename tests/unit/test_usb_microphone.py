"""Tests for USBMicrophone against a fake sounddevice."""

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
        sd.check_input_settings = MagicMock(return_value=None)  # type: ignore[attr-defined]
    else:
        sd.check_input_settings = MagicMock(  # type: ignore[attr-defined]
            side_effect=RuntimeError("device unavailable")
        )

    # Like the real sd.rec: always (n, channels), even for mono.
    def _rec(frames, samplerate, channels, dtype, device, blocking):
        return np.zeros((frames, channels), dtype=np.float32)
    sd.rec = MagicMock(side_effect=_rec)  # type: ignore[attr-defined]

    sd.query_devices = MagicMock(return_value=[  # type: ignore[attr-defined]
        {"name": "Built-in Microphone", "max_input_channels": 1,
         "max_output_channels": 0, "default_samplerate": 44100.0},
        {"name": "USB Speaker",         "max_input_channels": 0,
         "max_output_channels": 2, "default_samplerate": 48000.0},
        {"name": "USB Headset",         "max_input_channels": 1,
         "max_output_channels": 2, "default_samplerate": 16000.0},
    ])
    sd.stop = MagicMock()  # type: ignore[attr-defined]
    sd.wait = MagicMock()  # type: ignore[attr-defined]
    sd.play = MagicMock()  # type: ignore[attr-defined]
    sd.check_output_settings = MagicMock(return_value=None)  # type: ignore[attr-defined]

    sys.modules["sounddevice"] = sd
    return sd

@pytest.fixture
def fake_sd():
    sd = _install_fake_sounddevice()
    yield sd
    sys.modules.pop("sounddevice", None)

def test_default_name_when_no_index(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    m = USBMicrophone()
    assert m.name == "usb_microphone_default"

def test_default_name_with_index(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    m = USBMicrophone(device_index=2)
    assert m.name == "usb_microphone_2"

def test_invalid_sample_rate_raises(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    with pytest.raises(ValueError, match="sample_rate"):
        USBMicrophone(sample_rate=0)

def test_invalid_channels_raises(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    with pytest.raises(ValueError, match="channels"):
        USBMicrophone(channels=8)

def test_connect_success(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    m = USBMicrophone()
    assert m.connect() is True
    assert m.is_connected() is True

def test_connect_failure_when_device_unavailable():
    _install_fake_sounddevice(check_ok=False)
    try:
        from monorobot.devices.microphone import USBMicrophone
        m = USBMicrophone()
        assert m.connect() is False
        assert not m.is_connected()
    finally:
        sys.modules.pop("sounddevice", None)

def test_disconnect_is_idempotent(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    m = USBMicrophone()
    m.connect()
    m.disconnect()
    m.disconnect()
    assert not m.is_connected()

def test_get_chunk_requires_connect(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    m = USBMicrophone()
    with pytest.raises(DeviceConnectionError):
        m.get_chunk(100)

def test_get_chunk_uses_default_duration(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    m = USBMicrophone(sample_rate=16000, chunk_duration_s=0.1)
    m.connect()
    chunk = m.get_chunk()
    # 0.1 s at 16000 Hz is 1600 samples, mono
    assert chunk.shape == (1600,)
    assert chunk.dtype == np.float32

def test_get_chunk_returns_1d_for_mono(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    m = USBMicrophone(sample_rate=16000, channels=1)
    m.connect()
    chunk = m.get_chunk(800)
    assert chunk.ndim == 1
    assert chunk.shape == (800,)

def test_get_chunk_returns_2d_for_stereo(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    m = USBMicrophone(sample_rate=16000, channels=2)
    m.connect()
    chunk = m.get_chunk(400)
    assert chunk.shape == (400, 2)

def test_get_chunk_invalid_num_samples_raises(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    m = USBMicrophone()
    m.connect()
    with pytest.raises(ValueError, match="num_samples"):
        m.get_chunk(0)

def test_get_reading_calls_get_chunk(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    m = USBMicrophone(sample_rate=8000, chunk_duration_s=0.05)
    m.connect()
    reading = m.get_reading()
    # 0.05 s at 8000 Hz is 400 samples
    assert reading.shape == (400,)

def test_discover_finds_only_input_devices(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    mics = USBMicrophone.discover()
    # 2 input-capable devices out of 3 (index 1 is speaker-only)
    assert len(mics) == 2
    assert {m.device_index for m in mics} == {0, 2}
    for m in mics:
        assert not m.is_connected(), "discover() must return un-connected instances"

def test_discover_returns_empty_when_no_sounddevice(monkeypatch):
    sys.modules.pop("sounddevice", None)
    import importlib.util as u
    real_find_spec = u.find_spec

    def _no_sd(name, *args, **kwargs):
        if name == "sounddevice":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(u, "find_spec", _no_sd)

    from monorobot.devices.microphone import USBMicrophone
    assert USBMicrophone.discover() == []

def test_metadata_shape(fake_sd):
    from monorobot.devices.microphone import USBMicrophone
    m = USBMicrophone(device_index=1, sample_rate=48000, channels=2)
    md = m.get_metadata()
    assert md["kind"] == "microphone"
    assert md["driver"] == "USBMicrophone"
    assert md["device_index"] == 1
    assert md["sample_rate"] == 48000
    assert md["channels"] == 2


# --- the continuous stream: sounddevice.InputStream faked, no device ever opened


class _FakeInputStream:
    """Records how it was made; the test feeds its callback as sounddevice's audio thread would."""

    made: list[_FakeInputStream] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.callback = kwargs["callback"]
        self.started = self.stopped = self.closed = False
        _FakeInputStream.made.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True

    def feed(self, samples):
        block = np.asarray(samples, dtype=np.float32)
        if block.ndim == 1:
            block = block.reshape(-1, 1)
        self.callback(block, len(block), None, None)


@pytest.fixture
def streaming_sd(fake_sd):
    _FakeInputStream.made = []
    fake_sd.InputStream = _FakeInputStream
    fake_sd.rec = MagicMock(side_effect=AssertionError("no blocking recording while streaming"))
    return fake_sd


def _mic(**kwargs):
    from monorobot.devices.microphone import USBMicrophone

    mic = USBMicrophone(sample_rate=1000, **kwargs)
    assert mic.connect()
    return mic


def test_the_stream_reads_what_came_since_the_last_read(streaming_sd):
    mic = _mic(device_index=3)
    assert not mic.is_streaming()
    mic.start_stream(buffer_s=2.0)
    assert mic.is_streaming()
    (stream,) = _FakeInputStream.made
    assert stream.started
    assert stream.kwargs["samplerate"] == 1000 and stream.kwargs["channels"] == 1
    assert stream.kwargs["dtype"] == "float32" and stream.kwargs["device"] == 3
    samples, dropped = mic.read_stream()
    assert samples.shape == (0,) and samples.dtype == np.float32 and dropped == 0
    stream.feed(np.linspace(-1, 1, 300))
    stream.feed(np.full(200, 0.5))
    samples, dropped = mic.read_stream()
    assert samples.shape == (500,) and dropped == 0
    assert samples[0] == -1.0 and samples[299] == 1.0 and np.all(samples[300:] == 0.5)
    assert mic.read_stream()[0].shape == (0,)


def test_read_stream_takes_at_most_max_samples_and_keeps_the_rest(streaming_sd):
    mic = _mic()
    mic.start_stream(buffer_s=1.0)
    _FakeInputStream.made[0].feed(np.arange(600) / 1000)
    first, _ = mic.read_stream(max_samples=250)
    rest, _ = mic.read_stream()
    assert first.shape == (250,) and rest.shape == (350,)
    assert np.allclose(np.concatenate([first, rest]), np.arange(600) / 1000)


def test_a_full_buffer_drops_the_oldest_and_counts_them(streaming_sd):
    mic = _mic()
    mic.start_stream(buffer_s=1.0)                         # 1,000 samples kept
    stream = _FakeInputStream.made[0]
    stream.feed(np.zeros(800))
    stream.feed(np.ones(500))                              # 300 too many: the oldest go
    samples, dropped = mic.read_stream()
    assert samples.shape == (1000,) and dropped == 300
    assert np.all(samples[:500] == 0) and np.all(samples[500:] == 1)
    stream.feed(np.full(2500, 0.25))                       # more than the whole buffer at once
    samples, dropped = mic.read_stream()
    assert samples.shape == (1000,) and np.all(samples == 0.25) and dropped == 300 + 1500
    stream.feed(np.full(10, 0.1))
    assert mic.read_stream()[1] == 1800                    # dropped so far, not since the last read


def test_a_stereo_microphone_streams_mono(streaming_sd):
    mic = _mic(channels=2)
    mic.start_stream()
    _FakeInputStream.made[0].callback(np.array([[0.2, 0.4], [1.0, 0.0]], np.float32), 2, None, None)
    samples, _ = mic.read_stream()
    assert samples.shape == (2,) and np.allclose(samples, [0.3, 0.5])


def test_get_chunk_is_refused_while_streaming(streaming_sd):
    mic = _mic()
    mic.start_stream()
    with pytest.raises(RuntimeError, match="streaming"):
        mic.get_chunk(100)
    mic.stop_stream()
    streaming_sd.rec = MagicMock(side_effect=lambda frames, **kw: np.zeros((frames, 1), np.float32))
    assert mic.get_chunk(100).shape == (100,)


def test_stop_and_disconnect_end_the_stream(streaming_sd):
    mic = _mic()
    mic.start_stream()
    stream = _FakeInputStream.made[0]
    mic.stop_stream()
    assert stream.stopped and stream.closed and not mic.is_streaming()
    with pytest.raises(RuntimeError, match="not streaming"):
        mic.read_stream()
    stream.feed(np.zeros(10))                              # a late callback after the stop is ignored
    mic.stop_stream()                                      # twice is fine
    mic.start_stream()
    second = _FakeInputStream.made[1]
    mic.disconnect()
    assert second.stopped and second.closed and not mic.is_streaming() and not mic.is_connected()


def test_the_streams_rules(streaming_sd):
    from monorobot.devices.microphone import USBMicrophone

    with pytest.raises(DeviceConnectionError):
        USBMicrophone().start_stream()
    mic = _mic()
    for bad in (0.5, 121.0):
        with pytest.raises(ValueError, match="buffer_s"):
            mic.start_stream(buffer_s=bad)
    mic.start_stream(buffer_s=120.0)
    with pytest.raises(RuntimeError, match="already streaming"):
        mic.start_stream()
    with pytest.raises(ValueError):
        mic.read_stream(max_samples=-1)
    assert not _FakeInputStream.made[0].kwargs.get("blocking")


def test_a_microphone_that_cant_stream_says_so():
    from monorobot.devices.microphone.base import Microphone

    class _Plain(Microphone):
        def connect(self):
            return True

        def disconnect(self):
            pass

        def is_connected(self):
            return True

        def get_chunk(self, num_samples=None):
            return np.zeros(1, np.float32)

    plain = _Plain(name="plain")
    assert plain.is_streaming() is False
    for call in (plain.start_stream, plain.read_stream, plain.stop_stream):
        with pytest.raises(NotImplementedError, match="this microphone can't stream"):
            call()


def test_the_stream_methods_cross_the_device_process():
    from monorobot.devices.microphone import USBMicrophone
    from monorobot.hal.device_proxy import build_device_proxy_class

    proxy = build_device_proxy_class(USBMicrophone)
    for name in ("start_stream", "read_stream", "stop_stream", "is_streaming"):
        assert callable(getattr(proxy, name, None)), name
