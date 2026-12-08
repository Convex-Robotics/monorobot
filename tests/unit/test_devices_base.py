"""Unit tests for device base classes (Device, Sensor, Actuator)."""

from __future__ import annotations

from typing import Any

import pytest

from monorobot.devices.base import (
    Actuator,
    Device,
    DeviceConnectionError,
    Sensor,
)


class _StubSensor(Sensor):
    KIND = "stub_sensor"

    def __init__(self, *, name: str = "stub", **kw: Any) -> None:
        super().__init__(name=name, **kw)
        self._connected = False
        self._reading = 42

    def connect(self) -> bool:
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def get_reading(self) -> int:
        self._require_connected()
        return self._reading

class _StubActuator(Actuator):
    KIND = "stub_actuator"

    def __init__(self, *, name: str = "stub_act") -> None:
        super().__init__(name=name)
        self._connected = False
        self.last_command: Any = None

    def connect(self) -> bool:
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def send_command(self, command: Any) -> None:
        self._require_connected()
        self.last_command = command

def test_name_required():
    with pytest.raises(ValueError, match="non-empty"):
        _StubSensor(name="")

def test_name_stored():
    s = _StubSensor(name="wrist_cam")
    assert s.name == "wrist_cam"

def test_repr_includes_name_and_status():
    s = _StubSensor(name="foo")
    r = repr(s)
    assert "foo" in r
    assert "connected=False" in r

def test_device_is_abstract():
    with pytest.raises(TypeError):
        Device(name="x")  # type: ignore[abstract]

def test_sensor_is_abstract():
    with pytest.raises(TypeError):
        Sensor(name="x")  # type: ignore[abstract]

def test_actuator_is_abstract():
    with pytest.raises(TypeError):
        Actuator(name="x")  # type: ignore[abstract]

def test_require_connected_raises_when_disconnected():
    s = _StubSensor(name="s")
    with pytest.raises(DeviceConnectionError, match="not connected"):
        s.get_reading()

def test_require_connected_passes_when_connected():
    s = _StubSensor(name="s")
    s.connect()
    assert s.get_reading() == 42

def test_discover_default_is_empty():
    class _ChildSensor(_StubSensor):
        pass

    assert _ChildSensor.discover() == []

def test_metadata_has_required_fields():
    s = _StubSensor(name="my_stub")
    m = s.get_metadata()
    assert m["kind"] == "stub_sensor"
    assert m["name"] == "my_stub"
    assert m["driver"] == "_StubSensor"
    assert m["connected"] is False

def test_metadata_reflects_connection():
    s = _StubSensor(name="x")
    s.connect()
    assert s.get_metadata()["connected"] is True
    s.disconnect()
    assert s.get_metadata()["connected"] is False

def test_sensor_get_reading_returns_expected():
    s = _StubSensor(name="s")
    s.connect()
    assert s.get_reading() == 42

def test_actuator_send_command_stores():
    a = _StubActuator()
    a.connect()
    a.send_command({"volume": 0.5})
    assert a.last_command == {"volume": 0.5}

def test_actuator_send_command_requires_connect():
    a = _StubActuator()
    with pytest.raises(DeviceConnectionError):
        a.send_command("hi")

def test_disconnect_when_never_connected_is_safe():
    s = _StubSensor(name="s")
    s.disconnect()
    assert not s.is_connected()
