from __future__ import annotations

from typing import Any

import pytest

from monorobot.devices.base import Sensor
from monorobot.hal.base import RobotBase


class _StubRobot(RobotBase):
    def __init__(self, *, connect_ok: bool = True) -> None:
        super().__init__()
        self._connect_ok = connect_ok
        self._connected = False
        self.do_connect_calls = 0
        self.do_disconnect_calls = 0

    def _do_connect(self) -> bool:
        self.do_connect_calls += 1
        if self._connect_ok:
            self._connected = True
        return self._connect_ok

    def _do_disconnect(self) -> None:
        self.do_disconnect_calls += 1
        self._connected = False

    def emergency_stop(self) -> None:
        pass

    def is_connected(self) -> bool:
        return self._connected

    def get_joint_positions(self) -> list[float]:
        return []

    def get_telemetry(self) -> object:
        return None

class _StubDevice(Sensor):
    KIND = "stub"

    def __init__(
        self,
        *,
        name: str,
        connect_ok: bool = True,
        raise_on_connect: bool = False,
        raise_on_disconnect: bool = False,
    ) -> None:
        super().__init__(name=name)
        self._connect_ok = connect_ok
        self._raise_on_connect = raise_on_connect
        self._raise_on_disconnect = raise_on_disconnect
        self._connected = False
        self.connect_calls = 0
        self.disconnect_calls = 0

    def connect(self) -> bool:
        self.connect_calls += 1
        if self._raise_on_connect:
            raise RuntimeError(f"boom on connect for {self.name}")
        if self._connect_ok:
            self._connected = True
        return self._connect_ok

    def disconnect(self) -> None:
        self.disconnect_calls += 1
        if self._raise_on_disconnect:
            raise RuntimeError(f"boom on disconnect for {self.name}")
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def get_reading(self) -> Any:
        return None

def test_devices_starts_empty():
    r = _StubRobot()
    assert dict(r.devices) == {}

def test_attach_device_registers_by_name():
    r = _StubRobot()
    d = _StubDevice(name="wrist_cam")
    r.attach_device("wrist_cam", d)
    assert r.devices["wrist_cam"] is d

def test_attach_device_rejects_empty_name():
    r = _StubRobot()
    with pytest.raises(ValueError, match="non-empty"):
        r.attach_device("", _StubDevice(name="x"))

def test_attach_device_rejects_duplicate_role_name():
    r = _StubRobot()
    r.attach_device("cam", _StubDevice(name="cam1"))
    with pytest.raises(ValueError, match="already attached"):
        r.attach_device("cam", _StubDevice(name="cam2"))

def test_devices_view_is_read_only():
    r = _StubRobot()
    r.attach_device("cam", _StubDevice(name="cam"))
    with pytest.raises(TypeError):
        r.devices["evil"] = _StubDevice(name="evil")  # type: ignore[index]

def test_attach_devices_kwargs_form():
    r = _StubRobot()
    c = _StubDevice(name="cam")
    m = _StubDevice(name="mic")
    r.attach_devices(wrist_cam=c, room_mic=m)
    assert r.devices["wrist_cam"] is c
    assert r.devices["room_mic"] is m

def test_attach_devices_dict_form():
    r = _StubRobot()
    c = _StubDevice(name="cam")
    m = _StubDevice(name="mic")
    r.attach_devices({"wrist_cam": c, "room_mic": m})
    assert r.devices["wrist_cam"] is c
    assert r.devices["room_mic"] is m

def test_attach_devices_mixed_dict_and_kwargs():
    r = _StubRobot()
    r.attach_devices(
        {"wrist_cam": _StubDevice(name="wc")},
        room_mic=_StubDevice(name="rm"),
    )
    assert set(r.devices) == {"wrist_cam", "room_mic"}

def test_connect_brings_up_robot_then_devices():
    r = _StubRobot()
    d1 = _StubDevice(name="d1")
    d2 = _StubDevice(name="d2")
    r.attach_devices(d1=d1, d2=d2)
    assert r.connect() is True
    assert r.do_connect_calls == 1
    assert d1.connect_calls == 1
    assert d2.connect_calls == 1
    assert d1.is_connected() and d2.is_connected()

def test_connect_returns_false_when_robot_fails_and_skips_devices():
    r = _StubRobot(connect_ok=False)
    d = _StubDevice(name="d")
    r.attach_device("d", d)
    assert r.connect() is False
    assert d.connect_calls == 0

def test_disconnect_tears_down_devices_before_robot_in_reverse():
    r = _StubRobot()
    d1 = _StubDevice(name="d1")
    d2 = _StubDevice(name="d2")
    d3 = _StubDevice(name="d3")
    r.attach_devices(d1=d1, d2=d2, d3=d3)
    r.connect()
    r.disconnect()
    assert d1.disconnect_calls == 1
    assert d2.disconnect_calls == 1
    assert d3.disconnect_calls == 1
    assert r.do_disconnect_calls == 1

def test_nonstrict_continues_when_device_fails_to_connect():
    r = _StubRobot()
    good = _StubDevice(name="good")
    bad = _StubDevice(name="bad", connect_ok=False)
    r.attach_devices(good=good, bad=bad)
    assert r.connect() is True
    assert good.is_connected()
    assert not bad.is_connected()

def test_nonstrict_continues_when_device_raises():
    r = _StubRobot()
    good = _StubDevice(name="good")
    boomer = _StubDevice(name="boomer", raise_on_connect=True)
    r.attach_devices(good=good, boomer=boomer)
    assert r.connect() is True
    assert good.is_connected()

def test_strict_aborts_and_rolls_back_when_device_fails():
    r = _StubRobot()
    r.set_strict_devices(True)
    good = _StubDevice(name="good")
    bad = _StubDevice(name="bad", connect_ok=False)
    r.attach_devices(good=good, bad=bad)
    assert r.connect() is False
    assert r.do_disconnect_calls == 1
    assert good.disconnect_calls == 1

def test_attach_after_connect_brings_up_immediately():
    r = _StubRobot()
    r.connect()
    d = _StubDevice(name="late")
    r.attach_device("late", d)
    assert d.connect_calls == 1
    assert d.is_connected()

def test_attach_after_connect_in_strict_mode_rolls_back_on_failure():
    r = _StubRobot()
    r.set_strict_devices(True)
    r.connect()
    d = _StubDevice(name="bad", connect_ok=False)
    with pytest.raises(RuntimeError, match="strict_devices"):
        r.attach_device("bad", d)
    assert "bad" not in r.devices

def test_detach_removes_and_returns_device():
    r = _StubRobot()
    d = _StubDevice(name="cam")
    r.attach_device("cam", d)
    r.connect()
    returned = r.detach_device("cam")
    assert returned is d
    assert "cam" not in r.devices
    assert d.disconnect_calls == 1

def test_detach_unknown_raises_key_error():
    r = _StubRobot()
    with pytest.raises(KeyError):
        r.detach_device("nope")

def test_disconnect_continues_if_device_raises():
    r = _StubRobot()
    boomer = _StubDevice(name="b", raise_on_disconnect=True)
    good = _StubDevice(name="g")
    r.attach_devices(b=boomer, g=good)
    r.connect()
    r.disconnect()
    assert r.do_disconnect_calls == 1
    assert good.disconnect_calls == 1

def test_disconnect_when_never_connected_is_safe():
    r = _StubRobot()
    d = _StubDevice(name="d")
    r.attach_device("d", d)
    r.disconnect()
    assert r.do_disconnect_calls == 1
    assert d.disconnect_calls == 1

def test_manifest_before_connect():
    r = _StubRobot()
    r.attach_device("wrist_cam", _StubDevice(name="wrist_cam"))
    m = r.get_manifest()
    assert m["robot"]["class"] == "_StubRobot"
    assert m["robot"]["connected"] is False
    assert m["devices"]["wrist_cam"]["name"] == "wrist_cam"
    assert m["devices"]["wrist_cam"]["kind"] == "stub"
    assert m["devices"]["wrist_cam"]["connected"] is False

def test_manifest_after_connect():
    r = _StubRobot()
    r.attach_device("wrist_cam", _StubDevice(name="wrist_cam"))
    r.connect()
    m = r.get_manifest()
    assert m["robot"]["connected"] is True
    assert m["devices"]["wrist_cam"]["connected"] is True

def test_context_manager_connects_and_disconnects():
    r = _StubRobot()
    d = _StubDevice(name="d")
    r.attach_device("d", d)
    with r as robot:
        assert robot is r
        assert r.is_connected()
        assert d.is_connected()
    assert not r.is_connected()
    assert not d.is_connected()

def test_context_manager_raises_when_robot_fails():
    r = _StubRobot(connect_ok=False)
    with pytest.raises(RuntimeError, match="connect\\(\\) returned False"):
        with r:
            pass
