"""The walking humanoid's gesture names: the type's ``CAPABILITIES["extras"]["gestures"]`` by default, plus any a
driver adds with ``_gesture_names()``."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from monorobot import robot_types
from monorobot.hal.adapters.unitree_humanoid import G1Adapter, G1Adapter23, R1Adapter
from monorobot.hal.base import HUMANOID_CALLS, LeggedHumanoidRobot
from monorobot.hal.proxy import build_proxy_class
from monorobot.hal.registry import load_adapter, register_adapter, unregister_adapter
from tests.robots.fake_humanoid import TINY_GESTURES, TinyWalker

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

SLUG = "tiny_walker_own_gestures"
OWN = ["own/bow", "own/spin"]


class OwnGesturesWalker(TinyWalker):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._own: list[str] = []

    def _do_connect(self) -> bool:
        ok = super()._do_connect()
        self._own = list(OWN) if ok else []
        return ok

    def _gesture_names(self) -> list[str]:
        return super()._gesture_names() + self._own


def _today() -> list[LeggedHumanoidRobot]:
    return [TinyWalker(), G1Adapter(host="127.0.0.1"), G1Adapter23(host="127.0.0.1"), R1Adapter(host="127.0.0.1")]


@pytest.mark.parametrize("robot", _today(), ids=lambda robot: type(robot).__name__)
def test_by_default_the_names_are_the_type_s_list(robot: LeggedHumanoidRobot) -> None:
    listed = list(type(robot).CAPABILITIES["extras"]["gestures"])
    assert robot._gesture_names() == listed
    assert robot.gestures() == listed


def test_gestures_is_a_humanoid_call_an_app_reaches_through_the_proxy() -> None:
    assert "gestures" in HUMANOID_CALLS
    proxy = build_proxy_class(OwnGesturesWalker)
    assert callable(getattr(proxy, "gestures", None))
    assert proxy.gestures.__doc__ == LeggedHumanoidRobot.gestures.__doc__


def test_an_override_is_what_gesture_and_gestures_see() -> None:
    robot = OwnGesturesWalker()
    assert robot.gestures() == TINY_GESTURES
    with pytest.raises(ValueError, match=r"Supported by this robot: \['wave', 'clap'\]"):
        robot.gesture("own/bow")
    assert robot.connect() is True
    assert robot.gestures() == TINY_GESTURES + OWN
    assert robot.gesture("own/bow") is True
    assert [s.args for s in robot.recorder.sent if s.what == "gesture"] == [("own/bow",)]
    with pytest.raises(ValueError, match=r"Supported by this robot: \['wave', 'clap', 'own/bow', 'own/spin'\]"):
        robot.gesture("own/nope")
    robot.disconnect()


def test_an_override_changes_neither_the_type_s_capabilities_nor_the_export() -> None:
    before = (robot_types.export_text(), dict(TinyWalker.CAPABILITIES), list(TINY_GESTURES))
    robot = OwnGesturesWalker()
    assert robot.connect() is True
    assert robot.gestures() == TINY_GESTURES + OWN
    assert OwnGesturesWalker.CAPABILITIES["extras"]["gestures"] == TINY_GESTURES
    assert TinyWalker().gestures() == TINY_GESTURES
    assert (robot_types.export_text(), dict(TinyWalker.CAPABILITIES), list(TINY_GESTURES)) == before
    robot.disconnect()


@pytest.fixture
def isolated() -> Iterator[object]:
    register_adapter(SLUG, f"{__name__}.OwnGesturesWalker", cmd_port=6847, tel_port=6848)
    try:
        proxy = load_adapter(SLUG, isolate=True)
        try:
            yield proxy
        finally:
            proxy.close()
    finally:
        unregister_adapter(SLUG)


def test_an_override_is_seen_through_the_driver_s_own_process(isolated: object) -> None:
    assert isolated.gestures() == TINY_GESTURES + OWN
    assert isolated.gesture("own/spin") is True
    with pytest.raises(Exception, match="own/nope"):
        isolated.gesture("own/nope")
