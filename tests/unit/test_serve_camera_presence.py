"""``serve/cameras.follow``: the cached cameras as the system lists them now, nothing opened."""

from __future__ import annotations

from typing import Any

import pytest

from monorobot.devices.camera_names import CameraName
from monorobot.serve.cameras import follow, merge
from monorobot.serve.events import EventBus
from monorobot.serve.topics import CAMERAS

pytestmark = pytest.mark.unit


def _name(name: str, unique_id: str | None, slot: int | None = None, view: str | None = None) -> CameraName:
    return CameraName(name=name, model_id=None, unique_id=unique_id, vid=None, pid=None, kind="usb", slot=slot,
                      view=view)


A = _name("Arducam", "0x141")
B = _name("Intel RealSense D435i", "0x142")
C = _name("USB 2.0 Camera", "0x143")


def _slot(index: int) -> dict[str, Any]:
    return {"index": index, "width": 640, "height": 480, "fps": 30.0, "picture": "color"}


def _seen(cameras: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """Each camera's name, whether it is plugged in, its slot as answered (``index``) and where it is now."""
    return [(c["name"], c["present"], c["index"], c["at"]) for c in cameras]


def test_a_sequence_of_plugs_and_unplugs_on_a_mac() -> None:
    cameras = follow([], [A, B])
    assert _seen(cameras) == [("Arducam", True, None, 0), ("Intel RealSense D435i", True, None, 1)]
    cameras = merge([_slot(0), _slot(1)], [A, B])
    cameras = follow(cameras, [B])                                   # the Arducam unplugged: the D435i moves to 0
    assert _seen(cameras) == [("Arducam", False, None, None), ("Intel RealSense D435i", True, 0, 0)]
    cameras = follow(cameras, [B, C])
    assert _seen(cameras) == [("Arducam", False, None, None), ("Intel RealSense D435i", True, 0, 0),
                              ("USB 2.0 Camera", True, None, 1)]
    cameras = follow(cameras, [A, B, C])                             # back: scanned once, so its slot is known
    assert _seen(cameras) == [("Arducam", True, 0, 0), ("Intel RealSense D435i", True, 1, 1),
                              ("USB 2.0 Camera", True, None, 2)]
    assert follow(cameras, [A, B, C]) == cameras


def test_on_linux_names_say_their_slots_and_a_view_keeps_its_own() -> None:
    depth = _name("Intel RealSense D435i · depth", "usb-8086_0b3a_1-if00", slot=2, view="depth")
    color = _name("Intel RealSense D435i · color", "usb-8086_0b3a_1-if03", slot=6, view="color")
    cameras = merge([_slot(6)], [depth, color])
    assert [(c["name"], c["view"], c["index"]) for c in cameras] == [("Intel RealSense D435i · color", "color", 6)]
    cameras = follow(cameras, [depth, color])
    assert _seen(cameras) == [("Intel RealSense D435i · color", True, 6, 6),
                              ("Intel RealSense D435i · depth", True, None, 2)]
    moved = [CameraName(**{**color.__dict__, "slot": 10}), CameraName(**{**depth.__dict__, "slot": 8})]
    cameras = follow(cameras, moved)                                 # into another port: other nodes
    assert _seen(cameras) == [("Intel RealSense D435i · color", True, 10, 10),
                              ("Intel RealSense D435i · depth", True, None, 8)]
    assert all(not c["present"] for c in follow(cameras, []))


def test_a_camera_with_no_id_is_followed_by_its_name_at_its_own_slot_first() -> None:
    one, two = _name("unicam-image", None, slot=12), _name("unicam-image", None, slot=14)
    cameras = merge([_slot(12), _slot(14)], [one, two])
    cameras = follow(cameras, [two])
    assert _seen(cameras) == [("unicam-image", False, None, None), ("unicam-image", True, 14, 14)]


def test_a_scanned_slot_with_no_name_follows_its_node_or_stays() -> None:
    nodes = {9}
    cameras = merge([{**_slot(9), "name": "Some Camera"}], [])
    assert _seen(follow(cameras, [])) == [("Some Camera", True, 9, 9)]                     # no way to tell: stays
    assert _seen(follow(cameras, [], video_node_exists=nodes.__contains__)) == [("Some Camera", True, 9, 9)]
    nodes.clear()
    gone = follow(cameras, [], video_node_exists=nodes.__contains__)
    assert _seen(gone) == [("Some Camera", False, None, None)]
    nodes.add(9)
    assert _seen(follow(gone, [], video_node_exists=nodes.__contains__)) == [("Some Camera", True, 9, 9)]


def test_listening_is_whether_a_client_gets_the_topic() -> None:
    bus = EventBus()
    assert not bus.listening(CAMERAS)
    robots, _, _ = bus.subscribe(topics=("robots",))
    assert not bus.listening(CAMERAS)
    everything, _, _ = bus.subscribe()                                  # no filter: everything but run/*
    assert bus.listening(CAMERAS)
    bus.unsubscribe(everything)
    assert not bus.listening(CAMERAS)
    cameras, _, _ = bus.subscribe(topics=("cam*",))
    assert bus.listening(CAMERAS)
    bus.unsubscribe(cameras)
    bus.unsubscribe(robots)
