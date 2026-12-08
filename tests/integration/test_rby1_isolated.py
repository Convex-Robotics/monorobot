"""The RB-Y1 A in its own driver process, on a stand-in for rby1-sdk 0.10.1 that writes everything sent to a file."""


from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.rainbow_rby1 import RBY1AAdapter
from monorobot.hal.registry import RegistrationError, load_adapter, register_adapter
from monorobot.hal.rpc_protocol import LATCHED_ERROR
from monorobot.hal.safety import SafetyViolation
from tests.robots import fake_rby1

pytestmark = pytest.mark.timeout(60)

TARGET = [0.25, 0.25, 0.05, -0.9, 0.05, 0.6, 0.05]


class _FileRecorder:
    def __init__(self, path: str) -> None:
        self._path = path

    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None) -> None:
        with open(self._path, "a", encoding="utf-8") as out:
            out.write(json.dumps([what, list(args), dict(kwargs or {})], default=str) + "\n")


class RecordedRBY1A(RBY1AAdapter):
    def __init__(self, *, calls_path: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._fake = fake_rby1.FakeRBY1(_FileRecorder(calls_path), model="A")

    def _do_connect(self) -> bool:
        sys.modules.update(fake_rby1.modules(self._fake))
        return super()._do_connect()


try:
    register_adapter("recorded_rainbow_rby1_a", RecordedRBY1A, cmd_port=6591, tel_port=6592)
except RegistrationError:
    pass  # this module was imported twice in one interpreter


def _calls(path: Path) -> list[tuple[str, list, dict]]:
    if not path.is_file():
        return []
    return [tuple(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]  # type: ignore[misc]


def _moves(calls: list[tuple[str, list, dict]]) -> list[tuple[str, list, dict]]:
    return [c for c in calls if c[0] == "send_command" and c[1][0].get("moves")]


@pytest.fixture
def rby1(tmp_path: Path, switch_env):
    switch_env(MONOROBOT_SIM_ONLY=None)
    calls = tmp_path / "rby1.jsonl"
    proxy = load_adapter("recorded_rainbow_rby1_a", isolate=True, host="192.168.30.1", calls_path=str(calls))
    try:
        yield proxy, calls
    finally:
        proxy.close()


def test_a_move_then_a_stop_then_the_close(rby1) -> None:
    proxy, path = rby1
    assert proxy.is_connected() is True
    assert proxy.move_joints(TARGET, 1.0) is True
    assert proxy.get_joint_positions()[:7] == pytest.approx(TARGET, abs=1e-9)
    proxy.emergency_stop()
    proxy.close()

    calls = _calls(path)
    moves = _moves(calls)
    assert [sorted(c[1][0]["parts"]) for c in moves] == [["left"]]
    assert moves[0][1][0]["parts"]["left"]["position"] == pytest.approx(TARGET)
    stop_at = next(i for i, c in enumerate(calls) if c[0] == "send_command" and c[1][0].get("stop"))
    assert "cancel_control" in [c[0] for c in calls[stop_at:]]
    assert _moves(calls[stop_at:]) == []
    assert not [c for c in calls if c[0] == "violation"]
    assert all("torso" not in c[1][0]["parts"] for c in calls if c[0] == "send_command")


def test_a_stop_from_the_window_latches_the_driver(rby1) -> None:
    proxy, path = rby1
    proxy.stop_and_latch()
    with pytest.raises(RuntimeError, match=LATCHED_ERROR):
        proxy.move_joints(TARGET, 0.5)
    proxy.close()
    calls = _calls(path)
    assert any(c[0] == "send_command" and c[1][0].get("stop") for c in calls)
    assert _moves(calls) == []


def test_a_target_past_a_limit_is_refused_before_it_reaches_the_driver(rby1) -> None:
    proxy, path = rby1
    beyond = list(TARGET)
    beyond[1] = RBY1AAdapter.arm_limits("left")[1][0] - math.radians(1.0)
    with pytest.raises(SafetyViolation, match="Joint 1"):
        proxy.move_joints(beyond)
    assert _moves(_calls(path)) == []


def test_each_arm_view_reaches_the_app_as_its_joints(rby1) -> None:
    proxy, _path = rby1
    right = proxy.get_right_arm()
    assert right["side"] == "right" and len(right["joint_positions"]) == 7
