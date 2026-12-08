"""The FR3 in its own driver process, on the stand-in for franky-control 2.0.0: connect, a move, a stop, the close.
The stop is the last thing sent that could move the arm.

The driver process puts the stand-in in place itself, as if on Linux, and writes everything sent to it to a file,
so the test reads what the arm would have been sent. A target past the FR3's limits is refused before it leaves
this process.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.franka.adapter import JOINT_LIMITS_RAD, FrankaFR3Adapter
from monorobot.hal.registry import RegistrationError, load_adapter, register_adapter
from monorobot.hal.rpc_protocol import LATCHED_ERROR
from monorobot.hal.safety import SafetyViolation
from tests.robots import fake_franky

pytestmark = pytest.mark.timeout(60)

TARGET = [0.05, -0.75, 0.05, -2.30, 0.05, 1.60, 0.80]


class _FileRecorder:
    """Writes each thing sent to the stand-in as one JSON line."""

    def __init__(self, path: str) -> None:
        self._path = path

    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None) -> None:
        with open(self._path, "a", encoding="utf-8") as out:
            out.write(json.dumps([what, list(args), dict(kwargs or {})], default=str) + "\n")


class RecordedFrankaFR3(FrankaFR3Adapter):
    """``FrankaFR3Adapter`` on the franky stand-in, as if on Linux."""

    def __init__(self, *, calls_path: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._fake_arm = fake_franky.FakeFranka(_FileRecorder(calls_path), speedup=20.0)  # type: ignore[arg-type]

    def _this_system(self) -> str:
        return "Linux"

    def _this_machine(self) -> str:
        return "x86_64"

    def _do_connect(self) -> bool:
        sys.modules.update(fake_franky.modules(self._fake_arm))
        return super()._do_connect()


try:
    register_adapter("recorded_franka_fr3", RecordedFrankaFR3, cmd_port=6441, tel_port=6442)
except RegistrationError:
    pass  # this module was imported twice in one interpreter


def _calls(path: Path) -> list[tuple[str, list, dict]]:
    if not path.is_file():
        return []
    return [tuple(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]  # type: ignore[misc]


@pytest.fixture
def fr3(tmp_path: Path, switch_env):
    # A real robot type loads only with the sim-only switch off; its arm here is the stand-in.
    switch_env(MONOROBOT_SIM_ONLY=None)
    calls = tmp_path / "franky.jsonl"
    proxy = load_adapter("recorded_franka_fr3", isolate=True, host="172.16.0.2", realtime="ignore", dynamics=0.3,
                         calls_path=str(calls))
    try:
        yield proxy, calls
    finally:
        proxy.close()


def test_a_move_then_a_stop_then_the_close(fr3) -> None:
    proxy, path = fr3
    assert proxy.is_connected() is True
    assert proxy.move_joints(TARGET, 1.0) is True
    assert proxy.get_joint_positions() == pytest.approx(TARGET, abs=1e-9)
    proxy.emergency_stop()
    proxy.close()

    calls = _calls(path)
    moves = [args for what, args, _ in calls if what == "move"]
    assert moves[0] == ["JointMotion", TARGET]
    stop_at = calls.index(next(c for c in calls if c[0] == "stop"))
    assert [c for c in calls[:stop_at] if c[0] in fake_franky.MOTION]
    assert [c for c in calls[stop_at:] if c[0] in fake_franky.MOTION] == []


def test_a_stop_from_the_window_latches_the_driver(fr3) -> None:
    proxy, path = fr3
    proxy.stop_and_latch()
    with pytest.raises(RuntimeError, match=LATCHED_ERROR):
        proxy.move_joints(TARGET, 0.5)
    proxy.close()
    calls = _calls(path)
    assert "stop" in [what for what, _args, _kw in calls]
    assert [c for c in calls if c[0] in fake_franky.MOTION] == []


def test_a_target_past_a_limit_is_refused_before_it_reaches_the_driver(fr3) -> None:
    proxy, path = fr3
    beyond = list(TARGET)
    beyond[1] = JOINT_LIMITS_RAD[1][1] + math.radians(1.0)
    with pytest.raises(SafetyViolation, match="Joint 1"):
        proxy.move_joints(beyond)
    assert [c for c in _calls(path) if c[0] in fake_franky.MOTION] == []
