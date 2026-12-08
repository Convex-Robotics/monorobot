"""An AgileX Piper and a NERO in their own driver process, on a stand-in ``can`` package put first on the driver
process's path: connect, a move, a stop, the close (home, then the damped stop, when the motors are on). The stop is
the last frame that could move the arm.

The stand-in package builds a ``FakePiper`` in the driver process and writes every frame it is sent to a file, so
the test reads what the arm would have been sent."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot.hal.registry import load_adapter
from monorobot.hal.rpc_protocol import LATCHED_ERROR
from tests.robots.fake_sdk import fake_package_dir, put_on_child_path

pytestmark = pytest.mark.timeout(60)

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = {"channel": "can0", "interface": "socketcan"}

STAND_IN = '''
"""A stand-in for python-can, for one test: a FakePiper on the bus, every frame sent written to a file."""
import json
import os

from tests.robots.fake_can import fake_can_module
from tests.robots.fake_piper import FakePiper, moves


class _FileRecorder:
    def add(self, channel, what, args=(), kwargs=None, *, moves=None):
        with open(os.environ["AGX_SENT"], "a", encoding="utf-8") as out:
            out.write(json.dumps([what, bytes(args[0]).hex(), bool(moves)]) + "\\n")


_joints = int(os.environ["AGX_JOINTS"])
_arm = FakePiper(joints=_joints, firmware=os.environ["AGX_FIRMWARE"], has_gripper=_joints == 6)
_module = fake_can_module(_arm, _FileRecorder(), moves=moves)
Bus = _module.Bus
Message = _module.Message
CanError = _module.CanError
interface = _module.interface
'''


@pytest.fixture
def sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env) -> Iterator[Path]:
    # A real robot type loads only with the sim-only switch off; its bus here is the stand-in.
    switch_env(MONOROBOT_SIM_ONLY=None)
    put_on_child_path(monkeypatch, ROOT)
    put_on_child_path(monkeypatch, fake_package_dir(tmp_path, {"can/__init__.py": STAND_IN}))
    path = tmp_path / "sent.jsonl"
    monkeypatch.setenv("AGX_SENT", str(path))
    monkeypatch.setenv("AGX_JOINTS", "6")
    monkeypatch.setenv("AGX_FIRMWARE", "S-V1.8-8")
    yield path


def _frames(path: Path) -> list[tuple[str, bytes, bool]]:
    return [(what, bytes.fromhex(data), moves) for what, data, moves in
            (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())]


def _is_stop(frame: tuple[str, bytes, bool]) -> bool:
    return frame[0] == "0x150" and frame[1][:1] == b"\x01"


def _assert_stop_is_last_motion(path: Path) -> None:
    frames = _frames(path)
    first_stop = next(i for i, f in enumerate(frames) if _is_stop(f))
    assert any(moves for _, _, moves in frames[:first_stop]), "the move never reached the arm"
    assert [f for f in frames[first_stop:] if f[2]] == []


def test_a_move_then_a_stop_then_the_close(sent: Path) -> None:
    proxy = load_adapter("agilex_piper", isolate=True, **SETTINGS)
    target = [0.1, 0.4, -0.4, 0.1, -0.1, 0.2]
    try:
        assert proxy.is_connected() is True
        assert proxy.get_firmware_profile() == "v188"
        assert proxy.move_joints(target, 1.0) is True
        assert proxy.get_joint_positions() == pytest.approx(target, abs=1e-5)
        assert proxy.gripper_open() is True
        proxy.emergency_stop()
    finally:
        proxy.close()
    _assert_stop_is_last_motion(sent)
    joints = [f for f in _frames(sent) if f[0] == "0x155"]
    assert int.from_bytes(joints[0][1][4:8], "big", signed=True) == round(math.degrees(0.4) * 1000)


def test_a_stop_from_the_window_latches_the_driver(sent: Path) -> None:
    proxy = load_adapter("agilex_piper", isolate=True, **SETTINGS)
    try:
        proxy.stop_and_latch()
        with pytest.raises(RuntimeError, match=LATCHED_ERROR):
            proxy.move_joints([0.0] * 6, 0.5)
    finally:
        proxy.close()
    frames = _frames(sent)
    assert any(_is_stop(f) for f in frames)
    assert [f for f in frames if f[2]] == []


def test_a_nero_in_its_own_process(sent: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGX_JOINTS", "7")
    monkeypatch.setenv("AGX_FIRMWARE", "1.21")
    proxy = load_adapter("agilex_nero", isolate=True, **SETTINGS)
    target = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.7]
    try:
        assert proxy.get_firmware_profile() == "v121"
        assert proxy.move_joints(target, 1.0) is True
        assert proxy.get_joint_positions() == pytest.approx(target, abs=1e-5)
    finally:
        proxy.close()                           # the motors are on: the close moves home, then the damped stop
    _assert_stop_is_last_motion(sent)
    frames = _frames(sent)
    assert "0x170" in [f[0] for f in frames]
    _assert_home_then_stop(frames, joints=7)


def _assert_home_then_stop(frames: list[tuple[str, bytes, bool]], joints: int) -> None:
    """The close's frames: the planned move home at 10 % (all zeros), then the damped stop as the last frame."""
    home = ["0x151", "0x155", "0x156", "0x157", *(["0x170"] if joints == 7 else [])]
    tail = frames[-len(home) - 1:]
    assert [f[0] for f in tail] == [*home, "0x150"]
    assert tail[0][1][:3] == bytes([0x01, 0x01, 10])
    assert all(f[1][:4] == bytes(4) for f in tail[1:-1])
    assert _is_stop(tail[-1])


def test_the_close_moves_a_piper_home_then_sends_the_damped_stop(sent: Path) -> None:
    proxy = load_adapter("agilex_piper", isolate=True, **SETTINGS)
    try:
        assert proxy.move_joints([0.1, 0.4, -0.4, 0.1, -0.1, 0.2], 1.0) is True
    finally:
        proxy.close()
    _assert_stop_is_last_motion(sent)
    _assert_home_then_stop(_frames(sent), joints=6)
