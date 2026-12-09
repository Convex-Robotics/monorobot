"""OpenArm drivers in their own process, on a stand-in ``can`` package that writes every frame sent to a file."""


from __future__ import annotations

import json
import os
import signal
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TypeVar

import pytest

from monorobot.hal.hold import RELEASE_TIMEOUT_S, HeldDriver, read_hold_records
from monorobot.hal.registry import load_adapter
from monorobot.hal.safety import SafetyViolation
from tests.integration.stop_helpers import alive, wait_gone
from tests.robots.fake_sdk import fake_package_dir, put_on_child_path

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(90),
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals"),
]

ROOT = Path(__file__).resolve().parents[2]
TARGET = [0.2, 0.3, 0.2, 0.5, 0.2, 0.2, 0.2]
LEFT_TARGET = [0.2, -0.3, 0.2, 0.5, 0.2, 0.2, 0.2]

STAND_IN = '''
"""A stand-in for python-can, for one test: a FakeDamiaoArm on each channel, every frame sent written to a file."""
import json
import os
import types

from tests.robots.fake_can import fake_can_module
from tests.robots.fake_damiao import FakeDamiaoArm


class _FileRecorder:
    def __init__(self, channel):
        self.channel = channel

    def add(self, channel, what, args=(), kwargs=None, *, moves=None):
        with open(os.environ["OPENARM_SENT"], "a", encoding="utf-8") as out:
            out.write(json.dumps([self.channel, what, bytes(args[0]).hex(), bool(moves)]) + "\\n")


_modules = {}
for _channel in ("can0", "can1"):
    _arm = FakeDamiaoArm()
    _modules[_channel] = fake_can_module(_arm, _FileRecorder(_channel), moves=_arm.moves)


def Bus(channel=None, interface=None, **kwargs):
    return _modules[channel].Bus(channel=channel, interface=interface, **kwargs)


Message = _modules["can0"].Message
CanError = _modules["can0"].CanError
interface = types.SimpleNamespace(Bus=Bus)
'''

DISABLE = "fffffffffffffffd"
T = TypeVar("T")


@pytest.fixture
def sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env) -> Iterator[Path]:
    switch_env(MONOROBOT_SIM_ONLY=None)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / ".monorobot"))
    put_on_child_path(monkeypatch, ROOT)
    put_on_child_path(monkeypatch, fake_package_dir(tmp_path, {"can/__init__.py": STAND_IN}))
    path = tmp_path / "sent.jsonl"
    monkeypatch.setenv("OPENARM_SENT", str(path))
    yield path
    for record in read_hold_records():
        try:
            os.kill(record.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _frames(path: Path) -> list[tuple[str, str, bytes, bool]]:
    return [(channel, what, bytes.fromhex(data), moves) for channel, what, data, moves in
            (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())]


def _disables(path: Path) -> list[tuple[str, str]]:
    return [(channel, what) for channel, what, data, _ in _frames(path) if data.hex() == DISABLE]


def _until(read: Callable[[], T], ok: Callable[[T], bool], what: str, timeout: float = 10.0,
           interval: float = 0.02) -> T:
    """Reads until ``ok`` holds for the value read, and returns it: a driver in its own process answers on its own
    time, and slower under load. Fails with the last value read once ``timeout`` has passed."""
    deadline = time.monotonic() + timeout
    while True:
        value = read()
        if ok(value):
            return value
        if time.monotonic() >= deadline:
            pytest.fail(f"{what}: not within {timeout:.0f} s; last read {value!r}")
        time.sleep(interval)


def _wait_record(pid: int, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while True:
        found = [r for r in read_hold_records() if r.pid == pid]
        if found:
            return found[0]
        assert time.monotonic() < deadline, f"process {pid} never wrote its hold record"
        time.sleep(0.05)


def test_an_app_that_ends_with_no_stop_leaves_the_arm_at_rest(sent: Path) -> None:
    proxy = load_adapter("enactic_openarm", isolate=True, channel="can0")
    try:
        assert proxy.is_connected() is True
        assert len(proxy.get_motor_registers()) == 8
        assert proxy.move_joints(TARGET, 1.0) is True
        # move_joints returns within REACHED_RAD of the target; the last replies settle the rest.
        _until(proxy.get_joint_positions, lambda joints: joints == pytest.approx(TARGET, abs=1e-3),
               "the joints settle on the target")
    finally:
        proxy.close()
    assert proxy.exit_effect == "rest"
    frames = _frames(sent)
    first_off = next(i for i, f in enumerate(frames) if f[2].hex() == DISABLE)
    assert sorted(w for _, w, d, _ in frames[first_off:] if d.hex() == DISABLE) == sorted(f"0x{i}" for i in range(1, 9))
    assert [f for f in frames[first_off:] if f[3]] == [], "nothing moves the arm once a motor is off"
    assert read_hold_records() == []


def test_after_a_stop_the_driver_holds_until_it_is_lowered(sent: Path) -> None:
    proxy = load_adapter("enactic_openarm", isolate=True, channel="can0")
    pid = proxy.process_info()["pid"]
    assert proxy.move_joints(TARGET, 1.0) is True
    proxy.stop_and_latch()
    proxy.close()
    assert proxy.exit_effect == "hold"
    record = _wait_record(pid)
    assert record.robot == "enactic_openarm"
    time.sleep(0.5)
    assert alive(pid)
    assert _disables(sent) == []
    count = len(_frames(sent))
    _until(lambda: len(_frames(sent)), lambda now: now > count, "the keep-alive goes on (frames sent)")
    held = HeldDriver(record)
    try:
        assert held.lower(60.0) is True
    finally:
        held.close()
    wait_gone(pid, 10.0)
    assert sorted(w for _, w in _disables(sent)) == sorted(f"0x{i}" for i in range(1, 9))


def test_after_a_stop_the_driver_holds_until_it_is_released(sent: Path) -> None:
    proxy = load_adapter("enactic_openarm_bimanual", isolate=True, right_channel="can0", left_channel="can1")
    pid = proxy.process_info()["pid"]
    assert proxy.move_joints(LEFT_TARGET + TARGET, 1.0) is True
    proxy.emergency_stop()
    proxy.close()
    assert proxy.exit_effect == "hold"
    record = _wait_record(pid)
    assert _disables(sent) == []
    held = HeldDriver(record)
    try:
        held.release(RELEASE_TIMEOUT_S)
    finally:
        held.close()
    wait_gone(pid, 10.0)
    off = _disables(sent)
    assert sorted(off) == sorted((channel, f"0x{i}") for channel in ("can0", "can1") for i in range(1, 9))


def test_a_left_arm_is_checked_against_the_left_limits_in_its_own_process(sent: Path) -> None:
    proxy = load_adapter("enactic_openarm", isolate=True, channel="can0", side="left")
    try:
        with pytest.raises(SafetyViolation):
            proxy.move_joints(TARGET, 1.0)                 # joint 2 at 0.3 rad is a right arm's
        assert proxy.move_joints(LEFT_TARGET, 1.0) is True
    finally:
        proxy.close()
    assert proxy.exit_effect == "rest"


def test_a_leader_in_its_own_process_sends_only_state_requests(sent: Path) -> None:
    proxy = load_adapter("enactic_openarm_bimanual_leader", isolate=True, right_channel="can0", left_channel="can1")
    try:
        assert len(proxy.get_joint_positions()) == 14
        with pytest.raises(Exception, match="torque_mode"):
            proxy.move_joints(LEFT_TARGET + TARGET, 0.5)
    finally:
        proxy.close()
    frames = _frames(sent)
    assert frames and {what for _, what, _, _ in frames} == {"0x7ff"}
    assert all(data[2] in (0xCC, 0x33) for _, _, data, _ in frames)


def test_an_app_gets_each_arm_as_its_side_and_joints_and_the_pairs_own_pose_says_so(sent: Path) -> None:
    proxy = load_adapter("enactic_openarm_bimanual", isolate=True, right_channel="can0", left_channel="can1")
    try:
        for side, view in (("left", proxy.get_left_arm()), ("right", proxy.get_right_arm())):
            assert set(view) == {"side", "joint_positions"}
            assert view["side"] == side and len(view["joint_positions"]) == 7
        # A point the proxy's own checks pass (above the floor, within reach), so the refusal is the driver's.
        with pytest.raises(ValueError, match=r"in the driver's own process only \(with isolate: true, the default"):
            proxy.move_to_pose((0.1, 0.0, 0.1))
    finally:
        proxy.close()
    assert proxy.exit_effect is None, "no motor came on, so the end of the app only closes the buses"
    assert [frame for frame in _frames(sent) if frame[3]] == [], "nothing moved either arm"
