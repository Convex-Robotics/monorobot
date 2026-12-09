"""OpenArm 1.0 drivers in their own process, on the same stand-in ``can`` package as the 2.0 ones.

The 1.0 gripper is sent its motor's angle, never a width in metres.
"""


from __future__ import annotations

import os
import signal
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot.hal.hold import RELEASE_TIMEOUT_S, HeldDriver, read_hold_records
from monorobot.hal.registry import load_adapter
from monorobot.hal.safety import SafetyViolation
from tests.integration.stop_helpers import wait_gone
from tests.integration.test_openarm_isolated import DISABLE, STAND_IN, _disables, _frames, _until, _wait_record
from tests.robots.fake_damiao import decode_posforce
from tests.robots.fake_sdk import fake_package_dir, put_on_child_path

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(90),
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals"),
]

ROOT = Path(__file__).resolve().parents[2]
TARGET = [0.2, 0.3, 0.2, 0.5, 0.2, 0.2, 0.2]
LEFT_TARGET = [0.2, -0.3, 0.2, 0.5, 0.2, 0.2, 0.2]
GRIPPER_POSFORCE_ID = "0x308"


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


def test_a_1_0_app_that_ends_with_no_stop_leaves_the_arm_at_rest(sent: Path) -> None:
    proxy = load_adapter("enactic_openarm_v1", isolate=True, channel="can0")
    try:
        assert proxy.is_connected() is True
        with pytest.raises(SafetyViolation):
            proxy.move_joints(LEFT_TARGET, 1.0)                # joint 2 at -0.3 rad is a left arm's
        assert proxy.move_joints(TARGET, 1.0) is True
        assert proxy.gripper_open() is True
        _until(proxy.gripper_get_width, lambda width: width == pytest.approx(1.0, abs=0.01), "the gripper reads open")
    finally:
        proxy.close()
    assert proxy.exit_effect == "rest"
    frames = _frames(sent)
    gripper = [decode_posforce(data)[0] for _, what, data, _ in frames if what == GRIPPER_POSFORCE_ID]
    assert min(gripper) == pytest.approx(-1.0472, abs=1e-4)
    assert all(abs(abs(t) - 0.044) > 1e-3 for t in gripper)
    first_off = next(i for i, f in enumerate(frames) if f[2].hex() == DISABLE)
    assert sorted(w for _, w, d, _ in frames[first_off:] if d.hex() == DISABLE) == sorted(f"0x{i}" for i in range(1, 9))
    assert [f for f in frames[first_off:] if f[3]] == [], "nothing moves the arm once a motor is off"
    assert read_hold_records() == []


def test_after_a_stop_the_1_0_pair_holds_until_it_is_released(sent: Path) -> None:
    proxy = load_adapter("enactic_openarm_v1_bimanual", isolate=True, right_channel="can0", left_channel="can1")
    pid = proxy.process_info()["pid"]
    assert proxy.move_joints(LEFT_TARGET + TARGET, 1.0) is True
    proxy.emergency_stop()
    proxy.close()
    assert proxy.exit_effect == "hold"
    record = _wait_record(pid)
    assert record.robot == "enactic_openarm_v1_bimanual"
    assert _disables(sent) == []
    held = HeldDriver(record)
    try:
        held.release(RELEASE_TIMEOUT_S)
    finally:
        held.close()
    wait_gone(pid, 10.0)
    off = _disables(sent)
    assert sorted(off) == sorted((channel, f"0x{i}") for channel in ("can0", "can1") for i in range(1, 9))
