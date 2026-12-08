"""The Dynamixel arm drivers in their own process and the park helper's Lower, on a stand-in ``dynamixel_sdk``
that writes everything the arm is sent to a file. No hardware.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot.detect.store import StoredRobot
from monorobot.hal.adapters.interbotix_xsarm.adapter import REST_REACHED_RAD
from monorobot.hal.hold import read_hold_records
from monorobot.hal.park import EXIT_STOPPED
from monorobot.hal.registry import get_adapter_class, load_adapter
from monorobot.hal.safety import SafetyViolation
from monorobot.serve.park import helper_argv
from tests.integration.stop_helpers import wait_gone
from tests.robots.fake_dynamixel import rad, ticks
from tests.robots.fake_sdk import fake_package_dir, put_on_child_path
from tests.sandbox import sandboxed_env

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(120),
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals"),
]

ROOT = Path(__file__).resolve().parents[2]
PORT = "/dev/ttyDXL"
TARGET = [0.2, -0.3, 0.3, 0.1, 0.2, 0.1]

STAND_IN = '''
"""A stand-in for dynamixel-sdk, for one test: one arm's servos on one port, everything sent written to a file."""
import json
import os

from tests.robots import fake_dynamixel as _fake


class _FileRecorder:
    def add(self, channel, what, args=(), kwargs=None, *, moves=None):
        if what in ("write", "sync_write", "reboot", "factory_reset"):
            with open(os.environ["DXL_SENT"], "a", encoding="utf-8") as out:
                out.write(json.dumps([what, _plain(args), bool(moves)]) + "\\n")


def _plain(value):
    if isinstance(value, dict):
        return {str(k): v for k, v in value.items()}
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return value


_servos = getattr(_fake, os.environ["DXL_ARM"])()
_bus = _fake.FakeDynamixelBus(_servos)
if os.environ.get("DXL_HOLD"):
    # The arm as another run left it holding there: the driver's setup, torque on everywhere.
    from monorobot.hal.registry import get_adapter_class
    from tests.robots.rigs.interbotix_xsarm import hold_at

    hold_at(_bus, get_adapter_class(os.environ["DXL_TYPE"]).TABLE, json.loads(os.environ["DXL_HOLD"]))
elif os.environ.get("DXL_SET_UP"):
    # The arm as a release left it: the driver's setup, torque off, lying where it is.
    from monorobot.hal.registry import get_adapter_class

    _fake.set_up_as(_bus, [(s.id, s.mode, _bus.servos[s.id].memory[10], s.limits)
                           for s in get_adapter_class(os.environ["DXL_SET_UP"]).TABLE.servos])
# Registers found otherwise than the driver leaves them: [[servo, address, value], ...].
for _servo, _address, _value in json.loads(os.environ.get("DXL_REGISTERS", "[]")):
    _bus.servos[_servo].memory[_address] = _value
_module, _ = _fake.fake_sdk_for({os.environ["DXL_PORT"]: _bus}, _FileRecorder())
globals().update({name: getattr(_module, name) for name in dir(_module) if not name.startswith("__")})
'''


@pytest.fixture
def sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env) -> Iterator[Path]:
    switch_env(MONOROBOT_SIM_ONLY=None)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / ".monorobot"))
    put_on_child_path(monkeypatch, ROOT)
    put_on_child_path(monkeypatch, fake_package_dir(tmp_path, {"dynamixel_sdk/__init__.py": STAND_IN}))
    path = tmp_path / "sent.jsonl"
    monkeypatch.setenv("DXL_SENT", str(path))
    monkeypatch.setenv("DXL_ARM", "wx250s_servos")
    monkeypatch.setenv("DXL_PORT", PORT)
    yield path


def _sent(path: Path) -> list[tuple[str, list, bool]]:
    if not path.exists():
        return []
    return [tuple(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]


def _torque_offs(path: Path) -> list[int]:
    return [args[0] for what, args, _ in _sent(path) if what == "write" and args[1] == 64 and args[2] == 0]


def test_an_app_that_ends_with_no_stop_leaves_the_arm_asleep_with_torque_off(sent: Path) -> None:
    proxy = load_adapter("interbotix_wx250s", isolate=True, port=PORT)
    try:
        assert proxy.is_connected() is True
        assert len(proxy.get_servo_setup()) == 9
        assert proxy.move_joints(TARGET, 1.0) is True
        assert proxy.get_joint_positions() == pytest.approx(TARGET, abs=0.02)
    finally:
        proxy.close()
    assert proxy.exit_effect == "rest"
    # A shadow takes its primary's torque write through its Secondary ID, so only the primaries are written.
    assert sorted(_torque_offs(sent)) == sorted(get_adapter_class("interbotix_wx250s").TABLE.primaries)
    records = _sent(sent)
    first_off = next(i for i, (what, args, _) in enumerate(records) if what == "write" and args[1] == 64
                     and args[2] == 0)
    assert not [r for r in records[first_off:] if r[0] == "sync_write"], "nothing moves the arm once torque is off"
    assert read_hold_records() == []


def test_after_a_stop_the_servos_hold_with_no_driver(sent: Path) -> None:
    proxy = load_adapter("interbotix_wx250s", isolate=True, port=PORT)
    pid = proxy.process_info()["pid"]
    assert proxy.move_joints(TARGET, 1.0) is True
    proxy.stop_and_latch()
    proxy.close()
    assert proxy.exit_effect == "hold"
    wait_gone(pid, 10.0)
    assert _torque_offs(sent) == [], "a stop never turns torque off"
    assert read_hold_records() == [], "the servos hold by themselves: no driver stays"
    assert not [r for r in _sent(sent) if r[0] in ("reboot", "factory_reset")]


def test_the_limits_are_checked_in_the_apps_process(sent: Path) -> None:
    proxy = load_adapter("interbotix_wx250s", isolate=True, port=PORT)
    try:
        with pytest.raises(SafetyViolation):
            proxy.move_joints([0.0, 2.5, 0.0, 0.0, 0.0, 0.0], 0.5)
    finally:
        proxy.close()
    assert proxy.exit_effect is None, "nothing was turned on, so nothing was folded"
    assert _torque_offs(sent) == []


def test_a_leader_in_its_own_process_writes_nothing(sent: Path) -> None:
    proxy = load_adapter("interbotix_wx250s_leader", isolate=True, port=PORT)
    try:
        assert len(proxy.get_joint_positions()) == 6
        with pytest.raises(Exception, match="torque_mode"):
            proxy.move_joints(TARGET, 0.5)
    finally:
        proxy.close()
    assert _sent(sent) == []


def test_an_omx_f_folds_to_its_rest_pose_in_its_own_process(sent: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DXL_ARM", "omx_f_servos")
    monkeypatch.setenv("DXL_PORT", "/dev/ttyACM0")
    proxy = load_adapter("robotis_omx_f", isolate=True, port="/dev/ttyACM0")
    try:
        assert proxy.move_joints([0.2, -0.5, 0.5, 0.3, 0.2], 1.0) is True
    finally:
        proxy.close()
    assert proxy.exit_effect == "rest"
    assert sorted(_torque_offs(sent)) == list(range(11, 17))
    modes = [args[2] for what, args, _ in _sent(sent) if what == "write" and args[1] == 11]
    assert modes == [3], "joint 1 leaves extended mode; no mode 4 is ever written"


def test_an_omx_l_in_its_own_process_writes_nothing(sent: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DXL_ARM", "omx_l_servos")
    monkeypatch.setenv("DXL_PORT", "/dev/ttyACM1")
    proxy = load_adapter("robotis_omx_l", isolate=True, port="/dev/ttyACM1")
    try:
        assert len(proxy.get_joint_positions()) == 5
    finally:
        proxy.close()
    assert _sent(sent) == []


HELPER_ENDS = ("released", "lowered", "stopped", "error")
GOAL_POSITION = 116     # the Goal Position register's address (e-Manual, X-series control table)


def _goal_writes(records: list[tuple[str, list, bool]]) -> list[int]:
    return [i for i, (what, args, _) in enumerate(records) if what == "sync_write" and args[0] == GOAL_POSITION]


def _moving_goals(records: list[tuple[str, list, bool]]) -> list[int]:
    return [i for i in _goal_writes(records) if records[i][2]]


def _goals(record: tuple[str, list, bool]) -> dict[int, int]:
    return {int(servo_id): value for servo_id, value in record[1][1].items()}


def _sleep_ticks(robot_type: str) -> dict[int, int]:
    table = get_adapter_class(robot_type).TABLE
    return {servo_id: ticks(value) for servo_id, value in zip(table.joint_ids, table.sleep, strict=True)}


def _park(robot_type: str, port: str, child_home: Path) -> subprocess.Popen[str]:
    robot = StoredRobot(id="arm-1", type=robot_type, name="Arm", via="usb", port=port, state="holding")
    return subprocess.Popen(helper_argv(Path(sys.executable), robot, [robot]), env=sandboxed_env(child_home),
                            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)


def _events_to_the_end(child: subprocess.Popen[str]) -> list[dict]:
    """Its events up to the last one. Closing stdin is a Stop, so it stays open until then."""

    assert child.stdout is not None and child.stdin is not None
    events = []
    for line in child.stdout:
        events.append(json.loads(line))
        if events[-1]["event"] in HELPER_ENDS:
            break
    child.stdin.close()
    return events


def _holding_at(monkeypatch: pytest.MonkeyPatch, robot_type: str, joints: list[float]) -> None:
    monkeypatch.setenv("DXL_TYPE", robot_type)
    monkeypatch.setenv("DXL_HOLD", json.dumps(joints))


@pytest.mark.parametrize(("robot_type", "arm", "port", "joints"), [
    ("interbotix_wx250s", "wx250s_servos", PORT, TARGET),
    ("robotis_omx_f", "omx_f_servos", "/dev/ttyACM0", [0.2, -0.5, 0.5, 0.3, 0.2]),
])
def test_a_lower_through_the_helper_folds_a_held_arm_and_turns_its_torque_off(
    sent: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path, robot_type: str, arm: str, port: str,
    joints: list[float],
) -> None:
    monkeypatch.setenv("DXL_ARM", arm)
    monkeypatch.setenv("DXL_PORT", port)
    _holding_at(monkeypatch, robot_type, joints)
    child = _park(robot_type, port, child_home)
    events = _events_to_the_end(child)
    assert child.wait(timeout=60) == 0, child.stderr.read() if child.stderr else ""
    assert [event["event"] for event in events] == ["connected", "lowering", "released"]
    assert events[1]["most_s"] == get_adapter_class(robot_type).LOWER_MOST_S
    records = _sent(sent)
    first_off = next(i for i, (what, args, _) in enumerate(records) if what == "write" and args[1] == 64
                     and args[2] == 0)
    assert _moving_goals(records[:first_off]), "a goal that moves the arm was sent before the release"
    sleep, last = _sleep_ticks(robot_type), _goals(records[_goal_writes(records[:first_off])[-1]])
    assert {i: last.get(i) for i in sleep} == sleep, f"the last goal before the release is not its sleep pose: {last}"
    assert sorted(_torque_offs(sent)) == sorted(get_adapter_class(robot_type).TABLE.primaries)
    assert not [r for r in records[first_off:] if r[0] == "sync_write"], "nothing moves the arm once torque is off"
    assert not [r for r in records if r[0] in ("reboot", "factory_reset")]


def test_a_stop_mid_lower_through_the_helper_leaves_the_arm_holding(
    sent: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path,
) -> None:
    _holding_at(monkeypatch, "interbotix_wx250s", TARGET)
    child = _park("interbotix_wx250s", PORT, child_home)
    assert child.stdout is not None and child.stdin is not None
    events = []
    for line in child.stdout:
        events.append(json.loads(line)["event"])
        if events[-1] == "lowering":
            break
    deadline = time.monotonic() + 30.0
    while not _moving_goals(_sent(sent)):
        assert time.monotonic() < deadline, "the Lower never began to move the arm"
        time.sleep(0.02)
    closed_at = len(_sent(sent))
    child.stdin.close()
    events += [json.loads(line)["event"] for line in child.stdout]
    assert child.wait(timeout=15) == EXIT_STOPPED
    assert events == ["connected", "lowering", "stopped"]
    records = _sent(sent)
    hold = _goal_writes(records)[-1]
    assert hold >= closed_at, "after the Stop, each joint's goal is written where it reads"
    assert not [r for r in records[hold:] if r[2]], "nothing moves the arm after its hold"
    held, sleep = _goals(records[hold]), _sleep_ticks("interbotix_wx250s")
    assert set(sleep) <= set(held), f"the hold leaves out a joint: {held}"
    short = max(abs(rad(held[i]) - rad(sleep[i])) for i in sleep)
    assert short > REST_REACHED_RAD, f"it held {short:.3f} rad at most from its sleep pose: the Lower went on"
    assert _torque_offs(sent) == [], "a stop never turns torque off"
    assert not [r for r in records if r[0] in ("reboot", "factory_reset")]


def test_a_lower_through_the_helper_leaves_an_arm_already_resting_as_it_is(
    sent: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path,
) -> None:
    monkeypatch.setenv("DXL_SET_UP", "interbotix_wx250s")
    child = _park("interbotix_wx250s", PORT, child_home)
    events = _events_to_the_end(child)
    assert child.wait(timeout=60) == 0, child.stderr.read() if child.stderr else ""
    assert [event["event"] for event in events] == ["connected", "lowering", "released"]
    assert _sent(sent) == [], "nothing is written to an arm already resting"


@pytest.mark.parametrize(("robot_type", "arm", "port", "joints", "registers", "words"), [
    ("interbotix_wx250s", "wx250s_servos", PORT, TARGET, [[4, 98, -1]],
     "Servo 4's bus watchdog has tripped, so it ignores new goals: support the arm, then switch its power off and "
     "on."),
    ("robotis_omx_f", "omx_f_servos", "/dev/ttyACM0", [0.2, -0.5, 0.5, 0.3, 0.2], [[12, 9, 5]],
     "Its servos are set up differently (servo 12 Return Delay Time is 5, not 0), so it can't be lowered from here. "
     "Support the arm, then switch its power off."),
], ids=["a tripped watchdog", "set up differently"])
def test_a_connect_the_driver_refuses_reaches_the_window_in_the_drivers_own_words(
    sent: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path, robot_type: str, arm: str, port: str,
    joints: list[float], registers: list[list[int]], words: str,
) -> None:
    monkeypatch.setenv("DXL_ARM", arm)
    monkeypatch.setenv("DXL_PORT", port)
    _holding_at(monkeypatch, robot_type, joints)
    monkeypatch.setenv("DXL_REGISTERS", json.dumps(registers))
    child = _park(robot_type, port, child_home)
    events = _events_to_the_end(child)
    assert child.wait(timeout=60) == 1, child.stderr.read() if child.stderr else ""
    assert events == [{"event": "error", "code": "connect_failed", "message": words, "lower_words": words}]
    assert _sent(sent) == [], "nothing is written to an arm that was not taken over"
