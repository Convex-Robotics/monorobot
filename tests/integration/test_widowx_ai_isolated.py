"""A WidowX AI in its own driver process on the trossen-arm stand-in, which logs each call to a file: a move,
a stop and the close, then a Lower through the park helper."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot.detect.store import StoredRobot
from monorobot.hal.adapters.trossen_arm.adapter import JOINT_TOLERANCE_RAD, SLEEP_RAD, WidowXAIAdapter
from monorobot.hal.park import EXIT_STOPPED
from monorobot.hal.registry import get_adapter_class, load_adapter
from monorobot.hal.rpc_protocol import LATCHED_ERROR
from monorobot.hal.safety import SafetyViolation
from monorobot.serve.park import helper_argv
from tests.robots import fake_trossen
from tests.robots.fake_sdk import fake_package_dir, put_on_child_path
from tests.sandbox import sandboxed_env

pytestmark = pytest.mark.timeout(60)

REPO = Path(__file__).resolve().parents[2]
TARGET = [0.15, 0.65, 0.55, 0.15, 0.15, 0.15]


@pytest.fixture
def widowx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env) -> Iterator[tuple[object, Path]]:
    switch_env(MONOROBOT_SIM_ONLY=None)
    put_on_child_path(monkeypatch, fake_package_dir(tmp_path, fake_trossen.package_files(REPO)))
    log = tmp_path / "trossen.jsonl"
    monkeypatch.setenv("FAKE_TROSSEN", json.dumps({"log": str(log)}))
    proxy = load_adapter("trossen_wxai", isolate=True, host="192.168.1.2")
    try:
        yield proxy, log
    finally:
        proxy.close()


def _is_hold(call: tuple) -> bool:
    return call[0] == "set_arm_positions" and call[1][1] == 0.1


def test_a_move_then_a_stop_then_the_close_and_the_stop_is_the_last_motion(widowx) -> None:
    proxy, log = widowx
    assert proxy.is_connected() is True
    assert proxy.move_joints(TARGET, 1.0) is True
    assert proxy.get_joint_positions() == pytest.approx(TARGET, abs=0.02)
    proxy.emergency_stop()
    proxy.close()

    calls = fake_trossen.read_log(log)
    assert calls[0][0] == "TrossenArmDriver"
    configure = next(call for call in calls if call[0] == "configure")
    assert configure[1][1:4] == ["wxai_v0_follower", "192.168.1.2", False]
    goals = [args for what, args, _, _ in calls if what == "set_arm_positions" and args[1] != 0.1]
    assert len(goals) == 1 and goals[0][0] == pytest.approx(TARGET) and goals[0][2] is False
    first_hold = next(i for i, call in enumerate(calls) if _is_hold(call))
    assert [call[0] for call in calls[first_hold + 1:] if call[3]] == []
    assert [args for what, args, _, _ in calls if what == "cleanup"] == [[False]]
    assert not {"reboot_controller", "clear_error", "set_factory_reset_flag"} & {call[0] for call in calls}


def test_a_target_past_a_limit_is_refused_before_it_reaches_the_driver(widowx) -> None:
    proxy, log = widowx
    beyond = list(TARGET)
    beyond[2] = WidowXAIAdapter.CAPABILITIES["joint_limits_hi"][2] + math.radians(1.0)
    with pytest.raises(SafetyViolation, match="Joint 2"):
        proxy.move_joints(beyond)
    assert "set_arm_positions" not in [call[0] for call in fake_trossen.read_log(log)]


def test_a_stop_from_the_window_latches_the_driver(widowx) -> None:
    proxy, log = widowx
    proxy.stop_and_latch()
    with pytest.raises(RuntimeError, match=LATCHED_ERROR):
        proxy.move_joints(TARGET, 0.5)
    proxy.close()
    calls = fake_trossen.read_log(log)
    assert [call[0] for call in calls if call[3]] == []
    assert [args for what, args, _, _ in calls if what == "cleanup"] == [[False]]


HOST = "192.168.1.2"
HELPER_ENDS = ("released", "lowered", "stopped", "error")
# START with the waist at 2.5 rad: the way down still passes the table check, and its one goal takes about 4 s
# (0.628 rad/s on the waist) instead of 1 s, so the Stop lands well before its end.
FAR_START = [2.5, *fake_trossen.START[1:]]


@pytest.fixture
def stand_in_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env) -> Path:
    switch_env(MONOROBOT_SIM_ONLY=None)
    put_on_child_path(monkeypatch, REPO)
    put_on_child_path(monkeypatch, fake_package_dir(tmp_path, fake_trossen.package_files(REPO)))
    log = tmp_path / "trossen-helper.jsonl"
    monkeypatch.setenv("FAKE_TROSSEN", json.dumps({"log": str(log)}))
    return log


def _stand_in_starting_at(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start: list[float]) -> None:
    text = (
        '"""The trossen-arm stand-in of tests/robots/fake_trossen.py, its arm starting where the test says."""\n'
        "import json\n"
        "import os\n"
        "import sys\n"
        f"sys.path.insert(0, {str(REPO)!r})\n"
        "from tests.robots import fake_trossen\n"
        "_log = json.loads(os.environ['FAKE_TROSSEN'])['log']\n"
        f"_controller = fake_trossen.FakeController(fake_trossen.FileRecorder(_log), positions={list(start)!r})\n"
        "_names = vars(fake_trossen.modules(_controller)['trossen_arm'])\n"
        "globals().update({name: value for name, value in _names.items() if not name.startswith('__')})\n"
    )
    put_on_child_path(monkeypatch, fake_package_dir(tmp_path / "far", {"trossen_arm/__init__.py": text}))


def _park(robot_type: str, child_home: Path) -> subprocess.Popen[str]:
    robot = StoredRobot(id="arm-1", type=robot_type, name="Arm", via="address", host=HOST, state="holding")
    argv = helper_argv(Path(sys.executable), robot, [robot])
    assert f'--kwarg=host="{HOST}"' in argv and "--port" not in argv
    return subprocess.Popen(argv, env=sandboxed_env(child_home), cwd=REPO, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _only_the_arm_joints_switch_mode(calls: list[tuple]) -> None:
    """``set_arm_modes`` leaves the gripper's mode as it is."""
    switches = [(what, [str(arg).rsplit(".", 1)[-1] for arg in args]) for what, args, _, _ in calls
                if what.startswith("set_") and what.endswith(("_mode", "_modes"))]
    assert switches == [("set_arm_modes", ["position"])], f"only the arm joints switch, to position: {switches}"
    names = {call[0] for call in calls}
    to_gripper = sorted(name for name in names if name.startswith(("set_gripper_", "set_all_")))
    assert to_gripper == [], f"the gripper is sent nothing: {to_gripper}"
    assert [args for what, args, _, _ in calls if what == "cleanup"] == [[False]]
    assert not fake_trossen.FORBIDDEN & names


@pytest.mark.parametrize("robot_type", ["trossen_wxai", "trossen_wxai_leader"])
def test_a_lower_through_the_helper_leaves_the_arm_at_sleep_held_by_its_controller(
    stand_in_log: Path, child_home: Path, robot_type: str,
) -> None:
    child = _park(robot_type, child_home)
    assert child.stdout is not None and child.stdin is not None
    events = []
    for line in child.stdout:
        events.append(json.loads(line))
        if events[-1]["event"] in HELPER_ENDS:
            break
    child.stdin.close()
    assert child.wait(timeout=60) == 0, child.stderr.read() if child.stderr else ""
    assert [event["event"] for event in events] == ["connected", "lowering", "lowered"]
    assert events[1]["most_s"] == get_adapter_class(robot_type).LOWER_MOST_S

    calls = fake_trossen.read_log(stand_in_log)
    configure = next(call for call in calls if call[0] == "configure")
    assert configure[1][2] == HOST
    goals = [args for what, args, _, _ in calls if what == "set_arm_positions"]
    assert goals and goals[-1][0] == pytest.approx(list(SLEEP_RAD))
    _only_the_arm_joints_switch_mode(calls)


def test_a_stop_mid_lower_through_the_helper_holds_where_it_stopped(
    stand_in_log: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path,
) -> None:
    _stand_in_starting_at(tmp_path, monkeypatch, FAR_START)
    child = _park("trossen_wxai", child_home)
    assert child.stdout is not None and child.stdin is not None
    events = []
    for line in child.stdout:
        events.append(json.loads(line)["event"])
        if events[-1] == "lowering":
            break
    deadline = time.monotonic() + 30.0
    while "set_arm_positions" not in [call[0] for call in fake_trossen.read_log(stand_in_log)]:
        assert time.monotonic() < deadline, "the Lower never sent its move"
        time.sleep(0.02)
    child.stdin.close()
    events += [json.loads(line)["event"] for line in child.stdout]
    assert child.wait(timeout=15) == EXIT_STOPPED
    assert events == ["connected", "lowering", "stopped"]

    calls = fake_trossen.read_log(stand_in_log)
    goals = [args for what, args, _, _ in calls if what == "set_arm_positions" and args[1] != 0.1]
    assert len(goals) == 1 and goals[0][0] == pytest.approx(list(SLEEP_RAD)), goals
    assert goals[0][1] > 3.0, f"the Lower's one goal takes {goals[0][1]:.2f} s, not about 4 s"
    holds = [i for i, call in enumerate(calls) if _is_hold(call)]
    assert holds, "the Stop sent no hold"
    assert [call[0] for call in calls[holds[0] + 1:] if call[3]] == [], "nothing moves the arm after its hold"
    short = max(abs(a - b) for a, b in zip(calls[holds[0]][1][0], SLEEP_RAD, strict=True))
    assert short > JOINT_TOLERANCE_RAD, f"it held {short:.3f} rad at most from the sleep pose: the Lower went on"
    _only_the_arm_joints_switch_mode(calls)


def test_a_controller_in_an_error_state_reaches_the_window_in_the_drivers_own_words(
    stand_in_log: Path, monkeypatch: pytest.MonkeyPatch, child_home: Path,
) -> None:
    monkeypatch.setenv("FAKE_TROSSEN", json.dumps({"log": str(stand_in_log), "error": "joint_overheated"}))
    child = _park("trossen_wxai", child_home)
    assert child.stdout is not None and child.stdin is not None
    events = [json.loads(line) for line in child.stdout]
    child.stdin.close()
    assert child.wait(timeout=60) == 1, child.stderr.read() if child.stderr else ""
    words = "It reports an error. Support the arm, then switch it off."
    assert events == [{"event": "error", "code": "connect_failed", "message": words, "lower_words": words}]

    calls = fake_trossen.read_log(stand_in_log)
    assert [call[0] for call in calls if call[3]] == [], "nothing that moves the arm was sent"
    configure = [args for what, args, _, _ in calls if what == "configure"]
    assert configure and all(args[3] is False for args in configure), "the error is never cleared"
    assert [args for what, args, _, _ in calls if what == "cleanup"] == [[False]]
    assert not fake_trossen.FORBIDDEN & {call[0] for call in calls}
