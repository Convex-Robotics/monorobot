"""The FR3 driver on a stand-in for franky-control 2.0.0."""

from __future__ import annotations

import logging
import math
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.franka import adapter as franka
from monorobot.hal.adapters.franka.adapter import FrankaFR3Adapter
from tests.robots import fake_franky
from tests.robots.fake_franky import FakeFranka
from tests.robots.fake_sdk import install_modules
from tests.robots.record import Recorder
from tests.waiting import until

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

HOST = "172.16.0.2"
NEAR = [0.05, -0.75, 0.05, -2.30, 0.05, 1.60, 0.80]
FAR = [2.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854]


@dataclass
class Bench:
    arm: FakeFranka
    recorder: Recorder
    built: list[FrankaFR3Adapter]

    def adapter(self, **settings: Any) -> FrankaFR3Adapter:
        made = FrankaFR3Adapter(**{"host": HOST, "realtime": "ignore", "dynamics": 0.3, **settings})
        self.built.append(made)
        return made

    def connected(self, **settings: Any) -> FrankaFR3Adapter:
        made = self.adapter(**settings)
        assert made.connect() is True
        return made

    def sent(self, what: str) -> list[Any]:
        return [s for s in self.recorder.sent if s.what == what]


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    recorder = Recorder(fake_franky.moves)
    arm = FakeFranka(recorder, speedup=20.0)
    install_modules(monkeypatch, fake_franky.modules(arm))
    monkeypatch.setattr(franka, "_system", lambda: "Linux")
    monkeypatch.setattr(franka, "_machine", lambda: "x86_64")
    found = Bench(arm, recorder, [])
    yield found
    for made in found.built:
        made.disconnect()


def _in_thread(call: Any) -> tuple[threading.Thread, dict[str, Any]]:
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", call()), daemon=True)
    thread.start()
    return thread, out


def test_the_class_imports_without_franky() -> None:
    code = ("import sys; import monorobot.hal.adapters.franka as f; "
            "assert 'franky' not in sys.modules; print(f.FrankaFR3Adapter.__name__)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "FrankaFR3Adapter"


@pytest.mark.parametrize("system", ["Darwin", "Windows", ""])
def test_connect_refuses_off_linux_and_opens_nothing(bench: Bench, monkeypatch: pytest.MonkeyPatch, system: str,
                                                    caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(franka, "_system", lambda: system)
    adapter = bench.adapter()
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "a Franka arm runs from Linux only" in caplog.text
    assert adapter.is_connected() is False
    assert bench.recorder.sent == []
    adapter.emergency_stop()
    assert bench.recorder.sent == []


@pytest.mark.parametrize("machine", ["aarch64", "arm64", ""])
def test_connect_refuses_on_linux_of_another_machine_and_says_which(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, machine: str, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(franka, "_machine", lambda: machine)
    adapter = bench.adapter()
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "a Franka arm runs from Linux on x86_64 only" in caplog.text
    assert "franka extra" not in caplog.text                 # installing it would not help
    assert bench.recorder.sent == []


def test_the_type_reads_no_where_franky_control_has_no_wheel() -> None:
    from monorobot.detect.types import ROBOT_TYPES

    rt = ROBOT_TYPES["franka_fr3"]
    assert rt.machines == ("x86_64",)
    assert rt.works_on("Linux", "x86_64") is True
    assert rt.works_on("Linux", "aarch64") is False and rt.support("Linux", "aarch64") == "no"
    assert rt.works_on("Darwin", "x86_64") is False and rt.works_on("Darwin", "arm64") is False
    import tomllib

    pyproject = tomllib.loads((Path(franka.__file__).resolve().parents[4] / "pyproject.toml").read_text("utf-8"))
    lines = pyproject["project"]["optional-dependencies"]["franka"]
    assert [line.split("==")[0] for line in lines] == ["franky-control", "panda-python"]
    for line in lines:
        assert "platform_machine == 'x86_64'" in line and "sys_platform == 'linux'" in line


def test_connect_without_franky_installed_names_the_extra(bench: Bench, monkeypatch: pytest.MonkeyPatch,
                                                         caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setitem(sys.modules, "franky", None)          # import franky raises ImportError
    with caplog.at_level(logging.ERROR):
        assert bench.adapter().connect() is False
    assert "franka extra" in caplog.text and "Linux x86_64" in caplog.text


def test_connect_opens_the_robot_and_the_hand_and_moves_nothing(bench: Bench) -> None:
    adapter = bench.connected(dynamics=0.2, realtime="enforce")
    robot = bench.sent("Robot")
    assert [(s.args, s.kwargs) for s in robot] == [((HOST,), {"relative_dynamics_factor": 0.2,
                                                              "realtime_config": "Enforce"})]
    assert bench.sent("joint_velocity_limit.set")[0].args == (list(franka.RECTANGLE_SPEEDS_RAD_S),)
    assert [s.args for s in bench.sent("Gripper")] == [(HOST,)]
    bench.recorder.assert_still_since(0)
    assert adapter.is_connected() and adapter.has_hand()
    assert adapter.get_robot_mode() == "Idle" and adapter.is_in_error() is False


def test_realtime_ignore_is_passed_on(bench: Bench) -> None:
    bench.connected(realtime="ignore")
    assert bench.sent("Robot")[0].kwargs["realtime_config"] == "Ignore"


def test_no_real_time_kernel_refuses_with_a_hint(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    bench.arm.realtime_kernel = False
    with caplog.at_level(logging.ERROR):
        assert bench.adapter(realtime="enforce").connect() is False
    assert "RealtimeException" in caplog.text and "realtime='ignore'" in caplog.text
    assert "brakes released and FCI active" in caplog.text


def test_an_arm_that_does_not_answer_fails_connect(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    bench.arm.refuse = True
    with caplog.at_level(logging.ERROR):
        adapter = bench.adapter()
        assert adapter.connect() is False
    assert adapter.is_connected() is False
    assert "NetworkException" in caplog.text


def test_a_robot_system_too_old_is_told_to_update(bench: Bench, monkeypatch: pytest.MonkeyPatch,
                                                  caplog: pytest.LogCaptureFixture) -> None:
    def old(*args: Any, **kwargs: Any) -> None:
        raise fake_franky.IncompatibleVersionException("libfranka: Incompatible library version (server version: 6)")

    monkeypatch.setattr(sys.modules["franky"], "Robot", old)
    with caplog.at_level(logging.ERROR):
        assert bench.adapter().connect() is False
    assert ("This FR3 driver needs robot system 5.9.0 or later (libfranka 0.18 or newer). Update the arm in the "
            "maker's web interface.") in caplog.text
    bench.recorder.assert_still_since(0)


def test_no_hand_leaves_the_arm_running_and_the_gripper_calls_false(bench: Bench) -> None:
    bench.arm.no_hand = True
    adapter = bench.connected()
    assert adapter.has_hand() is False
    mark = bench.recorder.mark()
    assert adapter.gripper_open() is False and adapter.gripper_close() is False
    assert adapter.gripper_get_width() == 0.0
    assert bench.recorder.since(mark) == []
    assert adapter.move_joints(NEAR, 1.0) is True


@pytest.mark.parametrize("settings", [
    {"host": ""}, {"realtime": "on"}, {"dynamics": 0.0}, {"dynamics": 0.31}, {"dynamics": -0.1},
    {"dynamics": float("inf")}, {"dynamics": True},
])
def test_bad_settings_are_refused(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        FrankaFR3Adapter(**{"host": HOST, **settings})


def test_dynamics_may_be_up_to_three_tenths() -> None:
    assert FrankaFR3Adapter(host=HOST, dynamics=0.3).dynamics == 0.3
    assert FrankaFR3Adapter(host=f"  {HOST} ").host == HOST


def test_a_joint_move_sends_radians_and_speed_as_the_motion_s_factor(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(NEAR, 0.8) is True
    [move] = bench.sent("move")
    assert move.args == ("JointMotion", NEAR)
    assert move.kwargs == {"relative_dynamics_factor": 0.8}
    assert adapter.get_joint_positions() == pytest.approx(NEAR, abs=1e-9)
    frame = adapter.get_telemetry()
    assert frame.robot == "franka_fr3" and frame.joints == pytest.approx(NEAR, abs=1e-9)
    assert len(frame.pose) == 7 and frame.is_moving is False


def test_the_arm_runs_at_speed_times_dynamics(bench: Bench) -> None:
    # The stand-in moves as franky would: joint 2 (1 rad/s in the rectangular set) at 0.5 * 0.2 of it.
    bench.arm.speedup = 1.0
    adapter = bench.connected(dynamics=0.2)
    target = list(bench.arm.q)
    target[1] += 0.05
    began = time.monotonic()
    assert adapter.move_joints(target, 0.5) is True
    took = time.monotonic() - began
    assert 0.05 / (1.0 * 0.5 * 0.2) - 0.05 <= took <= 1.0        # 0.5 s, and some for a busy computer


@pytest.mark.parametrize("speed", [0.0, -0.1, 1.01, float("nan")])
def test_a_speed_outside_zero_to_one_is_refused(bench: Bench, speed: float) -> None:
    adapter = bench.connected()
    with pytest.raises(ValueError, match="speed"):
        adapter.move_joints(NEAR, speed)
    assert bench.sent("move") == []


def test_a_target_past_a_limit_never_leaves_the_driver(bench: Bench) -> None:
    adapter = bench.connected()
    past = list(franka.HOME_RAD)
    past[3] = franka.JOINT_LIMITS_RAD[3][1] + 0.01
    with pytest.raises(ValueError, match="joint 3"):
        adapter.move_joints(past)
    assert bench.sent("move") == []


def test_a_move_far_too_slow_is_refused_before_it_is_sent(bench: Bench) -> None:
    adapter = bench.connected(dynamics=0.01)
    with pytest.raises(ValueError, match="would take about"):
        adapter.move_joints(FAR, 0.01)
    assert bench.sent("move") == []


def test_a_pose_move_sends_metres_a_quaternion_and_tip_speed(bench: Bench) -> None:
    adapter = bench.connected(dynamics=0.2)
    goal = (0.4, 0.1, 0.4)
    turned = (0.0, 1.0, 0.0, 0.0)
    assert adapter.move_to_pose(goal, turned, speed=0.3) is True
    [move] = bench.sent("move")
    assert move.args[0] == "CartesianMotion"
    assert move.args[1] == pytest.approx(goal) and move.args[2] == pytest.approx(turned)
    # 0.3 m/s of franky's 3.0 m/s at dynamics 0.2: a factor of 0.5.
    assert move.kwargs["relative_dynamics_factor"] == pytest.approx(0.5)
    position, quaternion = adapter.get_end_effector_pose()
    assert list(position) == pytest.approx(goal) and abs(quaternion[1]) == pytest.approx(1.0)


def test_a_pose_move_faster_than_the_dynamics_allow_is_capped(bench: Bench) -> None:
    adapter = bench.connected(dynamics=0.1)
    assert adapter.move_to_pose((0.35, 0.0, 0.45), speed=5.0) is True
    assert bench.sent("move")[0].kwargs["relative_dynamics_factor"] == 1.0


def test_a_pose_move_with_no_orientation_keeps_the_present_one(bench: Bench) -> None:
    adapter = bench.connected()
    _, before = adapter.get_end_effector_pose()
    assert adapter.move_to_pose((0.35, 0.05, 0.45)) is True
    assert bench.sent("move")[0].args[2] == pytest.approx(list(before))


def test_a_pose_the_arm_cannot_reach_is_a_false(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    bench.arm.reach_m = 0.5
    adapter = bench.connected()
    with caplog.at_level(logging.ERROR):
        assert adapter.move_to_pose((0.6, 0.0, 0.3)) is False
    assert "ControlException" in caplog.text
    assert adapter.is_in_error() is True
    assert adapter.get_robot_mode() == "Reflex"
    assert adapter.move_joints(NEAR, 1.0) is False
    assert adapter.recover_from_errors() is True
    assert adapter.move_joints(NEAR, 1.0) is True


@pytest.mark.parametrize(("position", "match"), [((2.0, 0.0, 0.5), "reach"), ((0.3, 0.0, -0.01), "below")])
def test_a_pose_out_of_bounds_is_refused_before_it_is_sent(bench: Bench, position: tuple, match: str) -> None:
    adapter = bench.connected()
    with pytest.raises(ValueError, match=match):
        adapter.move_to_pose(position)
    assert bench.sent("move") == []


def test_move_to_home_goes_to_home(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(NEAR, 1.0) is True
    assert adapter.move_to_home() is True
    assert adapter.get_joint_positions() == pytest.approx(list(franka.HOME_RAD), abs=1e-9)


def test_the_hand_opens_in_metres_and_reads_zero_to_one(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.gripper_open(0.04) is True
    assert bench.sent("gripper move_async")[0].args == (0.04, franka.GRIPPER_SPEED_M_S)
    assert adapter.gripper_get_width() == pytest.approx(0.5)
    assert adapter.gripper_open() is True
    assert bench.sent("gripper move_async")[1].args == (0.08, franka.GRIPPER_SPEED_M_S)
    assert adapter.gripper_get_width() == pytest.approx(1.0)
    assert adapter.get_telemetry().gripper == pytest.approx(0.0)          # TelemetryFrame: 0 open, 1 closed


def test_the_hand_closes_on_what_it_holds(bench: Bench) -> None:
    bench.arm.object_width = 0.03
    adapter = bench.connected()
    assert adapter.gripper_close(force=20.0) is True
    [grasp] = bench.sent("gripper grasp_async")
    assert grasp.args == (0.0, franka.GRIPPER_SPEED_M_S, 20.0)
    assert grasp.kwargs == {"epsilon_inner": 0.005, "epsilon_outer": 0.08}
    assert adapter.gripper_get_width() == pytest.approx(0.03 / 0.08)


@pytest.mark.parametrize("width", [-0.01, 0.081, float("nan")])
def test_a_width_outside_the_hand_is_refused(bench: Bench, width: float) -> None:
    adapter = bench.connected()
    with pytest.raises(ValueError, match="width"):
        adapter.gripper_open(width)
    assert bench.sent("gripper move_async") == []


def test_a_stop_ends_a_hand_move(bench: Bench) -> None:
    bench.arm.speedup = 0.02                     # the hand takes about a minute
    adapter = bench.connected()
    start = bench.arm.width
    thread, out = _in_thread(lambda: adapter.gripper_close())
    until(lambda: bench.arm.width < start, "the hand to move")
    adapter.emergency_stop()
    thread.join(2.0)
    assert not thread.is_alive() and out["result"] is False
    assert [s.what for s in bench.recorder.sent][-2:] == ["stop", "gripper stop"]


def test_a_stop_ends_a_move_and_nothing_moves_after_it(bench: Bench) -> None:
    bench.arm.speedup = 1.0
    adapter = bench.connected()
    thread, out = _in_thread(lambda: adapter.move_joints(FAR, 0.05))
    until(lambda: bench.arm.moving, "the arm to move")
    assert thread.is_alive()
    adapter.emergency_stop()
    mark = bench.recorder.mark()
    thread.join(2.0)
    assert not thread.is_alive() and out["result"] is False
    assert bench.sent("stop")
    time.sleep(0.1)
    bench.recorder.assert_still_since(mark)
    assert adapter.get_joint_positions() != pytest.approx(FAR, abs=0.01)
    assert adapter.move_joints(NEAR, 1.0) is True


@pytest.mark.parametrize("call", [
    lambda adapter: adapter.move_joints(NEAR, 1.0),
    lambda adapter: adapter.move_to_pose((0.35, 0.0, 0.45)),
], ids=["move_joints", "move_to_pose"])
def test_a_stop_during_the_read_before_a_move_ends_that_move(bench: Bench, call: Any) -> None:
    adapter = bench.connected()
    reading, release = threading.Event(), threading.Event()

    def hold() -> None:
        bench.arm.before_read = None
        reading.set()
        release.wait(5.0)

    bench.arm.before_read = hold
    thread, out = _in_thread(lambda: call(adapter))
    assert reading.wait(5.0)
    adapter.emergency_stop()
    release.set()
    thread.join(5.0)
    assert not thread.is_alive() and out["result"] is False
    assert bench.sent("move") == []


def test_the_latch_refuses_every_motion_and_connect(bench: Bench) -> None:
    adapter = bench.connected()
    adapter._stop_and_latch()
    mark = bench.recorder.mark()
    assert adapter.move_joints(NEAR) is False
    assert adapter.move_to_home() is False
    assert adapter.move_to_pose((0.35, 0.0, 0.45)) is False
    assert adapter.gripper_open() is False and adapter.gripper_close() is False
    assert adapter.recover_from_errors() is False
    adapter.disconnect()
    assert adapter.connect() is False
    bench.recorder.assert_still_since(mark)


def test_disconnect_stops_and_lets_go(bench: Bench) -> None:
    adapter = bench.connected()
    mark = bench.recorder.mark()
    adapter.disconnect()
    assert [s.what for s in bench.recorder.since(mark)] == ["stop"]
    assert adapter.is_connected() is False
    adapter.emergency_stop()
    adapter.disconnect()
    assert [s.what for s in bench.recorder.since(mark)] == ["stop"]


def test_one_move_at_a_time(bench: Bench) -> None:
    bench.arm.speedup = 1.0
    adapter = bench.connected()
    thread, _ = _in_thread(lambda: adapter.move_joints(FAR, 0.05))
    until(lambda: bench.arm.moving, "the arm to move")
    with pytest.raises(RuntimeError, match="one move at a time"):
        adapter.move_joints(NEAR)
    adapter.emergency_stop()
    thread.join(2.0)


def test_a_link_lost_before_a_move_refuses_it_and_ends_the_connection(
    bench: Bench, caplog: pytest.LogCaptureFixture,
) -> None:
    adapter = bench.connected()
    bench.arm.lost = True
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="reading the joints failed"):
        adapter.move_joints(NEAR)
    assert adapter.is_connected() is False
    assert "NetworkException" in caplog.text
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.get_telemetry()
    adapter.emergency_stop()


def test_a_link_lost_during_a_move_ends_it_and_the_connection(
    bench: Bench, caplog: pytest.LogCaptureFixture,
) -> None:
    bench.arm.speedup = 1.0
    adapter = bench.connected()
    thread, out = _in_thread(lambda: adapter.move_joints(FAR, 0.05))
    until(lambda: bench.arm.moving, "the arm to move")
    assert thread.is_alive()
    with caplog.at_level(logging.ERROR):
        bench.arm.lost = True
        thread.join(2.0)
    assert not thread.is_alive() and out["result"] is False
    assert adapter.is_connected() is False
    assert "the move ended early" in caplog.text and "NetworkException" in caplog.text
    adapter.emergency_stop()
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.move_joints(NEAR)


def test_a_failing_width_read_is_warned_once(bench: Bench, monkeypatch: pytest.MonkeyPatch,
                                             caplog: pytest.LogCaptureFixture) -> None:
    adapter = bench.connected()
    monkeypatch.setattr(type(adapter._gripper), "width", property(lambda _: (_ for _ in ()).throw(OSError("gone"))))
    with caplog.at_level(logging.DEBUG, logger=franka.__name__):
        for _ in range(3):
            assert adapter.gripper_get_width() == pytest.approx(1.0)        # the last width read
    said = [r for r in caplog.records if "width failed" in r.getMessage()]
    assert [r.levelno for r in said] == [logging.WARNING, logging.DEBUG, logging.DEBUG]


def test_the_estimates_are_in_seconds() -> None:
    assert franka.joint_move_seconds((0.5, 0, 0, 0, 0, 0, 0), 0.1) == pytest.approx(0.5 / 0.2 + 2.0 / 10.0)
    assert franka.tool_move_seconds(0.3, 0.0, 0.1) == pytest.approx(0.3 / 0.3 + 3.0 / 9.0)
    assert franka.tool_move_seconds(0.0, math.pi / 2, 0.1) == pytest.approx((math.pi / 2) / 0.25 + 2.5 / 17.0)


def test_every_move_ends_before_the_call_timeout(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = bench.connected(dynamics=0.3)
    waits: list[float] = []

    def run(motion: Any, stops: int, deadline: float) -> bool:
        waits.append(deadline - time.monotonic())
        return False

    monkeypatch.setattr(adapter, "_run", run)
    # The slowest moves a call may ask for, just under MAX_MOVE_S: 1 rad on joint 1, and 0.1 m.
    start = adapter.get_joint_positions()
    goal = [start[0] + (1.0 if start[0] < 0 else -1.0), *start[1:]]
    speed = 1.0 / (2.0 * (franka.MAX_MOVE_S - 1.0) * 0.3)
    adapter.move_joints(goal, speed)
    position, _ = adapter.get_end_effector_pose()
    adapter.move_to_pose((position[0], position[1], position[2] - 0.1), None, 0.1 / (franka.MAX_MOVE_S - 1.0))
    assert len(waits) == 2 and min(waits) > franka.MAX_MOVE_S - 5.0
    assert max(waits) <= franka.LONGEST_WAIT_S
    # A move's poll, the wait for it to settle, its stop and the answer all fit in the call's timeout.
    assert FrankaFR3Adapter.RPC_TIMEOUT_S >= franka.LONGEST_WAIT_S + franka.SETTLE_S + 20.0
