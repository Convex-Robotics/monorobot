"""The Panda driver on a stand-in for panda-python 1.1.1; its limits are the maker's FER table less 0.05 rad."""

from __future__ import annotations

import ast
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
import yaml

from monorobot.hal.adapters.franka import panda
from monorobot.hal.adapters.franka.panda import FrankaPandaAdapter
from tests.robots import fake_panda
from tests.robots.fake_panda import FakePanda
from tests.robots.fake_sdk import install_modules
from tests.robots.limits import assert_each_limit_is_refused
from tests.robots.record import Recorder

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

HOST = "172.16.0.2"
NEAR = [0.05, -0.75, 0.05, -2.30, 0.05, 1.60, 0.80]
FAR = [2.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854]
REPO = Path(__file__).resolve().parents[2]
FER_YAML = Path(panda.__file__).parent / "description" / "fer" / "joint_limits.yaml"
PAGE = "https://frankarobotics.github.io/docs/robot_specifications.html"
COMMIT = "7aeeddc449edf8d62b594f9e36a81da53e7796f9"
# Copied from the maker's page (read 2026-11-12), "Limits for Franka Emika Robot (FER)".
PAGE_Q_MAX = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)
PAGE_Q_MIN = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
PAGE_DQ_MAX = (2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100)
MOTION = {"move_to_joint_position", "move_to_pose", "automatic_error_recovery"}


@dataclass
class Bench:
    arm: FakePanda
    recorder: Recorder
    built: list[FrankaPandaAdapter]

    def adapter(self, **settings: Any) -> FrankaPandaAdapter:
        made = FrankaPandaAdapter(**{"host": HOST, "realtime": "ignore", "dynamics": 0.3, **settings})
        self.built.append(made)
        return made

    def connected(self, **settings: Any) -> FrankaPandaAdapter:
        made = self.adapter(**settings)
        assert made.connect() is True
        return made

    def sent(self, what: str) -> list[Any]:
        return [s for s in self.recorder.sent if s.what == what]


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    recorder = Recorder(fake_panda.moves)
    arm = FakePanda(recorder, speedup=20.0)
    install_modules(monkeypatch, fake_panda.modules(arm))
    monkeypatch.setattr(panda, "_system", lambda: "Linux")
    monkeypatch.setattr(panda, "_machine", lambda: "x86_64")
    found = Bench(arm, recorder, [])
    yield found
    for made in found.built:
        made.disconnect()


def _in_thread(call: Any) -> tuple[threading.Thread, dict[str, Any]]:
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", call()), daemon=True)
    thread.start()
    return thread, out


def test_the_class_imports_without_panda_python() -> None:
    code = ("import sys; import monorobot.hal.adapters.franka as f; "
            "assert 'panda_py' not in sys.modules and 'franky' not in sys.modules; "
            "print(f.FrankaPandaAdapter.__name__)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "FrankaPandaAdapter"


@pytest.mark.parametrize("system", ["Darwin", "Windows", ""])
def test_connect_refuses_off_linux_and_opens_nothing(bench: Bench, monkeypatch: pytest.MonkeyPatch, system: str,
                                                    caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(panda, "_system", lambda: system)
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
    monkeypatch.setattr(panda, "_machine", lambda: machine)
    adapter = bench.adapter()
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "a Franka arm runs from Linux on x86_64 only" in caplog.text
    assert "extra" not in caplog.text                        # installing it would not help
    assert bench.recorder.sent == []


def test_the_row_shares_the_fr3_s_family_and_extra() -> None:
    import tomllib

    from monorobot.detect.types import ROBOT_TYPES
    from monorobot.hal.registry import get_ports

    row = ROBOT_TYPES["franka_panda"]
    assert (row.family, row.extra, get_ports("franka_panda")) == ("franka", "franka", (5642, 5643))
    assert row.machines == ("x86_64",)
    assert row.works_on("Linux", "x86_64") is True
    assert row.works_on("Linux", "aarch64") is False and row.support("Linux", "aarch64") == "no"
    assert row.works_on("Darwin", "x86_64") is False and row.works_on("Darwin", "arm64") is False
    assert row.preview is True and row.tested_against == "a stand-in for panda-python 1.1.1"
    assert row.limits_source is not None
    assert PAGE in row.limits_source and COMMIT in row.limits_source and "our margin" in row.limits_source
    assert row.joints == panda.JOINT_NAMES
    assert row.stop_effect == "stops" and row.capabilities == ("arm", "gripper")
    assert (row.macos, row.linux) == ("no", "by_hand")
    assert (row.add_by_hand, row.address_kwargs, row.default_net_port) == (("address",), ("host",), None)
    # One extra for the FR3 and the Panda: the env check imports both drivers' modules, so an app may list both.
    fr3 = ROBOT_TYPES["franka_fr3"]
    assert (fr3.family, fr3.extra) == ("franka", "franka")
    assert (fr3.machines, fr3.macos, fr3.linux) == (row.machines, row.macos, row.linux)
    from monorobot.packaging import envs

    assert envs.DRIVER_MODULES["franka"] == ("franky", "panda_py")
    assert "franka_panda" not in envs.DRIVER_MODULES
    extras = tomllib.loads((REPO / "pyproject.toml").read_text("utf-8"))["project"]["optional-dependencies"]
    assert "franka_panda" not in extras
    assert extras["franka"] == ["franky-control==2.0.0; sys_platform == 'linux' and platform_machine == 'x86_64'",
                                "panda-python==1.1.1; sys_platform == 'linux' and platform_machine == 'x86_64'"]


def test_connect_without_panda_python_installed_names_the_extra(bench: Bench, monkeypatch: pytest.MonkeyPatch,
                                                               caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setitem(sys.modules, "panda_py", None)          # import panda_py raises ImportError
    with caplog.at_level(logging.ERROR):
        assert bench.adapter().connect() is False
    assert "franka extra" in caplog.text and "Linux x86_64" in caplog.text


def test_connect_opens_the_panda_and_the_hand_and_moves_nothing(bench: Bench) -> None:
    adapter = bench.connected(dynamics=0.2, realtime="enforce")
    assert [(s.args, s.kwargs) for s in bench.sent("Panda")] == [((HOST,), {"realtime_config": "kEnforce"})]
    assert [s.args for s in bench.sent("Gripper")] == [(HOST,)]
    bench.recorder.assert_still_since(0)
    assert adapter.is_connected() and adapter.has_hand()
    assert adapter.get_robot_mode() == "Idle" and adapter.is_in_error() is False
    assert adapter.get_server_version() == 5


def test_realtime_ignore_is_passed_on(bench: Bench) -> None:
    bench.connected(realtime="ignore")
    assert bench.sent("Panda")[0].kwargs["realtime_config"] == "kIgnore"


def test_no_real_time_kernel_refuses_with_a_hint(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    bench.arm.realtime_kernel = False
    with caplog.at_level(logging.ERROR):
        assert bench.adapter(realtime="enforce").connect() is False
    assert "realtime='ignore'" in caplog.text and "brakes released and FCI active" in caplog.text


def test_an_arm_that_does_not_answer_fails_connect(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    bench.arm.refuse = True
    with caplog.at_level(logging.ERROR):
        adapter = bench.adapter()
        assert adapter.connect() is False
    assert adapter.is_connected() is False
    assert "Connection timeout" in caplog.text


@pytest.mark.parametrize("server", [4, 6, 10])
def test_a_robot_system_of_another_version_is_told_to_update(bench: Bench, server: int,
                                                             caplog: pytest.LogCaptureFixture) -> None:
    bench.arm.server_version = server
    with caplog.at_level(logging.ERROR):
        assert bench.adapter().connect() is False
    assert ("This Panda driver needs robot system 4.2.1 or later (libfranka 0.9). Update the arm, or for an FR3 "
            "use the FR3 type.") in caplog.text
    bench.recorder.assert_still_since(0)


def test_an_arm_in_error_connects_and_says_how_to_clear_it(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    bench.arm.errors = ["joint_position_limits_violation"]
    bench.arm.mode = "Reflex"
    with caplog.at_level(logging.WARNING):
        adapter = bench.connected()
    assert "recover_from_errors()" in caplog.text
    assert adapter.is_in_error() is True and adapter.get_robot_mode() == "Reflex"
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
        FrankaPandaAdapter(**{"host": HOST, **settings})


def test_desk_is_never_used() -> None:
    tree = ast.parse(Path(panda.__file__).read_text(encoding="utf-8"))
    names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
    assert "Desk" not in names


@pytest.mark.parametrize("mode", ["Other", "Move", "Guiding", "Reflex", "UserStopped", "AutomaticErrorRecovery"])
def test_every_mode_but_idle_refuses_a_move_and_sends_nothing(bench: Bench, mode: str,
                                                             caplog: pytest.LogCaptureFixture) -> None:
    adapter = bench.connected()
    bench.arm.mode = mode
    mark = bench.recorder.mark()
    with caplog.at_level(logging.ERROR):
        assert adapter.move_joints(NEAR, 1.0) is False
        assert adapter.move_to_pose((0.3, 0.0, 0.5), speed=0.1) is False
        assert adapter.move_to_home() is False
    assert [s.what for s in bench.recorder.since(mark)] == []
    assert panda.MODE_WORDS[mode] in caplog.text


def test_an_error_while_idle_refuses_a_move_and_sends_nothing(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    adapter = bench.connected()
    bench.arm.errors = ["cartesian_reflex"]
    mark = bench.recorder.mark()
    with caplog.at_level(logging.ERROR):
        assert adapter.move_joints(NEAR, 1.0) is False
        assert adapter.move_to_pose((0.3, 0.0, 0.5), speed=0.1) is False
    assert bench.recorder.since(mark) == []
    assert "cartesian_reflex" in caplog.text and "recover_from_errors()" in caplog.text


def test_recover_from_errors_is_the_one_way_to_clear_an_error(bench: Bench) -> None:
    adapter = bench.connected()
    bench.arm.errors, bench.arm.mode = ["cartesian_reflex"], "Reflex"
    assert adapter.move_joints(NEAR, 1.0) is False
    assert bench.sent("automatic_error_recovery") == []
    assert adapter.recover_from_errors() is True
    assert len(bench.sent("automatic_error_recovery")) == 1
    assert adapter.move_joints(NEAR, 1.0) is True


def test_a_joint_move_sends_radians_and_speed_times_dynamics(bench: Bench) -> None:
    adapter = bench.connected(dynamics=0.2)
    assert adapter.move_joints(NEAR, 0.5) is True
    [sent] = bench.sent("move_to_joint_position")
    assert sent.args == (NEAR,)
    assert sent.kwargs["speed_factor"] == pytest.approx(0.1)


@pytest.mark.parametrize("dynamics", [0.05, 0.1, 0.3])
def test_the_speed_factor_is_never_above_dynamics_nor_three_tenths(bench: Bench, dynamics: float) -> None:
    adapter = bench.connected(dynamics=dynamics)
    assert adapter.move_joints(NEAR, 1.0) is True
    assert adapter.move_to_pose((0.35, 0.05, 0.45), speed=100.0) is True
    factors = [s.kwargs["speed_factor"] for s in bench.recorder.sent if s.what in MOTION]
    assert len(factors) == 2
    assert all(f <= dynamics + 1e-12 and f <= 0.3 for f in factors)


@pytest.mark.parametrize("speed", [-0.1, 0.0, 1.5, float("nan")])
def test_a_speed_outside_zero_to_one_is_refused(bench: Bench, speed: float) -> None:
    adapter = bench.connected()
    with pytest.raises(ValueError):
        adapter.move_joints(NEAR, speed)
    bench.recorder.assert_still_since(0)


def test_a_speed_below_panda_python_s_floor_is_refused_before_it_is_sent(bench: Bench) -> None:
    adapter = bench.connected(dynamics=0.01)
    with pytest.raises(ValueError, match="too slow"):
        adapter.move_joints(NEAR, 0.05)                      # 0.0005, below panda-python's 0.001
    with pytest.raises(ValueError, match="too slow"):
        adapter.move_to_pose((0.35, 0.05, 0.45), speed=0.001)
    bench.recorder.assert_still_since(0)


@pytest.mark.parametrize("speed", [0.05, 0.1, 0.25])
def test_a_diagonal_keeps_the_tip_at_or_below_the_asked_speed(bench: Bench, speed: float) -> None:
    adapter = bench.connected(dynamics=0.3)
    step = 0.05
    start = fake_panda.START_XYZ
    goal = (start[0] + step, start[1] + step, start[2] - step)
    assert adapter.move_to_pose(goal, speed=speed) is True
    [sent] = bench.sent("move_to_pose")
    factor = sent.kwargs["speed_factor"]
    # Each axis is planned at 1.7 m/s times the factor, so a diagonal with equal steps runs at sqrt(3) times that.
    assert factor * 1.7 * math.sqrt(3.0) <= speed + 1e-12
    assert factor == pytest.approx(speed / (1.7 * math.sqrt(3.0)))
    assert sent.args[0] == pytest.approx(list(goal))


def test_a_tip_speed_past_the_dynamics_is_capped_at_the_dynamics(bench: Bench) -> None:
    assert panda.tip_speed_factor(10.0, 0.1) == 0.1
    assert panda.tip_speed_factor(0.1, 0.3) == pytest.approx(0.1 / (1.7 * math.sqrt(3.0)))


def test_a_pose_move_with_no_orientation_keeps_the_present_one(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_to_pose((0.35, 0.0, 0.45), speed=0.2) is True
    [sent] = bench.sent("move_to_pose")
    assert [abs(c) for c in sent.args[1]] == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-9)


@pytest.mark.parametrize(("position", "match"), [((1.5, 0.0, 0.3), "reach"), ((0.4, 0.0, -0.01), "below")])
def test_a_pose_out_of_bounds_is_refused_before_it_is_sent(bench: Bench, position: tuple, match: str) -> None:
    adapter = bench.connected()
    with pytest.raises(ValueError, match=match):
        adapter.move_to_pose(position)
    bench.recorder.assert_still_since(0)


def test_move_to_home_goes_to_home(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(NEAR, 1.0) is True
    assert adapter.move_to_home() is True
    assert adapter.get_joint_positions() == pytest.approx(list(panda.HOME_RAD))


def test_a_move_far_too_slow_is_refused_before_it_is_sent(bench: Bench) -> None:
    adapter = bench.connected(dynamics=0.01)
    with pytest.raises(ValueError, match="more than 120 s"):
        adapter.move_joints(FAR, 0.15)
    bench.recorder.assert_still_since(0)


@pytest.mark.parametrize(("off", "ok"), [(0.005, True), (0.015, False)])
def test_a_joint_move_s_success_comes_from_the_state_after_it(bench: Bench, off: float, ok: bool,
                                                             caplog: pytest.LogCaptureFixture) -> None:
    adapter = bench.connected()
    bench.arm.land_off_rad = off
    with caplog.at_level(logging.ERROR):
        assert adapter.move_joints(NEAR, 1.0) is ok
    assert ("from the target" in caplog.text) is not ok
    # panda-python's own relative check is set wide; ours decides.
    assert bench.sent("move_to_joint_position")[0].kwargs["success_threshold"] == 1.0


@pytest.mark.parametrize(("off", "ok"), [(0.005, True), (0.015, False)])
def test_a_pose_move_s_success_comes_from_the_state_after_it(bench: Bench, off: float, ok: bool) -> None:
    adapter = bench.connected()
    bench.arm.land_off_m = off
    assert adapter.move_to_pose((0.35, 0.05, 0.45), speed=0.2) is ok


def test_a_move_panda_python_calls_failed_is_false(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = bench.connected()
    monkeypatch.setattr(bench.arm, "move_joints", lambda *a, **k: False)
    assert adapter.move_joints(NEAR, 1.0) is False


def test_a_stop_from_another_thread_ends_a_move_and_nothing_moves_after_it(bench: Bench) -> None:
    adapter = bench.connected()
    thread, out = _in_thread(lambda: adapter.move_joints(FAR, 0.05))
    bench.recorder.wait_for(lambda s: s.what == "move_to_joint_position")
    time.sleep(0.1)
    adapter.emergency_stop()
    mark = bench.recorder.mark()
    thread.join(2.0)
    assert not thread.is_alive() and out["result"] is False
    time.sleep(0.1)
    assert [s.what for s in bench.recorder.since(mark) if s.moves] == []
    assert bench.sent("stop")


def test_a_stop_before_panda_python_starts_its_loop_is_sent_again(bench: Bench,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = bench.connected()
    started = threading.Event()
    real = bench.arm.move_joints

    def late(*args: Any, **kwargs: Any) -> bool:
        started.set()
        time.sleep(0.2)                  # the stop lands here, before the loop: the fake forgets it as it starts
        return real(*args, **kwargs)

    monkeypatch.setattr(bench.arm, "move_joints", late)
    thread, out = _in_thread(lambda: adapter.move_joints(FAR, 0.05))
    assert started.wait(2.0)
    adapter.emergency_stop()
    thread.join(3.0)
    assert not thread.is_alive() and out["result"] is False
    assert len(bench.sent("stop")) >= 2


def test_a_stop_during_the_read_before_a_move_ends_that_move(bench: Bench) -> None:
    adapter = bench.connected()
    reading, release = threading.Event(), threading.Event()

    def hold() -> None:
        if threading.current_thread().name == "mover":
            reading.set()
            release.wait(2.0)

    bench.arm.before_read = hold
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", adapter.move_joints(NEAR, 1.0)),
                              name="mover", daemon=True)
    thread.start()
    assert reading.wait(2.0)
    adapter.emergency_stop()
    release.set()
    thread.join(2.0)
    assert out["result"] is False
    assert bench.sent("move_to_joint_position") == []


def test_an_overdue_move_is_stopped(bench: Bench, monkeypatch: pytest.MonkeyPatch,
                                    caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(panda, "LONGEST_WAIT_S", 0.3)
    adapter = bench.connected()
    with caplog.at_level(logging.ERROR):
        assert adapter.move_joints(FAR, 0.05) is False
    assert "took too long" in caplog.text and bench.sent("stop")


def test_the_latch_refuses_every_motion_and_connect(bench: Bench) -> None:
    adapter = bench.connected()
    adapter._stop_and_latch()
    mark = bench.recorder.mark()
    assert adapter.move_joints(NEAR, 1.0) is False
    assert adapter.move_to_pose((0.35, 0.0, 0.45)) is False
    assert adapter.gripper_open() is False and adapter.gripper_close() is False
    assert adapter.recover_from_errors() is False
    assert bench.recorder.since(mark) == []
    adapter.disconnect()
    assert adapter.connect() is False


def test_disconnect_stops_and_lets_go(bench: Bench) -> None:
    adapter = bench.connected()
    adapter.disconnect()
    assert bench.sent("stop") and adapter.is_connected() is False


def test_one_move_at_a_time(bench: Bench) -> None:
    adapter = bench.connected()
    thread, _out = _in_thread(lambda: adapter.move_joints(FAR, 0.05))
    bench.recorder.wait_for(lambda s: s.what == "move_to_joint_position")
    with pytest.raises(RuntimeError, match="one move at a time"):
        adapter.move_joints(NEAR, 1.0)
    adapter.emergency_stop()
    thread.join(2.0)


def test_reads_answer_during_a_move(bench: Bench) -> None:
    adapter = bench.connected()
    thread, _out = _in_thread(lambda: adapter.move_joints(FAR, 0.05))
    bench.recorder.wait_for(lambda s: s.what == "move_to_joint_position")
    time.sleep(0.05)
    first = adapter.get_telemetry()
    time.sleep(0.1)
    second = adapter.get_telemetry()
    assert first.is_moving and second.is_moving
    assert second.joints[0] > first.joints[0]
    adapter.emergency_stop()
    thread.join(2.0)


def test_a_second_move_after_the_first_is_sent(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(NEAR, 1.0) is True
    assert bench.arm.controller_running is False
    assert adapter.get_robot_mode() == "Idle"
    assert adapter.move_joints(list(fake_panda.START_Q), 1.0) is True
    assert adapter.move_to_pose((0.35, 0.05, 0.45), speed=0.2) is True
    assert len(bench.sent("move_to_joint_position")) == 2 and len(bench.sent("move_to_pose")) == 1


def test_a_move_after_a_stopped_one_is_sent(bench: Bench) -> None:
    adapter = bench.connected()
    thread, out = _in_thread(lambda: adapter.move_joints(FAR, 0.05))
    bench.recorder.wait_for(lambda s: s.what == "move_to_joint_position")
    time.sleep(0.1)
    adapter.emergency_stop()
    thread.join(2.0)
    assert out["result"] is False
    assert bench.arm.controller_running is False
    time.sleep(panda.KEEP_STOPPING_S)                 # the repeated stop has long ended
    assert adapter.move_joints(NEAR, 1.0) is True


def test_recover_from_errors_after_a_move_reads_the_arm_afresh(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(NEAR, 1.0) is True
    bench.arm.errors = ["cartesian_reflex"]
    bench.arm.mode = "Reflex"
    assert adapter.is_in_error() is True
    assert adapter.recover_from_errors() is True
    assert adapter.move_joints(list(fake_panda.START_Q), 1.0) is True


def test_readings_between_moves_are_fresh(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(NEAR, 1.0) is True
    bench.arm.q = [v + 0.1 for v in NEAR]             # the owner guides the arm by hand
    bench.arm.mode = "Guiding"
    frame = adapter.get_telemetry()
    assert frame.joints == pytest.approx([v + 0.1 for v in NEAR]) and frame.is_moving is False
    assert adapter.get_robot_mode() == "Guiding"


def test_a_move_right_after_a_stopped_one_is_not_stopped(bench: Bench) -> None:
    adapter = bench.connected()
    thread, out = _in_thread(lambda: adapter.move_joints(FAR, 0.05))
    bench.recorder.wait_for(lambda s: s.what == "move_to_joint_position")
    time.sleep(0.1)
    adapter.emergency_stop()
    thread.join(2.0)
    assert out["result"] is False
    stops = len(bench.sent("stop"))
    # Sent while the first move's repeated stop is still running and could catch this one.
    assert adapter.move_joints(list(fake_panda.START_Q), 0.2) is True
    assert len(bench.sent("stop")) == stops


def test_a_link_lost_ends_the_connection(bench: Bench) -> None:
    adapter = bench.connected()
    bench.arm.lost = True
    with pytest.raises(RuntimeError, match="reading the state failed"):
        adapter.move_joints(NEAR, 1.0)
    assert adapter.is_connected() is False
    assert bench.sent("move_to_joint_position") == []


def test_the_hand_opens_in_metres_and_reads_zero_to_one(bench: Bench) -> None:
    adapter = bench.connected()
    bench.arm.width = 0.0
    assert adapter.gripper_open(0.04) is True
    [sent] = bench.sent("gripper move")
    assert sent.args == (0.04, panda.GRIPPER_SPEED_M_S)
    assert adapter.gripper_get_width() == pytest.approx(0.5)


def test_the_hand_closes_on_what_it_holds(bench: Bench) -> None:
    adapter = bench.connected()
    bench.arm.object_width = 0.03
    assert adapter.gripper_close(20.0) is True
    [sent] = bench.sent("gripper grasp")
    assert sent.args == (0.0, panda.GRIPPER_SPEED_M_S, 20.0)
    assert adapter.gripper_get_width() == pytest.approx(0.03 / 0.08)


@pytest.mark.parametrize("width", [-0.01, 0.09, float("nan")])
def test_a_width_outside_the_hand_is_refused(bench: Bench, width: float) -> None:
    adapter = bench.connected()
    with pytest.raises(ValueError):
        adapter.gripper_open(width)


def test_a_stop_ends_a_hand_move(bench: Bench) -> None:
    bench.arm.speedup = 0.5
    adapter = bench.connected()
    bench.arm.width = 0.0
    thread, out = _in_thread(adapter.gripper_open)
    bench.recorder.wait_for(lambda s: s.what == "gripper move")
    adapter.emergency_stop()
    thread.join(2.0)
    assert out["result"] is False and bench.sent("gripper stop")


def test_the_table_is_the_maker_s_page() -> None:
    assert panda.FER_TABLE_RAD == tuple(zip(PAGE_Q_MIN, PAGE_Q_MAX, strict=True))
    assert panda.FER_TABLE_SPEEDS_RAD_S == PAGE_DQ_MAX


def test_the_limits_are_the_vendored_yaml_less_our_margin() -> None:
    limits = yaml.safe_load(FER_YAML.read_text(encoding="utf-8"))
    assert list(limits) == [f"joint{i}" for i in range(1, 8)]
    for i, name in enumerate(limits):
        entry = limits[name]["limit"]
        assert (entry["lower"], entry["upper"]) == panda.FER_TABLE_RAD[i], name
        assert entry["velocity"] == panda.FER_TABLE_SPEEDS_RAD_S[i], name
        lo, hi = panda.JOINT_LIMITS_RAD[i]
        assert lo == pytest.approx(entry["lower"] + 0.05, abs=1e-12), name
        assert hi == pytest.approx(entry["upper"] - 0.05, abs=1e-12), name
    assert panda.MARGIN_RAD == 0.05
    caps = FrankaPandaAdapter.CAPABILITIES
    assert list(zip(caps["joint_limits_lo"], caps["joint_limits_hi"], strict=True)) == list(panda.JOINT_LIMITS_RAD)


def test_the_vendored_file_is_the_downloaded_one() -> None:
    import hashlib

    lines = (FER_YAML.parent / "SOURCE.txt").read_text(encoding="utf-8").splitlines()
    assert any(COMMIT in line for line in lines)
    [digest] = [line.split()[1] for line in lines if line.strip().startswith("joint_limits.yaml")]
    assert hashlib.sha256(FER_YAML.read_bytes()).hexdigest() == digest
    assert (FER_YAML.parent.parent / "LICENSE").is_file() and (FER_YAML.parent.parent / "NOTICE").is_file()


def test_one_degree_past_each_limit_is_refused() -> None:
    assert_each_limit_is_refused(FrankaPandaAdapter, list(panda.HOME_RAD))


def test_one_degree_past_each_limit_never_leaves_the_driver(bench: Bench) -> None:
    adapter = bench.connected()
    for i, (lo, hi) in enumerate(panda.JOINT_LIMITS_RAD):
        for past in (lo - math.radians(1.0), hi + math.radians(1.0)):
            target = list(panda.HOME_RAD)
            target[i] = past
            with pytest.raises(ValueError, match=f"joint {i} "):
                adapter.move_joints(target, 0.5)
    bench.recorder.assert_still_since(0)


def test_home_is_inside_the_limits() -> None:
    for value, (lo, hi) in zip(panda.HOME_RAD, panda.JOINT_LIMITS_RAD, strict=True):
        assert lo < value < hi


def test_notice_attributes_the_panda_s_files_and_library() -> None:
    notice = (REPO / "NOTICE").read_text(encoding="utf-8")
    assert "Vendored: monorobot/hal/adapters/franka/description/fer/" in notice
    entry = notice[notice.index("panda-python 1.1.1"):].split("\n\n")[0]
    assert "Apache License 2.0" in entry and "`franka` extra" in entry and "never bundled" in entry
