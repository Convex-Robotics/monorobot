"""The NAO 6 driver on the fake ``qi`` of ``tests/robots/fake_nao.py`` (no LibQi, no robot)."""

from __future__ import annotations

import ast
import logging
import math
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.aldebaran_nao import NaoAdapter
from monorobot.hal.adapters.aldebaran_nao import adapter as nao
from monorobot.hal.base import HumanoidArmReader, LeggedHumanoidRobot
from monorobot.hal.safety import SafetyMonitor, SafetyViolation
from monorobot.hal.supervisor import serialize_adapter_kwargs
from tests.robots.fake_nao import FakeNao, limp, quick
from tests.robots.limits import ONE_DEGREE

pytestmark = pytest.mark.unit

# The maker's NAO 6 joint page: (lower, upper) radians.
MAKER_LIMITS = {
    "LShoulderPitch": (-2.0857, 2.0857), "LShoulderRoll": (-0.3142, 1.3265), "LElbowYaw": (-2.0857, 2.0857),
    "LElbowRoll": (-1.5446, -0.0349), "LWristYaw": (-1.8238, 1.8238),
    "RShoulderPitch": (-2.0857, 2.0857), "RShoulderRoll": (-1.3265, 0.3142), "RElbowYaw": (-2.0857, 2.0857),
    "RElbowRoll": (0.0349, 1.5446), "RWristYaw": (-1.8238, 1.8238),
}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeNao]:
    found = FakeNao().install(monkeypatch)
    quick(monkeypatch)
    yield found
    found.release()


def _connected(**settings: object) -> NaoAdapter:
    adapter = NaoAdapter(**{"ip": "127.0.0.1", **settings})
    assert adapter.connect() is True
    return adapter


@pytest.fixture
def robot(fake: FakeNao) -> Iterator[NaoAdapter]:
    adapter = _connected()
    yield adapter
    adapter.disconnect()


def _wait_for(test, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if test():
            return
        time.sleep(0.01)
    raise AssertionError("the fake never saw it")


def _after(fake: FakeNao, mark: int) -> list[str]:
    return [s.what for s in fake.recorder.since(mark)]


def test_the_nao_row_is_a_preview_humanoid_on_the_qi_wheels() -> None:
    row = ROBOT_TYPES["aldebaran_nao6"]
    assert (row.family, row.kind, row.maker, row.connect, row.stop_effect) == (
        "aldebaran_nao", "humanoid", "Aldebaran", "network", "stops")
    assert row.preview is True and row.tested_against and "joints_naov6" in row.limits_source
    assert row.joints == nao.ARM_JOINTS
    assert row.address_kwargs == ("ip", "port") and row.default_net_port == 9559
    from monorobot.hal import registry

    assert registry.PORT_REGISTRY["aldebaran_nao6"] == (5780, 5781)


@pytest.mark.parametrize("slug", ["aldebaran_nao6", "softbank_pepper"])
def test_both_rows_name_the_machines_and_python_of_qi_3_1_5(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    assert row.machines_by_os == (("Darwin", ("arm64",)), ("Linux", ("x86_64",)))
    assert row.python_below == (3, 13)
    assert row.runs_on() == ("macOS arm64", "Linux x86_64")
    assert row.works_on("Darwin", "arm64", (3, 12)) and row.works_on("Linux", "x86_64", (3, 12))
    assert not row.works_on("Darwin", "x86_64", (3, 12))
    assert not row.works_on("Linux", "aarch64", (3, 12))
    assert not row.works_on("Darwin", "arm64", (3, 13))


def test_the_extra_pins_qi_3_1_5_with_its_wheels_markers() -> None:
    import tomllib

    pyproject = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text(encoding="utf-8"))
    (line,) = pyproject["project"]["optional-dependencies"]["aldebaran_nao"]
    assert line.startswith("qi==3.1.5; python_version < '3.13'")
    assert "sys_platform == 'darwin' and platform_machine == 'arm64'" in line
    assert "sys_platform == 'linux' and platform_machine == 'x86_64'" in line


def test_it_is_a_walking_humanoid_with_read_only_arms() -> None:
    assert issubclass(NaoAdapter, LeggedHumanoidRobot)
    assert not hasattr(NaoAdapter, "move_joints") and not hasattr(NaoAdapter, "move_to_pose")
    assert "main_arm" not in NaoAdapter.CAPABILITIES


def test_the_limits_are_the_maker_s() -> None:
    assert nao.JOINT_LIMITS == MAKER_LIMITS
    caps = NaoAdapter.CAPABILITIES
    assert caps["joint_limits_lo"] == [MAKER_LIMITS[j][0] for j in nao.ARM_JOINTS]
    assert caps["joint_limits_hi"] == [MAKER_LIMITS[j][1] for j in nao.ARM_JOINTS]
    for side, joints in (("left", nao.LEFT_ARM_JOINTS), ("right", nao.RIGHT_ARM_JOINTS)):
        assert caps["arms"][side]["joint_limits_lo"] == [MAKER_LIMITS[j][0] for j in joints]
        assert caps["arms"][side]["joint_limits_hi"] == [MAKER_LIMITS[j][1] for j in joints]


def test_the_right_arm_mirrors_the_left_rolls() -> None:
    for joint in ("ShoulderRoll", "ElbowRoll"):
        lo, hi = MAKER_LIMITS[f"L{joint}"]
        assert MAKER_LIMITS[f"R{joint}"] == (-hi, -lo)


@pytest.mark.parametrize("side", ["left", "right"])
def test_each_arm_limit_is_checked(side: str) -> None:
    monitor = SafetyMonitor.for_adapter(NaoAdapter).for_arm(side)
    arm = NaoAdapter.CAPABILITIES["arms"][side]
    middle = [(lo + hi) / 2 for lo, hi in zip(arm["joint_limits_lo"], arm["joint_limits_hi"], strict=True)]
    monitor.validate("move_joints", {"joints": middle})
    for i in range(len(middle)):
        for past in (arm["joint_limits_lo"][i] - ONE_DEGREE, arm["joint_limits_hi"][i] + ONE_DEGREE):
            target = list(middle)
            target[i] = past
            with pytest.raises(SafetyViolation):
                monitor.validate("move_joints", {"joints": target})


def test_the_walk_pairs_are_our_numbers() -> None:
    assert NaoAdapter.CAPABILITIES["walk"] == {"vx": [-0.05, 0.08], "vy": [-0.04, 0.04], "vyaw": [-0.5, 0.5],
                                              "navigate_m": [0.05, 2.0]}
    assert NaoAdapter.CAPABILITIES["max_base_speed_m_s"] == 0.08
    assert NaoAdapter.CAPABILITIES["max_vyaw_rad_s"] == 0.5


def test_the_gestures_are_at_most_eight_standing_gestures() -> None:
    assert 0 < len(nao.GESTURES) <= 8
    assert all(path.startswith("animations/Stand/Gestures/") for path in nao.GESTURES.values())
    assert NaoAdapter.CAPABILITIES["extras"]["gestures"] == list(nao.GESTURES)


@pytest.mark.parametrize("settings", [{"ip": None}, {"ip": "  "}, {"ip": "1.2.3.4", "port": 0},
                                      {"ip": "1.2.3.4", "port": 70000}, {"ip": "1.2.3.4", "port": "9559"}])
def test_bad_settings_are_refused(settings: dict) -> None:
    with pytest.raises(ValueError):
        NaoAdapter(**settings)


def test_the_defaults_cross_the_process_line() -> None:
    serialize_adapter_kwargs({"ip": "10.0.0.5", "port": 9559})


def test_the_driver_never_names_a_call_that_could_make_nao_fall() -> None:
    source = Path(nao.__file__).read_text(encoding="utf-8")
    called = {node.func.attr for node in ast.walk(ast.parse(source))
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    assert not called & {"killAll", "killMove", "killTasksUsingResources", "killTask", "setStiffnesses",
                         "stiffnessInterpolation", "setFallManagerEnabled", "cancel", "stopAll"}


def test_connect_from_a_crouch_turns_life_off_keeps_the_arms_out_of_the_walk_and_stands(
        fake: FakeNao, robot: NaoAdapter) -> None:
    methods = fake.methods()
    assert methods.index("setState") < methods.index("setMoveArmsEnabled") < methods.index("wakeUp")
    assert fake.calls("setState") == [("disabled",)]
    assert fake.calls("setMoveArmsEnabled") == [(False, False)]
    assert fake.calls("goToPosture") == [("StandInit", nao.STAND_SPEED)]
    assert fake.family == "Standing" and robot.get_state()["walking_allowed"] is True
    assert fake.forbidden == []


def test_connect_with_life_already_off_does_not_set_it(fake: FakeNao) -> None:
    fake.life = "disabled"
    adapter = _connected()
    assert "setState" not in fake.methods()
    adapter.disconnect()


@pytest.mark.parametrize("family", ["Standing", "LyingBack", "LyingBelly", "Unknown"])
def test_connect_refuses_a_nao_that_is_not_sitting_or_crouched(fake: FakeNao, family: str,
                                                               caplog: pytest.LogCaptureFixture) -> None:
    fake.family = family
    with caplog.at_level(logging.ERROR):
        assert NaoAdapter(ip="127.0.0.1").connect() is False
    assert "sit or crouch NAO first, then connect" in caplog.text
    assert fake.recorder.motion_since(0) == []
    assert not {"setState", "wakeUp", "rest", "setMoveArmsEnabled"} & set(fake.methods())
    assert all(session.closed for session in fake.sessions)


@pytest.mark.parametrize("kind", ["Juliette", "Pepper"])
def test_connect_refuses_a_pepper(fake: FakeNao, kind: str, caplog: pytest.LogCaptureFixture) -> None:
    fake.robot_type = kind
    with caplog.at_level(logging.ERROR):
        assert NaoAdapter(ip="127.0.0.1").connect() is False
    assert "this is a Pepper: use the Pepper type" in caplog.text
    assert fake.recorder.motion_since(0) == [] and "rest" not in fake.methods()


def test_connect_refuses_another_robot(fake: FakeNao, caplog: pytest.LogCaptureFixture) -> None:
    fake.robot_type = "Romeo"
    with caplog.at_level(logging.ERROR):
        assert NaoAdapter(ip="127.0.0.1").connect() is False
    assert "not a NAO" in caplog.text


def test_another_naoqi_is_only_warned_of(fake: FakeNao, caplog: pytest.LogCaptureFixture) -> None:
    fake.version = "2.1.4.13"
    with caplog.at_level(logging.WARNING):
        adapter = _connected()
    assert "written for NAOqi 2.8" in caplog.text
    adapter.disconnect()


def test_connect_without_libqi_says_which_extra(monkeypatch: pytest.MonkeyPatch,
                                                caplog: pytest.LogCaptureFixture) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "qi", None)
    with caplog.at_level(logging.ERROR):
        assert NaoAdapter(ip="127.0.0.1").connect() is False
    assert "aldebaran_nao extra" in caplog.text and "Python 3.12" in caplog.text


def test_an_unreachable_nao_fails_in_words(fake: FakeNao, caplog: pytest.LogCaptureFixture) -> None:
    fake.unreachable = True
    with caplog.at_level(logging.ERROR):
        assert NaoAdapter(ip="127.0.0.1", port=9600).connect() is False
    assert "could not reach NAOqi at 127.0.0.1:9600" in caplog.text


def test_a_nao_that_does_not_stand_up_crouches_again(fake: FakeNao) -> None:
    fake.stand_ok = False
    assert NaoAdapter(ip="127.0.0.1").connect() is False
    assert fake.methods()[-1] == "rest"


def test_a_failure_before_the_wake_up_moves_nothing(fake: FakeNao) -> None:
    fake.fail["setMoveArmsEnabled"] = RuntimeError("ALMotion is busy")
    assert NaoAdapter(ip="127.0.0.1").connect() is False
    assert "wakeUp" not in fake.methods() and "rest" not in fake.methods()


def test_a_failure_after_the_wake_up_crouches_again(fake: FakeNao) -> None:
    fake.fail["goToPosture"] = RuntimeError("ALRobotPosture is busy")
    assert NaoAdapter(ip="127.0.0.1").connect() is False
    assert fake.methods()[-1] == "rest"


def test_with_the_fall_manager_off_it_connects_but_never_turns_it_on(fake: FakeNao,
                                                                      caplog: pytest.LogCaptureFixture) -> None:
    fake.fall_manager = False
    with caplog.at_level(logging.WARNING):
        adapter = _connected()
    assert "fall manager is off" in caplog.text
    with pytest.raises(RuntimeError, match="refused, nothing was sent"):
        adapter.move_base(0.05, 0.0, 0.0)
    with pytest.raises(RuntimeError, match="refused, nothing was sent"):
        adapter.gesture("hello")
    assert "moveTo" not in fake.methods() and "run" not in fake.methods()
    adapter.disconnect()
    assert fake.forbidden == []


def test_move_base_sends_one_bounded_move_to_without_waiting(fake: FakeNao, robot: NaoAdapter) -> None:
    robot.move_base(0.08, -0.04, 0.5)
    (sent,) = [s for s in fake.recorder.sent if s.what == "moveTo"]
    tick = NaoAdapter.WALK_TICK_S
    assert sent.args == pytest.approx((0.08 * tick, -0.04 * tick, 0.5 * tick))
    assert sent.kwargs == {"_async": True}
    assert fake.walks[0].isRunning()


def test_move_base_sends_nothing_more_on_its_own(fake: FakeNao, robot: NaoAdapter) -> None:
    robot.move_base(0.08, 0.0, 0.0)
    time.sleep(0.2)
    moves = fake.calls("moveTo")
    assert len(moves) == 1 and abs(moves[0][0]) <= 0.08 * NaoAdapter.WALK_TICK_S
    assert "stopMove" not in fake.methods()


def test_move_base_ten_times_a_second_is_sent_its_speed_not_ten_times_it(fake: FakeNao, robot: NaoAdapter) -> None:
    # NAOqi takes each moveTo goal from where NAO is and drops the one under way, so the goals add up to the
    # distance NAO walks, which may pass the asked speed by one tick's walk at most.
    started = time.monotonic()
    for _ in range(10):
        robot.move_base(0.08, 0.0, 0.0)
        time.sleep(0.1)
    elapsed = time.monotonic() - started
    goals = [x for x, _y, _t in fake.calls("moveTo")]
    assert len(goals) == 10 and all(0 <= x <= 0.08 * NaoAdapter.WALK_TICK_S for x in goals)
    assert sum(goals) <= 0.08 * (NaoAdapter.WALK_TICK_S + elapsed) + 1e-9


def test_every_tick_of_a_walk_to_a_point_is_bounded_and_ends_with_a_stop(fake: FakeNao, robot: NaoAdapter) -> None:
    assert robot.navigate_to(0.05, 0.0) is True
    moves = fake.calls("moveTo")
    assert moves and all(abs(x) <= 0.08 * NaoAdapter.WALK_TICK_S + 1e-9 for x, _y, _t in moves)
    _wait_for(lambda: "stopMove" in fake.methods())


def test_the_goals_of_a_walk_to_a_point_add_up_to_its_distance_at_most(fake: FakeNao, robot: NaoAdapter) -> None:
    # 0.1 m at 0.048 m/s takes about 2 s.
    assert robot.navigate_to(0.06, 0.08) is True
    moves = fake.calls("moveTo")
    assert len(moves) >= 2
    assert sum(math.hypot(x, y) for x, y, _t in moves) <= 0.1 + 1e-9
    assert all(math.hypot(x, y) <= 0.048 * NaoAdapter.WALK_TICK_S + 1e-9 for x, y, _t in moves)
    _wait_for(lambda: "stopMove" in fake.methods())


def test_the_longest_walk_to_a_point_fits_inside_the_call_timeout() -> None:
    walk = NaoAdapter.CAPABILITIES["walk"]
    longest = walk["navigate_m"][1] / (NaoAdapter.NAVIGATE_SPEED_SHARE * walk["vx"][1])
    assert longest == pytest.approx(nao.LONGEST_WALK_S) and longest > 30.0
    assert NaoAdapter.RPC_TIMEOUT_S >= longest + 10.0
    assert NaoAdapter.RPC_TIMEOUT_S >= nao.GESTURE_MAX_S + 10.0


def test_past_a_walk_pair_nothing_is_sent(fake: FakeNao, robot: NaoAdapter) -> None:
    mark = fake.recorder.mark()
    with pytest.raises(SafetyViolation):
        robot.move_base(0.09, 0.0, 0.0)
    with pytest.raises(SafetyViolation):
        robot.navigate_to(2.5, 0.0)
    assert "moveTo" not in _after(fake, mark)


@pytest.mark.parametrize("change, words", [
    (lambda f: setattr(f, "family", "Sitting"), "not standing"),
    (lambda f: setattr(f, "fall_manager", False), "fall manager is off"),
    (lambda f: setattr(f, "stiffness", 0.6), "stiffness is 0.6 or below"),
    (lambda f: setattr(f, "temperature", [1, ["LKneePitch"]]), "LKneePitch"),
])
def test_walking_and_gestures_are_refused_when_nao_cannot_walk(fake: FakeNao, robot: NaoAdapter, change, words,
                                                               caplog: pytest.LogCaptureFixture) -> None:
    change(fake)
    mark = fake.recorder.mark()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="refused, nothing was sent"):
            robot.move_base(0.05, 0.0, 0.0)
        with pytest.raises(RuntimeError, match="refused, nothing was sent"):
            robot.gesture("hello")
    assert words in caplog.text
    assert fake.recorder.motion_since(mark) == []


def test_a_hot_head_joint_does_not_stop_the_walk(fake: FakeNao, robot: NaoAdapter) -> None:
    fake.temperature = [1, ["HeadYaw"]]
    robot.move_base(0.05, 0.0, 0.0)
    assert fake.calls("moveTo")


def test_a_state_that_cannot_be_read_sends_nothing(fake: FakeNao, robot: NaoAdapter) -> None:
    fake.fail["getStiffnesses"] = RuntimeError("ALMotion is gone")
    with pytest.raises(RuntimeError, match="refused, nothing was sent"):
        robot.move_base(0.05, 0.0, 0.0)
    assert "moveTo" not in fake.methods()


def test_a_walk_nao_refused_is_said_at_the_next_call(fake: FakeNao, robot: NaoAdapter) -> None:
    robot.move_base(0.05, 0.0, 0.0)
    fake.walks[-1].finish("the robot is not in a state to walk")
    with pytest.raises(RuntimeError, match="the last walk was refused: the robot is not in a state to walk"):
        robot.move_base(0.05, 0.0, 0.0)


def test_a_gesture_plays_its_standing_animation(fake: FakeNao, robot: NaoAdapter) -> None:
    assert robot.gesture("hello") is True
    assert fake.calls("run") == [("animations/Stand/Gestures/Hey_1",)]


def test_a_gesture_outside_the_list_is_refused_and_sends_nothing(fake: FakeNao, robot: NaoAdapter) -> None:
    mark = fake.recorder.mark()
    for name in ("animations/Sit/Gestures/Hey_1", "Hey_1", "sit_down"):
        with pytest.raises(ValueError):
            robot.gesture(name)
    assert _after(fake, mark) == []


def test_a_gesture_nao_does_not_have_raises_in_words(fake: FakeNao, robot: NaoAdapter) -> None:
    fake.gesture_error = "behavior not found"
    with pytest.raises(RuntimeError, match="gesture 'hello' failed: behavior not found"):
        robot.gesture("hello")


def test_a_stop_sends_stop_move_and_nothing_else(fake: FakeNao, robot: NaoAdapter) -> None:
    robot.move_base(0.05, 0.0, 0.0)
    mark = fake.recorder.mark()
    robot.emergency_stop()
    _wait_for(lambda: "stopMove" in _after(fake, mark))
    time.sleep(0.1)
    assert _after(fake, mark) == ["stopMove"]
    assert fake.forbidden == []
    assert fake.family == "Standing"


def test_the_stop_returns_at_once_while_stop_move_waits_for_the_feet(fake: FakeNao, robot: NaoAdapter) -> None:
    fake.stop_s = 1.0
    started = time.monotonic()
    robot.emergency_stop()
    assert time.monotonic() - started < 0.05
    _wait_for(lambda: "stopMove" in fake.methods())


def test_a_started_gesture_is_not_cancelled(fake: FakeNao, robot: NaoAdapter) -> None:
    fake.gesture_s = 0.5
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", robot.gesture("hello")))
    thread.start()
    _wait_for(lambda: bool(fake.animations))
    mark = fake.recorder.mark()
    robot.emergency_stop()
    thread.join(1.0)
    assert out["result"] is False
    assert fake.animations[0].isRunning()
    _wait_for(lambda: "stopMove" in _after(fake, mark))
    time.sleep(0.1)
    assert _after(fake, mark) == ["stopMove"] and fake.forbidden == []
    _wait_for(lambda: fake.animations[0].isFinished())


def test_after_a_stop_that_does_not_latch_nothing_is_sent_while_the_gesture_still_plays(
        fake: FakeNao, robot: NaoAdapter) -> None:
    fake.gesture_s = 1.0
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", robot.gesture("hello")))
    thread.start()
    _wait_for(lambda: bool(fake.animations))
    robot.emergency_stop()
    thread.join(1.0)
    assert out["result"] is False and fake.animations[0].isRunning()
    _wait_for(lambda: "stopMove" in fake.methods())
    mark = fake.recorder.mark()
    with pytest.raises(RuntimeError, match="a gesture is still playing"):
        robot.move_base(0.05, 0.0, 0.0)
    with pytest.raises(RuntimeError, match="a gesture is still playing"):
        robot.gesture("hello")
    with pytest.raises(RuntimeError, match="a gesture is still playing"):
        robot.navigate_to(0.5, 0.0)
    assert fake.recorder.motion_since(mark) == [] and "stopMove" not in _after(fake, mark)
    _wait_for(lambda: fake.animations[0].isFinished())
    robot.move_base(0.05, 0.0, 0.0)
    assert fake.calls("moveTo")


def test_after_the_latch_no_gesture_or_walk_is_sent(fake: FakeNao, robot: NaoAdapter) -> None:
    robot._stop_and_latch()
    mark = fake.recorder.mark()
    assert robot.gesture("hello") is False
    robot.move_base(0.05, 0.0, 0.0)
    assert robot.navigate_to(0.5, 0.0) is False
    assert fake.recorder.motion_since(mark) == []
    assert robot.connect() is False


@pytest.mark.parametrize("answer", [False, RuntimeError("ALMotion is gone")])
def test_a_stop_move_that_fails_is_said_and_nothing_more_is_sent(fake: FakeNao, robot: NaoAdapter, answer,
                                                                 caplog: pytest.LogCaptureFixture) -> None:
    fake.stop_answer = answer
    mark = fake.recorder.mark()
    with caplog.at_level(logging.ERROR):
        robot.emergency_stop()
        _wait_for(lambda: "nothing more was sent" in caplog.text)
    assert _after(fake, mark) == ["stopMove"]


def test_a_stop_before_connect_and_after_disconnect_sends_nothing(fake: FakeNao) -> None:
    adapter = NaoAdapter(ip="127.0.0.1")
    adapter.emergency_stop()
    assert fake.methods() == []
    assert adapter.connect() is True
    adapter.disconnect()
    mark = fake.recorder.mark()
    adapter.emergency_stop()
    assert _after(fake, mark) == []


def test_a_stop_while_nao_wakes_up_fails_the_connect_and_crouches(fake: FakeNao, monkeypatch) -> None:
    adapter = NaoAdapter(ip="127.0.0.1")
    real = fake._ALMotion_wakeUp

    def wake_then_stop() -> None:
        real()
        adapter.emergency_stop()

    monkeypatch.setattr(fake, "_ALMotion_wakeUp", wake_then_stop)
    assert adapter.connect() is False
    assert "goToPosture" not in fake.methods() and fake.methods()[-1] == "rest"


def test_the_end_of_an_app_stops_then_crouches(fake: FakeNao) -> None:
    adapter = _connected()
    adapter.move_base(0.05, 0.0, 0.0)
    mark = fake.recorder.mark()
    adapter.disconnect()
    assert _after(fake, mark) == ["stopMove", "rest"]
    assert fake.family == "Crouching" and adapter.is_connected() is False
    assert all(session.closed for session in fake.sessions)


@pytest.mark.parametrize("how", ["emergency_stop", "_stop_and_latch"])
def test_after_a_stop_the_end_of_the_app_still_crouches(fake: FakeNao, how: str,
                                                        caplog: pytest.LogCaptureFixture) -> None:
    adapter = _connected()
    getattr(adapter, how)()
    _wait_for(lambda: "stopMove" in fake.methods())
    with caplog.at_level(logging.WARNING):
        adapter.disconnect()
    assert fake.methods()[-1] == "rest" and "NAO crouches now" in caplog.text
    assert fake.forbidden == []


def test_the_end_waits_for_a_gesture_still_playing_before_the_rest(fake: FakeNao) -> None:
    fake.gesture_s = 0.3
    adapter = _connected()
    thread = threading.Thread(target=lambda: adapter.gesture("hello"))
    thread.start()
    _wait_for(lambda: bool(fake.animations))
    adapter.emergency_stop()
    thread.join(1.0)
    adapter.disconnect()
    run_at = next(s.at for s in fake.recorder.sent if s.what == "run")
    rest_at = next(s.at for s in fake.recorder.sent if s.what == "rest")
    assert fake.animations[0].isFinished() and rest_at >= run_at + 0.25


def test_a_rest_that_fails_is_said(fake: FakeNao, caplog: pytest.LogCaptureFixture) -> None:
    adapter = _connected()
    fake.fail["rest"] = RuntimeError("ALMotion is gone")
    with caplog.at_level(logging.ERROR):
        adapter.disconnect()
    assert "NAO did not crouch" in caplog.text


def test_a_stop_never_crouches_or_changes_posture(fake: FakeNao, robot: NaoAdapter) -> None:
    mark = fake.recorder.mark()
    robot.emergency_stop()
    robot.stop_base()
    time.sleep(0.2)
    assert set(_after(fake, mark)) == {"stopMove"}


def test_a_whole_session_sends_nothing_limp(fake: FakeNao) -> None:
    adapter = _connected()
    adapter.move_base(0.05, 0.0, 0.0)
    adapter.gesture("hello")
    adapter.emergency_stop()
    adapter._stop_and_latch()
    adapter.disconnect()
    assert [s.what for s in fake.recorder.sent if limp(s.channel, s.what, s.args, s.kwargs)] == []
    assert fake.forbidden == []


def test_each_arm_is_read_from_the_sensors(fake: FakeNao, robot: NaoAdapter) -> None:
    left = robot.get_left_arm()
    assert isinstance(left, HumanoidArmReader)
    assert left.get_joint_positions() == pytest.approx([0.01, 0.02, 0.03, 0.04, 0.05])
    assert robot.get_right_arm().get_joint_positions() == pytest.approx([0.06, 0.07, 0.08, 0.09, 0.10])
    assert fake.calls("getAngles")[0] == (list(nao.LEFT_ARM_JOINTS), True)
    frame = robot.get_telemetry()
    assert frame.robot == "aldebaran_nao6" and len(frame.joints) == 10


def test_an_arm_that_cannot_be_read_raises_and_never_reads_zeros(fake: FakeNao, robot: NaoAdapter) -> None:
    fake.fail["getAngles"] = RuntimeError("ALMotion is gone")
    with pytest.raises(RuntimeError, match="could not be read"):
        robot.get_joint_positions()
    with pytest.raises(RuntimeError, match="could not be read"):
        robot.get_left_arm().get_joint_positions()


def test_the_state_has_no_fsm_and_the_battery(fake: FakeNao, robot: NaoAdapter) -> None:
    assert robot.get_state() == {"fsm_id": None, "fsm_mode": None, "walking_allowed": True, "battery_pct": 80.0}
    assert robot.get_posture_family() == "Standing"


def test_a_battery_that_cannot_be_read_is_none(fake: FakeNao, robot: NaoAdapter) -> None:
    fake.battery = RuntimeError("no ALBattery")
    assert robot.get_battery() is None and robot.get_state()["battery_pct"] is None


def test_reads_move_nothing(fake: FakeNao, robot: NaoAdapter) -> None:
    mark = fake.recorder.mark()
    robot.get_state()
    robot.get_telemetry()
    robot.get_battery()
    robot.get_posture_family()
    assert fake.recorder.motion_since(mark) == []
