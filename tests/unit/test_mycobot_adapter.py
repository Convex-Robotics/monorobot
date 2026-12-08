"""The Elephant Robotics myCobot and mechArm driver on ``FakeMyCobot``."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pytest

from monorobot.hal.adapters.elephant_mycobot import adapter as elephant
from monorobot.hal.adapters.elephant_mycobot import protocol as wire
from monorobot.hal.hold import HoldsAtStop
from tests.robots.fake_mycobot import NO_ANSWER, FakeMyCobot, FakeMyCobotPort, patch_mycobot_serial
from tests.robots.record import Recorder
from tests.robots.rigs import short_sleeps

pytestmark = pytest.mark.unit

SLUGS = sorted(elephant.ADAPTERS)
PORT = "/dev/fake-mycobot"
BENT = [0.0, -30.0, -30.0, 0.0, 0.0, 0.0]
# Poses away from the wrist's straight line, where a short line needs no fast joint.
AWAY = {"elephant_mycobot_280": [15.0, -25.0, -45.0, 20.0, 35.0, 0.0],
        "elephant_mycobot_320": [15.0, -25.0, -45.0, 20.0, 35.0, 0.0],
        "elephant_mecharm_270": [0.0, 30.0, -60.0, 0.0, 40.0, 0.0]}


@dataclass
class Bench:
    arm: FakeMyCobot
    ports: list[FakeMyCobotPort]
    recorder: Recorder
    monkeypatch: pytest.MonkeyPatch
    built: list[elephant._ElephantBase]

    def make(self, slug: str = "elephant_mycobot_280") -> elephant._ElephantBase:
        self.arm.top_deg_s = elephant.MODELS[slug].top_deg_s
        adapter = elephant.ADAPTERS[slug](port=PORT)
        self.built.append(adapter)
        return adapter

    def connected(self, slug: str = "elephant_mycobot_280") -> elephant._ElephantBase:
        adapter = self.make(slug)
        assert adapter.connect() is True
        return adapter

    def sent(self, code: int) -> list[bytes]:
        return [data for _, c, data in self.arm.received if c == code]


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    short_sleeps(monkeypatch, elephant, 0.02)
    arm = FakeMyCobot()
    recorder = Recorder.still()
    ports = patch_mycobot_serial(monkeypatch, arm, recorder)
    found = Bench(arm, ports, recorder, monkeypatch, [])
    yield found
    for adapter in found.built:
        adapter.disconnect()
    assert arm.forbidden == [], f"the driver sent {arm.forbidden}"


def test_each_class_holds_with_no_process() -> None:
    for cls in elephant.ADAPTERS.values():
        assert issubclass(cls, HoldsAtStop) and cls.HOLD_NEEDS_THE_PROCESS is False
        assert cls.CAPABILITIES["has_gripper"] is False and cls.CAPABILITIES["dof"] == 6


def test_the_port_is_required() -> None:
    for bad in ("", "  ", None, 3):
        with pytest.raises(ValueError, match="serial port"):
            elephant.MyCobot280Adapter(port=bad)  # type: ignore[arg-type]


def test_connect_opens_the_port_as_the_maker_does(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []

    class _Time:
        def sleep(self, seconds: float) -> None:
            slept.append(seconds)
            time.sleep(min(seconds, 0.02))

        def __getattr__(self, name: str):
            return getattr(time, name)

    monkeypatch.setattr(elephant, "time", _Time())
    adapter = bench.connected()
    [port] = bench.ports
    assert port.port == PORT and port.baudrate == 115200
    assert port.rts_at_open is False, "RTS is set low before the port opens"
    assert port.dtr_writes == 0, "DTR is left at pyserial's default"
    assert slept[0] == 1.5
    assert bench.arm.fresh_mode == 1
    assert adapter.get_firmware_versions() == {"system": 3.5, "basic": 1.0}
    assert bench.recorder.motion_since(0) == []


def test_connect_reads_the_versions_then_the_angles_then_sets_fresh_mode(bench: Bench) -> None:
    bench.connected()
    assert bench.arm.codes()[:4] == [wire.SOFTWARE_VERSION, wire.GET_BASIC_VERSION, wire.GET_ANGLES,
                                     wire.SET_FRESH_MODE]


@pytest.mark.parametrize(("code", "answers", "words"), [
    (wire.GET_ANGLES, (NO_ANSWER,) * 3, "did not answer the angle question"),
    (wire.GET_ANGLES, (b"",) * 3, "did not answer the angle question"),
    (wire.GET_ANGLES, (b"\xff\xff",), "with -1"),
    (wire.GET_ANGLES, (bytes(10),), "10 bytes, not 12"),
    (wire.SOFTWARE_VERSION, (NO_ANSWER,) * 3, "did not answer the system version question"),
    (wire.SOFTWARE_VERSION, (b"\xff",), "not a version"),
    (wire.GET_BASIC_VERSION, (b"\x00",), "not a version"),
])
def test_a_bad_reply_refuses_the_connect_never_zeros(bench: Bench, monkeypatch: pytest.MonkeyPatch,
                                                      caplog: pytest.LogCaptureFixture, code: int,
                                                      answers: tuple, words: str) -> None:
    monkeypatch.setattr(elephant, "ANSWER_WAIT_S", 0.05)
    bench.arm.script(code, *answers)
    adapter = bench.make()
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert adapter.is_connected() is False
    assert words in caplog.text and "Transponder" in caplog.text
    assert wire.SEND_ANGLES not in bench.arm.codes() and wire.SET_FRESH_MODE not in bench.arm.codes()
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.get_joint_positions()


def test_a_question_is_asked_again_when_no_answer_comes(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(elephant, "ANSWER_WAIT_S", 0.05)
    bench.arm.script(wire.GET_ANGLES, NO_ANSWER, NO_ANSWER)
    bench.connected()
    assert bench.arm.codes().count(wire.GET_ANGLES) == 3


def test_a_bad_reading_after_connect_raises_never_zeros(bench: Bench) -> None:
    bench.arm.angles = [10.0, 20.0, -20.0, 5.0, 5.0, 5.0]
    adapter = bench.connected()
    assert adapter.get_joint_positions() == pytest.approx([math.radians(v) for v in bench.arm.angles])
    bench.arm.script(wire.GET_ANGLES, bytes(4))
    with pytest.raises(RuntimeError, match="could not read the joints: .*4 bytes"):
        adapter.get_joint_positions()
    bench.arm.script(wire.GET_ANGLES, b"\xff\xff")
    with pytest.raises(RuntimeError, match="-1"):
        adapter.get_telemetry()
    bench.arm.script(wire.GET_ERROR_INFO, b"\x00\x00\x00")
    with pytest.raises(RuntimeError, match="error code"):
        adapter.get_error_info()


@pytest.mark.parametrize("slug", SLUGS)
def test_a_reading_past_the_limits_by_more_than_2_degrees_refuses(bench: Bench, slug: str) -> None:
    hi = math.degrees(elephant.MODELS[slug].limits_rad[0][1])
    bench.arm.angles = [hi + 1.9, 0.0, 0.0, 0.0, 0.0, 0.0]
    first = bench.make(slug)
    assert first.connect() is True
    first.disconnect()
    bench.arm.angles = [hi + 2.1, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert bench.make(slug).connect() is False


def test_an_arm_that_echoes_what_it_is_sent_still_works(bench: Bench) -> None:
    bench.arm.echo = True
    adapter = bench.connected()
    assert adapter.get_firmware_versions()["system"] == 3.5
    assert adapter.move_joints([0.1] * 6, 1.0) is True


@pytest.mark.parametrize(("speed", "number"), [(1.0, 50), (5.0, 50), (0.5, 25), (0.02, 1), (0.1, 5)])
def test_the_speed_number_is_half_the_map_at_most_and_never_faster_than_asked(speed: float, number: int) -> None:
    assert elephant.MyCobot280Adapter(port=PORT).speed_number(speed) == number


def test_a_speed_under_the_slowest_is_refused() -> None:
    adapter = elephant.MyCobot280Adapter(port=PORT)
    for bad in (0.019, 0.0, -1.0, math.nan):
        with pytest.raises(ValueError):
            adapter.speed_number(bad)


@pytest.mark.parametrize("slug", SLUGS)
def test_the_speed_map(slug: str) -> None:
    adapter = elephant.ADAPTERS[slug](port=PORT)
    assert adapter.joint_speed_deg_s(100) == {"elephant_mycobot_280": 160.0, "elephant_mycobot_320": 120.0,
                                              "elephant_mecharm_270": 120.0}[slug]
    assert adapter.CAPABILITIES["extras"]["joint_speed_deg_s"] == adapter.joint_speed_deg_s(50)


def test_move_joints_sends_one_command_and_waits_until_there(bench: Bench) -> None:
    adapter = bench.connected()
    target = [0.2, 0.3, -0.3, 0.2, 0.2, 0.2]
    assert adapter.move_joints(target, 1.0) is True
    [(angles, number)] = bench.arm.sent_angles
    assert angles == pytest.approx([math.degrees(v) for v in target], abs=0.01) and number == 50
    assert adapter.get_joint_positions() == pytest.approx(target, abs=math.radians(1.0))
    assert wire.IS_IN_POSITION in bench.arm.codes()


def test_move_joints_refuses_a_target_past_the_limits_and_sends_nothing(bench: Bench) -> None:
    adapter = bench.connected()
    lo = elephant.MODELS["elephant_mycobot_280"].limits_rad[1][0]
    with pytest.raises(ValueError, match="joint 1"):
        adapter.move_joints([0.0, lo - 0.01, 0.0, 0.0, 0.0, 0.0], 1.0)
    with pytest.raises(ValueError, match="6 numbers"):
        adapter.move_joints([0.0] * 5, 1.0)
    assert bench.arm.sent_angles == []


def test_a_move_that_does_not_get_there_reads_the_error_and_stops(bench: Bench, monkeypatch: pytest.MonkeyPatch,
                                                                    caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(elephant, "TIME_SLACK_S", 0.2)
    adapter = bench.connected()
    bench.arm.top_deg_s = 0.0
    bench.arm.error_code = 17
    with caplog.at_level(logging.ERROR):
        assert adapter.move_joints([0.1] * 6, 1.0) is False
    assert "collision protection (code 17)" in caplog.text
    codes = bench.arm.codes()
    # The stop goes out first: a stuck arm keeps pushing while its error code is asked for.
    assert codes.index(wire.STOP) < codes.index(wire.GET_ERROR_INFO)
    assert codes.count(wire.STOP) == 3


def test_move_to_home_is_the_zero_pose(bench: Bench) -> None:
    bench.arm.angles = [5.0, -5.0, 5.0, -5.0, 5.0, -5.0]
    adapter = bench.connected()
    assert adapter.move_to_home() is True
    assert bench.arm.sent_angles == [([0.0] * 6, 10)]


def _distance_to_line(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    direction = (b - a) / np.linalg.norm(b - a)
    offset = point - a
    return float(np.linalg.norm(offset - np.dot(offset, direction) * direction))


@pytest.mark.parametrize("slug", SLUGS)
def test_move_to_pose_follows_a_straight_line(bench: Bench, slug: str) -> None:
    bench.arm.angles = list(AWAY[slug])
    adapter = bench.connected(slug)
    start, _ = adapter.get_end_effector_pose()
    goal = start + np.array([0.03, 0.02, -0.03])
    assert adapter.move_to_pose(tuple(goal), None, 0.1) is True
    chain = elephant.kinematics(elephant.MODELS[slug])
    points = [chain.fk([math.radians(a) for a in angles])[:3, 3] for angles, _ in bench.arm.sent_angles]
    assert len(points) >= 2
    for point in points:
        assert _distance_to_line(point, start, goal) < elephant.POSE_TOLERANCE_M
    assert np.linalg.norm(points[-1] - goal) < elephant.POSE_TOLERANCE_M
    where, _ = adapter.get_end_effector_pose()
    assert np.linalg.norm(where - goal) < 0.01


def test_a_line_gets_the_time_limit_of_its_whole_plan(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    # Three times the plan plus 0.1 s: an arm at 40% of the speed map falls behind the points by more than a
    # fixed limit after the last point, and still ends the line well within the limit of the whole plan.
    monkeypatch.setattr(elephant, "TIME_FACTOR", 3.0)
    monkeypatch.setattr(elephant, "TIME_SLACK_S", 0.1)
    bench.arm.angles = list(AWAY["elephant_mycobot_280"])
    adapter = bench.connected()
    # Real sleeps, so the points go out at 20 Hz as on a real arm.
    monkeypatch.setattr(elephant, "time", time)
    bench.arm.top_deg_s *= 0.4
    start, _ = adapter.get_end_effector_pose()
    goal = start + np.array([0.0, 0.0, -0.05])
    assert adapter.move_to_pose(tuple(goal), None, 0.1) is True
    assert bench.arm.stops == 0
    where, _ = adapter.get_end_effector_pose()
    assert np.linalg.norm(where - goal) < 0.01


def test_the_tip_speed_is_capped_at_a_tenth_of_a_metre_a_second(bench: Bench) -> None:
    bench.arm.angles = list(AWAY["elephant_mycobot_280"])
    adapter = bench.connected()
    start, _ = adapter.get_end_effector_pose()
    goal = start + np.array([0.0, 0.0, -0.05])
    assert adapter.move_to_pose(tuple(goal), None, 1.0) is True
    # 0.05 m at 0.1 m/s is 0.5 s: ten points at 20 Hz at least, not the one a speed of 1 m/s would give.
    assert len(bench.arm.sent_angles) >= math.ceil(0.05 / elephant.TIP_SPEED_CAP_M_S * elephant.WAYPOINT_HZ)
    chain = elephant.kinematics(elephant.MODELS["elephant_mycobot_280"])
    points = [start] + [chain.fk([math.radians(a) for a in angles])[:3, 3] for angles, _ in bench.arm.sent_angles]
    for a, b in zip(points, points[1:], strict=False):
        assert np.linalg.norm(b - a) / elephant.WAYPOINT_S <= elephant.TIP_SPEED_CAP_M_S * 1.05


def test_move_to_pose_refuses_past_the_reach_and_below_the_base(bench: Bench) -> None:
    adapter = bench.connected()
    with pytest.raises(ValueError, match="reach"):
        adapter.move_to_pose((1.0, 0.0, 0.2))
    with pytest.raises(ValueError, match="below the plane"):
        adapter.move_to_pose((0.1, 0.0, -0.01))
    assert bench.arm.sent_angles == []


def test_the_gripper_calls_do_nothing(bench: Bench) -> None:
    adapter = bench.connected()
    mark = bench.recorder.mark()
    assert adapter.gripper_open() is False and adapter.gripper_close() is False
    assert adapter.gripper_get_width() == 0.0
    assert bench.recorder.since(mark) == []


def test_the_telemetry_is_the_arm_s_angles(bench: Bench) -> None:
    bench.arm.angles = list(BENT)
    frame = bench.connected().get_telemetry()
    assert frame.joints == pytest.approx([math.radians(v) for v in BENT])
    assert frame.gripper == 0.0 and frame.is_moving is False and len(frame.pose) == 7


def test_is_arm_moving_asks_the_arm(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.is_arm_moving() is False
    assert wire.IS_MOVING in bench.arm.codes()


def test_a_stop_sends_the_stop_three_times_and_nothing_that_releases(bench: Bench) -> None:
    adapter = bench.connected()
    out: dict[str, bool] = {}
    thread = threading.Thread(target=lambda: out.setdefault("moved", adapter.move_joints([0.5] * 6, 0.02)))
    thread.start()
    bench.recorder.wait_for(lambda sent: sent.moves)
    time.sleep(0.1)
    mark = bench.recorder.mark()
    adapter.emergency_stop()
    thread.join(2.0)
    assert out == {"moved": False}
    words = [sent.what for sent in bench.recorder.since(mark)]
    assert words.count("STOP") == 3 and words[0] == "STOP"
    assert bench.arm.stops == 3
    time.sleep(0.1)
    bench.recorder.assert_still_since(mark)
    assert adapter.is_connected() is True, "a stop keeps the port open: the servos hold"


def test_stops_before_connect_and_after_disconnect_are_safe(bench: Bench) -> None:
    adapter = bench.make()
    adapter.emergency_stop()
    assert adapter.connect() is True
    adapter.disconnect()
    adapter.emergency_stop()
    assert bench.arm.stops == 0


def test_the_latch_refuses_every_move_and_a_new_connect(bench: Bench) -> None:
    adapter = bench.connected()
    adapter._stop_and_latch()
    mark = bench.recorder.mark()
    assert adapter.move_joints([0.1] * 6, 1.0) is False
    assert adapter.move_to_home() is False
    assert adapter.move_to_pose((0.1, 0.0, 0.2)) is False
    bench.recorder.assert_still_since(mark)
    adapter.disconnect()
    assert adapter.connect() is False


@pytest.mark.parametrize("stopped", [False, True])
def test_the_end_of_an_app_sends_nothing_and_the_arm_holds(bench: Bench, stopped: bool) -> None:
    adapter = bench.connected()
    assert adapter.move_joints([0.1] * 6, 1.0) is True
    if stopped:
        adapter.emergency_stop()
    mark = bench.recorder.mark()
    adapter.disconnect()
    assert bench.recorder.since(mark) == []
    assert adapter.exit_effect == "hold"
    assert bench.ports[-1].is_open is False


def test_a_driver_that_never_connected_ends_with_no_effect(bench: Bench) -> None:
    adapter = bench.make()
    adapter.disconnect()
    assert adapter.exit_effect is None


def test_a_whole_session_sends_only_the_driver_s_commands(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints([math.radians(v) for v in AWAY["elephant_mycobot_280"]], 1.0) is True
    start, _ = adapter.get_end_effector_pose()
    assert adapter.move_to_pose(tuple(start + np.array([0.0, 0.0, -0.02]))) is True
    adapter.get_error_info()
    adapter.emergency_stop()
    adapter.disconnect()
    assert set(bench.arm.codes()) <= wire.SENT_CODES
    assert bench.arm.forbidden == []


def test_a_line_the_arm_cannot_follow_is_refused_before_anything_moves(bench: Bench) -> None:
    bench.arm.angles = list(AWAY["elephant_mycobot_280"])
    adapter = bench.connected()
    # Inside the reach sphere, but inside the arm's own base: no point near it can be solved.
    with pytest.raises(ValueError, match="cannot follow a straight line"):
        adapter.move_to_pose((0.0, 0.0, 0.02), None, 0.1)
    assert bench.arm.sent_angles == []


def test_solve_pose_stays_near_its_seed() -> None:
    model = elephant.MODELS["elephant_mycobot_280"]
    seed = [math.radians(v) for v in AWAY[model.slug]]
    target = elephant.kinematics(model).fk(seed)
    target[:3, 3] += [0.005, 0.0, -0.005]
    joints, off_m, off_rad = elephant.solve_pose(model, target, seed)
    assert off_m < 1e-4 and off_rad < 1e-3
    assert max(abs(a - b) for a, b in zip(joints, seed, strict=True)) < math.radians(5.0)
