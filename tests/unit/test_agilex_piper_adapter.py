"""The AgileX driver on ``FakePiper``: connect moves nothing and reads the firmware and the arm's limits; moves are the
controller's planned moves; the stop is the damped one and the arm then waits for an explicit reset."""

from __future__ import annotations

import logging
import math
import struct
import sys
import threading
import time
from collections.abc import Iterator

import pytest

from monorobot.hal.adapters.agilex_piper import adapter as agx
from monorobot.hal.adapters.agilex_piper import protocol as wire
from tests.robots.fake_piper import TOOL_SPEED_M_S, FakePiper, fake_can_for, is_stop
from tests.robots.fake_sdk import install_modules
from tests.robots.record import Recorder

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

SETTINGS = {"channel": "can0", "interface": "socketcan"}
TARGET = [0.2, 0.5, -0.5, 0.2, 0.2, 0.2]


class Bench:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, arm: FakePiper) -> None:
        self.arm = arm
        self.module, self.recorder = fake_can_for(arm)
        install_modules(monkeypatch, {"can": self.module})
        self.built: list[agx.AgxArmAdapter] = []

    def make(self, slug: str = "agilex_piper", **settings) -> agx.AgxArmAdapter:
        adapter = agx.ADAPTERS[slug](**{**SETTINGS, **settings})
        self.built.append(adapter)
        return adapter

    def connected(self, slug: str = "agilex_piper", **settings) -> agx.AgxArmAdapter:
        adapter = self.make(slug, **settings)
        assert adapter.connect() is True
        return adapter

    def sent(self, mark: int = 0) -> list[tuple[str, bytes]]:
        return [(s.what, s.args[0]) for s in self.recorder.since(mark)]


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    found = Bench(monkeypatch, FakePiper())
    yield found
    for adapter in found.built:
        adapter.disconnect()


@pytest.fixture
def nero(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    found = Bench(monkeypatch, FakePiper(joints=7, firmware="1.21", has_gripper=False))
    yield found
    for adapter in found.built:
        adapter.disconnect()


# ---------------------------------------------------------------------------------------------- settings


def test_building_checks_the_settings_and_opens_nothing(bench: Bench) -> None:
    adapter = bench.make()
    assert (adapter.channel, adapter.interface, adapter.bitrate) == ("can0", "socketcan", 1_000_000)
    assert bench.recorder.sent == []
    for bad in ({"channel": " "}, {"interface": "kvaser"}, {"bitrate": -1}, {"max_speed": 2.0},
                {"gripper_stroke_m": 0.2}, {"firmware": "1.12"}, {"home_joints": [0.0, -0.5, 0, 0, 0, 0]}):
        with pytest.raises(ValueError):
            bench.make(**bad)
    assert bench.make("agilex_nero", firmware="1.12").firmware == "1.12"


@pytest.mark.parametrize(("system", "expected"), [("Darwin", "slcan"), ("Linux", "socketcan")])
def test_no_interface_picks_the_one_of_this_system(monkeypatch: pytest.MonkeyPatch, system: str,
                                                   expected: str) -> None:
    monkeypatch.setattr(agx.platform, "system", lambda: system)
    assert agx.PiperAdapter(channel="can0").interface == expected


def test_the_bus_is_opened_with_the_settings(bench: Bench) -> None:
    opened = []
    real = bench.module.Bus

    def bus(**kwargs):
        opened.append(kwargs)
        return real(**kwargs)

    bench.module.Bus = bus
    bench.connected(interface="slcan", channel="/dev/cu.usbmodem1")
    assert opened == [{"interface": "slcan", "channel": "/dev/cu.usbmodem1", "bitrate": 1_000_000}]


# ---------------------------------------------------------------------------------------------- connect


def test_connect_reads_and_moves_nothing(bench: Bench) -> None:
    adapter = bench.connected()
    bench.recorder.assert_still_since(0)
    asked = [what for what, _ in bench.sent()]
    assert asked == ["0x4af", *["0x472"] * 6, "0x477"]
    assert adapter.get_firmware_version() == "S-V1.8-8" and adapter.get_firmware_profile() == "v188"
    assert adapter.get_joint_positions() == pytest.approx([0.0] * 6)
    assert adapter.get_arm_status() == "normal" and adapter.is_motors_enabled() is False


def test_connect_narrows_the_limits_to_what_the_arm_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    reported = [(-150.0, 150.0), (0.0, 180.0), (-170.0, 0.0), (-100.0, 100.0), (-70.0, 70.0), (-100.0, 100.0)]
    found = Bench(monkeypatch, FakePiper(limits_deg=reported))
    adapter = found.connected()
    try:
        assert type(adapter).CAPABILITIES["joint_limits_hi"][5] == pytest.approx(2.09439)    # the class keeps its own
        assert adapter.CAPABILITIES["joint_limits_hi"][5] == pytest.approx(math.radians(100.0))
        assert adapter.CAPABILITIES["joint_limits_hi"][0] == pytest.approx(2.6179)            # the declared is tighter
        assert adapter.get_reported_limits()[5] == pytest.approx([math.radians(-100.0), math.radians(100.0)])
        mark = found.recorder.mark()
        with pytest.raises(ValueError, match="joint 5"):
            adapter.move_joints([0.0, 0.0, 0.0, 0.0, 0.0, math.radians(110.0)])
        found.recorder.assert_still_since(mark)
    finally:
        adapter.disconnect()


def test_a_report_that_misses_the_declared_range_leaves_it(monkeypatch: pytest.MonkeyPatch,
                                                         caplog: pytest.LogCaptureFixture) -> None:
    reported = [(-150.0, 150.0), (-180.0, -10.0)] + [(-150.0, 150.0)] * 4
    found = Bench(monkeypatch, FakePiper(limits_deg=reported))
    with caplog.at_level(logging.WARNING):
        adapter = found.connected()
    try:
        assert adapter.CAPABILITIES["joint_limits_lo"][1] == 0.0
        assert adapter.CAPABILITIES["joint_limits_hi"][1] == pytest.approx(3.14)
        assert "misses the declared range" in caplog.text
    finally:
        adapter.disconnect()


def test_no_limit_answers_leave_the_declared_limits(monkeypatch: pytest.MonkeyPatch,
                                                    caplog: pytest.LogCaptureFixture) -> None:
    arm = FakePiper()
    arm.answers_limits = False
    found = Bench(monkeypatch, arm)
    with caplog.at_level(logging.WARNING):
        adapter = found.connected()
    try:
        assert adapter.get_joint_limits() == [list(pair) for pair in agx.PIPER_LIMITS_RAD]
        assert adapter.get_reported_limits() == [[]] * 6
        assert "did not report its limits" in caplog.text
    finally:
        adapter.disconnect()


def test_a_silent_arm_does_not_connect(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    arm = FakePiper()
    arm.silent = True
    found = Bench(monkeypatch, arm)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "sent no joint or status feedback" in caplog.text and "CAN push" not in caplog.text
    caplog.clear()
    quiet = FakePiper(joints=7, firmware="1.11", has_gripper=False)
    quiet.silent = True
    nero = Bench(monkeypatch, quiet)
    with caplog.at_level(logging.ERROR):
        assert nero.make("agilex_nero").connect() is False
    assert "CAN push" in caplog.text                    # the hint is a NERO's only


def test_no_python_can_is_named(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setitem(sys.modules, "can", None)
    with caplog.at_level(logging.ERROR):
        assert agx.PiperAdapter(**SETTINGS).connect() is False
    assert "agilex_piper extra" in caplog.text


def test_no_firmware_answer_needs_the_setting(monkeypatch: pytest.MonkeyPatch,
                                              caplog: pytest.LogCaptureFixture) -> None:
    found = Bench(monkeypatch, FakePiper(firmware_bytes=None))
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "firmware setting" in caplog.text
    adapter = found.connected(firmware="S-V1.8-3")
    try:
        assert adapter.get_firmware_profile() == "v183"
    finally:
        adapter.disconnect()


def test_a_piper_type_refuses_a_nero_and_the_other_way(monkeypatch: pytest.MonkeyPatch,
                                                      caplog: pytest.LogCaptureFixture) -> None:
    found = Bench(monkeypatch, FakePiper(firmware="1.21"))
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "is it a NERO" in caplog.text
    caplog.clear()
    other = Bench(monkeypatch, FakePiper(joints=7, firmware="S-V1.8-8", has_gripper=False))
    with caplog.at_level(logging.ERROR):
        assert other.make("agilex_nero").connect() is False
    assert "runs Piper firmware" in caplog.text


# ---------------------------------------------------------------------------------------------- moves


def test_a_joint_move_enables_then_sends_the_planned_move(bench: Bench) -> None:
    adapter = bench.connected()
    mark = bench.recorder.mark()
    assert adapter.move_joints(TARGET, 0.3) is True
    assert adapter.get_joint_positions() == pytest.approx(TARGET, abs=1e-5)
    sent = bench.sent(mark)
    assert sent[0] == ("0x471", bytes.fromhex("0702000000000000"))
    assert sent[1] == ("0x151", bytes.fromhex("01011e0000000000"))            # move J at 30 %
    joints = [struct.unpack(">ii", data) for what, data in sent[2:5]]
    assert [what for what, _ in sent[2:5]] == ["0x155", "0x156", "0x157"]
    assert [v for pair in joints for v in pair] == [round(math.degrees(v) * 1000) for v in TARGET]
    # Enabled once; the second move does not enable again.
    mark = bench.recorder.mark()
    assert adapter.move_joints([0.0] * 6, 1.0) is True
    assert [what for what, _ in bench.sent(mark)] == ["0x151", "0x155", "0x156", "0x157"]
    assert bench.sent(mark)[0][1][2] == 50                                    # capped by max_speed


def test_speed_is_the_controller_s_percent_never_above_what_was_asked(bench: Bench) -> None:
    adapter = bench.make(max_speed=0.8)
    assert [adapter.joint_percent(s) for s in (0.01, 0.019, 0.02, 0.25, 0.256, 0.8, 1.0)] == [1, 1, 2, 25, 25, 80, 80]
    for slow in (0.0, 0.004, 0.0099):
        with pytest.raises(ValueError):
            adapter.joint_percent(slow)


def test_a_pose_move_sends_the_planned_pose_move(bench: Bench) -> None:
    adapter = bench.connected()
    mark = bench.recorder.mark()
    quat = wire.rpy_to_quat(0.0, math.radians(85.0), 0.0)
    assert adapter.move_to_pose((0.15, 0.05, 0.25), quat, speed=0.1) is True
    sent = bench.sent(mark)
    assert sent[1] == ("0x151", bytes([0x01, 0x00, round(0.1 / TOOL_SPEED_M_S * 100), 0, 0, 0, 0, 0]))
    assert [what for what, _ in sent[2:]] == ["0x152", "0x153", "0x154"]
    assert struct.unpack(">ii", sent[2][1]) == (150_000, 50_000)
    assert struct.unpack(">ii", sent[3][1])[0] == 250_000
    position, orientation = adapter.get_end_effector_pose()
    assert list(position) == pytest.approx([0.15, 0.05, 0.25], abs=1e-6)
    assert list(orientation) == pytest.approx(quat, abs=1e-5)


def test_a_pose_move_keeps_the_orientation_when_none_is_given(bench: Bench) -> None:
    adapter = bench.connected()
    mark = bench.recorder.mark()
    assert adapter.move_to_pose((0.1, 0.0, 0.2)) is True
    rx, ry = struct.unpack(">ii", bench.sent(mark)[3][1])[1], struct.unpack(">ii", bench.sent(mark)[4][1])[0]
    assert (rx, ry) == (0, 85_000)


def test_tool_speed_turns_into_the_arm_s_percent(bench: Bench) -> None:
    adapter = bench.connected(max_tool_speed_m_s=0.3)
    assert [adapter.tool_percent(s) for s in (0.005, 0.1, 0.25, 0.9)] == [1, 20, 50, 60]
    with pytest.raises(ValueError, match="slowest"):
        adapter.tool_percent(0.001)


def test_an_uneven_top_tool_speed_rounds_down_under_the_cap(bench: Bench) -> None:
    adapter = bench.connected(max_tool_speed_m_s=0.2)
    adapter._tool_speed = 3.0                           # an arm that reports 3 m/s: 0.2 m/s is 6.67 %
    percent = adapter.tool_percent(1.0)
    assert percent == 6 and percent / 100 * 3.0 <= 0.2
    assert adapter.tool_percent(0.031) == 1
    with pytest.raises(ValueError):
        adapter.tool_percent(0.02)                      # 0.67 %: refused, not raised to 1 %


def test_no_tool_speed_from_the_arm_refuses_pose_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = FakePiper()
    arm.answers_tool_speed = False
    found = Bench(monkeypatch, arm)
    adapter = found.connected()
    try:
        with pytest.raises(RuntimeError, match="top tool speed"):
            adapter.move_to_pose((0.1, 0.0, 0.2))
        found.recorder.assert_still_since(0)
    finally:
        adapter.disconnect()


def test_pose_targets_outside_reach_or_below_the_base_are_refused(bench: Bench) -> None:
    adapter = bench.connected()
    with pytest.raises(ValueError, match="reach"):
        adapter.move_to_pose((0.7, 0.0, 0.2))
    with pytest.raises(ValueError, match="below"):
        adapter.move_to_pose((0.2, 0.0, -0.01))
    bench.recorder.assert_still_since(0)


def test_an_arm_error_ends_the_move(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints([0.0] * 6) is True

    def collide() -> None:
        time.sleep(0.2)
        bench.arm.arm_status = 0x07
        bench.arm.target = None

    threading.Thread(target=collide, daemon=True).start()
    assert adapter.move_joints([0.6, 0.6, -0.6, 0.6, 0.6, 0.6], 0.02) is False
    with pytest.raises(RuntimeError, match="collision"):
        adapter.move_joints(TARGET)


def test_a_lost_link_ends_the_move_and_sends_the_stop(bench: Bench) -> None:
    adapter = bench.connected()

    def unplug() -> None:
        time.sleep(0.2)
        bench.arm.silent = True

    threading.Thread(target=unplug, daemon=True).start()
    assert adapter.move_joints([0.6, 0.6, -0.6, 0.6, 0.6, 0.6], 0.02) is False
    assert adapter.is_connected() is False
    assert is_stop(*bench.sent()[-1])


# ---------------------------------------------------------------------------------------------- stop


def test_the_stop_ends_a_move_and_the_arm_waits_for_a_reset(bench: Bench) -> None:
    adapter = bench.connected()
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("ok", adapter.move_joints([0.6] * 2 + [-0.6] + [0.6] * 3,
                                                                                       0.02)))
    thread.start()
    time.sleep(0.3)
    adapter.emergency_stop()
    mark = bench.recorder.mark()
    thread.join(2.0)
    assert out["ok"] is False
    assert is_stop(*bench.sent()[mark - 1])
    bench.recorder.assert_still_since(mark)
    deadline = time.monotonic() + 2.0
    while adapter.get_arm_status() != "emergency stop" and time.monotonic() < deadline:
        time.sleep(0.01)                   # the arm's next status frame says so
    assert adapter.get_arm_status() == "emergency stop"
    with pytest.raises(RuntimeError, match="reset_after_stop"):
        adapter.move_joints(TARGET)
    bench.recorder.assert_still_since(mark)
    # The reset is the person's call; then the arm moves again (enabled anew: the reset turned its motors off).
    assert adapter.reset_after_stop() is True
    assert bench.sent(mark)[0] == ("0x150", bytes.fromhex("0200000000000000"))
    assert adapter.move_joints(TARGET, 1.0) is True
    assert "0x471" in [what for what, _ in bench.sent(mark)]


def test_stops_are_safe_before_connect_twice_and_after_disconnect(bench: Bench) -> None:
    adapter = bench.make()
    adapter.emergency_stop()
    assert bench.recorder.sent == []
    assert adapter.connect() is True
    adapter.emergency_stop()
    adapter.emergency_stop()
    adapter.disconnect()
    adapter.emergency_stop()
    assert [what for what, _ in bench.sent()].count("0x150") == 2


def test_the_latch_holds(bench: Bench) -> None:
    adapter = bench.connected()
    adapter._stop_and_latch()
    mark = bench.recorder.mark()
    assert adapter.move_joints(TARGET) is False
    assert adapter.move_to_pose((0.1, 0.0, 0.2)) is False
    assert adapter.gripper_open() is False
    assert adapter.reset_after_stop() is False
    bench.recorder.assert_still_since(mark)
    adapter.disconnect()
    assert adapter.connect() is False


def _home_then_stop(sent: list[tuple[str, bytes]], joints: int) -> None:
    """The close's frames: the planned move home at 10 %, then the damped stop, and nothing after it."""
    ids = ["0x151", "0x155", "0x156", "0x157", *(["0x170"] if joints == 7 else []), "0x150"]
    assert [what for what, _ in sent] == ids
    assert sent[0][1][:3] == bytes([0x01, 0x01, 10])                          # move J at a tenth of the top speed
    for what, data in sent[1:-1]:
        assert data[:4] == bytes(4) and (what == "0x170" or data[4:] == bytes(4)), (what, data)
    assert is_stop(*sent[-1])


def test_disconnect_moves_an_enabled_arm_home_then_sends_the_damped_stop(bench: Bench) -> None:
    resting = bench.connected()
    resting.disconnect()
    assert "0x150" not in [what for what, _ in bench.sent()]
    adapter = bench.connected()
    assert adapter.move_joints(TARGET) is True
    mark = bench.recorder.mark()
    adapter.disconnect()
    _home_then_stop(bench.sent(mark), 6)
    assert bench.arm.q == pytest.approx([0.0] * 6, abs=math.radians(1.0))   # home, then stopped there
    assert bench.arm.arm_status == 0x01


def test_the_move_home_keeps_to_max_speed_and_home_joints(bench: Bench) -> None:
    home = [0.1, 0.3, -0.3, 0.0, 0.1, 0.0]
    adapter = bench.connected(max_speed=0.05, home_joints=home)
    assert adapter.move_joints(TARGET, 0.05) is True
    mark = bench.recorder.mark()
    adapter.disconnect()
    sent = bench.sent(mark)
    assert sent[0] == ("0x151", bytes([0x01, 0x01, 5, 0, 0, 0, 0, 0]))      # 10 % asked, max_speed caps it at 5 %
    assert struct.unpack(">ii", sent[1][1]) == (round(math.degrees(0.1) * 1000), round(math.degrees(0.3) * 1000))
    assert is_stop(*sent[-1])
    assert bench.arm.q == pytest.approx(home, abs=math.radians(1.0))


def test_a_move_home_that_does_not_get_there_still_ends_with_the_damped_stop(
        bench: Bench, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(TARGET) is True
    monkeypatch.setattr(agx, "MAX_MOVE_S", 1.0)
    bench.arm.ignore_moves = True                       # a blocked arm: the move home never gets there
    mark = bench.recorder.mark()
    with caplog.at_level(logging.WARNING):
        adapter.disconnect()
    sent = bench.sent(mark)
    assert [what for what, _ in sent][:4] == ["0x151", "0x155", "0x156", "0x157"]
    assert is_stop(*sent[-1]) and all(not (what == "0x150" and data[0] != 0x01) for what, data in sent)
    assert "did not get there" in caplog.text
    assert bench.arm.q == pytest.approx(TARGET, abs=1e-5)                    # stopped where it was


def test_a_refused_move_home_still_ends_with_the_damped_stop(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(TARGET) is True
    bench.arm.arm_status = 0x07                         # the arm reports a collision: no move is taken
    time.sleep(0.05)
    mark = bench.recorder.mark()
    with caplog.at_level(logging.WARNING):
        adapter.disconnect()
    assert [what for what, _ in bench.sent(mark)] == ["0x150"]
    assert is_stop(*bench.sent(mark)[0])
    assert "the move home was refused" in caplog.text and "collision" in caplog.text


def test_a_home_pose_outside_the_reported_limits_ends_with_the_damped_stop_where_it_is(
        monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    reported = [(-150.0, 150.0), (10.0, 180.0)] + [(-150.0, 150.0)] * 4
    found = Bench(monkeypatch, FakePiper(limits_deg=reported, start=[0.0, 0.5, 0.0, 0.0, 0.0, 0.0]))
    adapter = found.connected()                         # home (all zeros) is now past joint2's lower limit
    assert adapter.move_joints(TARGET) is True
    mark = found.recorder.mark()
    with caplog.at_level(logging.WARNING):
        adapter.disconnect()
    assert [what for what, _ in found.sent(mark)] == ["0x150"]
    assert "the move home was refused" in caplog.text


@pytest.mark.parametrize("raised", [KeyboardInterrupt, SystemExit])
def test_ctrl_c_during_the_move_home_still_sends_the_damped_stop_and_closes(
        bench: Bench, raised: type[BaseException]) -> None:
    adapter = bench.connected()
    far = [0.6, 0.6, -0.6, 0.6, 0.6, 0.6]
    assert adapter.move_joints(far, 1.0) is True
    real = adapter._outside_limits
    polls: list[int] = []

    def then_ctrl_c(start: list[float]) -> str | None:
        polls.append(1)
        if len(polls) == 20:                            # well inside the move home, after its frames went out
            raise raised()
        return real(start)

    adapter._outside_limits = then_ctrl_c              # type: ignore[method-assign]
    mark = bench.recorder.mark()
    with pytest.raises(raised):
        adapter.disconnect()
    sent = bench.sent(mark)
    assert [what for what, _ in sent] == ["0x151", "0x155", "0x156", "0x157", "0x150"]
    assert is_stop(*sent[-1])                           # the last frame is the damped stop
    assert adapter._bus is None and not adapter._connected   # and the bus is closed
    time.sleep(0.1)
    assert bench.arm.arm_status == 0x01 and max(abs(q) for q in bench.arm.q) > 0.2   # stopped short of home


def test_a_stop_during_the_move_home_ends_it_where_the_arm_is(bench: Bench) -> None:
    adapter = bench.connected()
    far = [0.6, 0.6, -0.6, 0.6, 0.6, 0.6]
    assert adapter.move_joints(far, 1.0) is True
    closing = threading.Thread(target=adapter.disconnect)
    mark = bench.recorder.mark()
    closing.start()
    time.sleep(0.3)                                     # the move home at 10 % takes about 2 s
    adapter.emergency_stop()
    closing.join(5.0)
    assert not closing.is_alive()
    sent = bench.sent(mark)
    first = next(i for i, (what, data) in enumerate(sent) if is_stop(what, data))
    assert [what for what, _ in sent[:first]] == ["0x151", "0x155", "0x156", "0x157"]
    assert all(is_stop(*frame) for frame in sent[first:])                    # nothing moves after the stop
    assert max(abs(q) for q in bench.arm.q) > 0.2                            # it did not get home


def test_a_stopped_or_latched_arm_does_not_move_home(bench: Bench) -> None:
    stopped = bench.connected()
    assert stopped.move_joints(TARGET) is True
    stopped.emergency_stop()
    mark = bench.recorder.mark()
    stopped.disconnect()
    bench.recorder.assert_still_since(mark)
    assert bench.sent(mark) == []
    assert bench.arm.q == pytest.approx(TARGET, abs=1e-5)
    assert stopped.connect() is True and stopped.reset_after_stop() is True
    assert stopped.move_joints(TARGET) is True
    stopped._stop_and_latch()
    mark = bench.recorder.mark()
    stopped.disconnect()
    bench.recorder.assert_still_since(mark)
    assert bench.arm.q == pytest.approx(TARGET, abs=1e-5)


def test_a_stop_just_before_the_move_home_is_sent_keeps_the_arm_still(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(TARGET) is True
    real = adapter._ready_to_move

    def then_a_stop() -> wire.Status:
        status = real()
        adapter.emergency_stop()                        # a stop lands after the checks, before the frames
        return status

    adapter._ready_to_move = then_a_stop               # type: ignore[method-assign]
    mark = bench.recorder.mark()
    adapter.disconnect()
    bench.recorder.assert_still_since(mark)
    assert bench.arm.q == pytest.approx(TARGET, abs=1e-5)


def test_the_driver_never_disables_or_resets_on_its_own(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(TARGET) is True
    adapter.emergency_stop()
    adapter.disconnect()
    for what, data in bench.sent():
        assert not (what == "0x471" and data[1] == 0x01), "a motor disable was sent"
        assert not (what == "0x150" and data[0] == 0x02), "a reset was sent"


def test_the_reset_is_refused_unless_the_arm_is_in_its_stop(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(TARGET) is True
    mark = bench.recorder.mark()
    with caplog.at_level(logging.WARNING):
        assert adapter.reset_after_stop() is False
    assert "not in its emergency stop" in caplog.text
    assert "0x150" not in [what for what, _ in bench.sent(mark)]
    bench.recorder.assert_still_since(mark)
    assert adapter.is_motors_enabled() is True


def test_the_reset_does_not_run_beside_a_move(bench: Bench) -> None:
    adapter = bench.connected()
    thread = threading.Thread(target=lambda: adapter.move_joints([0.6, 0.6, -0.6, 0.6, 0.6, 0.6], 0.02))
    thread.start()
    time.sleep(0.3)
    adapter._stopped = True                             # as if a stop had been seen, the move still running
    mark = bench.recorder.mark()
    try:
        with pytest.raises(RuntimeError, match="already moving"):
            adapter.reset_after_stop()
        assert "0x150" not in [what for what, _ in bench.sent(mark)]
    finally:
        adapter.emergency_stop()
        thread.join(5.0)


def test_after_an_app_left_the_motors_on_the_next_connect_waits_for_the_reset(
        bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    first = bench.connected()
    assert first.move_joints(TARGET) is True
    first.disconnect()                                  # the motors were on: home, then the damped stop
    with caplog.at_level(logging.WARNING):
        second = bench.connected()
    assert "is in its emergency stop" in caplog.text
    mark = bench.recorder.mark()
    with pytest.raises(RuntimeError, match="reset_after_stop"):
        second.move_joints([0.0] * 6)
    bench.recorder.assert_still_since(mark)
    assert second.reset_after_stop() is True            # the arm's own status says it is in its stop
    assert second.move_joints([0.0] * 6) is True


def test_a_pose_move_that_takes_a_joint_past_its_limits_is_stopped(monkeypatch: pytest.MonkeyPatch,
                                                                   caplog: pytest.LogCaptureFixture) -> None:
    # The arm reports joint 6 at +-170 degrees; the driver keeps the URDF's +-120. The controller's own solution of
    # the pose turns joint 6 to 140 degrees.
    start = [0.0, 0.5, -0.5, 0.0, 0.0, math.radians(115.0)]
    found = Bench(monkeypatch, FakePiper(limits_deg=[(-150.0, 150.0)] * 5 + [(-170.0, 170.0)], start=start))
    found.arm.pose_solution = [0.0, 0.5, -0.5, 0.0, 0.0, math.radians(140.0)]
    adapter = found.connected()
    try:
        with caplog.at_level(logging.ERROR):
            assert adapter.move_to_pose((0.06, 0.0, 0.21), speed=0.1) is False
        assert "past its limits" in caplog.text
        assert is_stop(*found.sent()[-1])
        assert math.degrees(adapter.get_joint_positions()[5]) < 122.0
    finally:
        adapter.disconnect()


def test_a_pose_move_that_arrives_past_a_joint_limit_between_two_polls_is_stopped(
        monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    from tests.robots import fake_piper

    # The arm gets all the way to a target past joint 6's limit before the driver's next poll, and says it arrived.
    start = [0.0, 0.5, -0.5, 0.0, 0.0, math.radians(115.0)]
    found = Bench(monkeypatch, FakePiper(limits_deg=[(-150.0, 150.0)] * 5 + [(-170.0, 170.0)], start=start))
    found.arm.pose_solution = [0.0, 0.5, -0.5, 0.0, 0.0, math.radians(140.0)]
    found.arm.pose_speedup = 1e6
    adapter = found.connected()
    monkeypatch.setattr(fake_piper, "TOP_SPEED_RAD_S", 1e6)  # the joints arrive in one step
    send, connected = adapter._send_motion, adapter.is_connected
    sent: list[bool] = []

    def and_mark(frames: list[tuple[int, bytes]], stops: int) -> bool:
        ok = send(frames, stops)
        sent.append(ok)
        return ok

    def after_it_arrived() -> bool:
        if sent == [True]:                              # the first poll after the move went out
            sent.append(True)
            deadline = time.monotonic() + 1.0          # held until the arm is there and says so
            while time.monotonic() < deadline:
                status, q6 = adapter._feedback.status, adapter._feedback.joints[5]
                if status is not None and status.motion_status == wire.REACHED and q6 > math.radians(139.0):
                    break
                time.sleep(0.001)
            time.sleep(0.02)
        return connected()

    adapter._send_motion = and_mark                    # type: ignore[method-assign]
    adapter.is_connected = after_it_arrived            # type: ignore[method-assign]
    try:
        with caplog.at_level(logging.ERROR):
            assert adapter.move_to_pose((0.06, 0.0, 0.21), speed=0.1) is False
        assert "past its limits" in caplog.text
        assert is_stop(*found.sent()[-1])
    finally:
        adapter._stop_and_latch()                       # no move home from 140 degrees
        adapter.disconnect()


def test_a_reached_status_from_before_the_arm_took_the_move_is_not_its_end(
        monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    # The target pose is within the tool tolerance of where the arm is, so only the motion status tells the move
    # has not run yet. The arm takes the frames 50 ms late: statuses meanwhile still say "reached".
    start = [0.0, 0.5, -0.5, 0.0, 0.0, math.radians(115.0)]
    found = Bench(monkeypatch, FakePiper(limits_deg=[(-150.0, 150.0)] * 5 + [(-170.0, 170.0)], start=start))
    found.arm.pose_solution = [0.0, 0.5, -0.5, 0.0, 0.0, math.radians(140.0)]
    adapter = found.connected()
    take, held = found.arm.on_frame, []

    def late(frame):  # noqa: ANN001, ANN202 - the stand-in's own frame type
        if frame.arbitration_id not in (0x151, *wire.POSE_COMMAND):
            return take(frame)
        held.append(frame)
        if frame.arbitration_id == wire.POSE_COMMAND[-1]:
            frames = list(held)
            threading.Timer(0.05, lambda: [take(f) for f in frames]).start()
        return []

    found.arm.on_frame = late                          # type: ignore[method-assign]
    try:
        with caplog.at_level(logging.ERROR):
            assert adapter.move_to_pose((0.056, 0.0, 0.212), speed=0.1) is False
        assert "past its limits" in caplog.text
        assert is_stop(*found.sent()[-1])
    finally:
        adapter._stop_and_latch()
        adapter.disconnect()


def test_a_move_to_where_the_arm_already_is_still_ends(bench: Bench) -> None:
    adapter = bench.connected()
    assert adapter.move_joints(TARGET) is True
    began = time.monotonic()
    assert adapter.move_joints(TARGET) is True          # the arm never reads "moving": it ends after the settle
    assert agx.REACHED_SETTLE_S <= time.monotonic() - began < 1.0


def test_a_pose_move_whose_tool_outruns_the_cap_is_stopped(bench: Bench, caplog: pytest.LogCaptureFixture) -> None:
    adapter = bench.connected(max_tool_speed_m_s=0.1)
    bench.arm.pose_speedup = 3.0                        # 0.1 m/s asked, the tool goes at 0.3
    with caplog.at_level(logging.ERROR):
        assert adapter.move_to_pose((0.25, 0.1, 0.3), speed=0.1) is False
    assert "past max_tool_speed_m_s" in caplog.text
    assert is_stop(*bench.sent()[-1])


def test_a_pose_move_at_its_speed_is_not_stopped(bench: Bench) -> None:
    adapter = bench.connected(max_tool_speed_m_s=0.1)
    assert adapter.move_to_pose((0.25, 0.1, 0.3), speed=0.1) is True


def test_the_driver_exits_soon_after_its_app_is_gone(bench: Bench) -> None:
    from monorobot.hal import subprocess_entry
    from monorobot.hal.base import RobotBase

    # The long close bound is for the move home; once the app is gone the stop goes out first, so it never moves.
    cls = agx.AgxArmAdapter
    assert cls.DISCONNECT_TIMEOUT_S > agx.MAX_MOVE_S
    assert subprocess_entry.exit_deadline_s(cls) == cls.STOPPED_DISCONNECT_TIMEOUT_S + 5.0 < 15.0
    assert subprocess_entry.exit_deadline_s(RobotBase) == RobotBase.DISCONNECT_TIMEOUT_S + 5.0   # others unchanged
    adapter = bench.connected()
    assert adapter.move_joints(TARGET) is True
    adapter.emergency_stop()                            # what the driver does first once its app is gone
    mark = bench.recorder.mark()
    began = time.monotonic()
    adapter.disconnect()
    assert time.monotonic() - began < cls.STOPPED_DISCONNECT_TIMEOUT_S / 2
    assert bench.sent(mark) == []                       # no move home after that stop


def test_a_move_ends_before_the_call_s_own_time_limit(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = bench.connected()
    assert adapter._deadline(0.0, agx.MAX_ESTIMATE_S) <= agx.MAX_MOVE_S
    assert agx.MAX_MOVE_S + agx.ENABLE_WAIT_S < agx.AgxArmAdapter.RPC_TIMEOUT_S
    with pytest.raises(ValueError, match="would take about"):
        adapter.move_joints([2.0, 0.5, -0.5, 0.0, 0.0, 0.0], 0.01)   # 2 rad at 0.03 rad/s: over a minute
    bench.recorder.assert_still_since(0)
    # A move the arm never finishes ends at MAX_MOVE_S with the stop, not at three times its estimate and 10 s.
    monkeypatch.setattr(agx, "MAX_MOVE_S", 1.0)
    bench.arm.ignore_moves = True
    began = time.monotonic()
    assert adapter.move_joints(TARGET, 0.5) is False
    assert time.monotonic() - began < 4.0
    assert is_stop(*bench.sent()[-1])


# ---------------------------------------------------------------------------------------------- firmware


def test_old_firmware_in_the_mit_mode_refuses_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    found = Bench(monkeypatch, FakePiper(firmware="S-V1.8-4"))
    found.arm.mode_feedback = 0x04
    adapter = found.connected(fresh_start=True)
    try:
        with pytest.raises(RuntimeError, match="MIT pass-through"):
            adapter.move_joints(TARGET)
        found.recorder.assert_still_since(0)
    finally:
        adapter.disconnect()


def test_old_firmware_in_the_follower_mode_its_status_hides_refuses_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    # The maker's SDK enters the fast follower mode with move J and the 0xAD flag: the status says move J (0x01).
    found = Bench(monkeypatch, FakePiper(firmware="S-V1.8-4"))
    found.arm.mode_feedback = 0x01
    adapter = found.connected()
    try:
        for move in (lambda: adapter.move_joints(TARGET), lambda: adapter.move_to_pose((0.1, 0.0, 0.2)),
                     lambda: adapter.gripper_open()):
            with pytest.raises(RuntimeError, match="fresh_start"):
                move()
        found.recorder.assert_still_since(0)
    finally:
        adapter.disconnect()


def test_old_firmware_moves_once_known_fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    found = Bench(monkeypatch, FakePiper(firmware="S-V1.8-4"))
    adapter = found.connected(fresh_start=True)
    try:
        assert adapter.move_joints(TARGET) is True
    finally:
        adapter.disconnect()
    # Or after the reset, which takes the arm out of that mode: the stop the close sent, then the reset.
    other = found.connected()
    try:
        assert other.reset_after_stop() is True
        assert other.move_joints([0.0] * 6) is True
    finally:
        other.disconnect()


def test_from_s_v1_8_5_no_fresh_start_is_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    found = Bench(monkeypatch, FakePiper(firmware="S-V1.8-5"))
    adapter = found.connected()
    try:
        assert adapter.move_joints(TARGET) is True
    finally:
        adapter.disconnect()


def test_from_s_v1_8_8_mode_0x04_is_not_the_mit_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    found = Bench(monkeypatch, FakePiper(firmware="S-V1.8-8"))
    found.arm.mode_feedback = 0x04
    adapter = found.connected()
    try:
        assert adapter.move_joints(TARGET) is True
    finally:
        adapter.disconnect()


@pytest.mark.parametrize("firmware", ["S-V1.8-2", "S-V1.8-3", "S-V1.8-8", "S-V1.8-9"])
def test_a_piper_x_s_joints_4_and_5_keep_their_sign_on_every_firmware(monkeypatch: pytest.MonkeyPatch,
                                                                      firmware: str) -> None:
    # The maker's SDK flips joints 4 and 5 of a Piper X only in the MIT and CPV commands, which this driver never
    # sends; the planned joint move carries them as they are.
    found = Bench(monkeypatch, FakePiper(firmware=firmware))
    adapter = found.connected("agilex_piper_x", fresh_start=True)       # needed below S-V1.8-5, harmless above
    try:
        assert adapter.move_joints([0.0, 0.3, -0.3, 0.4, -0.5, 0.0]) is True
        joints = {what: struct.unpack(">ii", data) for what, data in found.sent() if what in ("0x156", "0x157")}
        assert joints["0x156"][1] == round(math.degrees(0.4) * 1000)
        assert joints["0x157"][0] == round(math.degrees(-0.5) * 1000)
        assert adapter.get_joint_positions()[3:5] == pytest.approx([0.4, -0.5], abs=1e-5)
    finally:
        adapter.disconnect()


def test_a_newer_firmware_is_run_with_the_newest_profile(monkeypatch: pytest.MonkeyPatch,
                                                        caplog: pytest.LogCaptureFixture) -> None:
    found = Bench(monkeypatch, FakePiper(firmware="S-V1.9-1"))
    with caplog.at_level(logging.WARNING):
        adapter = found.connected()
    try:
        assert adapter.get_firmware_profile() == "v189"
        assert "newer than the profiles" in caplog.text
    finally:
        adapter.disconnect()


# ---------------------------------------------------------------------------------------------- gripper


def test_the_gripper_opens_and_closes_in_metres(bench: Bench) -> None:
    adapter = bench.connected()
    mark = bench.recorder.mark()
    assert adapter.gripper_open() is True
    assert adapter.gripper_get_width() == pytest.approx(1.0, abs=0.02)
    assert adapter.gripper_open(0.035) is True
    assert adapter.gripper_get_width() == pytest.approx(0.5, abs=0.02)
    assert adapter.gripper_close(force=10.0) is True
    grips = [struct.unpack(">iHB", data[:7]) for what, data in bench.sent(mark) if what == "0x159"]
    assert grips == [(70_000, 1000, 1), (35_000, 1000, 1), (0, 3000, 1)]   # the force capped at 3 N
    assert adapter.get_telemetry().gripper == pytest.approx(1.0, abs=0.02)
    with pytest.raises(ValueError):
        adapter.gripper_open(0.08)


def test_a_longer_gripper_is_a_setting(bench: Bench) -> None:
    adapter = bench.connected(gripper_stroke_m=0.1)
    assert adapter.gripper_open(0.09) is True
    assert adapter.gripper_get_width() == pytest.approx(0.9, abs=0.02)


# ---------------------------------------------------------------------------------------------- NERO


def test_nero_has_seven_joints_and_no_gripper(nero: Bench) -> None:
    adapter = nero.connected("agilex_nero")
    assert adapter.get_firmware_profile() == "v121"
    assert [what for what, _ in nero.sent()].count("0x472") == 7
    target = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.7]
    assert adapter.move_joints(target) is True
    sent = nero.sent()
    assert ("0x471", bytes.fromhex("ff02000000000000")) in sent
    joint7 = [data for what, data in sent if what == "0x170"]
    assert struct.unpack(">i", joint7[0][:4])[0] == round(math.degrees(-0.7) * 1000)
    assert adapter.get_joint_positions() == pytest.approx(target, abs=1e-5)
    mark = nero.recorder.mark()
    assert adapter.gripper_open() is False and adapter.gripper_close() is False
    nero.recorder.assert_still_since(mark)
    assert len(adapter.get_telemetry().joints) == 7 and adapter.get_telemetry().gripper == 0.0


def test_a_nero_moves_home_then_sends_the_damped_stop(nero: Bench) -> None:
    adapter = nero.connected("agilex_nero")
    assert adapter.move_joints([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.7], 1.0) is True
    mark = nero.recorder.mark()
    adapter.disconnect()
    _home_then_stop(nero.sent(mark), 7)
    assert nero.arm.q == pytest.approx([0.0] * 7, abs=math.radians(1.0))


def test_a_stopped_nero_does_not_move_home(nero: Bench) -> None:
    adapter = nero.connected("agilex_nero")
    target = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.7]
    assert adapter.move_joints(target, 1.0) is True
    adapter.emergency_stop()
    mark = nero.recorder.mark()
    adapter.disconnect()
    assert nero.sent(mark) == []
    assert nero.arm.q == pytest.approx(target, abs=1e-5)


def test_nero_1_10_refuses_poses(monkeypatch: pytest.MonkeyPatch) -> None:
    found = Bench(monkeypatch, FakePiper(joints=7, firmware="1.10", has_gripper=False))
    adapter = found.connected("agilex_nero")
    try:
        assert adapter.get_firmware_profile() == "default"
        with pytest.raises(RuntimeError, match="1.11 or later"):
            adapter.move_to_pose((0.1, 0.0, 0.2))
        with pytest.raises(RuntimeError, match="1.11 or later"):
            adapter.get_end_effector_pose()
        assert adapter.get_telemetry().pose == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        assert adapter.move_joints([0.1] * 7) is True
    finally:
        adapter.disconnect()


def test_the_stand_in_records_only_what_it_was_sent() -> None:
    recorder = Recorder.still()
    arm = FakePiper()
    module, _ = fake_can_for(arm, recorder)
    bus = module.Bus(interface="socketcan", channel="can0", bitrate=1_000_000)
    try:
        bus.send(module.Message(arbitration_id=0x150, data=bytes.fromhex("0100000000000000")))
        assert [(s.what, s.moves) for s in recorder.sent] == [("0x150", False)]
        assert bus.recv(timeout=0.5) is not None
    finally:
        bus.shutdown()
