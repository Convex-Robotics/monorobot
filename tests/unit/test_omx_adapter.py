"""The ROBOTIS OMX drivers on the stand-in Dynamixel servos."""

from __future__ import annotations

import logging
import math
import threading
import time
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.interbotix_xsarm import adapter as xs
from monorobot.hal.adapters.interbotix_xsarm.adapter import joint_limits
from monorobot.hal.adapters.robotis_omx import adapter as omx
from monorobot.hal.adapters.robotis_omx.adapter import OMX_F, OMX_L, OMXFollowerAdapter, OMXLeaderAdapter
from monorobot.hal.base import UnsupportedTorqueModeError
from monorobot.hal.hold import HoldsAtStop
from tests.robots.fake_dynamixel import (
    FakeDynamixelBus,
    FakeServo,
    fake_sdk_for,
    limp_since,
    omx_f_servos,
    omx_l_servos,
    open_manipulator_x_servos,
    rad,
    ticks,
)
from tests.robots.fake_sdk import install_modules
from tests.robots.limits import assert_each_limit_is_refused
from tests.robots.rigs.interbotix_xsarm import hold_at

pytestmark = pytest.mark.unit

PORT = "/dev/ttyACM0"
COMMIT = "cb946894a8b5d242d2d4e012f93f01eecac5a3ce"
TARGET = [0.2, -0.5, 0.5, 0.3, 0.2]
# The maker's Min and Max Position Limit per joint (omx_f.ros2_control.xacro): none on 11, 14 and 15, which in
# position mode is one turn.
REGISTER_TICKS = [(0, 4095), (830, 3129), (1024, 3140), (0, 4095), (0, 4095)]
# The maker's hardware page, degrees, typed apart from the driver.
PAGE_DEG = [(-270, 360), (-120, 90), (-120, 90), (-100, 100), (-270, 270)]
# The maker's poses (omx_f.srdf).
INIT = [0.0, 0.0, 0.0, 0.0, 0.0]
HOME = [0.0, -1.57, 1.57, 1.57, 0.0]


class Arm:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, servos: list[FakeServo]) -> None:
        self.bus = FakeDynamixelBus(servos)
        module, self.recorder = fake_sdk_for({PORT: self.bus})
        install_modules(monkeypatch, {"dynamixel_sdk": module})
        self.built: list[object] = []

    def make(self, cls: type = OMXFollowerAdapter) -> object:
        adapter = cls(port=PORT)
        self.built.append(adapter)
        return adapter

    def connected(self, cls: type = OMXFollowerAdapter) -> object:
        adapter = self.make(cls)
        assert adapter.connect() is True
        return adapter

    def writes(self, since: int = 0) -> list[tuple]:
        return [s.args for s in self.recorder.since(since) if s.what == "write"]

    def sent(self, since: int = 0) -> list[tuple[str, tuple]]:
        return [(s.what, s.args) for s in self.recorder.since(since) if s.what in ("write", "sync_write")]


@pytest.fixture
def arm(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Arm]]:
    monkeypatch.setattr(xs, "REST_SPEED", 1.0)
    monkeypatch.setattr(xs, "REST_PROFILE_VELOCITY", 0)
    made: list[Arm] = []

    def make(servos: list[FakeServo] | None = None) -> Arm:
        found = Arm(monkeypatch, servos if servos is not None else omx_f_servos())
        made.append(found)
        return found

    yield make
    for found in made:
        for adapter in found.built:
            try:
                adapter.disconnect()
            except Exception:  # noqa: BLE001 - tidying up
                pass


@pytest.mark.parametrize("slug", ["robotis_omx_f", "robotis_omx_l"])
def test_each_row_is_a_preview_on_usb_with_no_usb_id(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    assert row.preview and row.tested_against and row.limits_source
    assert COMMIT in row.limits_source and "hardware_omx.html" in row.limits_source
    assert "one turn" in row.limits_source and "our numbers" in row.limits_source
    assert row.connect == "usb" and row.usb_ids == () and row.family == "robotis_omx" and row.extra == "robotis_omx"
    assert row.stop_effect == ("holds" if slug == "robotis_omx_f" else "released")


def test_the_follower_holds_with_no_process() -> None:
    assert issubclass(OMXFollowerAdapter, HoldsAtStop) and OMXFollowerAdapter.HOLD_NEEDS_THE_PROCESS is False


def test_the_gate_is_written_down_with_its_source() -> None:
    text = (Path(omx.__file__).parent / "description" / "SOURCE.txt").read_text(encoding="utf-8")
    assert "Present Position 0.0015339807878856412 rad" in text and "-3.14159265359" in text
    assert "tick 2048 is the URDF's zero on every joint" in text
    assert "transmission_to_joint_matrix" in text


def _urdf_limits(path: Path) -> list[tuple[float, float]]:
    out = {}
    for joint in ElementTree.parse(path).getroot().findall("joint"):
        limit = joint.find("limit")
        if joint.get("type") == "revolute" and limit is not None:
            out[joint.get("name")] = (float(limit.get("lower")), float(limit.get("upper")))
    return [out[f"joint{i}"] for i in range(1, 6)]


def test_each_limit_is_the_tightest_source_less_the_margin() -> None:
    urdf = _urdf_limits(OMX_F.urdf)
    assert urdf == [(-2 * math.pi, 2 * math.pi)] * 5
    for (lo, hi), (u_lo, u_hi), (t_lo, t_hi), (p_lo, p_hi) in zip(joint_limits(OMX_F), urdf, REGISTER_TICKS,
                                                                    PAGE_DEG, strict=True):
        assert lo == pytest.approx(max(u_lo, rad(t_lo), math.radians(p_lo)) + 0.02, abs=1e-12)
        assert hi == pytest.approx(min(u_hi, rad(t_hi), math.radians(p_hi)) - 0.02, abs=1e-12)


def test_joints_1_and_5_are_kept_to_one_turn() -> None:
    for index in (0, 4):
        lo, hi = joint_limits(OMX_F)[index]
        assert -math.pi < lo and hi < math.pi
    for servo in OMX_F.servos:
        assert servo.mode != 4


@pytest.mark.parametrize("cls", [OMXFollowerAdapter, OMXLeaderAdapter])
def test_one_degree_past_each_limit_is_refused(cls: type) -> None:
    assert_each_limit_is_refused(cls, [(lo + hi) / 2 for lo, hi in joint_limits(cls.TABLE)])


def test_the_rest_pose_is_the_makers_home_inside_the_limits() -> None:
    for value, (lo, hi) in zip(OMX_F.sleep, joint_limits(OMX_F), strict=True):
        assert lo <= value <= hi
    moved = [i for i, (a, b) in enumerate(zip(OMX_F.sleep, HOME, strict=True)) if a != b]
    assert moved == [2] and OMX_F.sleep[2] == pytest.approx(HOME[2] - 0.02)
    assert list(OMX_F.home) == INIT


def test_the_model_check_knows_both_xl330s() -> None:
    assert {s.model for s in OMX_L.servos} == {1200, 1190}
    assert {s.model for s in OMX_F.servos} == {1060, 1200}


def test_connect_writes_position_mode_and_the_velocity_profile_with_torque_off(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    found.recorder.assert_still_since(0)
    modes = {args[0]: args[2] for args in found.writes() if args[1] == 11}
    assert modes == {11: 3}, "joint 1 leaves the maker's extended mode for one turn; nothing else changes"
    assert all(s.memory[10] & 0b100 == 0 for s in found.bus.servos.values())
    assert found.bus.servos[16].memory[11] == 5
    assert not [a for a in found.writes() if a[1] == 63], "the gripper's Shutdown is left as found"
    assert adapter.get_joint_positions() == pytest.approx(list(OMX_F.sleep), abs=2e-3)


def test_no_mode_but_position_and_current_based_position_is_ever_written(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    adapter.move_joints(TARGET, 1.0)
    adapter.gripper_open()
    adapter.disconnect()
    assert {a[2] for a in found.writes() if a[1] == 11} <= {3, 5}


def test_a_wrong_servo_is_named(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    servos = omx_f_servos()
    servos[0] = FakeServo(id=11, model=1200)
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "servo 11 is an XL330-M288 (1200), not the XL430-W250 an OMX-F has" in caplog.text
    assert found.writes() == []


def test_a_servo_one_past_the_table_is_refused(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    found = arm([*omx_f_servos(), FakeServo(id=17, model=1200)])
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "this arm has more servos than an OMX-F: servo 17 answers" in caplog.text
    assert found.writes() == []


def test_with_torque_on_nothing_is_written(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    servos = omx_f_servos()
    for servo in servos:
        servo.memory[64] = 1
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert ("its servos are set up differently (servo 11 Drive Mode is time-based), so it can't be lowered from "
            "here. Support the arm, then switch its power off.") in caplog.text
    assert found.writes() == []


def test_the_first_move_writes_goals_then_torque_on(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    sent = found.sent()
    first_goal = next(i for i, (what, args) in enumerate(sent) if what == "sync_write" and args[0] == 116)
    first_torque = next(i for i, (what, args) in enumerate(sent) if what == "write" and args[1] == 64)
    assert first_goal < first_torque
    assert [args[0] for what, args in sent if what == "write" and args[1] == 64] == [11, 12, 13, 14, 15, 16]
    assert adapter.get_joint_positions() == pytest.approx(TARGET, abs=0.02)


def test_a_stop_holds_and_never_turns_torque_off(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("r", adapter.move_joints([1.2, -1.57, 1.55, 1.57, 0.0],
                                                                                      1 / 3)))
    thread.start()
    time.sleep(0.3)
    adapter.emergency_stop()
    thread.join(3.0)
    assert out["r"] is False
    adapter.disconnect()
    assert adapter.exit_effect == "hold" and limp_since(found.recorder, 0) == []
    assert all(found.bus.torque().values())


def test_the_app_end_folds_to_rest_then_turns_torque_off(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    adapter.disconnect()
    assert adapter.exit_effect == "rest" and not any(found.bus.torque().values())
    positions = found.bus.positions()
    assert [rad(positions[i]) for i in range(11, 16)] == pytest.approx(list(OMX_F.sleep), abs=0.05)


def test_a_fault_latches_with_the_words(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    found.bus.fault(13, bit=2)
    with caplog.at_level(logging.ERROR):
        assert adapter.move_joints([0.0, -0.5, 0.5, 0.3, 0.2], 1.0) is False
    assert "servo 13 (joint3) reports overheating: if it turned its torque off the arm may have dropped" in caplog.text
    assert found.bus.reboots == []


def test_the_gripper_closes_on_its_current_fence_and_opens_fully_only(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.gripper_open() is True
    assert adapter.gripper_get_width() == pytest.approx(1.0, abs=0.03)
    found.bus.block[16] = float(ticks(0.5))
    assert adapter.gripper_close() is True
    assert (16, 102, omx.GRIP_CURRENT) in found.writes()
    with pytest.raises(ValueError, match="opens fully only"):
        adapter.gripper_open(0.02)


def test_the_leader_reads_all_six_and_never_writes(arm: Callable[..., Arm]) -> None:
    found = arm(omx_l_servos())
    leader = found.connected(OMXLeaderAdapter)
    assert len(leader.get_joint_positions()) == 5
    assert leader.get_gripper_position() == pytest.approx(0.3, abs=2e-3)
    with pytest.raises(UnsupportedTorqueModeError):
        leader.move_joints(TARGET, 0.5)
    leader.disconnect()
    assert found.sent() == []


def test_the_leader_refuses_torque_on(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    servos = omx_l_servos()
    servos[5].memory[64] = 1
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make(OMXLeaderAdapter).connect() is False
    assert "servo 6 of this leader has torque on" in caplog.text and found.sent() == []


def test_the_notice_names_the_vendored_description_and_its_commit() -> None:
    repo = Path(omx.__file__).resolve().parents[4]
    notice = (repo / "NOTICE").read_text(encoding="utf-8")
    assert COMMIT in notice and "monorobot/hal/adapters/robotis_omx/description/" in notice
    assert "dynamixel_hardware_interface" in notice
    folder = repo / "monorobot/hal/adapters/robotis_omx/description"
    assert "Apache License" in (folder / "LICENSE").read_text(encoding="utf-8")
    assert COMMIT in (folder / "SOURCE.txt").read_text(encoding="utf-8")


def test_each_leader_names_its_own_type_in_its_telemetry(arm: Callable[..., Arm]) -> None:
    found = arm(omx_l_servos())
    leader = found.connected(OMXLeaderAdapter)
    assert leader.get_telemetry().robot == "robotis_omx_l"
    assert OMXFollowerAdapter.TABLE.slug == "robotis_omx_f"


# On the vendored URDF, the direct way down from STAGED_START dips the wrist toward the table and the maker's "init"
# clears; from BLOCKED_START both do.
STAGED_START = [0.0, 0.11, 1.5, -1.56, 0.0]
BLOCKED_START = [0.0, 0.35, 1.46, 1.49, 0.0]
JOINT_SERVOS = (11, 12, 13, 14, 15)


def _holding(arm: Callable[..., Arm], joints: list[float]) -> tuple[Arm, object]:
    found = arm()
    hold_at(found.bus, OMX_F, joints)
    adapter = found.connected()
    assert found.writes() == [] and all(found.bus.torque().values()), "taken over as it holds"
    return found, adapter


def _joints(found: Arm) -> list[float]:
    positions = found.bus.positions()
    return [rad(positions[i]) for i in JOINT_SERVOS]


def test_the_follower_lowers_and_releases_from_the_window_and_the_leader_does_not() -> None:
    assert OMXFollowerAdapter.LOWER == "release" and ROBOT_TYPES["robotis_omx_f"].lower == "release"
    assert OMXLeaderAdapter.__dict__.get("LOWER") is None and not hasattr(OMXLeaderAdapter, "lower_to_rest")
    assert ROBOT_TYPES["robotis_omx_l"].lower is None
    assert OMX_F.staged == (0.0,) * 5 and OMX_F.rest_name == "rest pose"


def test_a_lower_folds_to_the_makers_home_and_releases_distal_first(arm: Callable[..., Arm]) -> None:
    found, adapter = _holding(arm, TARGET)
    assert adapter.rest_path(TARGET) == [list(OMX_F.sleep)]
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is True
    assert _joints(found) == pytest.approx(list(OMX_F.sleep), abs=0.05) and not any(found.bus.torque().values())
    assert not [a for a in found.writes(mark) if a[1] < 64], "nothing written to EEPROM"
    assert [a[0] for a in found.writes(mark) if a[1] == 64] == [16, 15, 14, 13, 12, 11]
    assert not found.bus.port_open


def test_a_blocked_direct_way_goes_through_the_makers_init(arm: Callable[..., Arm]) -> None:
    found, adapter = _holding(arm, STAGED_START)
    assert adapter.rest_path(STAGED_START) == [[0.0] * 5, list(OMX_F.sleep)]
    assert adapter.lower_to_rest() is True
    assert _joints(found) == pytest.approx(list(OMX_F.sleep), abs=0.05)


def test_a_blocked_way_moves_nothing_and_says_its_rest_pose(arm: Callable[..., Arm]) -> None:
    found, adapter = _holding(arm, BLOCKED_START)
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is False
    assert adapter.lower_words == "The way to its rest pose passes too close to the table, so it holds where it is."
    assert found.sent(mark) == [] and all(found.bus.torque().values())


def test_a_stop_mid_lower_holds_and_never_turns_torque_off(arm: Callable[..., Arm], monkeypatch) -> None:
    monkeypatch.setattr(xs, "REST_SPEED", 0.2)
    found, adapter = _holding(arm, [1.2, -1.57, 1.55, 1.57, 0.0])
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("lowered", adapter.lower_to_rest()))
    thread.start()
    time.sleep(0.5)
    adapter.emergency_stop()
    thread.join(5.0)
    assert out["lowered"] is False and limp_since(found.recorder, 0) == [] and all(found.bus.torque().values())


def test_a_stop_that_waits_for_the_bus_a_lower_closes_still_has_its_hold_written(arm: Callable[..., Arm],
                                                                                  monkeypatch) -> None:
    """The Stop latches, then loses the processor before it has the bus; the Lower closes its bus first, and the close
    must write the hold the Stop is owed."""
    found, adapter = _holding(arm, [1.2, -1.57, 1.55, 1.57, 0.0])
    found.bus.block[11] = float(ticks(1.1))
    latched, go_on = threading.Event(), threading.Event()
    latch = xs._Stops.stop

    def held_back(self: object, *args: object, **kwargs: object) -> None:
        latch(self, *args, **kwargs)
        if threading.current_thread() is not threading.main_thread():
            latched.set()
            go_on.wait(5.0)

    monkeypatch.setattr(xs._Stops, "stop", held_back)
    stopper = threading.Thread(target=adapter.emergency_stop, name="stop", daemon=True)
    seen = {"goals": 0}
    write = found.bus.sync_write

    def sync_write(address: int, size: int, values: dict[int, int]) -> int:
        result = write(address, size, values)
        if address == 116 and threading.current_thread() is threading.main_thread():
            seen["goals"] += 1
            if seen["goals"] == 10:                     # well on its way, the first joint blocked since its third
                seen["mark"] = found.recorder.mark()
                stopper.start()
                assert latched.wait(5.0)                # latched, while this packet still has the bus
        return result

    monkeypatch.setattr(found.bus, "sync_write", sync_write)
    try:
        assert adapter.lower_to_rest() is False
    finally:
        go_on.set()
    stopper.join(5.0)
    assert not stopper.is_alive() and adapter.lower_words == "It was stopped, so it holds where it is."
    holds = [args[1] for what, args in found.sent(seen["mark"]) if what == "sync_write" and args[0] == 116]
    here = found.bus.positions()
    assert len(holds) == 1 and set(holds[0]) == {*JOINT_SERVOS, 16}, "one hold: every joint and the gripper"
    assert all(abs(goal - here[i]) <= 2 for i, goal in holds[0].items()), "each goal where its servo reads"
    assert abs(found.bus.value(11, 116) - here[11]) <= 2, "the blocked joint no longer pushes toward rest"
    assert limp_since(found.recorder, 0) == [] and all(found.bus.torque().values()) and not found.bus.port_open


def test_a_limp_follower_past_a_limit_is_left_as_it_is(arm: Callable[..., Arm]) -> None:
    servos = omx_f_servos()
    servos[1].position = 830 - 34.0                    # joint 2 three degrees past its Min Position Limit
    found = arm(servos)
    adapter = found.connected()
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is True and adapter.lower_words == "It is already resting with its motors off."
    assert found.sent(mark) == []


def test_a_limp_follower_inside_its_registers_but_past_its_spec_limit_is_refused(arm: Callable[..., Arm]) -> None:
    # Joint 4 has no Min or Max Position Limit (one turn), but the spec page stops it at 100 degrees.
    found = arm(omx_f_servos([0.0, -1.57, 1.55, 1.9, 0.0]))
    adapter = found.connected()
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is False
    assert adapter.lower_words == "It lies with its motors off, outside its joint limits, so nothing was moved."
    assert adapter.lower_engaged is False
    assert found.sent(mark) == [] and not any(found.bus.torque().values())
    assert adapter.arrived_at is None


def test_the_bound_covers_the_slowest_way_down() -> None:
    assert xs.REST_SPEED == 0.2
    speeds = [v * xs.REST_SPEED for v in xs.joint_speeds(OMX_F)]
    assert speeds[0] == pytest.approx(0.48)
    limits = joint_limits(OMX_F)
    direct = max(max(abs(lo - r), abs(hi - r)) / v for (lo, hi), r, v in zip(limits, OMX_F.sleep, speeds,
                                                                                strict=True))
    staged = (max(max(abs(lo - s), abs(hi - s)) / v for (lo, hi), s, v in zip(limits, OMX_F.staged, speeds,
                                                                                 strict=True))
              + max(abs(r - s) / v for r, s, v in zip(OMX_F.sleep, OMX_F.staged, speeds, strict=True)))
    worst = max(direct, staged)
    assert 2.5 * worst + 2.0 + 5.0 <= OMXFollowerAdapter.LOWER_MOST_S
    assert worst <= xs.MAX_MOVE_S


def test_no_port_of_this_family_is_ever_opened_at_1200_bit_s(arm: Callable[..., Arm], monkeypatch) -> None:
    import sys

    found, adapter = _holding(arm, TARGET)
    rates: list[int] = []
    handler = sys.modules["dynamixel_sdk"].PortHandler
    real = handler.setBaudRate

    def record(self: object, baudrate: int) -> bool:
        rates.append(baudrate)
        return real(self, baudrate)

    monkeypatch.setattr(handler, "setBaudRate", record)
    for cls in (OMXFollowerAdapter, OMXLeaderAdapter):
        with pytest.raises(ValueError, match="1200"):
            cls(port=PORT, baudrate=1200)
    assert adapter.lower_to_rest() is True
    follower = found.connected()
    assert follower.move_joints(TARGET, 1.0) is True
    follower.disconnect()
    assert rates and set(rates) == {1_000_000}


OMX_X = omx.OPEN_MANIPULATOR_X
# The maker's URDF limits (open_manipulator_x.urdf at the commit above), typed apart from the vendored file.
OMX_X_URDF = [(-math.pi, math.pi), (-1.5, 1.5), (-1.5, 1.4), (-1.7, 1.97)]
OMX_X_HOME = [0.0, -1.0, 0.7, 0.3]


def test_the_open_manipulator_x_row_holds_and_has_no_lower() -> None:
    from monorobot.robot_types import adapters

    row = ROBOT_TYPES["robotis_open_manipulator_x"]
    assert row.name == row.model == "OpenMANIPULATOR-X" and row.role == "follower" and row.preview
    assert row.stop_effect == "holds" and row.lower is None
    assert row.connect == "usb" and row.add_by_hand == ("usb",) and row.usb_ids == () and row.extra == "robotis_omx"
    assert row.joints == ("joint1", "joint2", "joint3", "joint4") and row.capabilities == ("arm", "gripper")
    assert COMMIT in (row.limits_source or "") and "open_manipulator_x.urdf" in (row.limits_source or "")
    assert "the maker sets no servo position limits" in (row.limits_source or "")
    assert list(adapters()["robotis_open_manipulator_x"].hal_ports) == [5754, 5755]
    cls = omx.OpenManipulatorXAdapter
    assert issubclass(cls, HoldsAtStop) and cls.HOLD_NEEDS_THE_PROCESS is False and cls.LOWER is None
    assert "Preview: not yet run on a real robot." in (cls.__doc__ or "")


def test_the_open_manipulator_x_table_is_the_makers_xacro() -> None:
    assert [(s.id, s.model, s.mode, s.reverse, s.limits, s.shadow_of) for s in OMX_X.servos] == [
        (11, 1020, 3, False, None, None), (12, 1020, 3, False, None, None), (13, 1020, 3, False, None, None),
        (14, 1020, 3, False, None, None), (15, 1020, 5, True, None, None)]
    assert OMX_X.joint_ids == (11, 12, 13, 14) and OMX_X.gripper_id == 15 and OMX_X.velocity_limit is None
    assert OMX_X.sleep is None and OMX_X.staged is None and OMX_X.home == (0.0,) * 4
    assert OMX_X.gripper.current == 200 and OMX_X.gripper.pwm is None and OMX_X.gripper.finger_m is None
    # The xacro's unit line: metres = ticks * 0.000017626621790 - 0.036099321; tick 2048 is 0 rad.
    assert OMX_X.gripper.closed_rad == pytest.approx(-0.8703, abs=1e-4)
    assert OMX_X.gripper.open_rad == pytest.approx(1.6535, abs=1e-4)
    assert omx.gripper_rad(0.0) == pytest.approx(0.0, abs=1e-3)


def test_the_open_manipulator_x_limits_are_the_urdf_less_the_margin() -> None:
    assert _urdf_limits_named(OMX_X.urdf, 4) == OMX_X_URDF
    for (lo, hi), (u_lo, u_hi) in zip(joint_limits(OMX_X), OMX_X_URDF, strict=True):
        assert lo == pytest.approx(max(u_lo, rad(0)) + 0.02, abs=1e-12)
        assert hi == pytest.approx(min(u_hi, rad(4095)) - 0.02, abs=1e-12), "one turn in position mode"
    assert xs.joint_speeds(OMX_X) == pytest.approx((2.4,) * 4)
    assert_each_limit_is_refused(omx.OpenManipulatorXAdapter, [0.0, 0.0, 0.0, 0.0])
    for value, (lo, hi) in zip(OMX_X.home, joint_limits(OMX_X), strict=True):
        assert lo <= value <= hi


def _urdf_limits_named(path: Path, count: int) -> list[tuple[float, float]]:
    out = {}
    for joint in ElementTree.parse(path).getroot().findall("joint"):
        limit = joint.find("limit")
        if joint.get("type") == "revolute" and limit is not None:
            out[joint.get("name")] = (float(limit.get("lower")), float(limit.get("upper")))
    return [out[f"joint{i}"] for i in range(1, count + 1)]


def test_the_open_manipulator_x_connects_with_tick_2048_as_zero(arm: Callable[..., Arm]) -> None:
    found = arm(open_manipulator_x_servos())
    adapter = found.connected(omx.OpenManipulatorXAdapter)
    found.recorder.assert_still_since(0)
    assert adapter.get_joint_positions() == pytest.approx(OMX_X_HOME, abs=2e-3)
    assert found.bus.servos[15].memory[10] == 1, "the gripper keeps its direction, the time-based bit cleared"
    assert all(found.bus.servos[i].memory[10] == 0 for i in range(11, 15))
    assert adapter.move_joints([0.2, -0.5, 0.5, 0.3], 1.0) is True
    assert found.bus.servos[15].memory[102] == 200, "the maker's Goal Current"
    assert adapter.gripper_open() is True
    assert found.bus.positions()[15] == pytest.approx(ticks(OMX_X.gripper.open_rad), abs=20), "within 0.03 rad"
    assert adapter.gripper_close() is True and adapter.gripper_get_width() == pytest.approx(0.0, abs=0.02)
    with pytest.raises(ValueError, match="opens fully only"):
        adapter.gripper_open(0.02)
    assert adapter.move_to_home() is True
    assert adapter.get_joint_positions() == pytest.approx([0.0] * 4, abs=0.03), (
        "the maker's init: the upper arm stands up, the forearm and the gripper point forward")


def test_an_open_manipulator_x_whose_gripper_is_not_reversed_is_refused(
        arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    servos = open_manipulator_x_servos()
    servos[4].memory[10] = 4
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make(omx.OpenManipulatorXAdapter).connect() is False
    assert "servo 15 is not reversed: run the maker's setup once, with the arm resting" in caplog.text
    assert found.writes() == []


def test_an_open_manipulator_x_found_holding_and_set_up_differently_says_nothing_of_a_lower(
        arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    servos = open_manipulator_x_servos()           # the maker's xacro: Drive Mode 4, time-based, on 11 to 14
    for servo in servos:
        servo.memory[64] = 1
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make(omx.OpenManipulatorXAdapter).connect() is False
    assert ("its servos are set up differently (servo 11 Drive Mode is time-based), so it can't be taken over from "
            "here. Support the arm, then switch its power off.") in caplog.text
    assert "lowered" not in caplog.text, "it has no Lower"
    assert found.writes() == []


def test_a_refused_connect_says_why_on_the_omx_f_and_nothing_new_on_an_arm_with_no_lower(
        arm: Callable[..., Arm]) -> None:
    found = arm(omx_f_servos())
    hold_at(found.bus, OMX_F, TARGET)
    found.bus.servos[12].memory[9] = 5                # servo 12's Return Delay Time
    adapter = found.make()
    assert adapter.connect() is False
    assert adapter.lower_words == ("Its servos are set up differently (servo 12 Return Delay Time is 5, not 0), so "
                                   "it can't be lowered from here. Support the arm, then switch its power off.")
    assert found.writes() == [] and all(found.bus.torque().values())
    found = arm(omx_f_servos())
    found.bus.servos[13].memory[98] = 7
    adapter = found.make()
    assert adapter.connect() is False
    assert adapter.lower_words == ("Servo 13 has a bus watchdog set by other software: support the arm, then switch "
                                   "its power off and on.")
    servos = open_manipulator_x_servos()              # the maker's xacro: time-based, so held it is refused
    for servo in servos:
        servo.memory[64] = 1
    adapter = arm(servos).make(omx.OpenManipulatorXAdapter)
    assert adapter.connect() is False and adapter.lower_words is None


def test_the_open_manipulator_x_app_end_holds_where_it_is(arm: Callable[..., Arm]) -> None:
    found = arm(open_manipulator_x_servos())
    adapter = found.connected(omx.OpenManipulatorXAdapter)
    assert adapter.move_joints([0.2, -0.5, 0.5, 0.3], 1.0) is True
    mark = found.recorder.mark()
    adapter.disconnect()
    assert adapter.exit_effect == "hold"
    assert found.sent(mark) == [] and limp_since(found.recorder, mark) == [], "nothing moved, torque stays on"
    assert all(found.bus.torque().values())
    assert [rad(found.bus.positions()[i]) for i in range(11, 15)] == pytest.approx([0.2, -0.5, 0.5, 0.3], abs=0.03)


def test_the_open_manipulator_x_has_no_lower_and_writes_nothing_if_asked(arm: Callable[..., Arm]) -> None:
    found = arm(open_manipulator_x_servos())
    hold_at(found.bus, OMX_X, [0.2, -0.5, 0.5, 0.3])
    adapter = found.connected(omx.OpenManipulatorXAdapter)
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is False
    assert adapter.lower_words == "It has no rest pose, so it holds where it is. Support it, then switch it off."
    assert found.sent(mark) == [] and all(found.bus.torque().values()) and not adapter.is_connected()
    assert adapter.exit_effect == "hold"


def test_the_open_manipulator_x_refuses_a_servo_past_its_table_and_1200_bit_s(
        arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    found = arm([*open_manipulator_x_servos(), FakeServo(id=16, model=1020)])
    with caplog.at_level(logging.ERROR):
        assert found.make(omx.OpenManipulatorXAdapter).connect() is False
    assert "this arm has more servos than an OpenMANIPULATOR-X: servo 16 answers" in caplog.text
    with pytest.raises(ValueError, match="1200"):
        omx.OpenManipulatorXAdapter(port=PORT, baudrate=1200)
    caplog.clear()
    found = arm(omx_f_servos())
    with caplog.at_level(logging.ERROR):
        assert found.make(omx.OpenManipulatorXAdapter).connect() is False
    assert "servo 11 is an XL430-W250 (1060), not the XM430-W350 an OpenMANIPULATOR-X has" in caplog.text


def test_the_checklist_takes_the_open_manipulator_x_and_leaves_it_holding(arm: Callable[..., Arm], tmp_path,
                                                                           monkeypatch) -> None:
    import importlib.util
    import sys

    monkeypatch.chdir(tmp_path)
    found = arm(open_manipulator_x_servos())
    path = Path(__file__).resolve().parents[2] / "scripts" / "check_dynamixel_arm.py"
    spec = importlib.util.spec_from_file_location("check_dynamixel_arm", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_dynamixel_arm"] = module
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "STOP_AFTER_S", 0.3)
    monkeypatch.setattr(module, "AFTER_STOP_S", 0.2)
    asked: list[str] = []
    check = module.Checklist("robotis_open_manipulator_x", PORT, ask=lambda q: asked.append(q) or "yes",
                             say=lambda line: None, sdk=sys.modules["dynamixel_sdk"])
    assert check.run() == 0, [s.__dict__ for s in check.steps]
    assert [(s.number, s.result) for s in check.steps][-2:] == [(6, "PASS"), (7, "SKIP")]
    assert "holds where it is" in asked[-1] and not [q for q in asked if "Lower and release" in q]
    assert "rest on something that holds it up" in asked[0]
    assert all(found.bus.torque().values()), "it holds at the end, torque on"
