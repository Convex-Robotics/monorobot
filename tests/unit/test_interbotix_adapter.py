"""The Interbotix drivers on the stand-in Dynamixel servos: the setup rules at connect, the shadow servos, the stop,
the app end, faults, the gripper, the leader, and limits that equal the maker's sources."""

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
from monorobot.hal.adapters.interbotix_xsarm.adapter import (
    VX300S,
    WX250S,
    VX300sAdapter,
    WX250sAdapter,
    WX250sLeaderAdapter,
    angle_to_finger,
    finger_to_angle,
    joint_limits,
)
from monorobot.hal.adapters.robotis_omx.adapter import OMXFollowerAdapter
from monorobot.hal.base import UnsupportedTorqueModeError
from monorobot.hal.hold import HoldsAtStop
from monorobot.robot_types import adapters
from tests.robots.fake_dynamixel import (
    ERROR_DATA_LIMIT,
    STILL_TICKS,
    VX300S_SLEEP,
    FakeDynamixelBus,
    FakeServo,
    fake_sdk_for,
    limp_since,
    omx_f_servos,
    rad,
    ticks,
    vx300s_servos,
    wx250s_servos,
    xsarm_servos,
)
from tests.robots.fake_dynamixel import XSARM_ROWS as MAKER_ROWS
from tests.robots.fake_dynamixel import XSARM_SLEEP as MAKER_SLEEP
from tests.robots.fake_sdk import install_modules
from tests.robots.limits import assert_each_limit_is_refused
from tests.robots.record import Recorder
from tests.robots.rigs.interbotix_xsarm import hold_at

pytestmark = pytest.mark.unit

PORT = "/dev/ttyDXL"
COMMIT = "0bb2b0e6d0e619bff02cf74dbd5af5681dcf80c9"
# The maker's xacro limits in degrees (wx250s.urdf.xacro, vx300s.urdf.xacro at the commit above), typed from the
# files apart from the vendored URDF; None is the maker's +-(pi - 0.00001).
XACRO_DEG = {
    "interbotix_wx250s": [None, (-108, 114), (-123, 92), None, (-100, 123), None],
    "interbotix_vx300s": [None, (-106, 72), (-101, 92), None, (-107, 128), None],
}
# The maker's Min and Max Position Limit per joint's primary (wx250s.yaml, vx300s.yaml).
REGISTER_TICKS = {
    "interbotix_wx250s": [(0, 4095), (819, 3345), (648, 3094), (0, 4095), (910, 3447), (0, 4095)],
    "interbotix_vx300s": [(0, 4095), (841, 2867), (898, 3094), (0, 4095), (830, 3504), (0, 4095)],
}
TARGET = [0.2, -0.3, 0.3, 0.1, 0.2, 0.1]


class Arm:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, servos: list[FakeServo], **kwargs: object) -> None:
        self.bus = FakeDynamixelBus(servos, **kwargs)
        module, self.recorder = fake_sdk_for({PORT: self.bus})
        install_modules(monkeypatch, {"dynamixel_sdk": module})
        self.built: list[object] = []

    def make(self, cls: type = WX250sAdapter) -> object:
        adapter = cls(port=PORT)
        self.built.append(adapter)
        return adapter

    def connected(self, cls: type = WX250sAdapter) -> object:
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

    def make(servos: list[FakeServo] | None = None, **kwargs: object) -> Arm:
        found = Arm(monkeypatch, servos if servos is not None else wx250s_servos(), **kwargs)
        made.append(found)
        return found

    yield make
    for found in made:
        for adapter in found.built:
            try:
                adapter.disconnect()
            except Exception:  # noqa: BLE001 - tidying up
                pass


def _on_everything(servos: list[FakeServo]) -> list[FakeServo]:
    """The maker's setup as this driver writes it, torque on everywhere: an arm another run left holding."""
    for servo in servos:
        servo.memory[10] &= ~0b1100
        if servo.id == 9:
            servo.memory[11] = 3
        servo.memory[64] = 1
    return servos


@pytest.mark.parametrize("slug", ["interbotix_wx250s", "interbotix_vx300s", "interbotix_wx250s_leader"])
def test_each_row_is_a_preview_on_usb_with_no_usb_id(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    assert row.preview and row.tested_against and row.limits_source
    assert row.connect == "usb" and row.add_by_hand == ("usb",) and row.usb_ids == () and row.auto_usb_ids == ()
    assert row.family == "interbotix_xsarm" and row.extra == "interbotix_xsarm"
    assert row.stop_effect == ("released" if slug.endswith("leader") else "holds")


def test_the_followers_hold_with_no_process_and_lower_and_release_from_the_window() -> None:
    for cls in (WX250sAdapter, VX300sAdapter):
        assert issubclass(cls, HoldsAtStop) and cls.HOLD_NEEDS_THE_PROCESS is False
        assert cls.LOWER == "release" and callable(cls.lower_to_rest) and not hasattr(cls, "release")
        assert ROBOT_TYPES[cls.TABLE.slug].lower == "release"
    assert WX250sLeaderAdapter.__dict__.get("LOWER") is None and not hasattr(WX250sLeaderAdapter, "lower_to_rest")
    assert ROBOT_TYPES["interbotix_wx250s_leader"].lower is None


def test_the_limits_sources_name_the_commit() -> None:
    for slug in ("interbotix_wx250s", "interbotix_vx300s"):
        source = ROBOT_TYPES[slug].limits_source or ""
        assert "0.02 rad" in source and "our margin" in source
    assert COMMIT in (ROBOT_TYPES["interbotix_wx250s"].limits_source or "")


def _urdf_limits(path: object) -> dict[str, tuple[float, float]]:
    out = {}
    for joint in ElementTree.parse(path).getroot().findall("joint"):
        limit = joint.find("limit")
        if joint.get("type") == "revolute" and limit is not None:
            out[joint.get("name")] = (float(limit.get("lower")), float(limit.get("upper")))
    return out


@pytest.mark.parametrize(("slug", "table"), [("interbotix_wx250s", WX250S), ("interbotix_vx300s", VX300S)])
def test_the_vendored_urdf_is_the_xacro(slug: str, table: xs.ArmTable) -> None:
    found = _urdf_limits(table.urdf)
    for name, degrees in zip(xs.JOINT_NAMES, XACRO_DEG[slug], strict=True):
        wanted = (-math.pi + 1e-5, math.pi - 1e-5) if degrees is None else tuple(math.radians(d) for d in degrees)
        assert found[name] == pytest.approx(wanted, abs=1e-12), name


@pytest.mark.parametrize(("slug", "table"), [("interbotix_wx250s", WX250S), ("interbotix_vx300s", VX300S)])
def test_the_registers_agree_with_the_urdf(slug: str, table: xs.ArmTable) -> None:
    found = _urdf_limits(table.urdf)
    for name, (lo, hi) in zip(xs.JOINT_NAMES, REGISTER_TICKS[slug], strict=True):
        degrees = ((lo - 2048) * 0.087890625, (hi - 2048) * 0.087890625)
        urdf = tuple(math.degrees(v) for v in found[name])
        assert degrees == pytest.approx(urdf, abs=0.1), name


@pytest.mark.parametrize(("slug", "table"), [("interbotix_wx250s", WX250S), ("interbotix_vx300s", VX300S)])
def test_each_limit_is_the_tighter_source_less_the_margin(slug: str, table: xs.ArmTable) -> None:
    found = _urdf_limits(table.urdf)
    for name, (lo, hi), (t_lo, t_hi) in zip(xs.JOINT_NAMES, joint_limits(table), REGISTER_TICKS[slug], strict=True):
        u_lo, u_hi = found[name]
        assert lo == pytest.approx(max(u_lo, rad(t_lo)) + 0.02, abs=1e-12), name
        assert hi == pytest.approx(min(u_hi, rad(t_hi)) - 0.02, abs=1e-12), name


@pytest.mark.parametrize("cls", [WX250sAdapter, VX300sAdapter, WX250sLeaderAdapter])
def test_one_degree_past_each_limit_is_refused(cls: type) -> None:
    assert_each_limit_is_refused(cls, [(lo + hi) / 2 for lo, hi in joint_limits(cls.TABLE)])


def test_the_sleep_poses_sit_inside_the_limits() -> None:
    for table in (WX250S, VX300S):
        for value, (lo, hi) in zip(table.sleep, joint_limits(table), strict=True):
            assert lo <= value <= hi
    assert VX300S.sleep[1] == -1.83 and WX250S.sleep == (0.0, -1.80, 1.55, 0.0, 0.8, 0.0)


def _nine_servo_table(model: str, slug: str, urdf: str, arm_model: int, wrist_model: int,
                      limits: dict[int, tuple[int, int]], reversed_ids: set[int], sleep: tuple[float, ...],
                      gripper: xs.Gripper | None, gripper_mode: int) -> xs.ArmTable:
    """The WidowX 250 S and ViperX 300 S tables written out by hand: IDs 1 to 9, shadows 3 of 2 and 5 of 4, the
    first seven servos of one model and the last two of another."""
    names = {1: "waist", 2: "shoulder", 3: "shoulder_shadow", 4: "elbow", 5: "elbow_shadow", 6: "forearm_roll",
             7: "wrist_angle", 8: "wrist_rotate", 9: "gripper"}
    servos = tuple(xs.Servo(id=i, name=names[i], model=arm_model if i <= 7 else wrist_model,
                            reverse=i in reversed_ids, mode=gripper_mode if i == 9 else 3,
                            limits=limits.get(i, (0, 4095)), shadow_of={3: 2, 5: 4}.get(i)) for i in range(1, 10))
    prefix = urdf.removesuffix(".urdf")
    return xs.ArmTable(model=model, slug=slug, urdf=xs.DESCRIPTION / urdf, tip=f"{prefix}/ee_gripper_link",
                       servos=servos, joint_ids=(1, 2, 4, 6, 7, 8), gripper_id=9, gripper=gripper, sleep=sleep,
                       home=(0.0,) * 6, velocity_limit=131, staged=(0.0, -0.96, 1.16, 0.0, -0.3, 0.0),
                       rest_frames=tuple(f"{prefix}/{n}" for n in ("upper_forearm_link", "wrist_link",
                                                                   "gripper_link", "ee_gripper_link")))


def test_the_tables_built_from_the_makers_rows_equal_the_ones_before() -> None:
    assert WX250S == _nine_servo_table(
        "WidowX 250 S", "interbotix_wx250s", "wx250s.urdf", 1020, 1060,
        {2: (819, 3345), 3: (819, 3345), 4: (648, 3094), 5: (648, 3094), 7: (910, 3447)}, {3, 5, 7},
        (0.0, -1.80, 1.55, 0.0, 0.8, 0.0), WX250S.gripper, 3)
    assert VX300S == _nine_servo_table(
        "ViperX 300 S", "interbotix_vx300s", "vx300s.urdf", 1120, 1020,
        {2: (841, 2867), 3: (841, 2867), 4: (898, 3094), 5: (898, 3094), 7: (830, 3504)}, {2, 4, 7},
        (0.0, -1.83, 1.55, 0.0, 0.8, 0.0), VX300S.gripper, 5)
    assert WX250S.gripper == xs.Gripper(closed_rad=finger_to_angle(0.015, 0.014, 0.024),
                                        open_rad=finger_to_angle(0.037, 0.014, 0.024), horn_radius=0.014,
                                        arm_length=0.024, finger_m=(0.015, 0.037), pwm=300)
    assert VX300S.gripper == xs.Gripper(closed_rad=finger_to_angle(0.021, 0.022, 0.036),
                                        open_rad=finger_to_angle(0.057, 0.022, 0.036), horn_radius=0.022,
                                        arm_length=0.036, finger_m=(0.021, 0.057), current=200)


def test_the_builder_refuses_rows_out_of_order_or_with_no_gripper_last() -> None:
    rows = ((1, "waist", 1060, False, (0, 4095), None), (2, "gripper", 1060, False, (0, 4095), None))
    assert xs._interbotix("x", "x", "px100.urdf", rows, (0.0,), WX250S.gripper, 3).joint_ids == (1,)
    with pytest.raises(ValueError, match="end with the gripper"):
        xs._interbotix("x", "x", "px100.urdf", rows[::-1], (0.0,), WX250S.gripper, 3)


def test_connect_moves_nothing_and_writes_the_maker_setup_with_torque_off(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    found.recorder.assert_still_since(0)
    assert all(v == 0 for v in found.bus.torque().values()), "torque stays as found"
    for servo in found.bus.servos.values():
        assert servo.memory[10] & 0b100 == 0, f"servo {servo.id} keeps a time-based profile"
    assert found.bus.servos[3].memory[10] & 1 == 1 and found.bus.servos[5].memory[10] & 1 == 1
    assert found.bus.servos[9].memory[11] == 3, "the gripper leaves the maker's PWM mode for position"
    assert adapter.get_joint_positions() == pytest.approx(list(xs.WX250S.sleep), abs=2e-3)


def test_a_wrong_arm_is_named(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    found = arm(vx300s_servos())
    with caplog.at_level(logging.ERROR):
        assert found.make(WX250sAdapter).connect() is False
    assert "this looks like a ViperX 300 S, not a WidowX 250 S" in caplog.text
    assert found.writes() == [] and not found.bus.port_open


def test_an_arm_with_a_servo_past_the_table_is_refused(arm: Callable[..., Arm],
                                                       caplog: pytest.LogCaptureFixture) -> None:
    found = arm([*wx250s_servos(), FakeServo(id=10, model=1060)])
    adapter = found.make()
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "this arm has more servos than a WidowX 250 S: servo 10 answers" in caplog.text
    assert found.writes() == [] and not found.bus.port_open
    assert adapter.motors_unreachable is False, "a bigger arm answers: its motors are reachable"


def test_a_servo_of_the_table_that_does_not_answer_may_be_a_smaller_arm(
        arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    found = arm(wx250s_servos()[:8])
    adapter = found.make()
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "servo 9 did not answer: this may be a smaller arm than a WidowX 250 S, or its power is off" in caplog.text
    assert adapter.motors_unreachable is True and found.writes() == []


def test_the_leader_pings_only_its_table(arm: Callable[..., Arm]) -> None:
    found = arm([*wx250s_servos(), FakeServo(id=10, model=1060)])
    found.connected(WX250sLeaderAdapter)
    assert not [s for s in found.recorder.since(0) if s.what == "ping" and s.args == (10,)]


def test_a_servo_of_another_model_is_named(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    servos = wx250s_servos()
    servos[7] = FakeServo(id=8, model=1020)
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "servo 8 is an XM430-W350 (1020), not the XL430-W250 a WidowX 250 S has" in caplog.text


def test_each_arm_and_servo_name_takes_its_article() -> None:
    from monorobot.hal.adapters.dynamixel_bus import registers as reg
    from monorobot.hal.adapters.robotis_omx import adapter as omx

    articles = {
        "WidowX 250 S": "a", "ViperX 300 S": "a", "PincherX 100": "a", "PincherX 150": "a", "ReactorX 150": "a",
        "ReactorX 200": "a", "WidowX 200": "a", "WidowX 250": "a", "ViperX 250": "a", "ViperX 300": "a",
        "OMX-F": "an", "OMX-L": "an", "OpenMANIPULATOR-X": "an",
        # The servos, said "ex": an XM430-W350.
        "XM430-W350": "an", "XM540-W270": "an", "XL430-W250": "an", "XL330-M288": "an", "XL330-M077": "an",
        "model 1234": "a",
    }
    names = {cls.TABLE.model for cls in (*xs.ADAPTERS.values(), *omx.ADAPTERS.values())}
    assert names | set(reg.MODEL_NAMES.values()) <= set(articles), "every name the words use is listed here"
    for name, article in articles.items():
        assert xs._a(name) == f"{article} {name}"


def test_with_torque_on_nothing_is_written_and_a_difference_is_refused(
        arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    servos = _on_everything(wx250s_servos())
    # Servo 2 still time-based.
    servos[1].memory[10] |= 0b100
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert ("its servos are set up differently (servo 2 Drive Mode is time-based), so it can't be lowered from here. "
            "Support the arm, then switch its power off.") in caplog.text
    assert found.writes() == [] and found.bus.writes == []


def test_with_torque_on_and_the_setup_right_it_takes_the_arm_over_as_it_holds(arm: Callable[..., Arm]) -> None:
    found = arm(_on_everything(wx250s_servos()))
    adapter = found.connected()
    assert found.writes() == [] and all(found.bus.torque().values())
    assert adapter.move_joints(TARGET, 1.0) is True


def test_torque_on_some_servos_only_is_refused(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    servos = wx250s_servos()
    servos[0].memory[64] = 1
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "some servos have torque on and some do not" in caplog.text
    assert found.writes() == []


@pytest.mark.parametrize(("servo", "address", "value", "words"), [
    (3, 10, 0b100, "servo 3 is not reversed"),
    (2, 10, 0b101, "servo 2 is reversed"),
    (3, 12, 255, "servo 3 Secondary ID is 255, not 2"),
])
def test_a_direction_or_secondary_id_is_never_written_and_refuses(
        arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture, servo: int, address: int, value: int,
        words: str) -> None:
    servos = wx250s_servos()
    servos[servo - 1].memory[address] = value
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert f"{words}: run the maker's setup once, with the arm resting" in caplog.text
    assert found.writes() == []


def test_the_shadow_written_after_its_primary_keeps_its_reverse(arm: Callable[..., Arm]) -> None:
    # The stand-in passes EEPROM writes to the shadow too (the worst case), so ID 2's Drive Mode lands on ID 3.
    found = arm(shadow_takes_eeprom=True)
    found.connected()
    drive = [(args[0], args[2]) for args in found.writes() if args[1] == 10]
    assert drive.index((2, 0)) < drive.index((3, 1)), "a primary first, then its shadow"
    assert found.bus.servos[3].memory[10] == 1 and found.bus.servos[5].memory[10] == 1
    assert found.bus.servos[2].memory[10] == 0 and found.bus.servos[4].memory[10] == 0


def test_a_write_in_the_wrong_order_is_caught_before_any_torque_on(
        arm: Callable[..., Arm], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    shadow_first = sorted(WX250S.servos, key=lambda s: {2: 3, 3: 2}.get(s.id, s.id))
    monkeypatch.setattr(WX250sAdapter, "TABLE", xs.ArmTable(**{**WX250S.__dict__, "servos": tuple(shadow_first)}))
    found = arm(shadow_takes_eeprom=True)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "servo 3 is not reversed after the setup was written" in caplog.text
    assert not [args for args in found.writes() if args[1] == 64], "no torque was turned on"


def test_shoulder_servos_far_apart_are_refused(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    servos = wx250s_servos()
    servos[2].error = 300.0
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "the shoulder's two servos disagree" in caplog.text
    assert "run the maker's setup once, or power cycle with the arm resting" in caplog.text


@pytest.mark.parametrize("servos", [wx250s_servos, vx300s_servos])
def test_a_shadow_a_little_off_is_calibrated_in_the_makers_formula(arm: Callable[..., Arm], servos) -> None:
    arms = servos()
    arms[4].error = 60.0
    found = arm(arms)
    found.connected(WX250sAdapter if servos is wx250s_servos else VX300sAdapter)
    positions = found.bus.positions()
    assert abs(positions[5] - positions[4]) <= 1
    assert found.bus.servos[5].memory[20] == pytest.approx(60 if found.bus.servos[5].memory[10] & 1 else -60)


def test_an_attached_arm_a_little_off_is_refused_not_calibrated(
        arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    servos = _on_everything(wx250s_servos())
    servos[2].error = 60.0
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "the shoulder's two servos disagree" in caplog.text and found.writes() == []


def test_startup_configuration_is_cleared_from_firmware_45_and_untouched_below(arm: Callable[..., Arm]) -> None:
    servos = wx250s_servos()
    servos[0].memory[60] = 1
    servos[1].firmware = servos[1].memory[6] = 44
    found = arm(servos)
    found.connected()
    assert found.bus.servos[1].memory[60] == 0
    assert not [a for a in found.writes() if a[1] == 60 and a[0] == 2]


def test_the_shutdown_register_is_left_as_found_and_logged(arm: Callable[..., Arm],
                                                           caplog: pytest.LogCaptureFixture) -> None:
    servos = wx250s_servos()
    servos[8].memory[63] = 21
    found = arm(servos)
    with caplog.at_level(logging.INFO):
        found.connected()
    assert not [a for a in found.writes() if a[1] == 63]
    assert "the gripper, servo 9 (gripper) XL430-W250 firmware V46, Shutdown 21 (left as found)" in caplog.text


def test_connect_times_a_read_and_picks_the_step_rate(arm: Callable[..., Arm]) -> None:
    adapter = arm().connected()
    assert adapter.get_step_rate() == pytest.approx(xs.MAX_STEP_HZ)


def test_the_first_move_writes_goal_where_each_servo_is_then_torque_on(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    mark = found.recorder.mark()
    assert adapter.move_joints(TARGET, 1.0) is True
    sent = found.sent(mark)
    first_goal = next(i for i, (what, args) in enumerate(sent) if what == "sync_write" and args[0] == 116)
    first_torque = next(i for i, (what, args) in enumerate(sent) if what == "write" and args[1] == 64)
    assert first_goal < first_torque
    assert set(sent[first_goal][1][1]) == set(range(1, 10)), "every servo's goal where it reads"
    torque_ids = [args[0] for what, args in sent if what == "write" and args[1] == 64]
    assert torque_ids == [1, 2, 4, 6, 7, 8, 9], "torque on the primaries; the shadows follow"
    assert all(found.bus.torque().values())
    assert adapter.get_joint_positions() == pytest.approx(TARGET, abs=0.02)


def test_profile_and_goals_respect_the_speed_cap(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    mark = found.recorder.mark()
    assert adapter.move_joints([0.3, -1.80, 1.55, 0.0, 0.8, 0.0], 1.0) is True
    profile = next(args[1] for what, args in found.sent(mark) if what == "sync_write" and args[0] == 112)
    assert profile[1] == math.ceil(math.pi * 0.5 / 0.0239691227)
    waist = [args[1][1] for what, args in found.sent(mark) if what == "sync_write" and args[0] == 116 and 1 in args[1]]
    steps = [b - a for a, b in zip(waist, waist[1:], strict=False)]
    assert max(steps) <= math.ceil(math.pi * 0.5 / 50 * 4096 / (2 * math.pi)) + 1


def test_a_move_outside_the_limits_is_refused_and_sends_nothing(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    mark = found.recorder.mark()
    with pytest.raises(ValueError, match="shoulder"):
        adapter.move_joints([0.0, 2.5, 0.0, 0.0, 0.0, 0.0], 0.5)
    found.recorder.assert_still_since(mark)


def test_move_to_pose_goes_through_checked_waypoints(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    position, _ = adapter.get_end_effector_pose()
    goal = (float(position[0]) + 0.03, float(position[1]), float(position[2]) - 0.02)
    assert adapter.move_to_pose(goal, None, 0.25) is True
    now, _ = adapter.get_end_effector_pose()
    assert list(now) == pytest.approx(list(goal), abs=0.01)
    with pytest.raises(ValueError, match="reach"):
        adapter.move_to_pose((2.0, 0.0, 0.0))


def test_a_stop_writes_goal_where_each_primary_is_and_never_torque_off(arm: Callable[..., Arm]) -> None:
    import threading
    import time

    found = arm()
    adapter = found.connected()
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("r", adapter.move_joints([1.2, -1.8, 1.55, 0, 0.8, 0],
                                                                                      1 / 3)))
    thread.start()
    time.sleep(0.4)
    mark = found.recorder.mark()
    adapter.emergency_stop()
    thread.join(3.0)
    assert out["r"] is False
    stop = found.sent(mark)[0]
    assert stop[0] == "sync_write" and stop[1][0] == 116 and set(stop[1][1]) == {1, 2, 4, 6, 7, 8, 9}
    adapter.disconnect()
    assert limp_since(found.recorder, 0) == [], "a stop and the end after it never turn torque off"
    assert adapter.exit_effect == "hold" and all(found.bus.torque().values()) and not found.bus.port_open
    assert adapter.move_joints(TARGET, 1.0) is False


def test_a_stop_before_any_move_writes_nothing(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    mark = found.recorder.mark()
    adapter.emergency_stop()
    assert found.sent(mark) == []
    adapter.disconnect()
    assert adapter.exit_effect is None


def test_the_app_end_folds_to_sleep_then_turns_torque_off(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    mark = found.recorder.mark()
    adapter.disconnect()
    assert adapter.exit_effect == "rest"
    positions = found.bus.positions()
    assert [rad(positions[i]) for i in (1, 2, 4, 6, 7, 8)] == pytest.approx(list(WX250S.sleep), abs=0.05)
    off = [args[0] for args in found.writes(mark) if args[1] == 64 and args[2] == 0]
    assert off == [9, 8, 7, 6, 4, 2, 1], "distal first: the gripper, then each primary from the wrist down"
    assert not any(found.bus.torque().values()), "each shadow followed its primary"
    reads = [s.args[0] for s in found.recorder.since(mark) if s.what == "read" and s.args[1] == 64]
    assert sorted(reads[-9:]) == list(range(1, 10)), "torque read back on every servo by its own ID"
    last_goal = max(i for i, s in enumerate(found.recorder.since(mark)) if s.what == "sync_write")
    first_off = min(i for i, s in enumerate(found.recorder.since(mark)) if s.what == "write" and s.args[1] == 64)
    assert last_goal < first_off, "torque off only once the arm is there"


def test_the_app_end_holds_when_the_sleep_pose_is_not_reached(arm: Callable[..., Arm],
                                                             caplog: pytest.LogCaptureFixture) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    # The shoulder stopped on its way down.
    found.bus.block[2] = float(ticks(-0.8))
    with caplog.at_level(logging.ERROR):
        adapter.disconnect()
    assert adapter.exit_effect == "hold"
    assert limp_since(found.recorder, 0) == [] and all(found.bus.torque().values())
    assert "holds where it is" in caplog.text


def test_a_servo_fault_during_a_move_latches_with_the_words(arm: Callable[..., Arm],
                                                           caplog: pytest.LogCaptureFixture) -> None:
    import threading
    import time

    found = arm()
    adapter = found.connected()
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("r", adapter.move_joints([1.2, -1.8, 1.55, 0, 0.8, 0],
                                                                                      1 / 3)))
    with caplog.at_level(logging.ERROR):
        thread.start()
        time.sleep(0.3)
        found.bus.fault(4)
        thread.join(3.0)
    assert out["r"] is False
    assert ("servo 4 (elbow) reports an overload: if it turned its torque off the arm may have dropped. Support it, "
            "then power the arm off and on.") in caplog.text
    assert found.bus.reboots == [] and adapter.move_joints(TARGET, 1.0) is False
    adapter.disconnect()
    assert adapter.exit_effect == "hold" and limp_since(found.recorder, 0) == []


def test_a_servo_that_stops_answering_latches(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    found = arm()
    adapter = found.connected()
    found.bus.silent.add(7)
    with caplog.at_level(logging.ERROR):
        assert adapter.move_joints(TARGET, 1.0) is False
    assert "servo 7 did not answer" in caplog.text
    assert adapter.move_joints(TARGET, 1.0) is False


def test_a_shadow_that_does_not_turn_on_latches(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    servos = wx250s_servos()
    found = arm(servos)
    adapter = found.connected()
    # It no longer follows servo 2.
    found.bus.servos[3].memory[12] = 255
    found.bus.servos[3].memory[70] = 0
    with caplog.at_level(logging.ERROR):
        assert adapter.move_joints(TARGET, 1.0) is False
    assert "servo 3 (shoulder_shadow) did not turn its torque on" in caplog.text


def test_the_horn_geometry_round_trips() -> None:
    for grip in (WX250S.gripper, VX300S.gripper):
        for finger in (grip.finger_m[0], sum(grip.finger_m) / 2, grip.finger_m[1]):
            angle = finger_to_angle(finger, grip.horn_radius, grip.arm_length)
            assert angle_to_finger(angle, grip.horn_radius, grip.arm_length) == pytest.approx(finger, abs=1e-9)


@pytest.mark.parametrize(("cls", "servos", "mode", "fence"), [
    (WX250sAdapter, wx250s_servos, 3, (100, xs.WX250S_GRIP_PWM)),
    (VX300sAdapter, vx300s_servos, 5, (102, xs.VX300S_GRIP_CURRENT)),
])
def test_the_gripper_never_runs_in_pwm_mode(arm: Callable[..., Arm], cls: type, servos, mode: int,
                                           fence: tuple[int, int]) -> None:
    found = arm(servos())
    adapter = found.connected(cls)
    assert adapter.gripper_open() is True
    assert adapter.gripper_get_width() == pytest.approx(1.0, abs=0.02)
    found.bus.block[9] = float(ticks(cls.TABLE.gripper.open_rad - 0.5))
    assert adapter.gripper_close() is True, "held by what it closed on"
    assert 0.0 < adapter.gripper_get_width() < 1.0
    modes = [args[2] for args in found.writes() if args[1] == 11]
    assert 16 not in modes and found.bus.servos[9].memory[11] == mode
    assert (9, *fence) in found.writes()


def test_a_width_opens_the_fingers_that_far_apart(arm: Callable[..., Arm]) -> None:
    adapter = arm().connected()
    assert adapter.gripper_open(0.05) is True
    grip = WX250S.gripper
    angle = adapter._gripper_angle()
    assert 2 * angle_to_finger(angle, grip.horn_radius, grip.arm_length) == pytest.approx(0.05, abs=0.001)
    with pytest.raises(ValueError, match="span"):
        adapter.gripper_open(0.2)


def test_the_leader_reads_and_never_writes(arm: Callable[..., Arm]) -> None:
    found = arm()
    leader = found.connected(WX250sLeaderAdapter)
    assert leader.get_joint_positions() == pytest.approx(list(WX250S.sleep), abs=2e-3)
    assert 0.0 <= leader.gripper_get_width() <= 1.0
    with pytest.raises(UnsupportedTorqueModeError):
        leader.move_joints(TARGET, 0.5)
    leader.emergency_stop()
    leader.disconnect()
    assert found.sent() == [] and found.bus.writes == []


def test_the_leader_refuses_an_arm_with_torque_on(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    found = arm(_on_everything(wx250s_servos()))
    with caplog.at_level(logging.ERROR):
        assert found.make(WX250sLeaderAdapter).connect() is False
    assert "servo 1 of this leader has torque on: support the arm, then switch its power off and on" in caplog.text
    assert found.sent() == [] and all(found.bus.torque().values())


def test_the_viperx_300_s_leader_reads_and_never_turns_torque_on(arm: Callable[..., Arm],
                                                                 caplog: pytest.LogCaptureFixture) -> None:
    cls = xs.VX300sLeaderAdapter
    row = ROBOT_TYPES["interbotix_vx300s_leader"]
    assert row.role == "leader" and row.stop_effect == "released" and row.lower is None and row.preview
    assert row.capabilities == ("arm",) and row.limits_source == "(as interbotix_vx300s)"
    assert row.joints == xs.JOINT_NAMES and list(adapters()["interbotix_vx300s_leader"].hal_ports) == [5746, 5747]
    assert cls.TABLE is VX300S and not issubclass(cls, HoldsAtStop) and not hasattr(cls, "lower_to_rest")
    assert cls.CAPABILITIES["has_gripper"] is False and "Preview: not yet run on a real robot." in (cls.__doc__ or "")
    found = arm(vx300s_servos())
    leader = found.connected(cls)
    assert leader.get_joint_positions() == pytest.approx([0.0, -1.85, 1.55, 0.0, 0.8, 0.0], abs=2e-3)
    assert leader.get_telemetry().robot == "interbotix_vx300s_leader"
    for call in (lambda: leader.move_joints([0.0] * 6, 0.5), leader.move_to_home, leader.gripper_open,
                 leader.gripper_close):
        with pytest.raises(UnsupportedTorqueModeError):
            call()
    with pytest.raises(UnsupportedTorqueModeError):
        leader.set_torque_mode("hold")
    leader.emergency_stop()
    leader.disconnect()
    assert found.sent() == [] and found.bus.writes == [] and not any(found.bus.torque().values())
    found = arm(_on_everything(vx300s_servos()))
    with caplog.at_level(logging.ERROR):
        assert found.make(cls).connect() is False
    assert "servo 1 of this leader has torque on" in caplog.text and found.sent() == []


def test_nothing_ever_names_a_reboot(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    adapter.move_joints(TARGET, 1.0)
    adapter.emergency_stop()
    adapter.disconnect()
    assert not [s for s in found.recorder.sent if s.what in ("reboot", "factory_reset")]
    assert isinstance(found.recorder, Recorder)


def _checklist():
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "check_dynamixel_arm.py"
    spec = importlib.util.spec_from_file_location("check_dynamixel_arm", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_dynamixel_arm"] = module
    spec.loader.exec_module(module)
    return module


def test_the_checklist_writes_nothing_before_the_owners_word(arm: Callable[..., Arm], tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    found = arm()
    module = _checklist()
    said: list[str] = []
    check = module.Checklist("interbotix_wx250s", PORT, ask=lambda q: "no", say=said.append,
                             sdk=sys_module("dynamixel_sdk"))
    assert check.run() == 0
    assert found.sent() == [], "step 0 only reads, and the setup write waits for a yes"
    assert any("the gripper:" in line and "'shutdown': 52" in line for line in said)
    assert any("Drive Mode is time-based" in line for line in said)
    assert [s.result for s in check.steps] == ["PASS", "SKIP"]


def test_the_checklist_runs_every_step_on_the_stand_in(arm: Callable[..., Arm], tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    found = arm()
    module = _checklist()
    monkeypatch.setattr(module, "STOP_AFTER_S", 0.3)
    monkeypatch.setattr(module, "AFTER_STOP_S", 0.2)
    monkeypatch.setattr(module, "SETTLE_S", 0.0)
    asked: list[str] = []
    check = module.Checklist("interbotix_wx250s", PORT, ask=lambda q: asked.append(q) or "yes", say=lambda line: None,
                             sdk=sys_module("dynamixel_sdk"))
    assert check.run() == 0, [s.__dict__ for s in check.steps]
    assert [s.number for s in check.steps if s.result == "PASS"] == [0, 1, 2, 3, 3, 4, 5, 6, 7]
    assert not any(found.bus.torque().values()), "Lower and release turned torque off at the sleep pose"
    assert ("The arm will move slowly to its sleep pose, then turn its motors off. If its way is blocked it may rise "
            "first. Keep the area clear.") in asked[-1]
    lowered = check.steps[-1].saw
    assert "each joint arrived" in lowered and "degrees from its sleep pose" in lowered
    assert "in the 0 s after torque off" in lowered and "by the first read after it" in lowered
    assert module.SETTLE_S == 0.0
    report = (tmp_path / "check_dynamixel_arm-interbotix_wx250s.json").read_text(encoding="utf-8")
    assert '"step_rate_hz"' in report


def test_the_checklist_reads_a_leader_and_writes_nothing(arm: Callable[..., Arm], tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    found = arm()
    check = _checklist().Checklist("interbotix_wx250s_leader", PORT, ask=lambda q: "yes", say=lambda line: None,
                                   sdk=sys_module("dynamixel_sdk"))
    assert check.run() == 0
    assert found.sent() == []


def sys_module(name: str) -> object:
    import sys

    return sys.modules[name]


def test_the_notice_names_the_vendored_description_and_its_commit() -> None:
    from pathlib import Path

    repo = Path(xs.__file__).resolve().parents[4]
    notice = (repo / "NOTICE").read_text(encoding="utf-8")
    assert COMMIT in notice and "monorobot/hal/adapters/interbotix_xsarm/description/" in notice
    assert "Copyright (c) 2023, Trossen Robotics" in notice and "dynamixel-sdk 4.1.0" in notice
    folder = repo / "monorobot/hal/adapters/interbotix_xsarm/description"
    assert "BSD 3-Clause License" in (folder / "LICENSE").read_text(encoding="utf-8")
    assert COMMIT in (folder / "SOURCE.txt").read_text(encoding="utf-8")


def test_the_checklist_without_its_stop_keeps_the_driver_and_folds_only_when_asked(
        arm: Callable[..., Arm], tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    found = arm()
    module = _checklist()
    monkeypatch.setattr(module, "SETTLE_S", 0.0)
    marks: dict[str, int] = {}

    def ask(question: str) -> str:
        if "Run the end of an app" in question:
            marks["end"] = found.recorder.mark()
        return "no" if "stop it after" in question else "yes"

    check = module.Checklist("interbotix_wx250s", PORT, ask=ask, say=lambda line: None,
                             sdk=sys_module("dynamixel_sdk"))
    assert check.run() == 0, [s.__dict__ for s in check.steps]
    assert [(s.number, s.result) for s in check.steps] == [
        (0, "PASS"), (1, "PASS"), (2, "PASS"), (3, "PASS"), (3, "PASS"), (4, "SKIP"), (5, "PASS"), (6, "PASS"),
        (7, "PASS")]
    before_the_end = [s for s in found.recorder.since(0)][:marks["end"]]
    assert not [s for s in before_the_end if FakeDynamixelBus.limp(s.what, s.args)], \
        "no torque off before the owner said yes to the end of an app"
    assert not any(found.bus.torque().values()), "the end of an app turned torque off at the sleep pose"


def test_a_stop_just_before_the_folds_torque_off_holds(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    moved = adapter._move

    def then_stop(*args: object, **kwargs: object) -> bool:
        reached = moved(*args, **kwargs)
        adapter.emergency_stop()
        return reached

    adapter._move = then_stop
    adapter.disconnect()
    assert limp_since(found.recorder, 0) == [], "a stop never turns torque off"
    assert adapter.exit_effect == "hold" and all(found.bus.torque().values())


def test_a_servo_that_turns_torque_on_at_power_up_is_not_sent_to_power_cycle(
        arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    servos = _on_everything(wx250s_servos())
    servos[0].memory[60] = 1
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "servo 1 turns its torque on at power-up, so a power cycle turns it back on" in caplog.text
    assert "Dynamixel Wizard" in caplog.text and "set up differently" not in caplog.text
    assert found.writes() == []


def test_some_servos_on_at_power_up_name_the_setting_not_a_power_cycle(
        arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    servos = wx250s_servos()
    servos[0].memory[60] = 1
    servos[0].memory[64] = 1
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "servo 1 turns its torque on at power-up" in caplog.text and xs.PARTIAL_WORDS not in caplog.text
    assert found.writes() == []


def test_telemetry_keeps_to_its_share_of_a_slow_bus(arm: Callable[..., Arm], monkeypatch) -> None:
    import time

    found = arm()
    adapter = found.connected()
    delay = 0.01
    for name in ("sync_read", "read"):
        real = getattr(found.bus, name)

        def slow(*args: object, _real: Callable[..., object] = real) -> object:
            time.sleep(delay)
            return _real(*args)

        monkeypatch.setattr(found.bus, name, slow)
    adapter.get_telemetry()
    began = time.monotonic()
    frames = 5
    for _ in range(frames):
        adapter.get_telemetry()
    spent = time.monotonic() - began
    busy = frames * 2 * delay
    assert busy / spent <= xs.TELEMETRY_BUS_SHARE * 1.15, f"telemetry held the bus {busy / spent:.0%} of the time"
    assert adapter.get_telemetry_rate() <= xs.TELEMETRY_BUS_SHARE / (2 * delay) + 1e-9


# From STAGED_START the direct way down dips the gripper toward the table but the staged pose clears; from
# BLOCKED_START both ways do (on the vendored URDF).
STAGED_START = [0.0, -0.51, 1.51, 0.0, 1.98, 0.0]
BLOCKED_START = [0.0, 0.86, 1.35, 0.0, 0.99, 0.0]
JOINT_SERVOS = (1, 2, 4, 6, 7, 8)
RELEASE_ORDER = [9, 8, 7, 6, 4, 2, 1]


def _holding(arm: Callable[..., Arm], joints: list[float], servos: Callable[[], list[FakeServo]] = wx250s_servos,
             cls: type = WX250sAdapter, sag: dict[int, float] | None = None) -> tuple[Arm, object]:
    """An arm another run left holding at ``joints``, and a driver that took it over."""
    found = arm(servos())
    found.bus.sag.update(sag or {})
    hold_at(found.bus, cls.TABLE, joints)
    adapter = found.connected(cls)
    found.recorder.assert_still_since(0)
    assert found.writes() == [], "taken over as it holds: nothing written"
    return found, adapter


def _goals(found: Arm, since: int) -> list[dict[int, int]]:
    return [dict(args[1]) for what, args in found.sent(since) if what == "sync_write" and args[0] == 116]


def _joints(found: Arm) -> list[float]:
    positions = found.bus.positions()
    return [rad(positions[i]) for i in JOINT_SERVOS]


@pytest.mark.parametrize(("cls", "servos"), [(WX250sAdapter, wx250s_servos), (VX300sAdapter, vx300s_servos)])
def test_a_lower_folds_a_holding_arm_and_releases_it_distal_first(arm: Callable[..., Arm], cls: type,
                                                                  servos) -> None:
    found, adapter = _holding(arm, TARGET, servos, cls)
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is True
    assert adapter.lower_words is None and not adapter.partly_released and adapter.exit_effect == "rest"
    assert [rad(found.bus.positions()[i]) for i in JOINT_SERVOS] == pytest.approx(list(cls.TABLE.sleep), abs=0.05)
    assert not any(found.bus.torque().values())
    assert not [a for a in found.writes(mark) if a[1] < 64], "nothing written to EEPROM"
    off = [a[0] for a in found.writes(mark) if a[1] == 64]
    assert off == RELEASE_ORDER and all(a[2] == 0 for a in found.writes(mark) if a[1] == 64), "torque never on"
    tail = [s for s in found.recorder.since(mark)][-9:]
    assert [(s.what, s.args[1]) for s in tail] == [("read", 64)] * 9
    assert sorted(s.args[0] for s in tail) == list(range(1, 10)), "read back by each servo's own ID"
    assert not found.bus.port_open and not adapter.is_connected()
    after = found.recorder.mark()
    adapter.disconnect()
    assert found.recorder.since(after) == [], "a later disconnect sends nothing"


# Read before any fixture sets it to 0 for speed.
REST_PROFILE = xs.REST_PROFILE_VELOCITY
# One unit of Profile Velocity: 0.229 rev/min, in rad/s.
PROFILE_UNIT_RAD_S = 0.229 * 2 * math.pi / 60


def test_the_rest_fence_sits_above_every_rest_speed_and_below_every_top_speed() -> None:
    from monorobot.hal.adapters.robotis_omx.adapter import OMX_F

    assert xs.REST_PROFILE_VELOCITY == 27
    fence = xs.REST_PROFILE_VELOCITY * PROFILE_UNIT_RAD_S
    assert fence == pytest.approx(0.647, abs=1e-3)
    for table, times in ((WX250S, 2.06), (VX300S, 2.06), (OMX_F, 1.35)):
        top = xs.joint_speeds(table)
        rest = max(v * xs.REST_SPEED for v in top)
        assert rest < fence < min(top), table.model
        assert fence / rest == pytest.approx(times, abs=0.02), "the comment's 'about twice' and '1.35 times'"


def _followers() -> list[type]:
    from monorobot.hal.adapters.robotis_omx import adapter as omx

    return [cls for cls in (*xs.ADAPTERS.values(), *omx.ADAPTERS.values())
            if issubclass(cls, xs._XSArmBase) and cls.TABLE.sleep is not None]


def test_no_servo_is_fenced_looser_on_the_way_down_than_on_an_app_move() -> None:
    from monorobot.hal.adapters.robotis_omx.adapter import OMXFollowerAdapter

    assert xs.REST_SPEED == 0.2 and xs.REST_PROFILE_VELOCITY == 27
    for cls in _followers():
        adapter = cls(port=PORT)
        app, rest = adapter._profile(), adapter._rest_profile()
        assert set(rest) == set(cls.TABLE.ids), cls.TABLE.model
        speeds = xs.joint_speeds(cls.TABLE)
        for servo in cls.TABLE.servos:
            assert 1 <= rest[servo.id] <= app[servo.id], f"{cls.TABLE.model} servo {servo.id}"
            joint = adapter._joint_index(servo.id)
            if joint is not None:
                assert rest[servo.id] * PROFILE_UNIT_RAD_S > speeds[joint] * xs.REST_SPEED, "it keeps up the stream"
    for cls in (WX250sAdapter, VX300sAdapter, OMXFollowerAdapter):
        assert cls(port=PORT)._rest_profile() == dict.fromkeys(cls.TABLE.ids, 27), "today's arms: unchanged"
    # The ReactorX 200's shoulder pair: about twice its 0.1 rad/s rest speed, under its own app moves' 21.
    assert xs.RX200Adapter(port=PORT)._rest_profile() == {1: 27, 2: 9, 3: 9, 4: 27, 5: 27, 6: 27, 7: 27}


def test_the_reactorx_200_shoulder_is_fenced_on_its_way_down_below_its_app_moves(arm: Callable[..., Arm],
                                                                                 monkeypatch) -> None:
    monkeypatch.setattr(xs, "REST_SPEED", 0.2)
    monkeypatch.setattr(xs, "REST_PROFILE_VELOCITY", REST_PROFILE)
    cls = xs.RX200Adapter
    found, adapter = _holding(arm, [0.0, -1.72, 1.5, 0.8, 0.0], lambda: xsarm_servos("interbotix_rx200"), cls)
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is True
    profiles = [dict(args[1]) for what, args in found.sent(mark) if what == "sync_write" and args[0] == 112]
    app = {1: 66, 2: 21, 3: 21, 4: 66, 5: 66, 6: 66, 7: 66}
    assert profiles == [app, {1: 27, 2: 9, 3: 9, 4: 27, 5: 27, 6: 27, 7: 27}], "the app's fence, then the rest's"


def test_the_lower_fences_its_move_with_a_slow_profile(arm: Callable[..., Arm], monkeypatch) -> None:
    monkeypatch.setattr(xs, "REST_PROFILE_VELOCITY", REST_PROFILE)
    found, adapter = _holding(arm, [0.0, -1.4, 1.2, 0.0, 0.8, 0.0])
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is True
    profiles = [dict(args[1]) for what, args in found.sent(mark) if what == "sync_write" and args[0] == 112]
    assert profiles[-1] == dict.fromkeys(range(1, 10), 27), "Profile Velocity 27 on every servo before the move"
    accelerations = [dict(args[1]) for what, args in found.sent(mark) if what == "sync_write" and args[0] == 108]
    assert accelerations[-1] == dict.fromkeys(range(1, 10), xs.PROFILE_ACCELERATION)


def test_a_goal_close_to_where_the_servo_sags_is_kept_as_the_start(arm: Callable[..., Arm], monkeypatch) -> None:
    # Small steps: about 4 ticks each.
    monkeypatch.setattr(xs, "REST_SPEED", 0.2)
    near = [0.0, -1.5, 1.3, 0.0, 0.8, 0.0]
    # The shoulder sits 20 ticks below its goal.
    found, adapter = _holding(arm, near, sag={2: 20})
    present = found.bus.positions()[2]
    goal = found.bus.value(2, 116)
    assert goal - present == pytest.approx(20, abs=1)
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is True
    first = _goals(found, mark)[0]
    assert first[2] == goal and first[3] == goal, "the shoulder and its shadow keep the goal they held"
    stream = [g for g in _goals(found, mark)[1:] if set(g) == set(JOINT_SERVOS)]
    assert abs(stream[0][2] - goal) <= 6, "the path starts from the kept goal, not from where it sagged to"


def test_a_goal_far_from_where_the_servo_reads_is_written_where_it_reads(arm: Callable[..., Arm]) -> None:
    found, adapter = _holding(arm, TARGET, sag={2: 40})
    present = round(found.bus.positions()[2])
    mark = found.recorder.mark()
    assert adapter._engage(adapter._stop_count("the test")) is True
    first = _goals(found, mark)[0]
    assert abs(first[2] - present) <= 1 and adapter._kept_start[1] == pytest.approx(rad(first[2]))


def test_a_limp_arm_is_engaged_where_it_reads(arm: Callable[..., Arm]) -> None:
    found = arm(wx250s_servos(TARGET))
    adapter = found.connected()
    mark = found.recorder.mark()
    present = {i: round(v) for i, v in found.bus.positions().items()}
    assert adapter.lower_to_rest() is True
    first = _goals(found, mark)[0]
    assert all(abs(first[i] - present[i]) <= 1 for i in first), "goal = present: torque on moves nothing"
    assert not any(found.bus.torque().values())
    assert _joints(found) == pytest.approx(list(WX250S.sleep), abs=0.05)


def test_the_direct_way_down_when_it_is_clear(arm: Callable[..., Arm]) -> None:
    adapter = WX250sAdapter(port=PORT)
    path = adapter.rest_path(TARGET)
    assert path == [list(WX250S.sleep)]


def test_a_blocked_direct_way_goes_through_the_staged_pose(arm: Callable[..., Arm]) -> None:
    assert WX250sAdapter(port=PORT).rest_path(STAGED_START) == [list(xs.ALOHA_STAGED), list(WX250S.sleep)]
    found, adapter = _holding(arm, STAGED_START)
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is True
    staged = [ticks(v) for v in xs.ALOHA_STAGED]
    passed = [g for g in _goals(found, mark) if set(g) == set(JOINT_SERVOS)
              and all(abs(g[i] - t) <= 1 for i, t in zip(JOINT_SERVOS, staged, strict=True))]
    assert passed, "a goal at the staged pose was sent on the way"
    assert _joints(found) == pytest.approx(list(WX250S.sleep), abs=0.05) and not any(found.bus.torque().values())


def test_a_blocked_way_moves_nothing_and_holds(arm: Callable[..., Arm]) -> None:
    found, adapter = _holding(arm, BLOCKED_START)
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is False
    assert adapter.lower_words == "The way to its sleep pose passes too close to the table, so it holds where it is."
    assert found.sent(mark) == [], "nothing written: no goal, no profile, no torque"
    assert all(found.bus.torque().values()) and not found.bus.port_open and adapter.exit_effect == "hold"


def test_the_app_end_on_a_blocked_way_holds_and_does_not_push(arm: Callable[..., Arm]) -> None:
    found, adapter = _holding(arm, BLOCKED_START)
    mark = found.recorder.mark()
    adapter.disconnect()
    assert adapter.exit_effect == "hold" and found.sent(mark) == [] and all(found.bus.torque().values())


def test_a_move_that_times_out_writes_its_goal_where_it_is(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    # The shoulder stopped on its way down.
    found.bus.block[2] = float(ticks(-0.8))
    mark = found.recorder.mark()
    adapter.disconnect()
    assert adapter.exit_effect == "hold" and all(found.bus.torque().values())
    last = _goals(found, mark)[-1]
    assert set(last) == set(JOINT_SERVOS) and abs(last[2] - ticks(-0.8)) <= 1, "it stops pushing where it is"
    assert abs(found.bus.servos[2].memory[116] - found.bus.positions()[2]) <= 1


SHOULDER_BLOCKED_AT = -1.0
# The register whose read gets no answer after the sleep pose's goal, and how many reads of it pass first.
MISSED_READS = {"its error check as the goals stream": (70, 0), "its error check in the wait": (70, 1),
                "its position read in the wait": (132, 0)}


def _miss_one_read_after_the_sleep_goal(found: Arm, monkeypatch: pytest.MonkeyPatch, table: xs.ArmTable,
                                        address: int, skip: int) -> dict[str, int]:
    """Drop the ``skip + 1``-th sync read of ``address`` after the sleep pose's goal, as a lost status packet the bus
    does not retry. ``seen["missed"]`` counts the dropped reads."""
    from tests.robots.fake_dynamixel import COMM_RX_TIMEOUT

    sleep = {i: ticks(v) for i, v in zip(table.joint_ids, table.sleep, strict=True)}
    seen = {"armed": 0, "after": 0, "missed": 0}
    read, write = found.bus.sync_read, found.bus.sync_write

    def sync_write(where: int, size: int, values: dict[int, int]) -> int:
        if where == 116 and all(abs(values.get(i, 1 << 30) - t) <= 3 for i, t in sleep.items()):
            seen["armed"] = 1
        return write(where, size, values)

    def sync_read(where: int, size: int, ids: list[int]) -> tuple[int, dict[int, int]]:
        if seen["armed"] and not seen["missed"] and where == address and len(ids) > 1:
            seen["after"] += 1
            if seen["after"] > skip:
                seen["missed"] = 1
                return COMM_RX_TIMEOUT, {}
        return read(where, size, ids)

    monkeypatch.setattr(found.bus, "sync_write", sync_write)
    monkeypatch.setattr(found.bus, "sync_read", sync_read)
    return seen


def _assert_the_blocked_shoulder_holds(found: Arm) -> None:
    with found.bus.lock:
        found.bus._advance()
        shoulder = found.bus.servos[2]
        assert rad(shoulder.position) == pytest.approx(SHOULDER_BLOCKED_AT, abs=0.01)
        assert abs(shoulder.memory[116] - shoulder.position) <= STILL_TICKS, (
            "the blocked shoulder still pushes toward its sleep pose")
    assert limp_since(found.recorder, 0) == [] and all(found.bus.torque().values())


@pytest.mark.parametrize(("address", "skip"), MISSED_READS.values(), ids=MISSED_READS.keys())
def test_a_read_missed_on_the_way_down_of_a_lower_leaves_a_blocked_joint_holding_where_it_is(
        arm: Callable[..., Arm], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, address: int,
        skip: int) -> None:
    """Each goal is written where it reads before the Lower closes its bus: after the close no Stop can reach a
    blocked joint still pushing toward its sleep pose."""
    found, adapter = _holding(arm, TARGET)
    found.bus.block[2] = float(ticks(SHOULDER_BLOCKED_AT))
    seen = _miss_one_read_after_the_sleep_goal(found, monkeypatch, WX250S, address, skip)
    with caplog.at_level(logging.WARNING):
        assert adapter.lower_to_rest() is False
    assert seen["missed"] == 1
    assert adapter.lower_words == xs._sentence(xs.FAULT_WORDS) and adapter.exit_effect == "hold"
    assert not found.bus.port_open
    _assert_the_blocked_shoulder_holds(found)
    assert "after the fault, each joint holds where it is" in caplog.text


@pytest.mark.parametrize(("address", "skip"), MISSED_READS.values(), ids=MISSED_READS.keys())
def test_a_read_missed_on_the_way_down_at_an_apps_end_leaves_a_blocked_joint_holding_where_it_is(
        arm: Callable[..., Arm], monkeypatch: pytest.MonkeyPatch, address: int, skip: int) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    found.bus.block[2] = float(ticks(SHOULDER_BLOCKED_AT))
    seen = _miss_one_read_after_the_sleep_goal(found, monkeypatch, WX250S, address, skip)
    adapter.disconnect()
    assert seen["missed"] == 1 and adapter.exit_effect == "hold" and not found.bus.port_open
    _assert_the_blocked_shoulder_holds(found)


def test_a_servo_silent_after_a_fault_keeps_its_goal_and_the_others_hold(arm: Callable[..., Arm],
                                                                       caplog: pytest.LogCaptureFixture) -> None:
    found = arm()
    adapter = found.connected()
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("r", adapter.move_joints([1.2, -1.8, 1.55, 0, 0.8, 0],
                                                                                      1 / 3)))
    with caplog.at_level(logging.WARNING):
        thread.start()
        time.sleep(0.3)
        found.bus.block[2] = float(ticks(found.bus.present(2)))
        found.bus.silent.add(1)
        thread.join(5.0)
    assert out["r"] is False
    assert "no hold could be written for servo 1 (waist), which did not answer" in caplog.text
    with found.bus.lock:
        found.bus._advance()
        shoulder = found.bus.servos[2]
        assert abs(shoulder.memory[116] - shoulder.position) <= STILL_TICKS
    assert all(found.bus.torque().values())


def test_the_rest_move_is_there_at_0_05_rad_and_other_moves_at_0_02(arm: Callable[..., Arm]) -> None:
    assert xs.REACHED_RAD == 0.02 and xs.REST_REACHED_RAD == 0.05
    found = arm()
    adapter = found.connected()
    # 25 ticks is 0.038 rad: past 0.02, inside 0.05.
    found.bus.sag[1] = 25.0
    assert adapter.move_joints(TARGET, 1.0) is False, "an app's move is not there at 0.038 rad"
    assert adapter.lower_to_rest() is True, "the rest move is"
    assert not any(found.bus.torque().values())


def test_one_servo_that_stays_on_gives_partly_released(arm: Callable[..., Arm]) -> None:
    found, adapter = _holding(arm, TARGET)
    found.bus.stuck_on.add(7)
    assert adapter.lower_to_rest() is False
    assert adapter.partly_released is True and adapter.exit_effect == "hold"
    assert adapter.lower_words == "Some of its servos may still hold. Support the arm, then switch its power off."
    assert found.bus.torque()[7] == 1 and found.bus.torque()[2] == 0


def test_a_servo_silent_at_the_read_back_gives_partly_released(arm: Callable[..., Arm], monkeypatch) -> None:
    found, adapter = _holding(arm, TARGET)
    real = found.bus.read

    def silent_after_off(servo_id: int, address: int, size: int):
        if address == 64 and servo_id == 1 and found.bus.torque()[2] == 0:
            return 0, -3001, 0
        return real(servo_id, address, size)

    monkeypatch.setattr(found.bus, "read", silent_after_off)
    assert adapter.lower_to_rest() is False and adapter.partly_released is True


def test_a_stop_mid_lower_holds_where_it_stopped(arm: Callable[..., Arm], monkeypatch) -> None:
    import threading
    import time

    monkeypatch.setattr(xs, "REST_SPEED", 0.2)
    found, adapter = _holding(arm, [1.2, -1.8, 1.55, 0.0, 0.8, 0.0])
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("lowered", adapter.lower_to_rest()))
    thread.start()
    time.sleep(0.5)
    mark = found.recorder.mark()
    began = time.monotonic()
    adapter.emergency_stop()
    took = time.monotonic() - began
    thread.join(5.0)
    assert out["lowered"] is False and took < 3.0
    stop = found.sent(mark)[0]
    assert stop[0] == "sync_write" and stop[1][0] == 116, "the stop's hold went out first"
    assert limp_since(found.recorder, 0) == [] and all(found.bus.torque().values())
    assert adapter.lower_words == "It was stopped, so it holds where it is."
    waist = rad(found.bus.positions()[1])
    assert 0.05 < waist < 1.15, "it holds part way"
    after = found.recorder.mark()
    adapter.disconnect()
    assert found.recorder.since(after) == []


# A whole Lower from here is 40 goals on the stand-in. The waist is blocked 0.1 rad into its way down, so after
# STOP_AFTER_GOALS goals its goal is well past where the block holds it.
BLOCKED_LOWER_START = {WX250sAdapter: [1.2, -1.8, 1.55, 0.0, 0.8, 0.0],
                       VX300sAdapter: [1.2, -1.83, 1.55, 0.0, 0.8, 0.0]}
WAIST_BLOCKED_AT = 1.1
STOP_AFTER_GOALS = 10
# Every primary, and the gripper.
HOLD_SERVOS = {1, 2, 4, 6, 7, 8, 9}


def _stop_held_back_after_its_latch(monkeypatch: pytest.MonkeyPatch, *, held_back: bool = True) -> tuple[
        threading.Event, threading.Event]:
    """Hold a Stop's thread right after its latch until ``go_on`` is set, as a busy computer can. ``latched`` is set
    once it has latched. Only threads other than the main one are held, and none when ``held_back`` is False."""
    latched, go_on = threading.Event(), threading.Event()
    latch = xs._Stops.stop

    def stop(self: object, *args: object, **kwargs: object) -> None:
        latch(self, *args, **kwargs)
        if threading.current_thread() is not threading.main_thread():
            latched.set()
            if held_back:
                go_on.wait(5.0)

    monkeypatch.setattr(xs._Stops, "stop", stop)
    return latched, go_on


def _after_goals(found: Arm, monkeypatch: pytest.MonkeyPatch, count: int, then: Callable[[], None]) -> dict[str, int]:
    """Call ``then`` inside the main thread's ``count``-th Goal Position write, while that packet still has the bus;
    the returned ``mark`` is the recorder's mark just before ``then``."""
    seen = {"goals": 0}
    write = found.bus.sync_write

    def sync_write(address: int, size: int, values: dict[int, int]) -> int:
        result = write(address, size, values)
        if address == 116 and threading.current_thread() is threading.main_thread():
            seen["goals"] += 1
            if seen["goals"] == count:
                seen["mark"] = found.recorder.mark()
                then()
        return result

    monkeypatch.setattr(found.bus, "sync_write", sync_write)
    return seen


def _assert_one_hold_where_it_is(found: Arm, mark: int) -> None:
    holds = [args[1] for what, args in found.sent(mark) if what == "sync_write" and args[0] == 116]
    assert len(holds) == 1, f"one hold after the Stop, not {len(holds)}"
    assert set(holds[0]) == HOLD_SERVOS
    assert found.sent(mark)[-1] == ("sync_write", (116, holds[0])), "the hold is the last thing written"
    here = found.bus.positions()
    assert all(abs(goal - here[i]) <= 2 for i, goal in holds[0].items()), "each goal where its servo reads"
    assert abs(found.bus.value(1, 116) - here[1]) <= 2, "the blocked waist no longer pushes toward its sleep pose"
    assert limp_since(found.recorder, 0) == [] and all(found.bus.torque().values())


@pytest.mark.parametrize("held_back", [True, False], ids=["the stop held back", "the stop on time"])
@pytest.mark.parametrize("cls", [WX250sAdapter, VX300sAdapter])
def test_a_stop_that_waits_for_the_bus_a_lower_closes_still_has_its_hold_written(
        arm: Callable[..., Arm], monkeypatch: pytest.MonkeyPatch, cls: type, held_back: bool) -> None:
    """When the Lower closes its bus before a held-back Stop has it, the close writes the hold the Stop is owed;
    when the Stop has the bus first, it writes the hold itself and the close writes none."""
    servos = wx250s_servos if cls is WX250sAdapter else vx300s_servos
    found, adapter = _holding(arm, BLOCKED_LOWER_START[cls], servos, cls)
    found.bus.block[1] = float(ticks(WAIST_BLOCKED_AT))
    latched, go_on = _stop_held_back_after_its_latch(monkeypatch, held_back=held_back)
    threads: list[threading.Thread] = []

    def stop() -> None:
        thread = threading.Thread(target=adapter.emergency_stop, name="stop", daemon=True)
        threads.append(thread)
        thread.start()
        # Latched, while this packet still has the bus.
        assert latched.wait(5.0)

    seen = _after_goals(found, monkeypatch, STOP_AFTER_GOALS, stop)
    try:
        assert adapter.lower_to_rest() is False
    finally:
        go_on.set()
    threads[0].join(5.0)
    assert not threads[0].is_alive()
    assert adapter.lower_words == "It was stopped, so it holds where it is."
    assert not found.bus.port_open and adapter.exit_effect == "hold"
    assert rad(found.bus.positions()[1]) == pytest.approx(WAIST_BLOCKED_AT, abs=0.01)
    _assert_one_hold_where_it_is(found, seen["mark"])


def test_a_hold_a_stop_was_owed_is_never_written_after_a_later_connect(arm: Callable[..., Arm]) -> None:
    """A goal written where a loaded joint reads would let it sag."""
    found = arm(wx250s_servos(TARGET))
    adapter = found.connected()
    adapter.emergency_stop()
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is False and found.sent(mark) == []
    hold_at(found.bus, WX250S, TARGET)
    assert adapter.connect() is True
    again = found.recorder.mark()
    assert adapter.lower_to_rest() is False and adapter.lower_words == "It was stopped, so it holds where it is."
    assert found.sent(again) == [], "the Stop kept refuses the Lower, and its close writes no hold"


@pytest.mark.parametrize(("value", "words"), [
    (-1, "servo 4's bus watchdog has tripped, so it ignores new goals: support the arm, then switch its power off "
         "and on"),
    (5, "servo 4 has a bus watchdog set by other software: support the arm, then switch its power off and on"),
])
def test_a_bus_watchdog_that_is_not_zero_is_refused(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture,
                                                    value: int, words: str) -> None:
    for holding in (False, True):
        servos = wx250s_servos()
        servos[3].memory[98] = value
        found = arm(servos)
        if holding:
            hold_at(found.bus, WX250S, TARGET)
        caplog.clear()
        with caplog.at_level(logging.ERROR):
            assert found.make().connect() is False
        assert words in caplog.text
        assert found.writes() == [] and not found.bus.port_open


def test_stops_on_an_arm_taken_over_holding_before_any_move_never_let_a_loaded_joint_settle(
        arm: Callable[..., Arm]) -> None:
    """A goal written where the loaded shoulder reads would let it settle 20 ticks (1.8 degrees) lower at each Stop."""
    found, adapter = _holding(arm, TARGET, sag={2: 20.0})
    time.sleep(0.2)
    start, goal = found.bus.present(2), found.bus.servos[2].memory[116]
    assert goal - start == pytest.approx(20, abs=1)
    for _ in range(3):
        adapter.emergency_stop()
        time.sleep(0.3)
        assert found.bus.servos[2].memory[116] == goal
        assert found.bus.present(2) == pytest.approx(start, abs=1)
    assert all(found.bus.torque().values())


def test_a_stop_on_an_arm_taken_over_holding_whose_goal_is_far_holds_it_where_it_reads(
        arm: Callable[..., Arm]) -> None:
    found, adapter = _holding(arm, TARGET)
    with found.bus.lock:
        # The waist was sent somewhere else.
        found.bus.servos[1].memory[116] += 200
    adapter.emergency_stop()
    with found.bus.lock:
        found.bus._advance()
        waist = found.bus.servos[1]
        assert abs(waist.memory[116] - waist.position) <= STILL_TICKS


def _settled(found: Arm, servo_id: int) -> float:
    before = found.bus.present(servo_id)
    for _ in range(100):
        time.sleep(0.05)
        now = found.bus.present(servo_id)
        if now == before:
            return now
        before = now
    raise AssertionError(f"servo {servo_id} did not settle")


def test_a_stop_after_a_move_still_holds_each_joint_where_it_reads(arm: Callable[..., Arm]) -> None:
    """After a move the found goals are gone, so a Stop writes each goal where its servo reads. It is checked on
    what the Stop wrote, so a sag after that write does not count."""
    found, adapter = _holding(arm, TARGET, sag={2: 20.0})
    assert adapter.move_joints([0.25, -0.3, 0.3, 0.1, 0.2, 0.1], 1.0) in (True, False)
    here = _settled(found, 2)
    goal = found.bus.servos[2].memory[116]
    assert goal - here == pytest.approx(20, abs=1)
    mark = found.recorder.mark()
    adapter.emergency_stop()
    holds = _goals(found, mark)
    assert len(holds) == 1 and set(holds[0]) == HOLD_SERVOS
    assert holds[0][2] == round(here), "the Stop kept the goal it found instead of where the shoulder reads"


def _past_its_limit(found: Arm, servo_id: int, ticks_past: int) -> int:
    """Turn ``servo_id`` by hand to ``ticks_past`` below its Min Position Limit; its Goal Position stays where the
    servo powered up. Returns that limit."""
    limit = found.bus.servos[servo_id].memory[52]
    found.bus.turn_by_hand(servo_id, (limit - ticks_past) - found.bus.present(servo_id))
    return limit


def _goal_at_torque_on(found: Arm, servo_id: int) -> list[int]:
    """Each Goal Position ``servo_id`` holds as its Torque Enable 1 is written."""
    seen: list[int] = []
    write = found.bus.write

    def watched(written_id: int, address: int, size: int, value: int) -> tuple[int, int]:
        if written_id == servo_id and (address, int(value)) == (64, 1):
            seen.append(found.bus.servos[servo_id].memory[116])
        return write(written_id, address, size, value)

    found.bus.write = watched  # type: ignore[method-assign]
    return seen


ENGAGE_CASES = [
    (WX250sAdapter, lambda: wx250s_servos([0.0, -1.5, 1.2, 0.0, 0.8, 0.0]), 2, 1),
    (OMXFollowerAdapter, lambda: omx_f_servos((0.0, -1.0, 1.2, 1.0, 0.0)), 12, 1),
]


@pytest.mark.parametrize(("cls", "servos", "servo_id", "joint"), ENGAGE_CASES, ids=["WidowX 250 S", "OMX-F"])
def test_a_limp_joint_just_past_its_limit_gets_its_goal_at_the_limit_before_torque_on(
        arm: Callable[..., Arm], cls: type, servos: Callable[[], list[FakeServo]], servo_id: int, joint: int) -> None:
    """A servo in position mode refuses a goal past its limits, so torque on would drive the joint to the goal it
    powered up with."""
    found = arm(servos(), position_mode_rules=True)
    adapter = found.connected(cls)
    stale = found.bus.servos[servo_id].memory[116]
    # 3 degrees past.
    limit = _past_its_limit(found, servo_id, 34)
    assert abs(stale - limit) > 100, "the goal it powered up with is far from its limit"
    at_torque_on = _goal_at_torque_on(found, servo_id)
    target = adapter.get_joint_positions()
    target[joint] = joint_limits(cls.TABLE)[joint][0] + 0.05
    assert adapter.move_joints(target, 1.0) is True
    assert at_torque_on == [limit], "torque went on with the joint's goal at its limit, never the stale one"


@pytest.mark.parametrize(("cls", "servos", "servo_id", "joint"), ENGAGE_CASES, ids=["WidowX 250 S", "OMX-F"])
def test_a_limp_joint_far_past_its_limit_is_a_fault_with_torque_left_off(
        arm: Callable[..., Arm], cls: type, servos: Callable[[], list[FakeServo]], servo_id: int, joint: int) -> None:
    found = arm(servos(), position_mode_rules=True)
    adapter = found.connected(cls)
    # 17.6 degrees past.
    _past_its_limit(found, servo_id, 200)
    mark = found.recorder.mark()
    target = adapter.get_joint_positions()
    target[joint] = joint_limits(cls.TABLE)[joint][0] + 0.05
    assert adapter.move_joints(target, 1.0) is False
    assert adapter._fault_words.startswith(f"servo {servo_id} ") and "17.6 degrees past" in adapter._fault_words
    assert not any(found.bus.torque().values()), "torque stays off"
    found.recorder.assert_still_since(mark)
    assert adapter.move_joints(target, 1.0) is False, "the fault latches"


def test_torque_never_goes_on_with_a_goal_a_servo_did_not_take(arm: Callable[..., Arm],
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """A sync write gets no answer, so the goals are read back: the elbow refused its goal inside its limits."""
    found = arm(wx250s_servos([0.0, -1.5, 1.2, 0.0, 0.8, 0.0]))
    adapter = found.connected()
    write = found.bus.write

    def refuses_the_elbows_goal(servo_id: int, address: int, size: int, value: int) -> tuple[int, int]:
        if (servo_id, address) == (4, 116):
            return 0, ERROR_DATA_LIMIT
        return write(servo_id, address, size, value)

    monkeypatch.setattr(found.bus, "write", refuses_the_elbows_goal)
    # Its goal is where it powered up, 40 ticks away.
    found.bus.turn_by_hand(4, 40)
    mark = found.recorder.mark()
    assert adapter.move_joints(TARGET, 1.0) is False
    assert adapter._fault_words.startswith("servo 4 (elbow) did not take its Goal Position")
    assert not any(found.bus.torque().values())
    found.recorder.assert_still_since(mark)


def test_a_limp_arm_inside_its_limits_is_engaged_as_before(arm: Callable[..., Arm]) -> None:
    found = arm(wx250s_servos([0.0, -1.5, 1.2, 0.0, 0.8, 0.0]), position_mode_rules=True)
    adapter = found.connected()
    present = {i: found.bus.value(i, 132) for i in WX250S.ids}
    assert adapter.move_joints(adapter.get_joint_positions(), 1.0) is True
    goal_writes = [args for what, args in found.sent() if what == "sync_write" and args[0] == 116]
    assert goal_writes[0][1] == present, "the first goals are where each servo read"


def test_a_limp_arm_past_a_limit_is_left_as_it_is(arm: Callable[..., Arm]) -> None:
    servos = wx250s_servos()
    # The shoulder 3 degrees past its Min Position Limit.
    servos[1].position = 819 - 34.0
    found = arm(servos)
    adapter = found.connected()
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is True
    assert adapter.lower_words == "It is already resting with its motors off."
    assert found.sent(mark) == [], "no torque write and no goal write"
    assert not any(found.bus.torque().values()) and not found.bus.port_open


def test_a_limp_arm_at_its_sleep_pose_is_left_as_it_is(arm: Callable[..., Arm]) -> None:
    found = arm(wx250s_servos([0.02, -1.78, 1.53, 0.0, 0.8, 0.03]))
    adapter = found.connected()
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is True and adapter.lower_words == "It is already resting with its motors off."
    assert found.sent(mark) == []


def test_a_start_that_cannot_be_used_says_why_in_its_own_words() -> None:
    from monorobot.hal.rest_path import WORDS_START_OUTSIDE, WORDS_START_UNREAD, RestPathBlocked

    adapter = WX250sAdapter(port=PORT)
    assert adapter._blocked_words(RestPathBlocked(WORDS_START_OUTSIDE, "")) == \
        "It is outside its joint limits, so it holds where it is."
    assert adapter._blocked_words(RestPathBlocked(WORDS_START_UNREAD, "")) == \
        "Its joints could not be read, so it holds where it is."


def test_a_lower_keeps_the_joints_it_read_just_before_torque_off(arm: Callable[..., Arm]) -> None:
    found, adapter = _holding(arm, TARGET)
    assert adapter.lower_to_rest() is True
    assert adapter.arrived_at == pytest.approx(_joints(found), abs=1e-9), "read under the lock, then nothing moved"
    assert adapter.arrived_at == pytest.approx(list(WX250sAdapter.TABLE.sleep), abs=0.05)


def test_a_limp_arm_on_a_blocked_way_writes_nothing(arm: Callable[..., Arm]) -> None:
    found = arm(wx250s_servos(BLOCKED_START))
    adapter = found.connected()
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is False and "too close to the table" in adapter.lower_words
    assert found.sent(mark) == []


LIMP_SURFACE_WORDS = ("It lies with its motors off; its way down to its sleep pose passes too close to the table, so "
                      "nothing was moved.")


def test_a_limp_arm_whose_lower_is_refused_is_said_to_lie_with_its_motors_off(arm: Callable[..., Arm]) -> None:
    found = arm(wx250s_servos(BLOCKED_START))
    adapter = found.connected()
    assert adapter.lower_to_rest() is False
    assert adapter.lower_words == LIMP_SURFACE_WORDS and adapter.lower_engaged is False
    assert not any(found.bus.torque().values())


LIMP_STOPPED_WORDS = "It was stopped before its motors came on, so it lies as it was."


@pytest.mark.parametrize("when", ["before the Lower", "while it plans"])
def test_a_limp_arm_stopped_before_its_motors_came_on_is_said_to_lie_as_it_was(
        arm: Callable[..., Arm], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
        when: str) -> None:
    found = arm(wx250s_servos(TARGET))
    adapter = found.connected()
    if when == "before the Lower":
        adapter.emergency_stop()
    else:
        plan = adapter.rest_path

        def stopped_while_planning(start: list[float]) -> list[list[float]]:
            adapter.emergency_stop()
            return plan(start)

        monkeypatch.setattr(adapter, "rest_path", stopped_while_planning)
    mark = found.recorder.mark()
    with caplog.at_level(logging.INFO):
        assert adapter.lower_to_rest() is False
    assert adapter.lower_words == LIMP_STOPPED_WORDS and adapter.lower_engaged is False
    assert found.sent(mark) == [] and not any(found.bus.torque().values())
    assert "holds where it is" not in caplog.text


def test_a_holding_arm_stopped_before_its_lower_still_holds_in_its_words(arm: Callable[..., Arm]) -> None:
    found, adapter = _holding(arm, TARGET)
    adapter.emergency_stop()
    assert adapter.lower_to_rest() is False
    assert adapter.lower_words == "It was stopped, so it holds where it is." and adapter.lower_engaged is True
    assert all(found.bus.torque().values())


LIMP_UNREADIED_WORDS = ("It lies with its motors off; its servos could not be readied for torque on, so nothing "
                        "was moved.")


@pytest.mark.parametrize("refusal", ["a goal not taken", "a bus error"])
def test_a_limp_arm_whose_servos_refuse_what_torque_on_needs_is_said_to_lie_with_its_motors_off(
        arm: Callable[..., Arm], monkeypatch: pytest.MonkeyPatch, refusal: str) -> None:
    found = arm(wx250s_servos(TARGET))
    adapter = found.connected()
    write, sync_write = found.bus.write, found.bus.sync_write

    def refuses_the_elbows_goal(servo_id: int, address: int, size: int, value: int) -> tuple[int, int]:
        if (servo_id, address) == (4, 116):
            return 0, ERROR_DATA_LIMIT
        return write(servo_id, address, size, value)

    def profile_not_sent(address: int, size: int, values: dict[int, int]) -> int:
        return -1001 if address == 112 else sync_write(address, size, values)

    if refusal == "a goal not taken":
        monkeypatch.setattr(found.bus, "write", refuses_the_elbows_goal)
        # Its goal is where it powered up, 40 ticks away.
        found.bus.turn_by_hand(4, 40)
    else:
        monkeypatch.setattr(found.bus, "sync_write", profile_not_sent)
    assert adapter.lower_to_rest() is False
    assert adapter.lower_engaged is False
    assert adapter.lower_words == LIMP_UNREADIED_WORDS
    assert not any(found.bus.torque().values())


def test_a_holding_arm_whose_lower_is_refused_still_holds_in_its_words(arm: Callable[..., Arm]) -> None:
    found, adapter = _holding(arm, BLOCKED_START)
    assert adapter.lower_to_rest() is False
    assert adapter.lower_words == "The way to its sleep pose passes too close to the table, so it holds where it is."
    assert adapter.lower_engaged is True and all(found.bus.torque().values())


def test_a_limp_arm_whose_lower_comes_to_a_move_had_its_motors_on(arm: Callable[..., Arm]) -> None:
    found = arm(wx250s_servos(TARGET))
    adapter = found.connected()
    assert adapter.lower_to_rest() is True and adapter.lower_engaged is True


def test_the_park_helper_says_a_limp_arm_whose_lower_was_refused_was_never_engaged(
        arm: Callable[..., Arm], switch_env) -> None:
    """``engaged: false`` lets serve store the arm as it lies instead of holding."""
    import os

    from monorobot.hal import park

    switch_env(MONOROBOT_SIM_ONLY=None)
    for holding, extra in ((False, {"engaged": False}), (True, {})):
        found = arm(wx250s_servos(BLOCKED_START))
        if holding:
            hold_at(found.bus, WX250S, BLOCKED_START)
        events: list[dict] = []
        read_end, write_end = os.pipe()
        try:
            with os.fdopen(read_end, "rb", buffering=0) as stdin:
                code = park.park("interbotix_wx250s", robot_id="arm-1", port=PORT, emit=events.append, stdin=stdin,
                                 exit_now=None)
        finally:
            os.close(write_end)
        words = ("The way to its sleep pose passes too close to the table, so it holds where it is." if holding
                 else LIMP_SURFACE_WORDS)
        assert code == 1
        assert events[-1] == {"event": "error", "code": "holding", "message": words, "lower_words": words, **extra}


@pytest.mark.parametrize("holding", [False, True], ids=["found limp", "found holding"])
def test_the_park_helper_says_a_stop_before_a_limp_arms_motors_came_on_left_it_never_engaged(
        arm: Callable[..., Arm], switch_env, holding: bool) -> None:
    """serve's Stop closes the helper's stdin as it says ``connected``, so the Lower never starts."""
    import os

    from monorobot.hal import park

    switch_env(MONOROBOT_SIM_ONLY=None)
    found = arm(wx250s_servos(TARGET))
    if holding:
        hold_at(found.bus, WX250S, TARGET)
    events: list[dict] = []
    read_end, write_end = os.pipe()
    ends = [write_end]

    def emit(event: dict) -> None:
        events.append(event)
        if event["event"] == "connected":
            os.close(ends.pop())

    with os.fdopen(read_end, "rb", buffering=0) as stdin:
        code = park.park("interbotix_wx250s", robot_id="arm-1", port=PORT, emit=emit, stdin=stdin, exit_now=None)
    for end in ends:
        os.close(end)
    assert code == park.EXIT_STOPPED
    # A lowering event may come before the Stop is seen, or not.
    said = [event for event in events if event["event"] != "lowering"]
    assert said == [{"event": "connected"}, {"event": "stopped", **({} if holding else {"engaged": False})}]
    assert all(found.bus.torque().values()) if holding else not any(found.bus.torque().values())


def test_a_partial_torque_or_a_silent_servo_says_motors_unreachable(arm: Callable[..., Arm]) -> None:
    servos = wx250s_servos()
    servos[0].memory[64] = 1
    adapter = arm(servos).make()
    assert adapter.connect() is False and adapter.motors_unreachable is True
    found = arm()
    found.bus.silent.add(5)
    adapter = found.make()
    assert adapter.connect() is False and adapter.motors_unreachable is True
    adapter = arm(vx300s_servos()).make()
    assert adapter.connect() is False and adapter.motors_unreachable is False, "a wrong arm answers"


def test_an_attached_arm_set_up_differently_says_it_cant_be_lowered(arm: Callable[..., Arm],
                                                                     caplog: pytest.LogCaptureFixture) -> None:
    servos = wx250s_servos()
    found = arm(servos)
    hold_at(found.bus, WX250S, TARGET)
    # Servo 4's Return Delay Time.
    found.bus.servos[4].memory[9] = 5
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert ("its servos are set up differently (servo 4 Return Delay Time is 5, not 0), so it can't be lowered from "
            "here. Support the arm, then switch its power off.") in caplog.text
    assert found.writes() == []


DIFFERENT_WORDS = ("Its servos are set up differently (servo 4 Return Delay Time is 5, not 0), so it can't be lowered "
                   "from here. Support the arm, then switch its power off.")
WATCHDOG_WORDS = ("Servo 4's bus watchdog has tripped, so it ignores new goals: support the arm, then switch its "
                  "power off and on.")
PARTIAL_TORQUE_WORDS = "Some servos have torque on and some do not: support the arm, then switch its power off and on."


def _held_and_set_up_differently(found: Arm) -> None:
    hold_at(found.bus, WX250S, TARGET)
    # Servo 4's Return Delay Time.
    found.bus.servos[4].memory[9] = 5


def _held_with_a_tripped_watchdog(found: Arm) -> None:
    hold_at(found.bus, WX250S, TARGET)
    found.bus.servos[4].memory[98] = -1


def _torque_on_one_servo(found: Arm) -> None:
    found.bus.servos[1].memory[64] = 1


@pytest.mark.parametrize(("refuse", "words", "unreachable"), [
    (_held_and_set_up_differently, DIFFERENT_WORDS, False),
    (_held_with_a_tripped_watchdog, WATCHDOG_WORDS, False),
    (_torque_on_one_servo, PARTIAL_TORQUE_WORDS, True),
], ids=["set up differently", "a tripped watchdog", "torque on one servo"])
def test_a_refused_connect_says_why_in_lower_words(arm: Callable[..., Arm], refuse: Callable[[Arm], None],
                                                   words: str, unreachable: bool) -> None:
    found = arm()
    refuse(found)
    torque = found.bus.torque()
    adapter = found.make()
    assert adapter.connect() is False
    assert adapter.lower_words == words and adapter.motors_unreachable is unreachable
    assert found.writes() == [] and found.bus.writes == [] and found.bus.torque() == torque


def test_other_refused_connects_say_why_too(arm: Callable[..., Arm], monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    found = arm()
    found.bus.silent.add(5)
    adapter = found.make()
    assert adapter.connect() is False and adapter.motors_unreachable is True
    # The window's sentence leaves out what the servo maker's SDK said and the port; the log keeps both.
    assert adapter.lower_words == ("Servo 5 did not answer: this may be a smaller arm than a WidowX 250 S, or its "
                                   "power is off.")
    adapter = arm(vx300s_servos()).make()
    assert adapter.connect() is False
    assert adapter.lower_words == "This looks like a ViperX 300 S, not a WidowX 250 S."
    monkeypatch.setitem(sys.modules, "dynamixel_sdk", None)
    adapter = WX250sAdapter(port=PORT)
    assert adapter.connect() is False
    assert adapter.lower_words == "The servo maker's dynamixel-sdk package is not installed here."


# What the system or the servo maker's SDK could say when a step of the connect fails: a path and its own message.
SYSTEM_SAYS = "[Errno 13] could not open port /dev/ttyDXL: Permission denied: '/Users/someone/.cache/dxl/lock'"


def _open_raises(found: Arm, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    def raises(self: object) -> bool:
        raise OSError(SYSTEM_SAYS)

    monkeypatch.setattr(sys.modules["dynamixel_sdk"].PortHandler, "openPort", raises)


def _setup_read_fails(found: Arm, monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(bus: object, table: object) -> None:
        raise xs.BusError(f"servo 3 did not answer a read of Bus_Watchdog: [TxRxResult] There is no status packet! "
                          f"({SYSTEM_SAYS})")

    monkeypatch.setattr(xs, "read_setup", fails)


def _something_else_breaks(found: Arm, monkeypatch: pytest.MonkeyPatch) -> None:
    def breaks(bus: object, table: object) -> None:
        raise RuntimeError(SYSTEM_SAYS)

    monkeypatch.setattr(xs, "read_setup", breaks)


@pytest.mark.parametrize(("fail", "words"), [
    (_open_raises, xs.PORT_WORDS),
    (_setup_read_fails, xs.BUS_WORDS),
    (_something_else_breaks, None),
], ids=["the port can't be opened", "a read fails", "an error of none of the driver's"])
def test_what_the_sdk_or_the_system_says_at_connect_never_reaches_lower_words(
        arm: Callable[..., Arm], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
        fail: Callable[[Arm, pytest.MonkeyPatch], None], words: str | None) -> None:
    """With none of the driver's own sentences, the helper's words apply; the log keeps the system's text."""
    found = arm()
    fail(found, monkeypatch)
    adapter = found.make()
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert adapter.lower_words == words
    assert SYSTEM_SAYS in caplog.text
    assert found.writes() == [] and found.bus.writes == []


def test_a_port_that_is_not_there_gets_the_port_sentence(arm: Callable[..., Arm],
                                                         caplog: pytest.LogCaptureFixture) -> None:
    arm()
    adapter = WX250sAdapter(port="/dev/ttyDXL-not-there")
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert adapter.lower_words == xs.PORT_WORDS == ("Its port could not be opened: check that its board is plugged "
                                                    "in, then try again.")
    assert "/dev/ttyDXL-not-there could not be opened" in caplog.text


def test_a_connect_that_works_clears_the_words_of_the_one_before(arm: Callable[..., Arm]) -> None:
    found = arm()
    _held_with_a_tripped_watchdog(found)
    adapter = found.make()
    assert adapter.connect() is False and adapter.lower_words == WATCHDOG_WORDS
    found.bus.servos[4].memory[98] = 0
    assert adapter.connect() is True and adapter.lower_words is None


@pytest.mark.parametrize(("refuse", "words", "error"), [
    (_held_and_set_up_differently, DIFFERENT_WORDS, "connect_failed"),
    (_held_with_a_tripped_watchdog, WATCHDOG_WORDS, "connect_failed"),
    (_torque_on_one_servo, PARTIAL_TORQUE_WORDS, "motors_unreachable"),
], ids=["set up differently", "a tripped watchdog", "torque on one servo"])
def test_the_park_helper_passes_on_why_a_connect_was_refused(arm: Callable[..., Arm], switch_env,
                                                             refuse: Callable[[Arm], None], words: str,
                                                             error: str) -> None:
    """With torque on some servos only, the error is motors_unreachable: the arm may not hold."""
    import os

    from monorobot.hal import park

    # A real robot type is parked only with the sim-only switch off.
    switch_env(MONOROBOT_SIM_ONLY=None)
    found = arm()
    refuse(found)
    torque = found.bus.torque()
    events: list[dict] = []
    # A stdin that stays open: closing it is a Stop.
    read_end, write_end = os.pipe()
    try:
        with os.fdopen(read_end, "rb", buffering=0) as stdin:
            code = park.park("interbotix_wx250s", robot_id="arm-1", port=PORT, emit=events.append, stdin=stdin,
                             exit_now=None)
    finally:
        os.close(write_end)
    assert code == 1
    assert events == [{"event": "error", "code": error, "message": words, "lower_words": words}]
    assert found.writes() == [] and found.bus.writes == [] and found.bus.torque() == torque


@pytest.mark.parametrize("how", ["ctrl_c", "stdin"])
def test_a_stop_of_the_park_helper_holds_a_blocked_arm_whose_lower_closes_its_bus_first(
        arm: Callable[..., Arm], switch_env, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    """Ctrl+C is the terminal's stop and a closed stdin is serve's. The stop's thread is held back after its latch,
    so the Lower closes its bus first."""
    import os
    import signal

    from monorobot.hal import park

    # A real robot type is parked only with the sim-only switch off.
    switch_env(MONOROBOT_SIM_ONLY=None)
    found = arm()
    hold_at(found.bus, WX250S, BLOCKED_LOWER_START[WX250sAdapter])
    found.bus.block[1] = float(ticks(WAIST_BLOCKED_AT))
    latched, go_on = _stop_held_back_after_its_latch(monkeypatch)
    lower = xs._XSArmBase.lower_to_rest

    def lower_then_let_the_stop_go_on(self: object) -> bool:
        try:
            return lower(self)
        finally:
            go_on.set()

    monkeypatch.setattr(xs._XSArmBase, "lower_to_rest", lower_then_let_the_stop_go_on)
    read_end, write_end = os.pipe()
    closed: list[int] = []

    def stop() -> None:
        if how == "stdin":
            os.close(write_end)
            closed.append(write_end)
        else:
            signal.raise_signal(signal.SIGINT)
        assert latched.wait(5.0)

    seen = _after_goals(found, monkeypatch, STOP_AFTER_GOALS, stop)
    events: list[dict] = []
    try:
        with os.fdopen(read_end, "rb", buffering=0) as stdin:
            code = park.park("interbotix_wx250s", robot_id="arm-1", port=PORT, emit=events.append, stdin=stdin,
                             exit_now=None)
    finally:
        if not closed:
            os.close(write_end)
    assert code == park.EXIT_STOPPED
    assert [event["event"] for event in events] == ["connected", "lowering", "stopped"]
    assert not found.bus.port_open
    _assert_one_hold_where_it_is(found, seen["mark"])


def test_the_bound_covers_the_slowest_way_down() -> None:
    assert xs.REST_SPEED == 0.2
    for table, cls in ((WX250S, WX250sAdapter), (VX300S, VX300sAdapter)):
        speeds = [v * xs.REST_SPEED for v in xs.joint_speeds(table)]
        limits = joint_limits(table)
        direct = max(max(abs(lo - r), abs(hi - r)) / v for (lo, hi), r, v in zip(limits, table.sleep, speeds,
                                                                                    strict=True))
        staged = (max(max(abs(lo - s), abs(hi - s)) / v for (lo, hi), s, v in zip(limits, table.staged, speeds,
                                                                                     strict=True))
                  + max(abs(r - s) / v for r, s, v in zip(table.sleep, table.staged, speeds, strict=True)))
        worst = max(direct, staged)
        assert worst < 14.5
        assert 2.5 * worst + 2.0 + 5.0 <= cls.LOWER_MOST_S, table.model
        assert worst <= xs.MAX_MOVE_S, "the slowest way down is never refused as too long"


def test_the_rows_say_lower_and_release() -> None:
    for slug in ("interbotix_wx250s", "interbotix_vx300s"):
        assert ROBOT_TYPES[slug].lower == "release"
    assert ROBOT_TYPES["interbotix_wx250s_leader"].lower is None


def test_the_rig_hooks_hold_the_arm_and_read_its_torque(monkeypatch, tmp_path) -> None:
    from tests.robots.rigs.interbotix_xsarm import RIGS

    rig = RIGS["interbotix_wx250s"](monkeypatch, tmp_path)
    rig.hold_at(TARGET)
    assert rig.motors_on() == [True] * 9
    adapter = rig.build()
    assert adapter.connect() is True
    rig.recorder.assert_still_since(0)
    assert adapter.get_joint_positions() == pytest.approx(TARGET, abs=2e-3)
    assert adapter.lower_to_rest() is True and rig.motors_on() == [False] * 9


def test_the_checklist_lowers_an_arm_left_holding(arm: Callable[..., Arm], tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    found = arm()
    module = _checklist()
    assert module.SETTLE_S == 3.0, "the page's settle reading covers 3 s after torque off"
    monkeypatch.setattr(module, "SETTLE_S", 0.0)

    def ask(question: str) -> str:
        return "no" if ("stop it after" in question or "end of an app" in question) else "yes"

    check = module.Checklist("interbotix_wx250s", PORT, ask=ask, say=lambda line: None,
                             sdk=sys_module("dynamixel_sdk"))
    assert check.run() == 0, [s.__dict__ for s in check.steps]
    assert [(s.number, s.result) for s in check.steps][-2:] == [(6, "SKIP"), (7, "PASS")]
    assert not any(found.bus.torque().values())


OTHERS = {
    "interbotix_px100": xs.PX100Adapter, "interbotix_px150": xs.PX150Adapter, "interbotix_rx150": xs.RX150Adapter,
    "interbotix_rx200": xs.RX200Adapter, "interbotix_wx200": xs.WX200Adapter, "interbotix_wx250": xs.WX250Adapter,
    "interbotix_vx250": xs.VX250Adapter, "interbotix_vx300": xs.VX300Adapter,
}
FIVE = ("waist", "shoulder", "elbow", "wrist_angle", "wrist_rotate")
# The maker's xacro limits in degrees (<model>.urdf.xacro at the commit above), typed from the files apart from the
# vendored URDFs; None is the maker's +-(pi - 0.00001).
OTHER_XACRO_DEG = {
    "interbotix_px100": [None, (-111, 107), (-121, 92), (-100, 123)],
    "interbotix_px150": [None, (-113, 111), (-120, 95), (-100, 123), None],
    "interbotix_rx150": [None, (-106, 100), (-102, 95), (-100, 123), None],
    "interbotix_rx200": [None, (-108, 113), (-108, 93), (-100, 123), None],
    "interbotix_wx200": [None, (-108, 113), (-108, 93), (-100, 123), None],
    "interbotix_wx250": [None, (-108, 114), (-123, 92), (-100, 123), None],
    "interbotix_vx250": [None, (-102, 100), (-102, 92), (-100, 123), None],
    "interbotix_vx300": [None, (-106, 72), (-101, 92), (-107, 128), None],
}
OTHER_PORTS = {"interbotix_px100": [5810, 5811], "interbotix_px150": [5812, 5813], "interbotix_rx150": [5814, 5815],
               "interbotix_rx200": [5816, 5817], "interbotix_wx200": [5818, 5819], "interbotix_wx250": [5820, 5821],
               "interbotix_vx250": [5822, 5823], "interbotix_vx300": [5824, 5825]}


def _other_target(cls: type) -> list[float]:
    return [0.2, -0.3, 0.3, 0.2, 0.1][:len(cls.TABLE.joints)]


@pytest.mark.parametrize("slug", sorted(OTHERS))
def test_each_other_row_is_a_holding_preview_with_lower_and_release(slug: str) -> None:
    row, cls = ROBOT_TYPES[slug], OTHERS[slug]
    assert row.preview and row.tested_against and row.family == "interbotix_xsarm" and row.extra == "interbotix_xsarm"
    assert row.connect == "usb" and row.add_by_hand == ("usb",) and row.usb_ids == () and row.auto_usb_ids == ()
    assert row.role == "follower" and row.stop_effect == "holds" and row.lower == "release"
    assert row.capabilities == ("arm", "gripper")
    entry = adapters()[slug]
    assert list(entry.hal_ports) == OTHER_PORTS[slug] and entry.class_name == cls.__name__
    assert row.joints == cls.TABLE.joints == (FIVE[:4] if slug == "interbotix_px100" else FIVE)
    model = slug.removeprefix("interbotix_")
    source = row.limits_source or ""
    assert f"{model}.urdf.xacro" in source and f"{model}.yaml" in source and COMMIT in source
    assert "0.02 rad inside each end, our margin" in source
    assert row.name == row.model == cls.TABLE.model and cls.TABLE.slug == slug
    assert issubclass(cls, HoldsAtStop) and cls.HOLD_NEEDS_THE_PROCESS is False and cls.LOWER == "release"
    assert "Preview: not yet run on a real robot." in (cls.__doc__ or "")


# Each ViperX 300's shoulder on its maker's spec page (interbotix_xsarms_docs docs/specifications/vx300.rst and
# vx300s.rst at f1ee35e, "Default Joint Limits"), degrees, typed apart from the rows; with the table each row's
# limits are read from and the maker's own sleep pose (sleep_positions in vx300.yaml and vx300s.yaml).
VX300_PAGE_SHOULDER_DEG = {"interbotix_vx300": (-101, 101), "interbotix_vx300s": (-101, 101)}
VX300_TABLES = {"interbotix_vx300": (xs.VX300, MAKER_SLEEP["interbotix_vx300"]),
                "interbotix_vx300s": (xs.VX300S, VX300S_SLEEP)}


def test_the_known_spec_page_differences_are_named() -> None:
    assert "elbow -108 degrees" in (ROBOT_TYPES["interbotix_wx250"].limits_source or "")
    assert "-101 to 101 degrees" in (ROBOT_TYPES["interbotix_vx300"].limits_source or "")
    assert "-101 to 101 degrees" in (ROBOT_TYPES["interbotix_vx300s"].limits_source or "")


@pytest.mark.parametrize("slug", sorted(VX300_PAGE_SHOULDER_DEG))
def test_each_viperx_300_row_says_which_way_its_shoulder_differs_from_the_page(slug: str) -> None:
    page_lo, page_hi = VX300_PAGE_SHOULDER_DEG[slug]
    table, maker_sleep = VX300_TABLES[slug]
    lo, hi = (math.degrees(v) for v in xs.source_limits(table)[1])
    low = "looser" if lo < page_lo else "tighter"
    high = "looser" if hi > page_hi else "tighter"
    assert (low, high) == ("looser", "tighter"), "past the page's low end, short of its high end"
    source = ROBOT_TYPES[slug].limits_source or ""
    assert f"{low} than the maker's spec page on the shoulder's low end and {high} on its high end" in source
    wrong_way = "tighter" if low == "looser" else "looser"
    assert f"{wrong_way} than the maker's spec page on the shoulder" not in source, "the old words are gone"
    assert f"the page {page_lo} to {page_hi} degrees, the URDF and the registers {round(lo)} to {round(hi)}" in source
    sleep = math.degrees(maker_sleep[1])
    assert sleep < page_lo, "the maker's own sleep pose is past the page"
    assert f"the maker's own sleep pose, shoulder {round(sleep)}, is past the page's low end" in source


def _robots_row(slug: str) -> str:
    robots = Path(__file__).resolve().parents[2] / "docs" / "robots.md"
    return next(line for line in robots.read_text(encoding="utf-8").splitlines() if f"`{slug}`" in line)


def test_the_robots_page_says_each_follower_refuses_a_servo_one_id_past_its_table() -> None:
    for slug in ("interbotix_wx250s", "interbotix_vx300s", "robotis_omx_f", *OTHERS):
        assert "refuses an arm with a servo one ID past" in _robots_row(slug), slug


@pytest.mark.parametrize("slug", sorted(OTHERS))
def test_each_other_table_is_its_makers_yaml_rows(slug: str) -> None:
    table = OTHERS[slug].TABLE
    rows = [(s.id, s.model, int(s.reverse), s.limits, 255 if s.shadow_of is None else s.shadow_of)
            for s in table.servos]
    assert rows == list(MAKER_ROWS[slug])
    assert table.gripper_id == MAKER_ROWS[slug][-1][0] and table.servo(table.gripper_id).name == "gripper"
    assert table.joint_ids == tuple(r[0] for r in MAKER_ROWS[slug][:-1] if r[4] == 255)
    assert table.velocity_limit == 131 and table.staged is None, "no maker file gives these a staged pose"
    xl = table.servo(table.gripper_id).model == 1060
    assert table.servo(table.gripper_id).mode == (3 if xl else 5)
    assert (table.gripper.pwm, table.gripper.current) == ((300, None) if xl else (None, 200))
    span = (0.021, 0.057) if slug == "interbotix_vx300" else (0.015, 0.037)
    horn = (0.022, 0.036) if slug == "interbotix_vx300" else (0.014, 0.024)
    assert table.gripper.finger_m == span and (table.gripper.horn_radius, table.gripper.arm_length) == horn


def test_the_shadows_turn_the_other_way_as_each_yaml_says() -> None:
    for slug, cls in OTHERS.items():
        for servo in cls.TABLE.servos:
            if servo.shadow_of is None:
                continue
            primary = cls.TABLE.servo(servo.shadow_of)
            assert primary.reverse != servo.reverse, f"{slug} servo {servo.id}"
            assert primary.reverse is (slug in ("interbotix_vx250", "interbotix_vx300")), slug
    assert not [s for s in xs.RX150.servos if s.shadow_of], "the ReactorX 150 has no shadow"
    assert not [s for s in xs.PX100.servos if s.shadow_of], "nor the PincherX 100"
    assert [(s.id, s.shadow_of) for s in xs.PX150.servos if s.shadow_of] == [(3, 2), (5, 4)]


@pytest.mark.parametrize("slug", sorted(OTHERS))
def test_each_other_urdf_is_the_xacro_and_each_limit_the_tighter_source_less_the_margin(slug: str) -> None:
    table = OTHERS[slug].TABLE
    found = _urdf_limits(table.urdf)
    for index, (name, degrees) in enumerate(zip(table.joints, OTHER_XACRO_DEG[slug], strict=True)):
        wanted = (-math.pi + 1e-5, math.pi - 1e-5) if degrees is None else tuple(math.radians(d) for d in degrees)
        assert found[name] == pytest.approx(wanted, abs=1e-12), name
        t_lo, t_hi = MAKER_ROWS[slug][[r[0] for r in MAKER_ROWS[slug]].index(table.joint_ids[index])][3]
        lo, hi = joint_limits(table)[index]
        assert lo == pytest.approx(max(found[name][0], rad(t_lo)) + 0.02, abs=1e-12), name
        assert hi == pytest.approx(min(found[name][1], rad(t_hi)) - 0.02, abs=1e-12), name
        assert table.spec_limits is None


@pytest.mark.parametrize("slug", sorted(OTHERS))
def test_each_other_sleep_pose_sits_inside_the_limits(slug: str) -> None:
    table = OTHERS[slug].TABLE
    for value, (lo, hi) in zip(table.sleep, joint_limits(table), strict=True):
        assert lo <= value <= hi
    moved = {"interbotix_wx200": -1.86, "interbotix_vx300": -1.83}
    wanted = list(MAKER_SLEEP[slug])
    if slug in moved:
        assert abs(wanted[1] - moved[slug]) <= 0.021, "moved just inside our margin"
        wanted[1] = moved[slug]
    assert list(table.sleep) == wanted and table.home == (0.0,) * len(table.joints)
    assert joint_limits(xs.VX250)[1][0] == pytest.approx(-1.7602, abs=1e-4), "0.0002 rad: the <= matters"


@pytest.mark.parametrize("slug", sorted(OTHERS))
def test_each_other_rest_frame_is_on_the_chain_to_the_tip(slug: str) -> None:
    table = OTHERS[slug].TABLE
    prefix = slug.removeprefix("interbotix_")
    assert table.tip == f"{prefix}/ee_gripper_link" and table.rest_frames[-1] == table.tip
    chain = xs.kinematics(table)
    heights = chain.frame_heights([0.0] * len(table.joints), table.rest_frames)
    assert len(heights) == len(table.rest_frames) and all(h > 0.1 for h in heights), "upright, every frame high"
    assert all(h > 0.05 for h in chain.frame_heights(list(table.sleep), table.rest_frames)), "the sleep pose clears"


@pytest.mark.parametrize("cls", sorted(OTHERS.values(), key=lambda c: c.TABLE.slug))
def test_one_degree_past_each_other_limit_is_refused(cls: type) -> None:
    assert_each_limit_is_refused(cls, [(lo + hi) / 2 for lo, hi in joint_limits(cls.TABLE)])


def test_each_other_bound_covers_its_slowest_way_down() -> None:
    assert xs.REST_SPEED == 0.2
    for cls in OTHERS.values():
        table = cls.TABLE
        speeds = [v * xs.REST_SPEED for v in xs.joint_speeds(table)]
        worst = max(max(abs(lo - r), abs(hi - r)) / v for (lo, hi), r, v in zip(joint_limits(table), table.sleep,
                                                                                    speeds, strict=True))
        assert worst <= xs.MAX_MOVE_S, f"{table.model}: the slowest way down is never refused as too long"
        assert 2.5 * worst + 2.0 + 5.0 <= cls.LOWER_MOST_S, table.model
        assert 2.5 * worst + 2.0 <= cls.DISCONNECT_TIMEOUT_S, f"{table.model}: the app end's fold fits"
        assert cls.LOWER_MOST_S == (110.0 if cls is xs.RX200Adapter else 40.0)


def test_the_reactorx_200_shoulder_is_the_slow_one() -> None:
    speeds = xs.joint_speeds(xs.RX200)
    assert speeds[1] == pytest.approx(0.5) and speeds[0] == pytest.approx(math.pi / 2)
    rest = speeds[1] * xs.REST_SPEED
    assert rest == pytest.approx(0.1)
    far = joint_limits(xs.RX200)[1][1]
    assert (far - xs.RX200.sleep[1]) / rest == pytest.approx(37.5, abs=0.2)


def test_a_smaller_table_on_a_bigger_arm_is_refused_and_the_other_way_round(
        arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    found = arm(xsarm_servos("interbotix_px150"))
    with caplog.at_level(logging.ERROR):
        assert found.make(xs.PX100Adapter).connect() is False
    assert "this arm has more servos than a PincherX 100: servo 6 answers" in caplog.text
    assert found.writes() == []
    caplog.clear()
    found = arm(xsarm_servos("interbotix_px100"))
    adapter = found.make(xs.PX150Adapter)
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "servo 6 did not answer: this may be a smaller arm than a PincherX 150, or its power is off" in caplog.text
    assert found.writes() == []


def test_a_wrong_model_of_the_same_size_is_named(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    found = arm(xsarm_servos("interbotix_wx200"))
    with caplog.at_level(logging.ERROR):
        assert found.make(xs.RX200Adapter).connect() is False
    assert "this looks like a WidowX 200, not a ReactorX 200" in caplog.text


@pytest.mark.parametrize("slug", sorted(OTHERS))
def test_each_other_arm_connects_moves_and_folds_on_its_makers_setup(arm: Callable[..., Arm], slug: str) -> None:
    cls = OTHERS[slug]
    found = arm(xsarm_servos(slug))
    adapter = found.connected(cls)
    found.recorder.assert_still_since(0)
    for primary, shadow in ((s.shadow_of, s.id) for s in cls.TABLE.servos if s.shadow_of is not None):
        assert found.bus.servos[shadow].memory[10] & 1 != found.bus.servos[primary].memory[10] & 1
    assert adapter.move_joints(_other_target(cls), 1.0) is True
    assert adapter.get_joint_positions() == pytest.approx(_other_target(cls), abs=0.03)
    mark = found.recorder.mark()
    adapter.disconnect()
    assert adapter.exit_effect == "rest" and not any(found.bus.torque().values())
    off = [a[0] for a in found.writes(mark) if a[1] == 64 and a[2] == 0]
    assert off == [cls.TABLE.gripper_id, *reversed(cls.TABLE.joint_ids)]


def test_a_pincherx_100_end_to_end_on_the_stand_in(arm: Callable[..., Arm]) -> None:
    import threading
    import time

    cls = xs.PX100Adapter
    found = arm(xsarm_servos("interbotix_px100"))
    adapter = found.connected(cls)
    assert found.bus.servos[5].memory[11] == 3, "the gripper leaves the maker's PWM mode for position"
    assert adapter.move_joints([0.3, -0.4, 0.4, 0.3], 1.0) is True
    assert adapter.gripper_open() is True and adapter.gripper_close() is True
    assert adapter.get_telemetry().joints == pytest.approx([0.3, -0.4, 0.4, 0.3], abs=0.03)
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("moved", adapter.move_joints([1.5, -0.4, 0.4, 0.3],
                                                                                        0.1)))
    thread.start()
    time.sleep(0.3)
    mark = found.recorder.mark()
    adapter.emergency_stop()
    thread.join(5.0)
    assert out["moved"] is False and limp_since(found.recorder, mark) == []
    adapter.disconnect()
    assert adapter.exit_effect == "hold" and all(found.bus.torque().values()), "after a Stop it holds"
    lower = found.connected(cls)
    mark = found.recorder.mark()
    assert lower.lower_to_rest() is True and lower.exit_effect == "rest"
    assert [rad(found.bus.positions()[i]) for i in (1, 2, 3, 4)] == pytest.approx(list(xs.PX100.sleep), abs=0.05)
    assert [a[0] for a in found.writes(mark) if a[1] == 64] == [5, 4, 3, 2, 1]
    assert not any(found.bus.torque().values()) and not found.bus.port_open


def test_a_limp_other_arm_at_its_sleep_pose_is_left_as_it_is(arm: Callable[..., Arm]) -> None:
    # The maker's sleep shoulder is -1.88, 0.02 rad from ours.
    found = arm(xsarm_servos("interbotix_wx200"))
    adapter = found.connected(xs.WX200Adapter)
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is True and adapter.lower_words == "It is already resting with its motors off."
    assert found.sent(mark) == []


def test_an_other_arm_on_a_blocked_way_holds_with_no_staged_pose(arm: Callable[..., Arm]) -> None:
    found = arm(xsarm_servos("interbotix_wx250"))
    # Reaching forward and down, the wrist under.
    hold_at(found.bus, xs.WX250, [0.0, 1.2, 1.5, 1.9, 0.0])
    adapter = found.connected(xs.WX250Adapter)
    blocked = adapter.rest_path
    with pytest.raises(xs.RestPathBlocked):
        blocked([0.0, 1.2, 1.5, 1.9, 0.0])
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is False and "too close to the table" in (adapter.lower_words or "")
    assert found.sent(mark) == [] and all(found.bus.torque().values())


@pytest.mark.parametrize("slug", ["interbotix_px100", "interbotix_rx200", "interbotix_vx300"])
def test_the_checklist_takes_the_other_arms(arm: Callable[..., Arm], tmp_path, monkeypatch, slug: str) -> None:
    monkeypatch.chdir(tmp_path)
    found = arm(xsarm_servos(slug))
    module = _checklist()
    monkeypatch.setattr(module, "STOP_AFTER_S", 0.3)
    monkeypatch.setattr(module, "AFTER_STOP_S", 0.2)
    monkeypatch.setattr(module, "SETTLE_S", 0.0)
    asked: list[str] = []
    check = module.Checklist(slug, PORT, ask=lambda q: asked.append(q) or "yes", say=lambda line: None,
                             sdk=sys_module("dynamixel_sdk"))
    assert check.run() == 0, [s.__dict__ for s in check.steps]
    assert [s.number for s in check.steps if s.result == "PASS"] == [0, 1, 2, 3, 3, 4, 5, 6, 7]
    assert not any(found.bus.torque().values())
    assert asked[-1].endswith("The arm will move slowly to its sleep pose, then turn its motors off. Keep the area "
                              "clear. [yes/no] "), "no staged pose, so it never rises first"


def test_the_checklist_reads_the_viperx_300_s_leader_and_writes_nothing(arm: Callable[..., Arm], tmp_path,
                                                                         monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    found = arm(vx300s_servos())
    check = _checklist().Checklist("interbotix_vx300s_leader", PORT, ask=lambda q: "yes", say=lambda line: None,
                                   sdk=sys_module("dynamixel_sdk"))
    assert check.run() == 0
    assert found.sent() == []
