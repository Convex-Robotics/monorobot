"""The Koch v1.1 follower and leader drivers on stand-in Dynamixel servos with LeRobot calibration files."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.interbotix_xsarm import adapter as xs
from monorobot.hal.adapters.robotis_omx import koch
from monorobot.hal.adapters.robotis_omx.adapter import OMX_F, OMX_L, OMXLeaderAdapter
from monorobot.hal.adapters.robotis_omx.koch import KOCH_FOLLOWER, KOCH_LEADER, KochFollowerAdapter, KochLeaderAdapter
from monorobot.hal.base import UnsupportedTorqueModeError
from monorobot.hal.hold import HoldsAtStop
from tests.robots.fake_dynamixel import (
    KOCH_FOLLOWER_CALIBRATION,
    KOCH_LEADER_CALIBRATION,
    KOCH_MOTORS,
    LEROBOT_CURRENT_POSITION,
    LEROBOT_EXTENDED,
    FakeDynamixelBus,
    FakeServo,
    fake_sdk_for,
    koch_follower_servos,
    koch_leader_servos,
    limp_since,
    write_lerobot_calibration,
)
from tests.robots.fake_sdk import install_modules
from tests.robots.limits import assert_each_limit_is_refused

pytestmark = pytest.mark.unit

PORT = "/dev/ttyKOCH"
KOCH_COMMIT = "1a553e1fa7d5404b51bbd83b99b0f7eba54888e0"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TARGET = [0.2, -0.3, 0.3, 0.2, 0.1]
# The fixture's follower calibration cut by hand: our quarter turn (ticks 1024 to 3072) binds the shoulder pan and
# the wrist roll; each recorded range binds the others; then 0.02 rad (13.04 ticks) inside, rounded inward.
CUT_TICKS = [(1038, 3058), (1074, 2996), (1004, 3086), (1114, 2976), (1038, 3058)]
TICK = 2 * math.pi / 4096
MARGIN_TICKS = 0.02 / TICK
GUARD_TICKS = 0.35 / TICK


def rad(ticks: float) -> float:
    return (ticks - 2048) * TICK


def changed(table: dict[str, tuple[int, int, int, int]], **entries: tuple[int, int, int, int]
            ) -> dict[str, tuple[int, int, int, int]]:
    return {**table, **entries}


def calibration_of(table: dict[str, tuple[int, int, int, int]]) -> dict[str, koch.Calibration]:
    return {name: koch.Calibration(id=index + 1, drive_mode=table[name][3], homing_offset=table[name][0],
                                   range_min=table[name][1], range_max=table[name][2])
            for index, name in enumerate(KOCH_MOTORS)}


def lerobot_calibrates_again(bus: FakeDynamixelBus, table: dict[str, tuple[int, int, int, int]]) -> None:
    """What ``lerobot-calibrate`` writes when it keeps its file: extended position mode on each joint, current-based
    position mode on the gripper, then the file's limits (LeRobot koch_follower.py 159-175 and 123-126)."""
    for index, name in enumerate(KOCH_MOTORS):
        _, lo, hi, _ = table[name]
        bus.write(index + 1, 11, 1, LEROBOT_CURRENT_POSITION if name == "gripper" else LEROBOT_EXTENDED)
        bus.write(index + 1, 52, 4, lo)
        bus.write(index + 1, 48, 4, hi)


class _Hold:
    def __init__(self, lock: object, notes: list[tuple]) -> None:
        self._lock, self._notes, self._depth = lock, notes, 0

    def __enter__(self) -> _Hold:
        self._lock.acquire()
        self._depth += 1
        return self

    def __exit__(self, *exc: object) -> bool:
        self._depth -= 1
        if self._depth == 0:
            self._notes.append(("let go",))
        self._lock.release()
        return False


class Arm:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, servos: list[FakeServo], root: Path) -> None:
        self.bus = FakeDynamixelBus(servos, position_mode_rules=True)
        module, self.recorder = fake_sdk_for({PORT: self.bus})
        install_modules(monkeypatch, {"dynamixel_sdk": module})
        self.root = root
        self.built: list[object] = []

    def make(self, cls: type = KochFollowerAdapter, **settings: object) -> object:
        adapter = cls(port=PORT, **settings)
        self.built.append(adapter)
        return adapter

    def connected(self, cls: type = KochFollowerAdapter, **settings: object) -> object:
        adapter = self.make(cls, **settings)
        assert adapter.connect() is True
        return adapter

    def writes(self, since: int = 0) -> list[tuple]:
        return [s.args for s in self.recorder.since(since) if s.what == "write"]

    def sent(self, since: int = 0) -> list[tuple[str, tuple]]:
        return [(s.what, s.args) for s in self.recorder.since(since) if s.what in ("write", "sync_write")]

    def joints(self) -> list[float]:
        positions = self.bus.positions()
        return [rad(positions[i]) for i in range(1, 6)]


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "lerobot-calibration"
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(folder))
    return folder


@pytest.fixture
def arm(monkeypatch: pytest.MonkeyPatch, root: Path) -> Iterator[Callable[..., Arm]]:
    made: list[Arm] = []

    def make(servos: list[FakeServo] | None = None, calibration: object = "default", *, leader: bool = False) -> Arm:
        cls = KochLeaderAdapter if leader else KochFollowerAdapter
        if calibration == "default":
            calibration = KOCH_LEADER_CALIBRATION if leader else KOCH_FOLLOWER_CALIBRATION
        if calibration is not None:
            write_lerobot_calibration(root, cls.FOLDER, koch.LEADER_ID if leader else koch.FOLLOWER_ID, calibration)
        if servos is None:
            servos = koch_leader_servos() if leader else koch_follower_servos()
        found = Arm(monkeypatch, servos, root)
        made.append(found)
        return found

    yield make
    for found in made:
        for adapter in found.built:
            try:
                adapter.disconnect()
            except Exception:  # noqa: BLE001 - tidying up
                pass


@pytest.mark.parametrize("slug", ["koch_v11_follower", "koch_v11_leader"])
def test_each_row_is_a_preview_added_by_hand_with_no_usb_id(slug: str) -> None:
    from monorobot.robot_types import adapters

    row = ROBOT_TYPES[slug]
    follower = slug == "koch_v11_follower"
    assert row.preview and row.tested_against and row.limits_source
    assert row.maker == row.model == "Koch v1.1", "the project's own name, as its README gives it"
    assert row.name == ("Koch v1.1 follower" if follower else "Koch v1.1 leader")
    assert row.connect == "usb" and row.add_by_hand == ("usb",) and row.usb_ids == () and row.auto_usb_ids == ()
    assert row.family == "robotis_omx" and row.extra == "robotis_omx" and row.joints == JOINTS
    assert row.stop_effect == ("holds" if follower else "released") and row.lower is None
    assert row.capabilities == (("arm", "gripper") if follower else ("arm",))
    assert list(adapters()[slug].hal_ports) == ([5756, 5757] if follower else [5758, 5759])
    if follower:
        assert KOCH_COMMIT in row.limits_source and "holds CAD only" in row.limits_source
        assert "our own limits, cut at connect to the owner's LeRobot calibration ranges" in row.limits_source
    else:
        assert row.limits_source == "(as koch_v11_follower)"


def test_the_follower_holds_with_no_process_and_has_no_lower() -> None:
    assert issubclass(KochFollowerAdapter, HoldsAtStop) and KochFollowerAdapter.HOLD_NEEDS_THE_PROCESS is False
    assert KochFollowerAdapter.LOWER is None and not issubclass(KochLeaderAdapter, HoldsAtStop)
    for cls in (KochFollowerAdapter, KochLeaderAdapter):
        assert "Preview: not yet run on a real robot." in " ".join((cls.__doc__ or "").split())
        assert cls.EXTRA == "robotis_omx"


def test_the_servos_and_ids_are_lerobots() -> None:
    # LeRobot 0.6.1 koch_follower.py 54-59 and koch_leader.py 50-55, typed apart from the driver: (ID, name, Model
    # Number) with XL430-W250 1060, XL330-M288 1200, XL330-M077 1190.
    follower = [(1, "shoulder_pan", 1060), (2, "shoulder_lift", 1060), (3, "elbow_flex", 1200),
                (4, "wrist_flex", 1200), (5, "wrist_roll", 1200), (6, "gripper", 1200)]
    leader = [(i, name, 1190) for i, name, _ in follower]
    assert [(s.id, s.name, s.model) for s in KOCH_FOLLOWER.servos] == follower
    assert [(s.id, s.name, s.model) for s in KOCH_LEADER.servos] == leader
    assert [s.mode for s in KOCH_FOLLOWER.servos] == [3, 3, 3, 3, 3, 5], "one turn on the joints, never mode 4"
    assert [s.reverse for s in KOCH_FOLLOWER.servos] == [False] * 6
    assert [s.reverse for s in KOCH_LEADER.servos] == [False, False, True, False, False, False], "the elbow"
    assert KOCH_FOLLOWER.joint_ids == (1, 2, 3, 4, 5) and KOCH_FOLLOWER.gripper_id == 6
    assert KOCH_FOLLOWER.sleep is None and KOCH_FOLLOWER.staged is None and KOCH_FOLLOWER.velocity_limit is None
    assert all(s.limits is None for s in KOCH_FOLLOWER.servos), "each arm's limits come from its calibration"
    assert KochFollowerAdapter(port=PORT).baudrate == 1_000_000


def test_the_notice_names_the_cited_lerobot_files_and_the_koch_repository() -> None:
    notice = " ".join((Path(koch.__file__).resolve().parents[4] / "NOTICE").read_text(encoding="utf-8").split())
    assert "LeRobot 0.6.1 Koch v1.1 numbers (Apache License 2.0)" in notice
    for cited in ("lerobot/robots/koch_follower/koch_follower.py", "lerobot/teleoperators/koch_leader/koch_leader.py",
                  "lerobot/scripts/lerobot_calibrate.py", "monorobot/hal/adapters/robotis_omx/koch.py",
                  f"https://github.com/jess-moss/koch-v1-1 (Apache License 2.0), read at {KOCH_COMMIT}",
                  "no code of it is copied"):
        assert cited in notice, cited


def test_there_is_no_urdf_and_no_tip_pose() -> None:
    assert not koch.NO_URDF.exists(), "the maker publishes no URDF; nothing here may read one"
    assert "max_reach_m" not in KochFollowerAdapter.CAPABILITIES
    with pytest.raises(NotImplementedError, match="no maker URDF"):
        KochFollowerAdapter(port=PORT).move_to_pose((0.1, 0.0, 0.1))


def test_our_limits_are_inside_one_turn_and_a_quarter_turn_on_pan_and_roll() -> None:
    lo = KochFollowerAdapter.CAPABILITIES["joint_limits_lo"]
    hi = KochFollowerAdapter.CAPABILITIES["joint_limits_hi"]
    for index in (0, 4):
        assert lo[index] == pytest.approx(-math.pi / 2 + 0.02) and hi[index] == pytest.approx(math.pi / 2 - 0.02)
    for index in (1, 2, 3):
        assert lo[index] == pytest.approx(rad(0) + 0.02) and hi[index] == pytest.approx(rad(4095) - 0.02)
    assert KochLeaderAdapter.CAPABILITIES["joint_limits_lo"] == lo and not KochLeaderAdapter.CAPABILITIES[
        "has_gripper"]


@pytest.mark.parametrize("cls", [KochFollowerAdapter, KochLeaderAdapter])
def test_one_degree_past_each_class_limit_is_refused(cls: type) -> None:
    assert_each_limit_is_refused(cls, [0.0] * 5)


def test_the_speeds_are_the_omx_rules() -> None:
    assert koch.JOINT_SPEEDS == tuple(xs.joint_speeds(OMX_F)) == (2.4,) * 5
    assert KochFollowerAdapter.CAPABILITIES["extras"]["joint_speed_rad_s"] == [2.4] * 5
    profile = KochFollowerAdapter(port=PORT)._profile()
    assert set(profile.values()) == {math.ceil(2.4 / 0.0239691227)}, "every servo, the gripper too, at 2.4 rad/s"


def test_the_calibration_folder_follows_lerobot_as_the_so101_drivers(monkeypatch: pytest.MonkeyPatch,
                                                                     tmp_path: Path) -> None:
    from monorobot.hal.adapters.hf_so101.follower import _lerobot_calibration_root

    for name in ("HF_LEROBOT_CALIBRATION", "HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    cases = [{}, {"XDG_CACHE_HOME": str(tmp_path / "x")}, {"HF_HOME": str(tmp_path / "h")},
             {"HF_LEROBOT_HOME": str(tmp_path / "l")}, {"HF_LEROBOT_CALIBRATION": str(tmp_path / "c")}]
    for case in cases:
        for name, value in case.items():
            monkeypatch.setenv(name, value)
        assert koch.lerobot_calibration_root() == _lerobot_calibration_root(), case
    assert koch.lerobot_calibration_root() == tmp_path / "c"
    assert KochFollowerAdapter(port=PORT).calibration_path() == (
        tmp_path / "c/robots/koch_follower/koch_v11_follower.json")
    assert KochLeaderAdapter(port=PORT, robot_id="blue").calibration_path() == (
        tmp_path / "c/teleoperators/koch_leader/blue.json")


@pytest.mark.parametrize("robot_id", ["", "  ", "../follower", "a/b", "a\\b", ".", "..", "x" * 129, 7, None])
def test_a_robot_id_names_one_file_and_no_folder(robot_id: object) -> None:
    for cls in (KochFollowerAdapter, KochLeaderAdapter):
        with pytest.raises(ValueError, match="robot_id"):
            cls(port=PORT, robot_id=robot_id)


@pytest.mark.parametrize("leader", [False, True])
def test_connect_refuses_without_a_calibration_and_opens_nothing(arm: Callable[..., Arm], leader: bool,
                                                                 caplog: pytest.LogCaptureFixture) -> None:
    found = arm(calibration=None, leader=leader)
    cls = KochLeaderAdapter if leader else KochFollowerAdapter
    with caplog.at_level(logging.ERROR):
        assert found.make(cls).connect() is False
    kind, slug, robot_id = ("teleop", "koch_leader", "koch_v11_leader") if leader else (
        "robot", "koch_follower", "koch_v11_follower")
    path = found.root / ("teleoperators" if leader else "robots") / slug / f"{robot_id}.json"
    assert f"no calibration file at {path}" in caplog.text
    assert (f"Calibrate it once with LeRobot's own tools: lerobot-calibrate --{kind}.type={slug} "
            f"--{kind}.port={PORT} --{kind}.id={robot_id}") in caplog.text
    assert found.recorder.since(0) == [] and not found.bus.port_open, "the port was never opened"


BAD_FILES = [
    ([1, 2, 3], "it is not one entry per motor"),
    ({"shoulder_pan": {}}, "its entry for shoulder_pan is not five whole numbers"),
    ("drop:gripper", "its entry for gripper is not five whole numbers"),
    ("set:elbow_flex:range_min:12.5", "its entry for elbow_flex is not five whole numbers"),
    ("set:elbow_flex:drive_mode:true", "its entry for elbow_flex is not five whole numbers"),
    ("set:wrist_flex:id:9", "it gives wrist_flex the ID 9, not 4"),
    ("set:wrist_roll:drive_mode:2", "its drive_mode for wrist_roll is 2, not 0 or 1"),
    ("set:shoulder_lift:range_min:3010", "its range for shoulder_lift, 3010 to 3010, is not one turn or less"),
    ("set:elbow_flex:range_max:5100", "its range for elbow_flex, 990 to 5100, is not one turn or less"),
]


def _bad(spec: object) -> object:
    entries = json.loads(json.dumps({name: {"id": i + 1, "drive_mode": v[3], "homing_offset": v[0],
                                            "range_min": v[1], "range_max": v[2]}
                                     for i, (name, v) in enumerate(KOCH_FOLLOWER_CALIBRATION.items())}))
    if not isinstance(spec, str):
        return spec
    what, name, *rest = spec.split(":")
    if what == "drop":
        del entries[name]
    else:
        key, value = rest
        entries[name][key] = json.loads(value)
    return entries


@pytest.mark.parametrize(("spec", "why"), BAD_FILES)
def test_a_calibration_file_of_another_shape_is_refused(arm: Callable[..., Arm], spec: object, why: str,
                                                        caplog: pytest.LogCaptureFixture) -> None:
    found = arm(calibration=_bad(spec))
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "is not a Koch v1.1 follower calibration: " + why in caplog.text
    assert found.recorder.since(0) == []


def test_a_calibration_file_too_large_or_not_json_is_refused(arm: Callable[..., Arm], root: Path,
                                                             caplog: pytest.LogCaptureFixture) -> None:
    found = arm(calibration=None)
    path = root / "robots" / "koch_follower" / "koch_v11_follower.json"
    path.parent.mkdir(parents=True)
    for text, why in (("{", "is not a Koch v1.1 follower calibration"), (" " * (65 * 1024), "it is too large")):
        path.write_text(text, encoding="utf-8")
        caplog.clear()
        with caplog.at_level(logging.ERROR):
            assert found.make().connect() is False
        assert why in caplog.text
    assert found.recorder.since(0) == []


def test_another_robot_id_reads_its_own_file(arm: Callable[..., Arm], root: Path) -> None:
    found = arm(calibration=None)
    write_lerobot_calibration(root, koch.FOLLOWER_FOLDER, "bench_arm", KOCH_FOLLOWER_CALIBRATION)
    adapter = found.connected(robot_id="bench_arm")
    assert adapter.calibration_path() == root / "robots/koch_follower/bench_arm.json"


@pytest.mark.parametrize(("servo", "register", "value", "words"), [
    (3, 20, 120, "servo 3 (elbow_flex) does not carry the calibration in {path} (its Homing Offset is 120, the "
                 "file's 95)"),
    (6, 20, 0, "servo 6 (gripper) does not carry the calibration in {path} (its Homing Offset is 0, the file's "
               "-128)"),
    (4, 10, 1, "servo 4 (wrist_flex) does not carry the calibration in {path} (its direction is 1, the file's 0)"),
])
def test_a_servo_that_does_not_carry_the_calibration_is_refused(arm: Callable[..., Arm], servo: int, register: int,
                                                                value: int, words: str,
                                                                caplog: pytest.LogCaptureFixture) -> None:
    servos = koch_follower_servos()
    servos[servo - 1].memory[register] = value
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    path = found.root / "robots" / "koch_follower" / "koch_v11_follower.json"
    assert words.format(path=path) in caplog.text
    assert "calibrate it again with LeRobot's own tools, or give the robot_id of this arm's calibration" in caplog.text
    assert found.writes() == []


def test_a_follower_joint_reversed_is_refused_even_as_its_file_says(arm: Callable[..., Arm],
                                                                    caplog: pytest.LogCaptureFixture) -> None:
    calibration = changed(KOCH_FOLLOWER_CALIBRATION, shoulder_lift=(-340, 1060, 3010, 1))
    servos = koch_follower_servos(calibration=calibration)
    found = arm(servos, calibration)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert ("servo 2 (shoulder_lift) turns the other way (Drive Mode bit 0), which LeRobot's calibration of a Koch "
            "v1.1 follower does not leave: calibrate it with LeRobot's own tools") in caplog.text
    assert found.writes() == []


def test_the_limits_are_cut_to_the_calibration_and_written_into_the_servos(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.get_joint_limits() == [[rad(lo), rad(hi)] for lo, hi in CUT_TICKS]
    for servo_id, (lo, hi) in zip(range(1, 6), CUT_TICKS, strict=True):
        memory = found.bus.servos[servo_id].memory
        assert (memory[52], memory[48], memory[11]) == (lo, hi, 3), servo_id
    gripper = found.bus.servos[6].memory
    assert gripper[11] == 5 and (gripper[52], gripper[48]) == (1950, 2860), "the gripper's mode keeps no limits"
    grip = adapter.TABLE.gripper
    assert (grip.closed_rad, grip.open_rad, grip.current) == (rad(1964), rad(2846), 100)
    assert KochFollowerAdapter.TABLE is KOCH_FOLLOWER, "the class's table is left as it is"


def test_position_mode_reads_one_turn_from_the_homing_offset() -> None:
    # Its own encoder, 0 to 4095, plus the offset; inside the 0 to 4095 of the limit registers, what it reaches.
    assert koch.reading_turn(900) == (900, 4995) and koch.reading_turn(-340) == (-340, 3755)
    assert koch.mode_window(900) == (900, 4095) and koch.mode_window(-340) == (0, 3755)
    assert koch.TURN_GUARD_RAD == 0.35


@pytest.mark.parametrize(("entry", "start", "end"), [
    # The elbow's range recorded from 700 with its Homing Offset 900: position mode reads 700 to 899 a whole turn
    # away, 4796 to 4995.
    (("elbow_flex", (900, 700, 3300, 0)), 900, 4995),
    # Not across the turn, but within 0.35 rad (228 ticks) of it: 200 ticks above its bottom end.
    (("elbow_flex", (900, 1100, 3300, 0)), 900, 4995),
    # The top end: the wrist flex's turn ends at 3225, 225 ticks above its range.
    (("wrist_flex", (-870, 1100, 3000, 0)), -870, 3225),
])
def test_a_recorded_range_near_an_end_of_position_modes_turn_is_refused_before_the_port_opens(
        arm: Callable[..., Arm], entry: tuple[str, tuple[int, int, int, int]], start: int, end: int,
        caplog: pytest.LogCaptureFixture) -> None:
    name, values = entry
    calibration = changed(KOCH_FOLLOWER_CALIBRATION, **{name: values})
    found = arm(koch_follower_servos(calibration=calibration), calibration)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert (f"{name}'s recorded range, {values[1]} to {values[2]}, comes within 0.35 rad of an end of the one turn "
            f"position mode reads its servo in ({start} to {end}, from its Homing Offset {values[0]})") in caplog.text
    assert "its servo would drive it the wrong way round, so this driver does not run this arm" in caplog.text
    assert "set by how the servo was assembled, so calibrating again does not move it" in caplog.text
    assert found.recorder.since(0) == [] and not found.bus.port_open, "the port was never opened"


def test_a_recorded_range_just_clear_of_the_guard_is_taken(arm: Callable[..., Arm]) -> None:
    # The fixture's wrist flex ends 235 ticks below its turn's end (3225), 7 more than the guard; an elbow with its
    # Homing Offset 900 recorded from 1130, 230 ticks above its turn's start.
    assert KOCH_FOLLOWER_CALIBRATION["wrist_flex"] == (-870, 1100, 2990, 0) and 3225 - 2990 > GUARD_TICKS
    calibration = changed(KOCH_FOLLOWER_CALIBRATION, elbow_flex=(900, 1130, 3300, 0))
    found = arm(koch_follower_servos(calibration=calibration), calibration)
    adapter = found.connected()
    assert adapter.get_joint_limits()[2] == [rad(1144), rad(3286)]
    assert adapter.get_joint_limits()[3] == [rad(1114), rad(2976)]


@pytest.mark.parametrize("offset", [-1024, -1000, -797, -340, 0, 210, 512, 796, 1000, 1024])
def test_the_pan_and_the_roll_are_cut_short_of_the_turn_by_the_guard(offset: int) -> None:
    # LeRobot records no range for them (0 to 4095), so our quarter turn (1024 to 3072) is all that bounds them; with
    # a Homing Offset near 1024 either way it would reach the turn.
    calibration = changed(KOCH_FOLLOWER_CALIBRATION, shoulder_pan=(offset, 0, 4095, 0),
                          wrist_roll=(offset, 0, 4095, 0))
    _, cuts = koch.joint_ranges(calibration_of(calibration))
    start, end = offset, offset + 4095
    for index in (0, 4):
        lo, hi = cuts[index]
        assert lo - start >= GUARD_TICKS + MARGIN_TICKS and end - hi >= GUARD_TICKS + MARGIN_TICKS, (offset, lo, hi)
        assert 1024 + MARGIN_TICKS <= lo < hi <= 3072 - MARGIN_TICKS, "inside our quarter turn too"


def test_the_pan_with_a_homing_offset_of_1024_either_way_keeps_the_guard() -> None:
    # Cut by hand: 1024 + 228.18 = 1252.18, plus the margin, 1265.22, up to 1266; 3071 - 228.18 = 2842.82, less the
    # margin, 2829.78, down to 2829. The quarter turn binds the other end.
    for offset, wanted in ((1024, (1266, 3058)), (-1024, (1038, 2829)), (1000, (1242, 3058))):
        _, cuts = koch.joint_ranges(calibration_of(changed(KOCH_FOLLOWER_CALIBRATION,
                                                           shoulder_pan=(offset, 0, 4095, 0))))
        assert cuts[0] == wanted, offset


def test_every_joint_s_limits_keep_the_guard_from_its_turn() -> None:
    _, cuts = koch.joint_ranges(calibration_of(KOCH_FOLLOWER_CALIBRATION))
    for name, (lo, hi) in zip(JOINTS, cuts, strict=True):
        offset = KOCH_FOLLOWER_CALIBRATION[name][0]
        assert lo - offset >= GUARD_TICKS + MARGIN_TICKS and offset + 4095 - hi >= GUARD_TICKS + MARGIN_TICKS, name


def test_a_pan_pushed_past_its_limit_while_holding_still_reads_in_its_own_turn(arm: Callable[..., Arm]) -> None:
    # Its Homing Offset 1024: position mode reads it from 1024 up. Held at its limit and pushed 30 ticks (2.6
    # degrees) past it, it reads where it is and its servo brings it back the short way, not a whole turn round.
    calibration = changed(KOCH_FOLLOWER_CALIBRATION, shoulder_pan=(1024, 0, 4095, 0))
    found = arm(koch_follower_servos(calibration=calibration), calibration)
    adapter = found.connected()
    lo = adapter.get_joint_limits()[0][0]
    assert lo == rad(1266)
    assert adapter.move_joints([lo, 0.0, 0.0, 0.0, 0.0], 1.0) is True
    held = found.bus.positions()[1]
    found.bus.turn_by_hand(1, -30)
    assert 1024 <= found.bus.positions()[1] < held, "it reads where it was pushed to, not a whole turn away"
    time.sleep(0.3)
    assert found.bus.positions()[1] == pytest.approx(1266, abs=2), "and its servo took it back to its goal"


def test_a_recorded_range_too_small_for_the_margin_is_refused(arm: Callable[..., Arm],
                                                              caplog: pytest.LogCaptureFixture) -> None:
    calibration = changed(KOCH_FOLLOWER_CALIBRATION, wrist_flex=(-870, 2040, 2060, 0))
    found = arm(koch_follower_servos(calibration=calibration), calibration)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "wrist_flex's recorded range leaves nothing inside our margin" in caplog.text
    assert found.recorder.since(0) == []


def test_a_target_past_the_cut_limits_is_refused_and_sends_nothing(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    mark = found.recorder.mark()
    target = [0.0, rad(2996) + 0.01, 0.0, 0.0, 0.0]
    assert target[1] < KochFollowerAdapter.CAPABILITIES["joint_limits_hi"][1], "inside the class's own limits"
    with pytest.raises(ValueError, match="shoulder_lift"):
        adapter.move_joints(target, 0.5)
    assert found.sent(mark) == []


@pytest.mark.parametrize(("index", "at", "name"), [(2, 3105, "elbow_flex"), (1, 1050, "shoulder_lift"),
                                                   (0, 3148, "shoulder_pan")])
def test_a_joint_outside_its_range_is_refused_and_nothing_moves(arm: Callable[..., Arm], index: int, at: int,
                                                                name: str, caplog: pytest.LogCaptureFixture) -> None:
    # The elbow past its recorded end, the shoulder lift below its own, the shoulder pan past our quarter turn
    # (LeRobot records no range for it).
    pose = [2047] * 6
    pose[index] = at
    found = arm(koch_follower_servos(pose))
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert f"{name} reads {rad(at):.3f} rad, outside its range here" in caplog.text
    assert "so nothing was moved" in caplog.text
    assert found.writes() == [] and found.recorder.since(0) and limp_since(found.recorder, 0) == []
    found.recorder.assert_still_since(0)


def test_a_homing_offset_position_mode_would_ignore_is_refused(arm: Callable[..., Arm],
                                                               caplog: pytest.LogCaptureFixture) -> None:
    calibration = changed(KOCH_FOLLOWER_CALIBRATION, elbow_flex=(-1453, 990, 2600, 0))
    found = arm(koch_follower_servos(calibration=calibration), calibration)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert ("servo 3 (elbow_flex) has a Homing Offset of -1453 from its LeRobot calibration, outside the -1024 to "
            "1024 that position mode keeps") in caplog.text
    assert found.recorder.since(0) == [], "refused from the file, before the port opens"


AGAIN = ("run LeRobot's calibration again (lerobot-calibrate --robot.type=koch_follower --robot.port=/dev/ttyKOCH "
         "--robot.id=koch_v11_follower, then press Enter to use the calibration file it finds), which puts the joints "
         "back in extended position mode, and connect again")


def test_a_reading_that_moves_as_the_servo_enters_position_mode_is_refused_at_every_connect(
        arm: Callable[..., Arm], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    # As if position mode kept an offset of 1100, which the servo ignores: the reading falls by 1100 ticks, still
    # inside the range, when the mode is written. The driver reads again before it writes any limit, and refuses.
    monkeypatch.setattr(koch, "POSITION_MODE_OFFSET", 2048)
    calibration = changed(KOCH_FOLLOWER_CALIBRATION, elbow_flex=(1100, 1400, 3900, 0))
    found = arm(koch_follower_servos([2047, 2047, 3000, 2047, 2047, 2047], calibration), calibration)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert ("servo 3 (elbow_flex) read 3000 before position mode and 1900 after: its readings moved, so its limits "
            "were not written and nothing was moved. Support the arm so it rests still, then " + AGAIN) in caplog.text
    elbow = found.bus.servos[3].memory
    assert (elbow[11], elbow[52], elbow[48]) == (3, 1400, 3900), "in position mode, with the limits LeRobot left"
    assert not [a for a in found.writes() if a[1] in (48, 52)], "no joint's limits written"
    found.recorder.assert_still_since(0)
    # Connect again, as after a power cycle: refused again, nothing written; its reading in position mode, 1900,
    # sits inside its range, so only the limits tell.
    mark = found.recorder.mark()
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert ("servo 1 (shoulder_pan) is in position mode already, with Min and Max Position Limit 0 to 4095, not the "
            "1038 to 3058 this driver writes once a joint's reading was checked going into position mode, so its "
            "readings may not be in its calibration's frame and nothing was written: " + AGAIN) in caplog.text
    assert found.writes(mark) == []
    # LeRobot's calibration again puts the joints back in extended position mode: the same check, the same refusal.
    lerobot_calibrates_again(found.bus, calibration)
    assert found.bus.positions()[3] == pytest.approx(3000), "read with its Homing Offset again"
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "servo 3 (elbow_flex) read 3000 before position mode and 1900 after: its readings moved" in caplog.text
    found.recorder.assert_still_since(0)


def test_a_joint_in_position_mode_without_this_drivers_limits_is_refused_with_nothing_written(
        arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    # The shoulder lift left in position mode, with the limits LeRobot recorded: by another tool, or a connect that
    # stopped part way.
    servos = koch_follower_servos()
    servos[1].memory[11] = 3
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert ("servo 2 (shoulder_lift) is in position mode already, with Min and Max Position Limit 1060 to 3010, not "
            "the 1074 to 2996 this driver writes") in caplog.text
    assert found.writes() == []


def test_connect_again_with_torque_off_takes_its_own_setup_and_writes_nothing(arm: Callable[..., Arm]) -> None:
    found = arm()
    first = found.connected()
    first.disconnect()
    assert first.exit_effect is None and not any(found.bus.torque().values()), "torque never went on"
    mark = found.recorder.mark()
    second = found.connected()
    assert found.writes(mark) == [] and second.get_joint_limits() == [[rad(lo), rad(hi)] for lo, hi in CUT_TICKS]


def test_a_gripper_far_outside_its_recorded_range_is_refused(arm: Callable[..., Arm],
                                                             caplog: pytest.LogCaptureFixture) -> None:
    found = arm(koch_follower_servos([2047] * 5 + [1950 - 300]))
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert ("servo 6 (gripper) reads 1650, far outside its recorded range 1950 to 2860, so its readings are not in its "
            "calibration's frame") in caplog.text
    assert found.writes() == []


def test_mode_3_and_the_limits_are_written_only_with_torque_off(arm: Callable[..., Arm]) -> None:
    found = arm()
    found.connected()
    found.recorder.assert_still_since(0)
    writes = found.writes()
    assert {a[0]: a[2] for a in writes if a[1] == 11} == {1: 3, 2: 3, 3: 3, 4: 3, 5: 3, 6: 5}, (
        "LeRobot's 4 becomes 3 on the joints and 5 on the gripper")
    assert {a[0]: a[2] for a in writes if a[1] == 52} == {i: lo for i, (lo, _) in enumerate(CUT_TICKS, start=1)}
    assert {a[0]: a[2] for a in writes if a[1] == 48} == {i: hi for i, (_, hi) in enumerate(CUT_TICKS, start=1)}
    assert not [a for a in writes if a[1] in (20, 64)], "no Homing Offset written, and torque stays off"
    assert not any(found.bus.torque().values())
    # Each setup write comes right after a read of that servo's Torque Enable (the bus writes EEPROM only on a 0).
    sent = found.recorder.since(0)
    eeprom = [index for index, step in enumerate(sent) if step.what == "write" and step.args[1] < 64]
    assert eeprom
    for index in eeprom:
        before = sent[index - 1]
        assert (before.what, before.args) == ("read", (sent[index].args[0], 64)), sent[index].args
    # Every joint into position mode, then the joints read, and only then any limit.
    modes = [i for i, step in enumerate(sent) if step.what == "write" and step.args[1] == 11 and step.args[0] <= 5]
    limits = [i for i, step in enumerate(sent) if step.what == "write" and step.args[1] in (48, 52)]
    reads = [i for i, step in enumerate(sent) if step.what == "sync_read" and step.args == (132, (1, 2, 3, 4, 5))]
    assert max(modes) < min(i for i in reads if i > max(modes)) < min(limits)


@pytest.mark.parametrize("gripper_mode", [LEROBOT_EXTENDED, LEROBOT_CURRENT_POSITION])
def test_the_follower_connects_as_lerobot_leaves_it(arm: Callable[..., Arm], gripper_mode: int) -> None:
    # Right after lerobot-calibrate every servo is in extended position mode (4), the gripper too; after a LeRobot
    # session, or lerobot-calibrate keeping its file, the gripper is in current-based position mode (5).
    found = arm(koch_follower_servos([2047] * 5 + [2400], gripper_mode=gripper_mode))
    adapter = found.connected()
    assert [found.bus.servos[i].memory[11] for i in range(1, 7)] == [3, 3, 3, 3, 3, 5]
    assert [a for a in found.writes() if a[0] == 6 and a[1] == 11] == ([(6, 11, 5)] if gripper_mode == 4 else [])
    assert found.bus.positions()[6] == 2400 and adapter.gripper_get_width() == pytest.approx(
        (2400 - 1964) / (2846 - 1964)), "the gripper reads in its calibration's frame"
    found.recorder.assert_still_since(0)


@pytest.mark.parametrize("gripper_mode", [LEROBOT_EXTENDED, LEROBOT_CURRENT_POSITION])
def test_the_leader_connects_as_lerobot_leaves_it_and_writes_nothing(arm: Callable[..., Arm],
                                                                     gripper_mode: int) -> None:
    found = arm(koch_leader_servos(gripper_mode=gripper_mode), leader=True)
    leader = found.connected(KochLeaderAdapter)
    assert [found.bus.servos[i].memory[11] for i in range(1, 7)] == [4] * 5 + [gripper_mode]
    assert leader.get_joint_positions() == pytest.approx([rad(2047)] * 5)
    assert found.sent() == []


def test_taken_over_holding_with_its_own_setup_it_writes_nothing(arm: Callable[..., Arm]) -> None:
    found = arm()
    first = found.connected()
    assert first.move_joints(TARGET, 1.0) is True
    first.disconnect()
    assert first.exit_effect == "hold" and all(found.bus.torque().values())
    mark = found.recorder.mark()
    second = found.connected()
    assert found.sent(mark) == [], "taken over as it holds"
    assert second.get_joint_positions() == pytest.approx(TARGET, abs=0.02)


def test_holding_as_lerobot_left_it_is_refused_and_nothing_is_written(arm: Callable[..., Arm],
                                                                      caplog: pytest.LogCaptureFixture) -> None:
    servos = koch_follower_servos()
    for servo in servos:
        servo.memory[64] = 1
    found = arm(servos)
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert ("its servos are set up differently (servo 1 Operating Mode is 4, not 3), so it can't be taken over from "
            "here. Support the arm, then switch its power off.") in caplog.text
    assert found.writes() == [] and all(found.bus.torque().values())


def test_the_first_move_writes_goals_then_torque_on_and_gets_there(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    sent = found.sent()
    first_goal = next(i for i, (what, args) in enumerate(sent) if what == "sync_write" and args[0] == 116)
    first_torque = next(i for i, (what, args) in enumerate(sent) if what == "write" and args[1] == 64)
    assert first_goal < first_torque
    assert [args[0] for what, args in sent if what == "write" and args[1] == 64] == [1, 2, 3, 4, 5, 6]
    assert found.joints() == pytest.approx(TARGET, abs=0.02)
    assert adapter.move_to_home() is True
    assert found.joints() == pytest.approx([0.0] * 5, abs=0.03), "the middle LeRobot's calibration set"


def _engage_from_an_old_goal(arm: Callable[..., Arm]) -> tuple[Arm, object]:
    # The elbow lies 9 ticks past its cut limit (3086), inside its recorded range (3100), where a LeRobot run's last
    # goal (1200) is still in its Goal Position.
    servos = koch_follower_servos([2047, 2047, 3095, 2047, 2047, 2047])
    servos[2].memory[116] = 1200
    found = arm(servos)
    adapter = found.connected()
    assert adapter.gripper_open() is True
    time.sleep(0.2)
    return found, adapter


def test_a_joint_lying_past_its_limit_moves_to_the_limit_when_torque_turns_on(arm: Callable[..., Arm]) -> None:
    found, _ = _engage_from_an_old_goal(arm)
    assert found.bus.value(3, 116) == 3086
    assert found.bus.positions()[3] == pytest.approx(3086, abs=1), "nine ticks, to its limit"


def test_without_the_goal_at_its_limit_torque_stays_off_and_the_old_goal_never_moves_it(
        arm: Callable[..., Arm], monkeypatch: pytest.MonkeyPatch) -> None:
    # The servos refuse a goal past their limits, so a goal written where the elbow reads is not taken, and torque on
    # would drive it toward the old goal (1200). With both goal-at-limit steps patched out, torque must stay off.
    monkeypatch.setattr(KochFollowerAdapter, "_goals_at_limits", lambda self, bus, present: None)
    monkeypatch.setattr(xs._XSArmBase, "_goals_inside_limits", lambda self, present: (dict(present), None))
    servos = koch_follower_servos([2047, 2047, 3095, 2047, 2047, 2047])
    servos[2].memory[116] = 1200
    found = arm(servos)
    adapter = found.connected()
    assert adapter.gripper_open() is False
    assert adapter._fault_words.startswith("servo 3 ") and "did not take its Goal Position" in adapter._fault_words
    assert not any(found.bus.torque().values())
    time.sleep(0.2)
    assert found.bus.value(3, 116) == 1200 and found.bus.positions()[3] == pytest.approx(3095, abs=1)


def test_a_joint_that_settles_into_the_margin_after_connect_moves_only_to_its_limit(arm: Callable[..., Arm]) -> None:
    # The elbow inside its limit (3086) at connect, then 9 ticks past it while the arm is limp, inside its range.
    found = arm(koch_follower_servos([2047, 2047, 3080, 2047, 2047, 2047]))
    adapter = found.connected()
    found.bus.turn_by_hand(3, 15)
    assert adapter.gripper_open() is True
    time.sleep(0.2)
    assert found.bus.value(3, 116) == 3086 and found.bus.positions()[3] == pytest.approx(3086, abs=1)


@pytest.mark.parametrize(("servo", "turn", "name"), [
    # The shoulder pan turned by hand to 3500, past our quarter turn (3072): torque on would swing it 442 ticks
    # (39 degrees) back to its limit.
    (1, 3500 - 2047, "shoulder_pan"),
    # The wrist roll turned by hand down past its encoder's turn (its Homing Offset 512), 20 ticks: it reads a whole
    # turn away, 4588, and torque on would drive it 1530 ticks the wrong way round to its limit.
    (5, -(2047 - 512) - 20, "wrist_roll"),
])
def test_a_joint_turned_by_hand_after_connect_is_refused_at_the_first_move_and_nothing_moves(
        arm: Callable[..., Arm], servo: int, turn: int, name: str, caplog: pytest.LogCaptureFixture) -> None:
    found = arm()
    adapter = found.connected()
    found.bus.turn_by_hand(servo, turn)
    at = found.bus.positions()[servo]
    assert not 1024 <= at <= 3072, at
    mark = found.recorder.mark()
    with caplog.at_level(logging.ERROR):
        assert adapter.gripper_open() is False
    assert f"{name} reads {rad(at):.3f} rad, outside its range here" in caplog.text
    assert "nothing was moved" in caplog.text
    assert found.sent(mark) == [] and not any(found.bus.torque().values()), "torque stays off, nothing written"
    assert adapter.move_joints(TARGET, 1.0) is False, "a fault: nothing more is sent"
    assert found.sent(mark) == [] and found.bus.positions()[servo] == at
    adapter.disconnect()
    assert adapter.exit_effect is None and found.sent(mark) == []


def test_the_first_torque_on_reads_writes_and_turns_on_under_one_hold_of_the_bus_lock(
        arm: Callable[..., Arm], monkeypatch: pytest.MonkeyPatch) -> None:
    # The elbow 9 ticks past its limit at connect: the read it is checked on, its goal at the limit and the torque on
    # all come before the lock is let go, so nothing (a Stop, telemetry) comes between them.
    found = arm(koch_follower_servos([2047, 2047, 3095, 2047, 2047, 2047]))
    adapter = found.connected()
    bus = adapter._bus
    notes: list[tuple] = []
    monkeypatch.setattr(bus, "lock", _Hold(bus.lock, notes))
    for method in ("sync_read", "sync_write", "torque_on"):
        real = getattr(bus, method)

        def noted(*args: object, _real: Callable[..., object] = real, _method: str = method,
                  **kwargs: object) -> object:
            notes.append((_method, getattr(args[0], "name", args[0])))
            return _real(*args, **kwargs)

        monkeypatch.setattr(bus, method, noted)
    assert adapter.gripper_open() is True
    read = notes.index(("sync_read", "Present Position"))
    on = next(i for i, note in enumerate(notes) if note[0] == "torque_on")
    assert ("sync_write", "Goal Position") in notes[read:on]
    assert ("let go",) not in notes[read:on], notes[read:on]


def test_a_stop_holds_and_never_turns_torque_off(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    out: dict[str, object] = {}
    thread = threading.Thread(target=lambda: out.setdefault("r", adapter.move_joints([1.2, 0.0, 0.0, 0.0, 0.0],
                                                                                      1 / 3)))
    thread.start()
    time.sleep(0.3)
    adapter.emergency_stop()
    thread.join(3.0)
    assert out["r"] is False
    adapter.disconnect()
    assert adapter.exit_effect == "hold" and limp_since(found.recorder, 0) == []
    assert all(found.bus.torque().values())


def test_the_app_end_holds_where_it_is(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.move_joints(TARGET, 1.0) is True
    mark = found.recorder.mark()
    adapter.disconnect()
    assert adapter.exit_effect == "hold"
    assert found.sent(mark) == [] and limp_since(found.recorder, mark) == [], "nothing moved, torque stays on"
    assert all(found.bus.torque().values()) and found.joints() == pytest.approx(TARGET, abs=0.02)


def test_it_has_no_lower_and_writes_nothing_if_asked(arm: Callable[..., Arm]) -> None:
    found = arm()
    first = found.connected()
    assert first.move_joints(TARGET, 1.0) is True
    first.disconnect()
    adapter = found.connected()
    mark = found.recorder.mark()
    assert adapter.lower_to_rest() is False
    assert adapter.lower_words == "It has no rest pose, so it holds where it is. Support it, then switch it off."
    assert found.sent(mark) == [] and all(found.bus.torque().values()) and not adapter.is_connected()


def test_the_gripper_keeps_to_its_recorded_range_at_the_omx_current(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    assert adapter.gripper_open() is True
    assert found.bus.positions()[6] == pytest.approx(2846, abs=20) and adapter.gripper_get_width() == pytest.approx(
        1.0, abs=0.03)
    assert adapter.gripper_close() is True
    assert found.bus.positions()[6] == pytest.approx(1964, abs=20) and adapter.gripper_get_width() == pytest.approx(
        0.0, abs=0.03)
    assert (6, 102, 100) in found.writes(), "the OMX-F gripper's Goal Current"
    with pytest.raises(ValueError, match="opens fully only"):
        adapter.gripper_open(0.02)


def test_telemetry_has_no_pose_and_the_pose_read_is_not_a_number(arm: Callable[..., Arm]) -> None:
    found = arm()
    adapter = found.connected()
    frame = adapter.get_telemetry()
    assert frame.robot == "koch_v11_follower" and len(frame.joints) == 5 and frame.pose == list(koch.NO_POSE)
    assert 0.0 <= frame.gripper <= 1.0
    position, quaternion = adapter.get_end_effector_pose()
    assert all(math.isnan(v) for v in [*position, *quaternion])
    with pytest.raises(NotImplementedError):
        adapter.move_to_pose((0.1, 0.0, 0.1))
    found.recorder.assert_still_since(0)


def test_the_leader_reads_and_never_writes(arm: Callable[..., Arm]) -> None:
    found = arm(koch_leader_servos([2047, 1800, 2300, 2047, 2047, 2050]), leader=True)
    leader = found.connected(KochLeaderAdapter)
    assert leader.get_joint_positions() == pytest.approx([rad(v) for v in (2047, 1800, 2300, 2047, 2047)])
    assert leader.gripper_get_width() == pytest.approx((2050 - 1700) / (2400 - 1700), abs=1e-9), "LeRobot's 0 to 100"
    assert leader.get_telemetry().robot == "koch_v11_leader"
    assert all(math.isnan(v) for part in leader.get_end_effector_pose() for v in part)
    with pytest.raises(UnsupportedTorqueModeError):
        leader.move_joints(TARGET, 0.5)
    leader.disconnect()
    assert found.sent() == []


def test_the_leader_keeps_a_homing_offset_position_mode_would_not(arm: Callable[..., Arm]) -> None:
    # Its wrist flex's Homing Offset 1180 stays: the leader stays in extended position mode and is never written.
    assert KOCH_LEADER_CALIBRATION["wrist_flex"][0] == 1180
    found = arm(leader=True)
    found.connected(KochLeaderAdapter)
    assert found.sent() == []


@pytest.mark.parametrize(("servo", "drive", "file_drive", "words"), [
    (3, 0, 0, "servo 3 (elbow_flex) is not reversed (Drive Mode bit 0), which LeRobot's calibration of a Koch v1.1 "
              "leader does not leave"),
    (3, 0, 1, "servo 3 (elbow_flex) does not carry the calibration in {path} (its direction is 0, the file's 1)"),
    (2, 1, 1, "servo 2 (shoulder_lift) turns the other way (Drive Mode bit 0), which LeRobot's calibration of a Koch "
              "v1.1 leader does not leave"),
])
def test_the_leader_takes_the_directions_lerobot_leaves_and_no_other(
        arm: Callable[..., Arm], servo: int, drive: int, file_drive: int, words: str,
        caplog: pytest.LogCaptureFixture) -> None:
    name = koch.KOCH_LEADER.joint_of(servo)
    offset, lo, hi, _ = KOCH_LEADER_CALIBRATION[name]
    calibration = changed(KOCH_LEADER_CALIBRATION, **{name: (offset, lo, hi, file_drive)})
    servos = koch_leader_servos(calibration=calibration)
    servos[servo - 1].memory[10] = drive
    found = arm(servos, calibration, leader=True)
    with caplog.at_level(logging.ERROR):
        assert found.make(KochLeaderAdapter).connect() is False
    path = found.root / "teleoperators" / "koch_leader" / "koch_v11_leader.json"
    assert words.format(path=path) in caplog.text
    assert found.sent() == []


def test_the_leader_refuses_torque_on_another_mode_and_a_reading_off_its_frame(
        arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    for change, words in (
        (lambda s: s[5].memory.__setitem__(64, 1), "servo 6 of this leader has torque on"),
        (lambda s: s[1].memory.__setitem__(11, 3), "servo 2 (shoulder_lift) is in Operating Mode 3, not 4 as LeRobot "
                                                   "leaves it"),
        (lambda s: s[1].memory.__setitem__(11, 5), "servo 2 (shoulder_lift) is in Operating Mode 5, not 4 as LeRobot "
                                                   "leaves it"),
        (lambda s: s[5].memory.__setitem__(11, 3), "servo 6 (gripper) is in Operating Mode 3, not 4 or 5 as LeRobot "
                                                   "leaves it, so its readings may not be in its calibration's frame"),
        (lambda s: setattr(s[5], "position", 2400 + 500.0), "servo 6 (gripper) reads 2900, far outside its recorded "
                                                            "range 1700 to 2400"),
    ):
        servos = koch_leader_servos()
        change(servos)
        found = arm(servos, leader=True)
        caplog.clear()
        with caplog.at_level(logging.ERROR):
            assert found.make(KochLeaderAdapter).connect() is False
        assert words in caplog.text
        assert found.sent() == []


def test_the_leader_reads_a_full_turn_joint_wherever_its_encoder_puts_it(arm: Callable[..., Arm]) -> None:
    # LeRobot records no range for the wrist roll (0 to 4095); with its Homing Offset -640 it reads from -640 after a
    # power-up, so a reading below 0 is not off its frame. The recorded joints are held to their ranges (above).
    servos = koch_leader_servos([2047, 2047, 2047, 2047, -600, 2047])
    found = arm(servos, leader=True)
    assert found.connected(KochLeaderAdapter).get_joint_positions()[4] == pytest.approx(rad(-600))
    assert koch.FULL_TURN == ("shoulder_pan", "wrist_roll") and found.sent() == []


def test_each_arm_names_itself_once_when_it_has_no_port() -> None:
    with pytest.raises(ValueError, match=r"^Koch v1\.1 leader has no port set"):
        KochLeaderAdapter(port="")
    with pytest.raises(ValueError, match=r"^Koch v1\.1 follower has no port set"):
        KochFollowerAdapter(port=None)  # type: ignore[arg-type]


def test_a_wrong_arm_on_the_port_is_named(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    found = arm(koch_leader_servos())
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "this looks like a Koch v1.1 leader, not a Koch v1.1 follower" in caplog.text
    caplog.clear()
    found = arm(koch_leader_servos(), leader=True)
    with caplog.at_level(logging.ERROR):
        assert found.make(OMXLeaderAdapter).connect() is False
    assert OMX_L.model == "OMX-L" and "this looks like a Koch v1.1 leader, not an OMX-L" in caplog.text
    assert found.sent() == []


def test_a_servo_one_past_the_follower_is_refused(arm: Callable[..., Arm], caplog: pytest.LogCaptureFixture) -> None:
    found = arm([*koch_follower_servos(), FakeServo(id=7, model=1200)])
    with caplog.at_level(logging.ERROR):
        assert found.make().connect() is False
    assert "this arm has more servos than a Koch v1.1 follower: servo 7 answers" in caplog.text
    assert found.writes() == []


def _checklist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> object:
    import importlib.util
    import sys

    monkeypatch.chdir(tmp_path)
    path = Path(__file__).resolve().parents[2] / "scripts" / "check_dynamixel_arm.py"
    spec = importlib.util.spec_from_file_location("check_dynamixel_arm", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_dynamixel_arm", module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "STOP_AFTER_S", 0.3)
    monkeypatch.setattr(module, "AFTER_STOP_S", 0.2)
    return module


def test_the_checklist_takes_the_koch_follower_and_leaves_it_holding(arm: Callable[..., Arm], tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    found = arm()
    module = _checklist(tmp_path, monkeypatch)
    asked: list[str] = []
    said: list[str] = []
    check = module.Checklist("koch_v11_follower", PORT, ask=lambda q: asked.append(q) or "yes", say=said.append,
                             sdk=sys.modules["dynamixel_sdk"])
    assert check.run() == 0, [s.__dict__ for s in check.steps]
    assert [(s.number, s.result) for s in check.steps][-2:] == [(6, "PASS"), (7, "SKIP")]
    assert f"  its LeRobot calibration: {found.root / 'robots/koch_follower/koch_v11_follower.json'}" in said
    assert ("  the limits it writes, Min and Max Position Limit in ticks: " + ", ".join(
        f"{name} {lo} to {hi}" for name, (lo, hi) in zip(JOINTS, CUT_TICKS, strict=True))) in said
    assert "rest on something that holds it up" in asked[0] and "holds where it is" in asked[-1]
    assert all(found.bus.torque().values()), "it holds at the end, torque on"
    assert limp_since(found.recorder, 0) == []


def test_the_checklist_reads_a_koch_leader_by_its_robot_id(arm: Callable[..., Arm], root: Path, tmp_path: Path,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    found = arm(calibration=None, leader=True)
    write_lerobot_calibration(root, koch.LEADER_FOLDER, "blue", KOCH_LEADER_CALIBRATION)
    module = _checklist(tmp_path, monkeypatch)
    said: list[str] = []
    check = module.Checklist("koch_v11_leader", PORT, ask=lambda q: "yes", say=said.append,
                             sdk=sys.modules["dynamixel_sdk"], settings={"robot_id": "blue"})
    assert check.run() == 0, [s.__dict__ for s in check.steps]
    assert [(s.number, s.result) for s in check.steps] == [(0, "PASS"), (1, "PASS")]
    assert f"  its LeRobot calibration: {root / 'teleoperators/koch_leader/blue.json'}" in said
    assert not [line for line in said if "the limits it writes" in line], "a leader writes nothing"
    assert found.sent() == []
    captured: dict[str, object] = {}

    class Stub:
        def __init__(self, slug: str, port: str, **settings: object) -> None:
            captured.update(slug=slug, port=port, **settings)

        def run(self) -> int:
            return 0

    monkeypatch.setattr(module, "Checklist", Stub)
    assert module.main(["--slug", "koch_v11_leader", "--port", PORT, "--robot-id", "blue"]) == 0
    assert captured["settings"] == {"robot_id": "blue"} and captured["slug"] == "koch_v11_leader"
    assert module.main(["--slug", "interbotix_wx250s", "--port", PORT]) == 0 and captured["settings"] == {}
