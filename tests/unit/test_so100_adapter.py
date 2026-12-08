"""The SO-100 pair: its table rows, its limits against their sources, and its units, on a stand-in for LeRobot.

The driver is the SO-101's with the SO-100's arm model, so these check what the model changes: names, limits,
rest pose, URDF and tip frame, calibration, and that radians, degrees and gripper widths come out as the SO-101's.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pytest

from monorobot.detect.types import ROBOT_TYPES, match_usb
from monorobot.hal import registry
from monorobot.hal.adapters.hf_so101 import follower as follower_module
from monorobot.hal.adapters.hf_so101.follower import ARM_MOTOR_NAMES, SO101, rest_pose_value
from monorobot.hal.adapters.hf_so101.so100 import (
    JOINT_LIMITS_DEG,
    JOINT_LIMITS_RAD,
    REST_POSE_DEG,
    SO100,
    SO100FollowerAdapter,
    SO100LeaderAdapter,
)
from monorobot.hal.base import TorqueMode, UnsupportedTorqueModeError
from monorobot.hal.safety import SafetyMonitor, SafetyViolation
from tests.robots import fake_lerobot
from tests.robots.limits import assert_each_limit_is_refused, assert_limits_equal_urdf
from tests.robots.urdf_chain import UrdfChain

pytestmark = pytest.mark.unit

URDF_DIR = Path(__file__).resolve().parents[2] / "monorobot" / "hal" / "adapters" / "hf_so101" / "urdf"
MAKER = URDF_DIR / "so100.urdf"
DERIVED = URDF_DIR / "so100_middle_zero.urdf"
FOLLOWER, LEADER = "hf_so100_follower", "hf_so100_leader"
TESTED_AGAINST = "the SO-101 driver's tests, with stand-ins for LeRobot 0.6.1"

# Typed here from MuJoCo Menagerie's trs_so_arm100/so_arm100.xml at 370c43965323c0944b433b202aac5058b5f907a9
# (Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll), apart from the driver's own copy.
MENAGERIE = {"shoulder_pan": (-1.92, 1.92), "shoulder_lift": (-3.32, 0.174), "elbow_flex": (-0.174, 3.14),
             "wrist_flex": (-1.66, 1.66), "wrist_roll": (-2.79, 2.79)}


class _Clock:
    """Stands in for ``time`` in the follower module: ``sleep()`` moves the clock on at once."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    perf_counter = monotonic
    time = monotonic

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, seconds)


@pytest.fixture
def arm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> fake_lerobot.FakeArm:
    """The stand-in arm, with LeRobot's calibration folder in the test's own folder and one calibration in it."""
    found = fake_lerobot.new_arm()
    fake_lerobot.install(monkeypatch, found)
    for name in ("HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    (tmp_path / "arm.json").write_text("{}", encoding="utf-8")
    return found


@pytest.fixture
def instant(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(follower_module, "time", clock)
    return clock


def _follower(tmp_path: Path, **settings) -> SO100FollowerAdapter:
    return SO100FollowerAdapter(port="/dev/fake", robot_id="so100_test", calibration_path=str(tmp_path / "arm.json"),
                                **settings)


def _leader(tmp_path: Path, **settings) -> SO100LeaderAdapter:
    return SO100LeaderAdapter(port="/dev/fake", robot_id="so100_test", calibration_path=str(tmp_path / "arm.json"),
                              **settings)


def _sent(arm: fake_lerobot.FakeArm, what: str) -> list[dict]:
    return [s.args[0] for s in arm.recorder.sent if s.what == what]  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------------------------- the rows


@pytest.mark.parametrize("slug", [FOLLOWER, LEADER])
def test_the_rows_are_previews_in_the_so101_family(slug: str) -> None:
    rt, so101 = ROBOT_TYPES[slug], ROBOT_TYPES[slug.replace("so100", "so101")]
    assert (rt.model, rt.maker, rt.family, rt.extra, rt.kind, rt.role) == (
        "SO-100", "Hugging Face", "hf_so101", "hf_so101", "arm", so101.role)
    assert rt.preview is True and rt.tested_against == TESTED_AGAINST
    assert "a758567c3978dfeefe282ede0500085a48fe8f78" in rt.limits_source
    assert "370c43965323c0944b433b202aac5058b5f907a9" in rt.limits_source
    assert (rt.macos, rt.linux, rt.connect, rt.add_by_hand) == ("by_hand", "by_hand", "usb", ("usb",))
    assert (rt.joints, rt.usb_ids, rt.auto_usb_ids) == (so101.joints, so101.usb_ids, so101.auto_usb_ids)
    assert (rt.stop_effect, rt.capabilities) == (so101.stop_effect, so101.capabilities)


def test_the_hal_ports_are_the_ones_kept_for_the_so100() -> None:
    assert registry.PORT_REGISTRY[FOLLOWER] == (5581, 5582)
    assert registry.PORT_REGISTRY[LEADER] == (5583, 5584)
    assert registry.get_adapter_class(FOLLOWER) is SO100FollowerAdapter
    assert registry.get_adapter_class(LEADER) is SO100LeaderAdapter


def test_a_plugged_in_board_is_still_found_as_an_so101() -> None:
    assert match_usb(0x1A86, 0x55D3) == ("hf_so101", True)
    assert match_usb(0x1A86, 0x7523) == ("hf_so101", False)


# ---------------------------------------------------------------------------------------------- the limits


def _expected_limits() -> dict[str, tuple[float, float]]:
    """Each joint's limit counted from the middle: the tighter of the maker's URDF and Menagerie's range."""
    maker = UrdfChain(MAKER).joints
    out = {}
    for name in ARM_MOTOR_NAMES:
        lower, upper = maker[name].limits  # type: ignore[misc]
        m_lower, m_upper = MENAGERIE[name]
        half = min((upper - lower) / 2, (m_upper - m_lower) / 2)
        out[name] = (-half, half)
    return out


@pytest.mark.parametrize("cls", [SO100FollowerAdapter, SO100LeaderAdapter])
def test_the_limits_equal_their_sources(cls: type) -> None:
    expected = _expected_limits()
    maker = UrdfChain(MAKER).joints
    halves = {name: (maker[name].limits[1] - maker[name].limits[0]) / 2 for name in ARM_MOTOR_NAMES}  # type: ignore[index]
    from_menagerie = {name for name, (_lo, hi) in expected.items() if hi < halves[name] - 1e-9}
    assert from_menagerie == {"shoulder_pan", "shoulder_lift", "wrist_flex", "wrist_roll"}
    # The URDF the IK solves on carries exactly the declared limits, and they are the sources' tighter halves.
    assert_limits_equal_urdf(cls.CAPABILITIES, DERIVED, ARM_MOTOR_NAMES)
    flat = [bound for name in ARM_MOTOR_NAMES for bound in expected[name]]
    assert [bound for pair in JOINT_LIMITS_RAD for bound in pair] == pytest.approx(flat, abs=1e-9)
    assert cls.CAPABILITIES["dof"] == 5


@pytest.mark.parametrize("model", [SO101, SO100])
def test_the_urdf_the_ik_solves_on_has_the_declared_limits(model) -> None:
    from tests.robots.limits import read_urdf_limits

    in_urdf = read_urdf_limits(model.urdf)
    assert [in_urdf[name] for name in ARM_MOTOR_NAMES] == list(model.limits_rad)


def test_the_limits_in_degrees() -> None:
    flat = [bound for pair in JOINT_LIMITS_DEG for bound in pair]
    assert flat == pytest.approx(
        [-110.008, 110.008, -100.096, 100.096, -89.9996, 89.9996, -95.111, 95.111, -159.855, 159.855], abs=1e-3,
    )
    assert JOINT_LIMITS_RAD == SO100.limits_rad


@pytest.mark.parametrize("cls", [SO100FollowerAdapter, SO100LeaderAdapter])
def test_one_degree_past_each_limit_is_refused(cls: type) -> None:
    assert_each_limit_is_refused(cls, [0.0] * 5)


def test_a_wild_target_is_refused_and_the_rest_pose_passes() -> None:
    monitor = SafetyMonitor.for_adapter(SO100FollowerAdapter)
    with pytest.raises(SafetyViolation):
        monitor.validate_call("move_joints", [[0.0, 0.0, 1.69, 0.0, 0.0]], {})    # inside the SO-101's elbow limit
    rest = [0.0] + [math.radians(REST_POSE_DEG[n]) for n in ARM_MOTOR_NAMES[1:4]] + [0.0]
    monitor.validate_call("move_joints", [rest], {})


def test_the_rest_pose_folds_as_the_so101_s_and_keeps_inside_the_limits() -> None:
    for i, name in enumerate(ARM_MOTOR_NAMES):
        if name not in REST_POSE_DEG:
            continue
        lo, hi = JOINT_LIMITS_DEG[i]
        assert lo + 2.0 <= REST_POSE_DEG[name] <= hi - 2.0, name
        assert math.copysign(1, REST_POSE_DEG[name]) == math.copysign(1, SO101.rest_pose_deg[name]), name


def test_a_rest_pose_is_checked_against_the_so100_s_limits() -> None:
    pose = [0.0, -98.0, 104.0, -93.0, 0.0]       # elbow 104: within 10 degrees of the SO-101's limit only
    assert rest_pose_value(pose) is not None
    with pytest.raises(ValueError, match="outside the arm's joint ranges"):
        rest_pose_value(pose, SO100)
    with pytest.raises(ValueError, match="outside the arm's joint ranges"):
        SO100FollowerAdapter(port="/dev/fake", rest_pose_deg=pose)


# ---------------------------------------------------------------------------------------------- settings


def test_a_missing_port_is_refused_by_the_so100_s_name() -> None:
    with pytest.raises(ValueError, match="hf_so100_follower has no port set"):
        SO100FollowerAdapter(port=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="hf_so100_leader has no port set"):
        SO100LeaderAdapter(port="")


def test_with_lerobots_range_units_no_radian_limits_are_declared() -> None:
    assert SO100FollowerAdapter(port="/dev/fake", use_degrees=False).CAPABILITIES == {"dof": 5}
    assert SO100LeaderAdapter(port="/dev/fake", use_degrees=False).CAPABILITIES == {"dof": 5}
    assert SO100LeaderAdapter(port="/dev/fake").CAPABILITIES["dof"] == 5


def test_the_calibrate_commands_name_lerobots_so100_types() -> None:
    assert "--robot.type=so100_follower" in SO100FollowerAdapter(port="/dev/x", robot_id="a")._calibrate_command()
    assert "--teleop.type=so100_leader" in SO100LeaderAdapter(port="/dev/x", robot_id="a")._calibrate_command()


def test_there_is_no_packaged_calibration_for_the_so100(arm, tmp_path: Path, caplog) -> None:
    adapter = SO100FollowerAdapter(port="/dev/fake", robot_id="never_calibrated", use_default_calibration=True)
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    text = caplog.text
    assert "There is no packaged starter calibration for the SO-100" in text
    assert "lerobot-calibrate --robot.type=so100_follower" in text
    assert "use_default_calibration" not in text
    assert not (tmp_path / "calibration" / "robots" / "so_follower" / "never_calibrated.json").exists()
    assert not [s for s in arm.recorder.sent if s.what == "connect"]


@pytest.mark.parametrize(("cls", "folder", "default"), [
    (SO100FollowerAdapter, ("robots", "so_follower"), "follower_default.json"),
    (SO100LeaderAdapter, ("teleoperators", "so_leader"), "leader_default.json"),
])
@pytest.mark.parametrize("require", [True, False])
def test_the_so101_s_packaged_calibration_left_in_the_file_is_refused(
    arm, tmp_path: Path, caplog, cls: type, folder: tuple[str, str], default: str, require: bool,
) -> None:
    # The board answers as an SO-101, so a run as one may have left the SO-101's packaged copy under this id.
    packaged = Path(follower_module.__file__).parent / "calibrations" / default
    cache = tmp_path.joinpath("calibration", *folder, "usb-5B3D050299.json")
    cache.parent.mkdir(parents=True)
    cache.write_bytes(packaged.read_bytes())
    adapter = cls(port="/dev/fake", robot_id="usb-5B3D050299", require_calibration=require)
    with caplog.at_level(logging.ERROR):
        assert adapter.connect() is False
    assert "a copy of the SO-101's packaged starter calibration" in caplog.text
    assert "lerobot-calibrate" in caplog.text and "so100_" in caplog.text
    assert not [s for s in arm.recorder.sent if s.what == "connect"]
    cache.write_text('{"made": "on this arm"}')
    assert cls(port="/dev/fake", robot_id="usb-5B3D050299")._resolve_calibration() is True


# ---------------------------------------------------------------------------------------------- units


def test_joints_come_back_in_radians_and_the_gripper_as_a_width(arm, tmp_path: Path) -> None:
    arm.present.update({"shoulder_pan": 30.0, "shoulder_lift": -45.0, "elbow_flex": 60.0, "wrist_flex": -10.0,
                        "wrist_roll": 90.0, "gripper": 25.0})
    adapter = _follower(tmp_path, on_exit="hold")
    assert adapter.connect() is True
    try:
        assert adapter.get_joint_positions() == pytest.approx([math.radians(v) for v in (30, -45, 60, -10, 90)])
        assert adapter.gripper_get_width() == pytest.approx(0.25)
        frame = adapter.get_telemetry()
        assert frame.robot == FOLLOWER
        assert frame.gripper == pytest.approx(0.75)           # 0 open, 1 closed
        angles = dict(zip(ARM_MOTOR_NAMES, adapter.get_joint_positions(), strict=True))
        assert frame.pose[:3] == pytest.approx(UrdfChain(DERIVED).position("gripper_frame_link", angles), abs=1e-9)
    finally:
        adapter.disconnect()


def test_a_near_target_in_radians_is_sent_in_degrees_with_the_gripper_kept(arm, tmp_path: Path) -> None:
    adapter = _follower(tmp_path, on_exit="hold")
    assert adapter.connect() is True
    try:
        target = [0.01, -0.02, 0.03, -0.01, 0.02]
        assert adapter.move_joints(target) is True
        goal = _sent(arm, "send_action")[-1]
        assert [goal[n] for n in ARM_MOTOR_NAMES] == pytest.approx([math.degrees(v) for v in target])
        assert goal["gripper"] == pytest.approx(50.0)
        assert adapter.gripper_open() is True and _sent(arm, "send_action")[-1]["gripper"] == 100.0
        assert adapter.gripper_close() is True and _sent(arm, "send_action")[-1]["gripper"] == 0.0
    finally:
        adapter.disconnect()


def test_move_to_pose_reaches_a_point_of_the_so100_s_own_urdf(arm, tmp_path: Path, instant) -> None:
    angles = dict(zip(ARM_MOTOR_NAMES, (0.2, 0.3, -0.4, 0.2, 0.0), strict=True))
    point = UrdfChain(DERIVED).position("gripper_frame_link", angles)
    adapter = _follower(tmp_path, on_exit="hold")
    assert adapter.connect() is True
    try:
        assert adapter.move_to_pose(tuple(point), speed=0.1) is True
        reached, _quat = adapter.get_end_effector_pose()
        assert np.linalg.norm(np.asarray(reached) - point) < 0.005
    finally:
        adapter.disconnect()


def test_move_to_pose_past_the_declared_shoulder_pan_limit_is_refused(arm, tmp_path: Path, instant) -> None:
    # 112 degrees of shoulder_pan: inside the maker's 114.6 but past the declared 110. The IK keeps inside the
    # URDF's limits, which are the declared ones, so it misses the point and nothing is sent.
    angles = dict(zip(ARM_MOTOR_NAMES, (math.radians(112.0), 0.3, -0.4, 0.2, 0.0), strict=True))
    point = UrdfChain(DERIVED).position("gripper_frame_link", angles)
    adapter = _follower(tmp_path, on_exit="hold")
    assert adapter.connect() is True
    try:
        sent = len(_sent(arm, "send_action"))
        assert adapter.move_to_pose(tuple(point), speed=0.1) is False
        assert len(_sent(arm, "send_action")) == sent
    finally:
        adapter.disconnect()


def test_the_fold_to_rest_goes_to_the_so100_rest_pose_then_lets_go(arm, tmp_path: Path, instant) -> None:
    adapter = _follower(tmp_path)               # on_exit="rest"
    assert adapter.connect() is True
    adapter.disconnect()
    assert adapter.exit_effect == "rest"
    for name, degrees in REST_POSE_DEG.items():
        assert arm.present[name] == pytest.approx(degrees, abs=0.5), name
    assert not any(arm.torque.values()) and not arm.limp_goals


def test_a_stop_freezes_the_follower_where_it_is_with_torque_on(arm, tmp_path: Path) -> None:
    adapter = _follower(tmp_path, on_exit="rest")
    assert adapter.connect() is True
    assert all(arm.torque.values())              # LeRobot's configure() ends with torque on
    arm.present["shoulder_pan"] = 12.0
    adapter.emergency_stop()
    assert _sent(arm, "send_action")[-1]["shoulder_pan"] == 12.0
    assert all(arm.torque.values())
    mark = arm.recorder.mark()  # type: ignore[attr-defined]
    adapter.disconnect()                         # the last command was a stop: it holds, no fold
    assert adapter.exit_effect == "hold"
    arm.recorder.assert_still_since(mark)  # type: ignore[attr-defined]
    assert all(arm.torque.values()) and not arm.limp_goals


def test_a_follower_found_holding_is_taken_over_without_letting_go(arm, tmp_path: Path, caplog) -> None:
    first = _follower(tmp_path, on_exit="hold")
    assert first.connect() is True
    first.disconnect()                           # holds: torque stays on through the close
    assert all(arm.torque.values())
    mark = arm.recorder.mark()  # type: ignore[attr-defined]
    with caplog.at_level(logging.INFO):
        second = _follower(tmp_path, on_exit="hold")
        assert second.connect() is True
    try:
        assert "found the arm holding; taking over without letting go" in caplog.text
        assert all(arm.torque.values())
        after = [s.what for s in arm.recorder.since(mark)]  # type: ignore[attr-defined]
        assert "disable_torque" not in after and "configure" not in after
    finally:
        second.disconnect()


def test_the_logs_name_the_so100(arm, tmp_path: Path, caplog) -> None:
    adapter = _follower(tmp_path, on_exit="hold")
    with caplog.at_level(logging.INFO):
        assert adapter.connect() is True
        adapter.emergency_stop()
        adapter.disconnect()
    assert "SO-100 connected on /dev/fake" in caplog.text
    assert "SO-100 emergency stop" in caplog.text
    assert "SO-101" not in caplog.text


def test_the_leader_moves_only_with_torque_on_and_a_stop_lets_go(arm, tmp_path: Path) -> None:
    adapter = _leader(tmp_path)
    assert adapter.connect() is True
    try:
        assert adapter.torque_mode is TorqueMode.OFF
        assert not any(arm.torque.values())          # LeRobot's leader configure() leaves torque off
        with pytest.raises(UnsupportedTorqueModeError):
            adapter.move_joints([0.0] * 5)
        assert adapter.set_torque_mode("hold") is True
        assert all(arm.torque[name] for name in ARM_MOTOR_NAMES)
        assert adapter.move_joints([0.01, 0.0, 0.0, 0.0, 0.0]) is True
        assert _sent(arm, "send_feedback")[-1]["shoulder_pan"] == pytest.approx(math.degrees(0.01))
        assert arm.present["shoulder_pan"] == pytest.approx(math.degrees(0.01))   # moved: torque was on
        adapter.emergency_stop()
        assert adapter.torque_mode is TorqueMode.OFF and not any(arm.torque.values())
        assert adapter.get_telemetry().robot == LEADER
    finally:
        adapter.disconnect()
