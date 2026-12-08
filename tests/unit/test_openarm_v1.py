"""OpenArm 1.0 against ``FakeDamiaoArm`` and its vendored URDF."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.enactic_openarm import adapter as openarm
from monorobot.hal.adapters.enactic_openarm.adapter import (
    OpenArmAdapter,
    OpenArmBimanualAdapter,
    OpenArmBimanualLeaderAdapter,
    OpenArmLeaderAdapter,
    OpenArmV1Adapter,
    OpenArmV1BimanualAdapter,
)
from monorobot.hal.capabilities import normalize_capabilities
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.safety import RobotCapabilities, SafetyMonitor, SafetyViolation
from monorobot.robot_types import adapters
from tests.robots.fake_damiao import GRIPPER, FakeDamiaoArm, fake_can_for, limp_since
from tests.robots.fake_sdk import install_modules
from tests.robots.limits import ONE_DEGREE, read_urdf_limits

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

FOLDER = Path(openarm.__file__).parent / "description"
REPO = Path(__file__).resolve().parents[2]
V1_COMMIT = "38c64af1dd6f3bc246883754875cbb4259dce0fc"
ROS2_COMMIT = "8f23aeabb372c256f7807b9a74d48e035fc68386"
DRIVER_COMMIT = "5c73d835b31875057695f1b8688e0bf9c0bf87b0"
LEROBOT_COMMIT = "e6ffde60312365c5452c46189a26872483943154"
TARGET = [0.2, 0.3, 0.2, 0.5, 0.2, 0.2, 0.2]
LEFT_TARGET = [0.2, -0.3, 0.2, 0.5, 0.2, 0.2, 0.2]

# The maker's ROS 2 hardware (openarm_ros2 8f23aea, openarm_simple_hardware.hpp): the finger fully open, and the
# motor's angle there.
MAKER_FINGER_OPEN_M = 0.044
MAKER_MOTOR_OPEN_RAD = -1.0472
# LeRobot e6ffde6, config_openarm_follower.py, RIGHT_ and LEFT_DEFAULT_JOINTS_LIMITS (degrees), joints 1 to 7.
LEROBOT = {
    "right": [(-75.0, 75.0), (-9.0, 90.0), (-85.0, 85.0), (0.0, 135.0), (-85.0, 85.0), (-40.0, 40.0), (-80.0, 80.0)],
    "left": [(-75.0, 75.0), (-90.0, 9.0), (-85.0, 85.0), (0.0, 135.0), (-85.0, 85.0), (-40.0, 40.0), (-80.0, 80.0)],
}


# The 1.0 arm as read from the maker's v1.urdf at 38c64af, typed here by hand: each joint's origin (xyz, rpy) and
# axis, from the arm's base link to the flange. The right arm's base is mounted at (0, -0.03, 0.697) turned +90
# degrees about x, the left one's at (0, 0.03, 0.697) turned -90 degrees.

MOUNT = {"right": ((0.0, -0.03, 0.697), (1.5708, 0.0, 0.0)), "left": ((0.0, 0.03, 0.697), (-1.5708, 0.0, 0.0))}
CHAIN = {
    "right": [((0, 0, 0.0625), (0, 0, 0), (0, 0, 1)), ((0, 0, 0.06), (math.pi / 2, 0, 0), (-1, 0, 0)),
              ((0, 0, 0.06625), (0, 0, 0), (0, 0, 1)), ((0, 0, 0.15375), (0, 0, 0), (0, 1, 0)),
              ((0, 0, 0.0955), (0, 0, 0), (0, 0, 1)), ((0, 0, 0.1205), (0, 0, 0), (1, 0, 0)),
              ((0, 0, 0.0), (0, 0, 0), (0, 1, 0))],
    "left": [((0, 0, 0.0625), (0, 0, 0), (0, 0, 1)), ((0, 0, 0.06), (-math.pi / 2, 0, 0), (-1, 0, 0)),
             ((0, 0, 0.06625), (0, 0, 0), (0, 0, 1)), ((0, 0, 0.15375), (0, 0, 0), (0, 1, 0)),
             ((0, 0, 0.0955), (0, 0, 0), (0, 0, 1)), ((0, 0, 0.1205), (0, 0, 0), (1, 0, 0)),
             ((0, 0, 0.0), (0, 0, 0), (0, -1, 0))],
}
FLANGE_M = 0.1001


def _turn(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    """Rodrigues' formula, written here apart from the driver."""
    k = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


def _rpy(rpy: tuple[float, float, float]) -> np.ndarray:
    return _turn((0, 0, 1), rpy[2]) @ _turn((0, 1, 0), rpy[1]) @ _turn((1, 0, 0), rpy[0])


def _step(xyz: Any, rotation: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation, xyz
    return out


def _tip_by_hand(side: str, joints: list[float]) -> np.ndarray:
    """The flange in the arm's base frame: at the base link, with the body's axes."""
    xyz, rpy = MOUNT[side]
    pose = _step((0, 0, 0), _rpy(rpy))            # the base link's turn, seen from the body's axes
    for (origin, turn, axis), angle in zip(CHAIN[side], joints, strict=True):
        pose = pose @ _step(origin, _rpy(turn)) @ _step((0, 0, 0), _turn(axis, angle))
    return pose @ _step((0, 0, FLANGE_M), np.eye(3))


@pytest.mark.parametrize("side", ["right", "left"])
def test_hanging_straight_down_the_flange_is_below_the_shoulder(side: str) -> None:
    tip = openarm.tip_in_base(side, "1.0", [0.0] * 7)
    sign = -1.0 if side == "right" else 1.0
    # 0.0625 + 0.06 out to the side, then 0.06625 + 0.15375 + 0.0955 + 0.1205 + 0.1001 down.
    assert tip[:3, 3] == pytest.approx([0.0, sign * 0.1225, -0.5361], abs=1e-4)


@pytest.mark.parametrize("side", ["right", "left"])
def test_the_1_0_frames_give_the_tip_computed_by_hand(side: str) -> None:
    joints = list(TARGET if side == "right" else LEFT_TARGET)
    joints[0], joints[6] = 0.4, -0.3
    expected = _tip_by_hand(side, joints)
    got = openarm.tip_in_base(side, "1.0", joints)
    assert got[:3, 3] == pytest.approx(expected[:3, 3], abs=1e-4)
    assert got[:3, :3] == pytest.approx(expected[:3, :3], abs=1e-4)


def test_the_1_0_frames_differ_from_the_2_0_ones() -> None:
    joints = [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5]
    assert not np.allclose(openarm.tip_in_base("right", "1.0", joints)[:3, 3],
                           openarm.tip_in_base("right", "2.0", joints)[:3, 3], atol=1e-3)


def test_the_1_0_flange_and_tool_point_are_the_urdf_s() -> None:
    assert openarm.V1.link(openarm.V1.flange_link, "left") == "openarm_left_hand"
    assert openarm.V1.link(openarm.V1.tcp_link or "", "right") == "openarm_right_hand_tcp"
    import xml.etree.ElementTree as ElementTree

    joints = {j.get("name"): j for j in ElementTree.parse(FOLDER / "v1.urdf").getroot().findall("joint")}
    for side in ("right", "left"):
        hand = joints[f"openarm_{side}_hand_joint"].find("origin").get("xyz").split()
        tcp = joints[f"openarm_{side}_hand_tcp_joint"].find("origin").get("xyz").split()
        assert [float(v) for v in hand] == [0.0, 0.0, FLANGE_M]
        assert [float(v) for v in tcp] == [0.0, 0.0, openarm.V1_TCP_PAST_FLANGE_M]
    caps = OpenArmV1Adapter.CAPABILITIES
    assert caps["extras"]["flange"] == "openarm_right_hand" and caps["extras"]["tcp"] == "openarm_right_hand_tcp"


def test_the_reach_is_the_chain_s_length_to_the_flange() -> None:
    assert openarm.V1_MAX_REACH_M == pytest.approx(0.0625 + 0.06 + 0.06625 + 0.15375 + 0.0955 + 0.1205 + FLANGE_M,
                                                   abs=1e-4)
    assert OpenArmV1Adapter.CAPABILITIES["max_reach_m"] == openarm.V1_MAX_REACH_M
    assert openarm.MAX_REACH_M == pytest.approx(0.5585, abs=1e-4)


def _by_hand(*sources: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [(max(lo for lo, _ in pairs), min(hi for _, hi in pairs)) for pairs in zip(*sources, strict=True)]


def _pedestal(side: str) -> list[tuple[float, float]]:
    data = yaml.safe_load((FOLDER / "openarm_pedestal_limits.yaml").read_text(encoding="utf-8"))
    return [(float(lo), float(hi)) for lo, hi in data["joint_limits"][f"{side}_arm"]]


@pytest.mark.parametrize("side", ["right", "left"])
def test_the_1_0_limits_equal_their_sources(side: str) -> None:
    urdf = read_urdf_limits(FOLDER / "v1.urdf")
    v1 = [urdf[f"openarm_{side}_joint{i}"] for i in range(1, 8)]
    assert list(openarm.V1_URDF_RAD[side]) == v1
    v2 = read_urdf_limits(FOLDER / "v2.urdf")
    assert np.allclose(v1, [v2[f"openarm_{side}_joint{i}"] for i in range(1, 8)], atol=1e-4), "1.0 equals 2.0"
    lerobot = [(math.radians(lo), math.radians(hi)) for lo, hi in LEROBOT[side]]
    expected = _by_hand(v1, _pedestal(side)[:7], lerobot)
    assert list(openarm.V1_LIMITS_RAD[side]) == expected
    assert list(openarm.V1_LIMITS_RAD[side]) == list(openarm.LIMITS_RAD[side])
    caps = normalize_capabilities(openarm.capabilities(side, "1.0"))
    assert caps["joint_limits_lo"] == [lo for lo, _ in expected]
    assert caps["joint_limits_hi"] == [hi for _, hi in expected]


@pytest.mark.parametrize("side", ["right", "left"])
def test_one_degree_past_each_1_0_bound_is_refused(side: str) -> None:
    monitor = SafetyMonitor(RobotCapabilities.from_dict(openarm.capabilities(side, "1.0")))
    limits = openarm.V1_LIMITS_RAD[side]
    middle = [(lo + hi) / 2 for lo, hi in limits]
    monitor.validate("move_joints", {"joints": middle})
    for i, (lo, hi) in enumerate(limits):
        for past in (lo - ONE_DEGREE, hi + ONE_DEGREE):
            target = list(middle)
            target[i] = past
            with pytest.raises(SafetyViolation, match=f"Joint {i}"):
                monitor.validate("move_joints", {"joints": target})


def test_the_1_0_pair_declares_each_arm_left_then_right() -> None:
    caps = OpenArmV1BimanualAdapter.CAPABILITIES
    assert caps["dof"] == 14
    assert caps["arms"]["left"]["joint_limits_lo"] == [lo for lo, _ in openarm.V1_LIMITS_RAD["left"]]
    assert caps["arms"]["right"]["joint_limits_hi"] == [hi for _, hi in openarm.V1_LIMITS_RAD["right"]]
    assert caps["joint_limits_lo"] == caps["arms"]["left"]["joint_limits_lo"] + caps["arms"]["right"]["joint_limits_lo"]


@pytest.mark.parametrize("side", ["right", "left"])
def test_the_1_0_gripper_range_is_the_maker_s_map_within_the_pedestal_joint8(side: str) -> None:
    urdf = read_urdf_limits(FOLDER / "v1.urdf")
    for finger in (1, 2):
        assert urdf[f"openarm_{side}_finger_joint{finger}"] == (0.0, MAKER_FINGER_OPEN_M)
    assert openarm.V1_FINGER_OPEN_M == MAKER_FINGER_OPEN_M
    sign = 1.0 if side == "right" else -1.0              # the left arm mirrors the pedestal config
    open_rad = sign * MAKER_MOTOR_OPEN_RAD
    assert openarm.V1_GRIPPER_MOTOR_OPEN_RAD[side] == open_rad
    joint8 = _pedestal(side)[7]
    assert openarm.V1_GRIPPER_RAD[side] == (max(min(0.0, open_rad), joint8[0]), min(max(0.0, open_rad), joint8[1]))
    assert openarm.V1_GRIPPER_RAD[side] == ((open_rad, 0.0) if side == "right" else (0.0, open_rad))


def test_the_files_are_the_copied_ones_and_v1_has_no_shapes() -> None:
    text = (FOLDER / "SOURCE.txt").read_text(encoding="utf-8")
    assert V1_COMMIT in text and ROS2_COMMIT in text
    digest = next(line.split(":")[1].strip() for line in text.splitlines()
                  if line.startswith("SHA-256 of v1.urdf as copied:"))
    assert hashlib.sha256((FOLDER / "v1.urdf").read_bytes()).hexdigest() == digest
    urdf = (FOLDER / "v1.urdf").read_text(encoding="utf-8")
    for word in ("<mesh", "<visual", "<collision"):
        assert word not in urdf
    assert "Copyright 2026 Enactic, Inc." in urdf
    assert "v1.urdf" in (FOLDER / "NOTICE").read_text(encoding="utf-8")
    notice = (REPO / "NOTICE").read_text(encoding="utf-8")
    assert f"Pinned:   {V1_COMMIT}" in notice and f"Pinned:   {ROS2_COMMIT}" in notice
    assert "monorobot/hal/adapters/enactic_openarm/description/v1.urdf" in notice


@pytest.mark.parametrize("slug", ["enactic_openarm_v1", "enactic_openarm_v1_bimanual"])
def test_each_1_0_row_names_its_source(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    assert row.preview is True
    assert row.tested_against == ("a stand-in for the Damiao motors' CAN messages, written from the maker's "
                                  "openarm_can library")
    assert row.limits_source is not None
    assert V1_COMMIT in row.limits_source and ROS2_COMMIT in row.limits_source
    assert "assets/robot/openarm_v1.0/urdf/example/v1.urdf" in row.limits_source
    assert (row.macos, row.linux, row.connect, row.extra, row.maker) == ("no", "by_hand", "can", "enactic_openarm",
                                                                         "Enactic")
    assert row.add_by_hand == () and row.role == "follower" and row.stop_effect == "holds"
    assert len(row.joints) == (14 if "bimanual" in slug else 7)
    assert row.model == row.name == ("OpenArm 1.0 bimanual" if "bimanual" in slug else "OpenArm 1.0")
    adapter = adapters()[slug]
    assert adapter.hal_ports == ((5730, 5731) if "bimanual" in slug else (5728, 5729))
    assert adapter.class_name == ("OpenArmV1BimanualAdapter" if "bimanual" in slug else "OpenArmV1Adapter")


def test_both_bimanual_rows_name_their_two_channels() -> None:
    for slug in ("enactic_openarm_bimanual", "enactic_openarm_v1_bimanual"):
        assert ROBOT_TYPES[slug].device_kwargs == ("right_channel", "left_channel")
    for slug in ("enactic_openarm", "enactic_openarm_v1", "enactic_openarm_leader"):
        assert ROBOT_TYPES[slug].device_kwargs == ("channel",)
    assert ROBOT_TYPES["enactic_openarm"].model == "OpenArm"


def test_the_version_constant_and_the_1_0_classes() -> None:
    for cls in (OpenArmAdapter, OpenArmBimanualAdapter, OpenArmLeaderAdapter, OpenArmBimanualLeaderAdapter):
        assert cls.VERSION == "2.0"
    for cls, base in ((OpenArmV1Adapter, OpenArmAdapter), (OpenArmV1BimanualAdapter, OpenArmBimanualAdapter)):
        assert cls.VERSION == "1.0" and issubclass(cls, base)
        assert issubclass(cls, HoldsAtStop) and cls.HOLD_NEEDS_THE_PROCESS is True
        assert "Preview: not yet run on a real robot" in (cls.__doc__ or "")
        assert "not yet measured on a 1.0 arm" in (cls.__doc__ or "")
    assert openarm.ADAPTERS["enactic_openarm_v1"] is OpenArmV1Adapter
    assert openarm.ADAPTERS["enactic_openarm_v1_bimanual"] is OpenArmV1BimanualAdapter
    assert "version" not in OpenArmAdapter.CAPABILITIES["extras"]


class Bench:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, **arms: FakeDamiaoArm) -> None:
        self.arms = arms or {"can0": FakeDamiaoArm()}
        self.module, self.recorder = fake_can_for(self.arms)
        install_modules(monkeypatch, {"can": self.module})
        self.built: list[Any] = []

    def connected(self, cls: type = OpenArmV1Adapter, **settings: Any) -> Any:
        if cls is OpenArmV1BimanualAdapter:
            settings = {"right_channel": "can0", "left_channel": "can1", **settings}
        else:
            settings = {"channel": "can0", **settings}
        adapter = cls(**settings)
        self.built.append(adapter)
        assert adapter.connect() is True
        return adapter

    def close(self) -> None:
        for adapter in self.built:
            adapter.release()


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    found = Bench(monkeypatch)
    yield found
    found.close()


@pytest.fixture
def pair(monkeypatch: pytest.MonkeyPatch) -> Iterator[Bench]:
    found = Bench(monkeypatch, can0=FakeDamiaoArm(), can1=FakeDamiaoArm())
    yield found
    found.close()


def _gripper_targets(arm: FakeDamiaoArm) -> list[float]:
    return [position for _, index, position, *_ in arm.seen("posforce") if index == GRIPPER]


@pytest.mark.parametrize(("side", "open_rad"), [("right", -1.0472), ("left", 1.0472)])
def test_the_gripper_opens_to_the_motor_angle_of_its_side(bench: Bench, side: str, open_rad: float) -> None:
    adapter = bench.connected(side=side)
    arm = bench.arms["can0"]
    assert adapter.gripper_open() is True
    assert arm.positions()[GRIPPER] == pytest.approx(open_rad, abs=1e-4)
    assert adapter.gripper_get_width() == pytest.approx(1.0, abs=0.01)
    arm.gripper_block = open_rad * 0.25                  # a soft object, a quarter open
    assert adapter.gripper_close(5.0) is True
    assert adapter.gripper_get_width() == pytest.approx(0.25, abs=0.01)
    assert openarm.v1_motor_rad_to_finger(side, arm.positions()[GRIPPER]) == pytest.approx(0.011, abs=1e-4)
    assert {(speed, current) for *_, speed, current in arm.seen("posforce")} == {(5000, 2222)}


@pytest.mark.parametrize("side", ["right", "left"])
def test_the_finger_map_is_linear_both_ways(side: str) -> None:
    assert openarm.v1_finger_to_motor_rad(side, 0.0) == 0.0
    assert openarm.v1_finger_to_motor_rad(side, 0.044) == pytest.approx(openarm.V1_GRIPPER_MOTOR_OPEN_RAD[side])
    assert openarm.v1_finger_to_motor_rad(side, 0.022) == pytest.approx(openarm.V1_GRIPPER_MOTOR_OPEN_RAD[side] / 2)
    for width in (0.0, 0.01, 0.03, 0.044):
        assert openarm.v1_motor_rad_to_finger(side, openarm.v1_finger_to_motor_rad(side, width)) == pytest.approx(
            width)


def test_a_width_is_never_sent_as_an_angle(bench: Bench) -> None:
    adapter = bench.connected()
    arm = bench.arms["can0"]
    assert adapter.gripper_open() is True
    assert adapter.move_joints(TARGET, 1.0) is True
    assert adapter.gripper_close() is True
    assert adapter.lower_to_rest() is True
    targets = _gripper_targets(arm)
    assert targets, "the gripper was sent its targets"
    assert all(abs(abs(t) - MAKER_FINGER_OPEN_M) > 1e-3 for t in targets), "a width in metres went out as radians"
    assert min(targets) == pytest.approx(-1.0472, abs=1e-4) and max(targets) == pytest.approx(0.0, abs=1e-4)
    with pytest.raises(ValueError, match="opens fully only"):
        adapter.gripper_open(0.044)


def test_a_1_0_gripper_that_was_never_read_raises_not_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    Bench(monkeypatch)
    adapter = OpenArmV1Adapter(channel="can0")
    with pytest.raises(RuntimeError, match="not connected"):
        adapter.gripper_get_width()
    with pytest.raises(RuntimeError, match="has not answered"):
        adapter._arm.gripper_width()
    assert OpenArmAdapter(channel="can0")._arm.gripper_width() == 0.0


def test_move_to_pose_reaches_a_pose_of_the_1_0_frames(bench: Bench) -> None:
    adapter = bench.connected()
    goal = [0.3, 0.4, 0.1, 0.8, 0.1, 0.2, 0.0]
    tip = _tip_by_hand("right", goal)[:3, 3]
    assert adapter.move_to_pose(tuple(tip), None, 0.2) is True
    position, _ = adapter.get_end_effector_pose()
    assert position == pytest.approx(tip, abs=openarm.POSE_TOLERANCE_M + 0.02)
    telemetry = adapter.get_telemetry()
    assert telemetry.robot == "enactic_openarm_v1" and telemetry.pose[:3] == pytest.approx(list(position), abs=1e-3)
    with pytest.raises(ValueError, match="past its reach"):
        adapter.move_to_pose((0.0, 0.0, -0.7))


def test_a_stop_holds_and_never_turns_a_motor_off(bench: Bench) -> None:
    adapter = bench.connected()
    arm = bench.arms["can0"]
    done: dict[str, Any] = {}
    mover = threading.Thread(target=lambda: done.setdefault("moved", adapter.move_joints([1.0] + [0.0] * 6, 1.0)))
    mark = len(bench.recorder.sent)
    mover.start()
    time.sleep(0.3)
    adapter.emergency_stop()
    mover.join(5.0)
    assert done["moved"] is False
    time.sleep(0.2)
    assert limp_since(bench.recorder, mark) == []
    assert all(arm.enabled())
    adapter.disconnect()
    assert adapter.exit_effect == "hold" and all(arm.enabled())


def test_the_1_0_pair_moves_both_arms_and_opens_each_gripper_its_way(pair: Bench) -> None:
    adapter = pair.connected(OpenArmV1BimanualAdapter)
    assert adapter.move_joints(LEFT_TARGET + TARGET, 1.0) is True
    assert adapter.get_joint_positions() == pytest.approx(LEFT_TARGET + TARGET, abs=openarm.REACHED_RAD)
    assert adapter.gripper_open() is True
    assert pair.arms["can0"].positions()[GRIPPER] == pytest.approx(-1.0472, abs=1e-4)      # right
    assert pair.arms["can1"].positions()[GRIPPER] == pytest.approx(1.0472, abs=1e-4)       # left
    assert adapter.gripper_get_width() == pytest.approx(1.0, abs=0.01)
    left = adapter.get_left_arm()
    tip = _tip_by_hand("left", left.get_joint_positions())[:3, 3]
    assert left.get_end_effector_pose()[0] == pytest.approx(tip, abs=1e-3)
    assert adapter.get_telemetry().robot == "enactic_openarm_v1_bimanual"
    adapter.disconnect()
    assert adapter.exit_effect == "rest"
    assert not any(pair.arms["can0"].enabled()) and not any(pair.arms["can1"].enabled())


def test_a_1_0_driver_that_still_holds_an_arm_is_named() -> None:
    assert {"enactic_openarm_v1", "enactic_openarm_v1_bimanual"} <= set(openarm.FOLLOWER_SLUGS)


def _checklist_module() -> Any:
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("check_openarm", REPO / "scripts" / "check_openarm.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_openarm"] = module
    spec.loader.exec_module(module)
    return module


check_openarm = _checklist_module()


def _by_hand_answers(arm: FakeDamiaoArm, open_rad: float, *words: str):
    """Yes to each question (or ``words`` in turn); "hold it fully open" moves the stand-in's gripper there."""
    queue = list(words)
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        if "fully open, then press Enter" in question:
            with arm.lock:
                arm.motors[GRIPPER].position = open_rad
        elif "closed, then press Enter" in question:
            with arm.lock:
                arm.motors[GRIPPER].position = 0.0
        return queue.pop(0) if queue else "yes"

    return ask, asked


def test_a_1_0_run_reads_the_gripper_sign_first_and_holds_the_arm_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check_openarm, "LEVEL_HOLD_S", 0.2)
    monkeypatch.setattr(openarm, "PREVIEW_SPEED_CAP", 1.0)          # the stand-in moves at once
    arm = FakeDamiaoArm(registers={9: 5000}, timeout_s=0.25)
    arm.load_nm[1] = 0.7                                           # joint 2 sags 0.01 rad
    arm.gripper_block = -0.3
    module, recorder = fake_can_for({"can0": arm})
    install_modules(monkeypatch, {"can": module})
    ask, asked = _by_hand_answers(arm, -1.0)
    said: list[str] = []
    checklist = check_openarm.Checklist("enactic_openarm_v1", {"channel": "can0", "side": "right", "fd": True},
                                        ask=ask, say=said.append)
    assert checklist.version == "1.0"
    assert checklist.run() == 0, [(s.name, s.result, s.saw) for s in checklist.steps]
    names = [s.name for s in checklist.steps]
    assert names == ["ready", "motors", "zero", "gripper sign", "motors on", "nudge joint 7", "nudge joint 1", "sag",
                     "hold level", "gripper", "stop", "end of an app", "release", "timeout"]
    saw = {s.name: s.saw for s in checklist.steps}
    assert "open -57.3 degrees (the driver opens it to -60.0)" in saw["gripper sign"]
    assert "at most 0.6 degrees off its target" in saw["hold level"]
    assert any(line.startswith("  arm joint 2: 0.6") for line in said)
    assert checklist.report()["version"] == "1.0"
    assert limp_since(recorder, 0)


def test_a_left_gripper_that_opens_the_other_way_stops_before_anything_turns_on(
        monkeypatch: pytest.MonkeyPatch) -> None:
    arm = FakeDamiaoArm()
    module, recorder = fake_can_for({"can0": arm})
    install_modules(monkeypatch, {"can": module})
    ask, _ = _by_hand_answers(arm, -1.0)                         # a left arm's gripper read opening negative
    checklist = check_openarm.Checklist("enactic_openarm_v1", {"channel": "can0", "side": "left", "fd": True},
                                        ask=ask, say=lambda _: None)
    assert checklist.run() == 1
    last = checklist.steps[-1]
    assert (last.name, last.result) == ("gripper sign", "FAIL")
    assert "the left gripper opens the other way from the driver" in last.saw
    recorder.assert_still_since(0)


def test_a_skipped_gripper_sign_means_no_grip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check_openarm, "LEVEL_HOLD_S", 0.05)
    arms = {"can0": FakeDamiaoArm(), "can1": FakeDamiaoArm()}
    module, _ = fake_can_for(arms)
    install_modules(monkeypatch, {"can": module})
    # ready, zero, then no to the sign, yes to the motors, no to everything after.
    answers = ["yes", "yes", "no", "yes"] + ["no"] * 12
    ask, _ = _by_hand_answers(arms["can0"], -1.0, *answers)
    settings = {"right_channel": "can0", "left_channel": "can1", "fd": True}
    checklist = check_openarm.Checklist("enactic_openarm_v1_bimanual", settings, ask=ask, say=lambda _: None)
    checklist.run()
    results = {s.name: (s.result, s.saw) for s in checklist.steps}
    assert results["gripper sign"][0] == "SKIP"
    assert results["gripper"] == ("SKIP", "the gripper's sign was not checked (step 11): it does not grip")
    assert results["hold level"][0] == "SKIP" and "not yet measured on a 1.0 arm" in results["hold level"][1]
    assert not arms["can0"].seen("posforce") or all(abs(p) < 1e-3 for _, _, p, *_ in arms["can0"].seen("posforce"))


class _StubArm:
    """One arm for step 12 alone: each move answers from ``answers`` in turn and lands where it was sent."""

    def __init__(self, *answers: bool, joints: list[float] | None = None) -> None:
        self.answers = list(answers)
        self.joints = list(joints or [0.0] * 7)
        self.targets: list[list[float]] = []

    def get_joint_positions(self) -> list[float]:
        return list(self.joints)

    def get_joint_limits(self) -> list[tuple[float, float]]:
        return [tuple(pair) for pair in openarm.V1_LIMITS_RAD["right"]]

    def move_joints(self, joints: list[float], speed: float) -> bool:
        self.targets.append(list(joints))
        went = self.answers.pop(0) if self.answers else True
        if went:
            self.joints = list(joints)
        return went


def _step12(monkeypatch: pytest.MonkeyPatch, arm: _StubArm) -> tuple[Any, bool]:
    monkeypatch.setattr(check_openarm, "LEVEL_HOLD_S", 0.0)
    checklist = check_openarm.Checklist("enactic_openarm_v1", {"channel": "can0", "side": "right"},
                                        ask=lambda _: "yes", say=lambda _: None)
    checklist.adapter = arm
    return checklist, checklist.step12()


@pytest.mark.parametrize("elbow", [0.0, 0.01])
def test_the_level_hold_keeps_the_elbow_off_its_stop(monkeypatch: pytest.MonkeyPatch, elbow: float) -> None:
    arm = _StubArm(joints=[0.0, 0.0, 0.0, elbow, 0.0, 0.0, 0.0])
    _, went_on = _step12(monkeypatch, arm)
    assert went_on
    level = arm.targets[0]
    assert level[3] >= openarm.REST_JOINT4_RAD > openarm.V1_LIMITS_RAD["right"][3][0]
    assert level[1] == pytest.approx(math.radians(check_openarm.LEVEL_OUT_DEG))


def test_a_level_pose_never_reached_is_not_held(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(check_openarm.time, "sleep", slept.append)
    arm = _StubArm(False, True)
    checklist, went_on = _step12(monkeypatch, arm)
    assert went_on and not slept
    last = checklist.steps[-1]
    assert (last.name, last.result) == ("hold level", "FAIL")
    assert "did not reach the level pose; nothing was held" in last.saw
    assert "hold gains" not in last.saw


def test_an_arm_left_out_to_the_side_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = _StubArm(True, False)
    checklist, went_on = _step12(monkeypatch, arm)
    assert not went_on
    last = checklist.steps[-1]
    assert (last.name, last.result) == ("hold level", "FAIL")
    assert "still out to the side" in last.saw


def test_the_version_must_match_a_follower_type(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        check_openarm.main(["--version", "1.0", "--slug", "enactic_openarm", "--channel", "can0"])
    assert "use enactic_openarm_v1" in capsys.readouterr().err
    with pytest.raises(ValueError, match="is an OpenArm 1.0"):
        check_openarm.Checklist("enactic_openarm_v1", {"channel": "can0"}, version="2.0")
    leader = check_openarm.Checklist("enactic_openarm_leader", {"channel": "can0"}, version="1.0")
    assert leader.version == "1.0"
    assert check_openarm.Checklist("enactic_openarm", {"channel": "can0"}).version == "2.0"
