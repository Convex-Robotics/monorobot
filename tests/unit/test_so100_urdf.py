"""The SO-100's URDF files: the maker's, kept byte for byte, and the one the driver uses, counted as LeRobot counts.

The driver's file is the maker's arm with each joint's zero moved to the middle of its range. These checks read
both files with their own forward kinematics (``tests/robots/urdf_chain``), not with the code that wrote them.
"""

from __future__ import annotations

import hashlib
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.robots.urdf_chain import UrdfChain

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
URDF_DIR = REPO / "monorobot" / "hal" / "adapters" / "hf_so101" / "urdf"
MAKER = URDF_DIR / "so100.urdf"
DERIVED = URDF_DIR / "so100_middle_zero.urdf"
SO101 = URDF_DIR / "so101_new_calib.urdf"
SOURCE_NOTE = URDF_DIR / "SO100_SOURCE.txt"
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
LINKS = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper")
TURNED = {"shoulder_pan"}


def _middles() -> dict[str, float]:
    joints = UrdfChain(MAKER).joints
    return {name: sum(joints[name].limits) / 2 for name in ARM}  # type: ignore[arg-type]


def test_the_makers_file_is_the_one_the_note_names() -> None:
    note = SOURCE_NOTE.read_text(encoding="utf-8")
    recorded = re.search(r"so100\.urdf\n(?:.*\n)*?\s+SHA-256:\s+([0-9a-f]{64})", note)
    assert recorded, "SO100_SOURCE.txt names no SHA-256 for so100.urdf"
    assert hashlib.sha256(MAKER.read_bytes()).hexdigest() == recorded.group(1)
    assert "a758567c3978dfeefe282ede0500085a48fe8f78" in note
    assert (URDF_DIR / "LICENSE").read_text(encoding="utf-8").lstrip().startswith("Apache License")


def test_notice_attributes_the_so100_files() -> None:
    """The maker's file and the one written from it ship in the package, so NOTICE names both, and the pin."""
    notice = (REPO / "NOTICE").read_text(encoding="utf-8")
    entry = notice[notice.index("SO-100 URDF (Apache License 2.0)"):].split("\n\n", 1)[0]
    assert "Pinned:   a758567c3978dfeefe282ede0500085a48fe8f78" in entry
    for path in (MAKER, DERIVED, SOURCE_NOTE):
        assert path.is_file()
        assert path.relative_to(REPO).as_posix() in entry, f"NOTICE does not name {path.name}"


def test_the_derived_file_is_what_the_script_writes() -> None:
    done = subprocess.run([sys.executable, "-I", str(REPO / "scripts" / "derive_so100_urdf.py"), "--check"],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr


def test_no_mesh_ships_for_the_so100() -> None:
    text = DERIVED.read_text(encoding="utf-8")
    assert "<mesh" not in text and "<visual" not in text and "<collision" not in text


# Typed here from MuJoCo Menagerie's trs_so_arm100/so_arm100.xml at 370c43965323c0944b433b202aac5058b5f907a9,
# apart from the script's own copy.
MENAGERIE = {"shoulder_pan": (-1.92, 1.92), "shoulder_lift": (-3.32, 0.174), "elbow_flex": (-0.174, 3.14),
             "wrist_flex": (-1.66, 1.66), "wrist_roll": (-2.79, 2.79)}


def test_each_limit_is_the_tighter_half_range_of_the_maker_and_menagerie() -> None:
    # The IK of move_to_pose solves on this file, so its limits must be the ones the driver declares, not wider.
    maker, derived = UrdfChain(MAKER).joints, UrdfChain(DERIVED).joints
    for name in ARM:
        lower, upper = maker[name].limits  # type: ignore[misc]
        m_lower, m_upper = MENAGERIE[name]
        half = min((upper - lower) / 2, (m_upper - m_lower) / 2)
        assert derived[name].limits == pytest.approx((-half, half), abs=1e-6), name
    assert derived["gripper"].limits == maker["gripper"].limits


@pytest.mark.parametrize("seed", range(5))
def test_the_derived_arm_is_the_makers_counted_from_the_middle(seed: int) -> None:
    maker, derived = UrdfChain(MAKER), UrdfChain(DERIVED)
    middles = _middles()
    rng = np.random.default_rng(seed)
    angles = {name: float(rng.uniform(-1.0, 1.0)) for name in ARM}
    theirs = {name: middles[name] + (-a if name in TURNED else a) for name, a in angles.items()}
    # The derived file adds base_link, turned 90 degrees about z; the maker's root is "base".
    base = derived.transform("base")
    for link in LINKS:
        ours = np.linalg.inv(base) @ derived.transform(link, angles)
        assert np.allclose(ours, maker.transform(link, theirs), atol=1e-5), link


def test_at_the_middle_pose_the_tip_is_in_front_and_above() -> None:
    tip = UrdfChain(DERIVED).position("gripper_frame_link")
    assert tip[0] > 0.3 and abs(tip[1]) < 1e-3 and tip[2] > 0.15


def _tip_moves(chain: UrdfChain, joint: str, step: float = 0.2) -> np.ndarray:
    return chain.position("gripper_frame_link", {joint: step}) - chain.position("gripper_frame_link")


@pytest.mark.parametrize("joint", ARM[:4])
def test_each_joint_moves_the_tip_the_way_it_does_on_the_so101(joint: str) -> None:
    # The SO-100 and the SO-101 share the joint layout and the servos, and the SO-101's file matches LeRobot on a
    # real arm, so each joint turned the same angle must move the tip the same way on both.
    ours, theirs = _tip_moves(UrdfChain(DERIVED), joint), _tip_moves(UrdfChain(SO101), joint)
    cosine = float(ours @ theirs / (np.linalg.norm(ours) * np.linalg.norm(theirs)))
    assert cosine > 0.95, f"{joint}: the tip moves {ours.round(3)} on the SO-100, {theirs.round(3)} on the SO-101"


def test_wrist_roll_turns_the_gripper_the_way_it_does_on_the_so101() -> None:
    def turn_axis(chain: UrdfChain) -> np.ndarray:
        before = chain.transform("gripper_frame_link")[:3, :3]
        after = chain.transform("gripper_frame_link", {"wrist_roll": 0.3})[:3, :3]
        r = after @ before.T
        return np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / 2

    ours, theirs = turn_axis(UrdfChain(DERIVED)), turn_axis(UrdfChain(SO101))
    assert float(ours @ theirs) > 0.9 * math.sin(0.3) ** 2


def test_the_tip_frame_points_as_the_so101s() -> None:
    ours = UrdfChain(DERIVED).transform("gripper_frame_link")[:3, :3]
    theirs = UrdfChain(SO101).transform("gripper_frame_link")[:3, :3]
    for column in range(3):
        assert float(ours[:, column] @ theirs[:, column]) > 0.95, f"axis {'xyz'[column]}"
