"""Write the SO-100 URDF the driver uses from its maker's file, or check that the written one is up to date.

    python scripts/derive_so100_urdf.py           # writes so100_middle_zero.urdf next to so100.urdf
    python scripts/derive_so100_urdf.py --check   # exit 0 when that file is what this writes, else 1

The maker's so100.urdf counts each joint from a pose of its own. LeRobot 0.6.1 counts degrees from the middle of
the range it recorded at calibration, the middle of the sweep the person made between the arm's end stops. Assuming
the maker's limits are those end stops (not checked on a real SO-100), the written file moves each arm joint's zero
to the middle of its range. Its limits become plus and minus half the range, or half of MuJoCo Menagerie's range
for that joint where that is tighter, so the inverse kinematics solved on this file keeps inside the limits the
driver declares. It turns shoulder_pan the way the SO-101 file turns it, adds a base_link with +x forward and a
gripper_frame_link at the fixed jaw's tip, and leaves out every mesh.
``urdf/SO100_SOURCE.txt`` says where each change comes from. Standard library and numpy only.
"""

from __future__ import annotations

import argparse
import difflib
import math
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np

URDF_DIR = Path(__file__).resolve().parents[1] / "monorobot" / "hal" / "adapters" / "hf_so101" / "urdf"
SOURCE = URDF_DIR / "so100.urdf"
DERIVED = URDF_DIR / "so100_middle_zero.urdf"

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
# Joints whose axis points the other way from the SO-101's so101_new_calib.urdf.
TURNED = frozenset({"shoulder_pan"})
# MuJoCo Menagerie's trs_so_arm100 joint ranges, in radians, each in its own model's zero (google-deepmind/
# mujoco_menagerie at 370c43965323c0944b433b202aac5058b5f907a9, trs_so_arm100/so_arm100.xml, read 2026-11-11;
# Menagerie calls them approximate). Their names there: Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll.
MENAGERIE_RANGES_RAD: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-1.92, 1.92),
    "shoulder_lift": (-3.32, 0.174),
    "elbow_flex": (-0.174, 3.14),
    "wrist_flex": (-1.66, 1.66),
    "wrist_roll": (-2.79, 2.79),
}
# The maker's file has +y toward the back of the arm; a turn of 90 degrees about z puts +x forward.
BASE_YAW = math.pi / 2
# The outermost pad of the fixed jaw in MuJoCo Menagerie's trs_so_arm100 model, in the jaw's body (the maker's
# "gripper" link); the frame's z runs along the jaw, out of the gripper.
TIP_XYZ = (0.0089, -0.1014, 0.0)
TIP_RPY = (math.pi / 2, 0.0, 0.0)

HEADER = (
    " Written by scripts/derive_so100_urdf.py from so100.urdf (TheRobotStudio/SO-ARM100 at "
    "a758567c3978dfeefe282ede0500085a48fe8f78, Apache-2.0, see LICENSE). Do not edit: run the script. "
    "Each arm joint counts from the middle of its range, as LeRobot does (assuming the maker's limits are the arm's "
    "end stops), its limits the tighter of the maker's and MuJoCo Menagerie's halves; shoulder_pan turns the other "
    "way; base_link has +x forward; gripper_frame_link is the fixed jaw's tip; no meshes. See SO100_SOURCE.txt. "
)


def _number(value: float) -> str:
    if abs(value) < 1e-12:      # what is left of a sum that is zero
        return "0"
    return f"{value:.6g}"


def _numbers(values: tuple[float, ...] | list[float] | np.ndarray) -> str:
    return " ".join(_number(float(v)) for v in values)


def _rotation(rpy: tuple[float, float, float]) -> np.ndarray:
    """The URDF's fixed-axis roll, pitch, yaw: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _rpy(matrix: np.ndarray) -> tuple[float, float, float]:
    pitch = math.asin(max(-1.0, min(1.0, -float(matrix[2, 0]))))
    roll = math.atan2(float(matrix[2, 1]), float(matrix[2, 2]))
    yaw = math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))
    return roll, pitch, yaw


def _about(axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def _floats(text: str | None, default: str = "0 0 0") -> tuple[float, ...]:
    return tuple(float(v) for v in (text or default).split())


def _fixed_joint(
    name: str, parent: str, child: str, xyz: tuple[float, ...], rpy: tuple[float, ...],
) -> ElementTree.Element:
    joint = ElementTree.Element("joint", {"name": name, "type": "fixed"})
    ElementTree.SubElement(joint, "parent", {"link": parent})
    ElementTree.SubElement(joint, "child", {"link": child})
    ElementTree.SubElement(joint, "origin", {"xyz": _numbers(xyz), "rpy": _numbers(rpy)})
    return joint


def derive(source: Path = SOURCE) -> str:
    """The text of the derived URDF."""
    robot = ElementTree.parse(source).getroot()
    for link in robot.findall("link"):
        for tag in ("visual", "collision"):
            for element in link.findall(tag):
                link.remove(element)
    for element in robot.findall("material"):
        robot.remove(element)
    for transmission in robot.findall("transmission"):
        robot.remove(transmission)

    joints = {joint.get("name"): joint for joint in robot.findall("joint")}
    for name in ARM_JOINTS:
        joint = joints[name]
        limit = joint.find("limit")
        origin = joint.find("origin")
        axis_element = joint.find("axis")
        assert limit is not None and origin is not None and axis_element is not None, name
        lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
        middle = (lower + upper) / 2
        m_lower, m_upper = MENAGERIE_RANGES_RAD[name]
        half = min((upper - lower) / 2, (m_upper - m_lower) / 2)
        axis = np.array(_floats(axis_element.get("xyz")))
        turned = _rotation(_floats(origin.get("rpy"))) @ _about(axis, middle)   # angle 0 is now the middle
        origin.set("rpy", _numbers(_rpy(turned)))
        if name in TURNED:
            axis_element.set("xyz", _numbers(-axis))
        limit.set("lower", _number(-half))
        limit.set("upper", _number(half))

    children = list(robot)
    first_link = next(i for i, element in enumerate(children) if element.tag == "link")
    root_link = children[first_link].get("name", "")
    robot.insert(first_link, ElementTree.Element("link", {"name": "base_link"}))
    base_joint = _fixed_joint("base_joint", "base_link", root_link, (0.0, 0.0, 0.0), (0.0, 0.0, BASE_YAW))
    robot.insert(first_link + 1, base_joint)
    robot.append(ElementTree.Element("link", {"name": "gripper_frame_link"}))
    robot.append(_fixed_joint("gripper_frame_joint", "gripper", "gripper_frame_link", TIP_XYZ, TIP_RPY))
    robot.insert(0, ElementTree.Comment(HEADER))

    ElementTree.indent(robot, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ElementTree.tostring(robot, encoding="unicode") + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    args = parser.parse_args(argv)
    text = derive()
    if not args.check:
        DERIVED.write_text(text, encoding="utf-8")
        print(f"wrote {DERIVED}")
        return 0
    have = DERIVED.read_text(encoding="utf-8") if DERIVED.is_file() else ""
    if have == text:
        return 0
    sys.stdout.writelines(difflib.unified_diff(have.splitlines(True), text.splitlines(True), str(DERIVED), "derived"))
    print(f"{DERIVED.name} is not what scripts/derive_so100_urdf.py writes; run it.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
