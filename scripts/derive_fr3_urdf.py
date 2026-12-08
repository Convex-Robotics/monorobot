"""Write the FR3 URDF the driver's tests read from the maker's description files, or check that it is up to date.

    python scripts/derive_fr3_urdf.py           # writes description/fr3.urdf next to the maker's files
    python scripts/derive_fr3_urdf.py --check   # exit 0 when that file is what this writes, else 1

The maker builds its URDF with xacro from ``fr3.urdf.xacro``, ``franka_arm.xacro`` and ``franka_hand.xacro``,
which read ``kinematics.yaml`` and ``joint_limits.yaml``. This script writes what those files give with their
defaults (an FR3 with no prefix, the Franka Hand at the flange) without xacro, and leaves out every mesh, collision
shape, inertia and dynamics entry: what is left is the links, the joints, their origins, axes and limits, the hand's
TCP frame and its two fingers. Each number is read from the vendored files; the shape of the chain (seven revolute
joints about z, link0 to link8, then the hand) is ``franka_arm.xacro``'s, written out here. Standard library and
PyYAML only.
"""

from __future__ import annotations

import argparse
import difflib
import math
import re
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import yaml

FOLDER = Path(__file__).resolve().parents[1] / "monorobot" / "hal" / "adapters" / "franka" / "description"
DERIVED = FOLDER / "fr3.urdf"
COMMIT = "7aeeddc449edf8d62b594f9e36a81da53e7796f9"
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
PREFIX = "fr3_"

HEADER = (
    f" Written by scripts/derive_fr3_urdf.py from frankarobotics/franka_description at {COMMIT} (Apache-2.0, see "
    "LICENSE and NOTICE): kinematics.yaml, joint_limits.yaml, fr3.urdf.xacro, franka_arm.xacro and "
    "franka_hand.xacro, with their defaults. Do not edit: run the script. No meshes, no collision shapes, no "
    "inertia, no dynamics. See SOURCE.txt. "
)


def _number(value: float) -> str:
    if value == 0:
        return "0"
    text = repr(float(value))
    return text.removesuffix(".0")


def _yaml(name: str) -> dict:
    return yaml.safe_load((FOLDER / name).read_text(encoding="utf-8"))


def _origin(parent: ElementTree.Element, xyz: tuple[float, ...], rpy: tuple[float, ...]) -> None:
    ElementTree.SubElement(parent, "origin", xyz=" ".join(_number(v) for v in xyz),
                           rpy=" ".join(_number(v) for v in rpy))


def _kinematic(kinematics: dict, joint: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    k = kinematics[joint]["kinematic"]
    return (float(k["x"]), float(k["y"]), float(k["z"])), (float(k["roll"]), float(k["pitch"]), float(k["yaw"]))


def _xacro_default(text: str, name: str) -> str:
    """The default of one xacro argument or macro parameter, as written."""
    match = re.search(rf'<xacro:arg name="{name}" default="([^"]*)"', text) or \
        re.search(rf"\b{name}:='([^']*)'", text)
    if match is None:
        raise ValueError(f"no default for {name!r}")
    return match.group(1)


def _vector(text: str) -> tuple[float, ...]:
    """A xacro vector of numbers, where ``${pi}``, ``${-pi/4}`` and the like may stand for a number."""
    values = []
    for word in text.split():
        match = re.fullmatch(r"\$\{(-?)pi(?:/(\d+))?\}", word)
        if match:
            values.append((-1 if match.group(1) else 1) * math.pi / int(match.group(2) or 1))
            continue
        try:
            values.append(float(word))
        except ValueError:
            raise ValueError(f"{word!r} is not a number this script reads") from None
    return tuple(values)


def _hand_joint(hand: str, name: str) -> ElementTree.Element:
    """One <joint> of franka_hand.xacro, its prefix taken off."""
    pattern = rf'<joint name="\$\{{ee_prefix\}}{name}" type="(\w+)">(.*?)</joint>'
    match = re.search(pattern, hand, flags=re.S)
    if match is None:
        raise ValueError(f"franka_hand.xacro has no joint {name!r}")
    return ElementTree.fromstring(f'<joint type="{match.group(1)}">{match.group(2)}</joint>')


def derive() -> str:
    kinematics = _yaml("kinematics.yaml")
    limits = _yaml("joint_limits.yaml")
    top = (FOLDER / "fr3.urdf.xacro").read_text(encoding="utf-8")
    hand = (FOLDER / "franka_hand.xacro").read_text(encoding="utf-8")

    robot = ElementTree.Element("robot", name="fr3")
    robot.append(ElementTree.Comment(HEADER))
    # franka_arm.xacro: connected_to defaults to "base", fixed to link0 at the origin.
    ElementTree.SubElement(robot, "link", name="base")
    base = ElementTree.SubElement(robot, "joint", name=f"{PREFIX}base_joint", type="fixed")
    ElementTree.SubElement(base, "parent", link="base")
    ElementTree.SubElement(base, "child", link=f"{PREFIX}link0")
    _origin(base, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    ElementTree.SubElement(robot, "link", name=f"{PREFIX}link0")
    for i, name in enumerate(ARM_JOINTS, start=1):
        ElementTree.SubElement(robot, "link", name=f"{PREFIX}link{i}")
        joint = ElementTree.SubElement(robot, "joint", name=f"{PREFIX}{name}", type="revolute")
        _origin(joint, *_kinematic(kinematics, name))
        ElementTree.SubElement(joint, "parent", link=f"{PREFIX}link{i - 1}")
        ElementTree.SubElement(joint, "child", link=f"{PREFIX}link{i}")
        ElementTree.SubElement(joint, "axis", xyz="0 0 1")
        limit = limits[name]["limit"]
        ElementTree.SubElement(joint, "limit", lower=_number(limit["lower"]), upper=_number(limit["upper"]),
                               effort=_number(limit["effort"]), velocity=_number(limit["velocity"]))
    ElementTree.SubElement(robot, "link", name=f"{PREFIX}link8")
    flange = ElementTree.SubElement(robot, "joint", name=f"{PREFIX}joint8", type="fixed")
    _origin(flange, *_kinematic(kinematics, "joint8"))
    ElementTree.SubElement(flange, "parent", link=f"{PREFIX}link7")
    ElementTree.SubElement(flange, "child", link=f"{PREFIX}link8")

    # The hand: fr3.urdf.xacro's xyz_ee and rpy_ee at link8, then franka_hand.xacro's TCP and fingers.
    ElementTree.SubElement(robot, "link", name=f"{PREFIX}hand")
    mount = ElementTree.SubElement(robot, "joint", name=f"{PREFIX}hand_joint", type="fixed")
    ElementTree.SubElement(mount, "parent", link=f"{PREFIX}link8")
    ElementTree.SubElement(mount, "child", link=f"{PREFIX}hand")
    _origin(mount, _vector(_xacro_default(top, "xyz_ee")), _vector(_xacro_default(top, "rpy_ee")))
    ElementTree.SubElement(robot, "link", name=f"{PREFIX}hand_tcp")
    tcp = ElementTree.SubElement(robot, "joint", name=f"{PREFIX}hand_tcp_joint", type="fixed")
    _origin(tcp, _vector(_xacro_default(hand, "tcp_xyz")), _vector(_xacro_default(hand, "tcp_rpy")))
    ElementTree.SubElement(tcp, "parent", link=f"{PREFIX}hand")
    ElementTree.SubElement(tcp, "child", link=f"{PREFIX}hand_tcp")
    for finger, side in (("finger_joint1", "leftfinger"), ("finger_joint2", "rightfinger")):
        source = _hand_joint(hand, finger)
        ElementTree.SubElement(robot, "link", name=f"{PREFIX}{side}")
        joint = ElementTree.SubElement(robot, "joint", name=f"{PREFIX}{finger}", type=str(source.get("type")))
        ElementTree.SubElement(joint, "parent", link=f"{PREFIX}hand")
        ElementTree.SubElement(joint, "child", link=f"{PREFIX}{side}")
        origin = source.find("origin")
        axis = source.find("axis")
        limit = source.find("limit")
        if origin is None or axis is None or limit is None:
            raise ValueError(f"franka_hand.xacro's {finger} lacks an origin, axis or limit")
        _origin(joint, _vector(str(origin.get("xyz"))), _vector(str(origin.get("rpy"))))
        ElementTree.SubElement(joint, "axis", xyz=" ".join(_number(v) for v in _vector(str(axis.get("xyz")))))
        ElementTree.SubElement(joint, "limit", **{key: _number(float(str(limit.get(key))))
                                                  for key in ("lower", "upper", "effort", "velocity")})
        if source.find("mimic") is not None:
            ElementTree.SubElement(joint, "mimic", joint=f"{PREFIX}finger_joint1")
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
    print(f"{DERIVED.name} is not what scripts/derive_fr3_urdf.py writes; run it.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
