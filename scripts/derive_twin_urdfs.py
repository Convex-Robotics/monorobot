"""Write the URDFs of the xArm 6, xArm 7, Lite 6 and UR5e twins from the makers' files, or check they are up to date.

    python scripts/derive_twin_urdfs.py           # writes the four URDFs next to the makers' files
    python scripts/derive_twin_urdfs.py --check   # exit 0 when every file is what this writes, else 1

The makers build their URDFs with xacro. This script writes what their files give with their defaults, without
xacro, and leaves out every mesh, collision shape, inertia and dynamics entry: what is left is the links, the joints,
their origins, axes and limits, and the tip frame. Each number is read from the vendored files; the shape of each
chain is the makers' xacro's, written out here.

- UFACTORY (``monorobot/hal/adapters/ufactory_xarm/description/``, xArm-Developer/xarm_ros2): each joint's origin is
  ``config/kinematics/default/<model>_default_kinematics.yaml`` (``common.link.xacro``'s ``common_joint_origin``
  writes x, y, z as the origin's xyz and roll, pitch, yaw as its rpy), every axis is z, and each limit is the
  default of the ``<model>.urdf.xacro`` macro, with its velocity of 3.14. ``xarm_device_macro.xacro`` puts
  ``link_eef`` on the last link with a fixed joint at no offset: the flange, where the SDK's pose is with no tool
  offset set.
- Universal Robots (``monorobot/hal/adapters/universal_robots/description/``,
  UniversalRobots/Universal_Robots_ROS2_Description): ``urdf/ur_macro.xacro``'s chain from ``base``, the
  controller's own base frame, to ``tool0``. In that file ``base`` and ``base_link_inertia`` are both ``base_link``
  turned by pi about z, so they are one frame, and the shoulder joint hangs from it. The origins are
  ``config/ur5e/default_kinematics.yaml``; the limits are ``config/ur5e/joint_limits.yaml``, which the driver
  vendors in ``joint_limits/``. ``flange`` is ``wrist_3_link`` turned by rpy (0, -pi/2, -pi/2) and ``tool0`` is
  ``flange`` turned by rpy (pi/2, 0, pi/2), as that file writes them.

Standard library and PyYAML only.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import math
import operator
import re
import sys
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

ADAPTERS = Path(__file__).resolve().parents[1] / "monorobot" / "hal" / "adapters"
XARM = ADAPTERS / "ufactory_xarm" / "description"
UR = ADAPTERS / "universal_robots" / "description"
UR_LIMITS = ADAPTERS / "universal_robots" / "joint_limits" / "ur5e" / "joint_limits.yaml"
XARM_COMMIT = "ac736c92b02de7ca7e0be6f737d77d46707464d8"
UR_COMMIT = "0eb1a861f7772fceb38510d90fa2f98ec668070c"
XARM_VELOCITY = 3.14            # every joint's velocity in the xacro files
UR_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
UR_ORIGINS = ("shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3")
UR_LINKS = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link")


def _header(script_note: str) -> str:
    return (f" Written by scripts/derive_twin_urdfs.py from {script_note}, with their defaults. Do not edit: run the "
            "script. No meshes, no collision shapes, no inertia, no dynamics. See SOURCE.txt. ")


def _number(value: float) -> str:
    if value == 0:
        return "0"
    return repr(float(value)).removesuffix(".0")


_OPERATORS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _evaluate(text: str) -> float:
    """A xacro ``${...}`` expression of numbers, ``pi``, + - * / and brackets, or a plain number."""
    expression = text[2:-1] if text.startswith("${") and text.endswith("}") else text

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id == "pi":
            return math.pi
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](walk(node.operand))
        raise ValueError(f"{text!r} is not an expression this script reads")

    return walk(ast.parse(expression, mode="eval"))


def xacro_limits(text: str, joint: str) -> tuple[float, float]:
    """The default lower and upper limit of ``joint`` in a ``<model>.urdf.xacro`` macro's parameters."""
    found = []
    for side in ("lower", "upper"):
        match = re.search(rf"\b{joint}_{side}_limit:=(\$\{{[^}}]*\}}|[-0-9.]+)", text)
        if match is None:
            raise ValueError(f"no default {side} limit for {joint}")
        found.append(_evaluate(match.group(1)))
    return found[0], found[1]


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class _DegreesLoader(yaml.SafeLoader):
    """The Universal Robots files write angles as ``!degrees 180.0``."""


_DegreesLoader.add_constructor("!degrees", lambda loader, node: math.radians(float(loader.construct_scalar(node))))


def _origin(parent: ElementTree.Element, xyz: tuple[float, ...], rpy: tuple[float, ...]) -> None:
    ElementTree.SubElement(parent, "origin", xyz=" ".join(_number(v) for v in xyz),
                           rpy=" ".join(_number(v) for v in rpy))


def _kinematic(entry: dict) -> tuple[tuple[float, ...], tuple[float, ...]]:
    return ((float(entry["x"]), float(entry["y"]), float(entry["z"])),
            (float(entry["roll"]), float(entry["pitch"]), float(entry["yaw"])))


def _joint(robot: ElementTree.Element, name: str, kind: str, parent: str, child: str,
           xyz: tuple[float, ...], rpy: tuple[float, ...]) -> ElementTree.Element:
    joint = ElementTree.SubElement(robot, "joint", name=name, type=kind)
    _origin(joint, xyz, rpy)
    ElementTree.SubElement(joint, "parent", link=parent)
    ElementTree.SubElement(joint, "child", link=child)
    if kind == "revolute":
        ElementTree.SubElement(joint, "axis", xyz="0 0 1")
    return joint


def _text(robot: ElementTree.Element) -> str:
    ElementTree.indent(robot, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ElementTree.tostring(robot, encoding="unicode") + "\n"


@dataclass(frozen=True)
class XArmSource:
    model: str          # the makers' file prefix: xarm6, xarm7, lite6
    dof: int


XARM_MODELS = (XArmSource("xarm6", 6), XArmSource("xarm7", 7), XArmSource("lite6", 6))


def derive_xarm(source: XArmSource) -> str:
    kinematics = _yaml(XARM / f"{source.model}_default_kinematics.yaml")["kinematics"]
    xacro = (XARM / f"{source.model}.urdf.xacro").read_text(encoding="utf-8")
    robot = ElementTree.Element("robot", name=source.model)
    robot.append(ElementTree.Comment(_header(
        f"xArm-Developer/xarm_ros2 at {XARM_COMMIT} (BSD 3-Clause, see LICENSE): "
        f"{source.model}_default_kinematics.yaml and {source.model}.urdf.xacro")))
    ElementTree.SubElement(robot, "link", name="link_base")
    for i in range(1, source.dof + 1):
        name = f"joint{i}"
        ElementTree.SubElement(robot, "link", name=f"link{i}")
        parent = "link_base" if i == 1 else f"link{i - 1}"
        joint = _joint(robot, name, "revolute", parent, f"link{i}", *_kinematic(kinematics[name]))
        lower, upper = xacro_limits(xacro, name)
        ElementTree.SubElement(joint, "limit", lower=_number(lower), upper=_number(upper),
                               velocity=_number(XARM_VELOCITY))
    ElementTree.SubElement(robot, "link", name="link_eef")
    _joint(robot, "joint_eef", "fixed", f"link{source.dof}", "link_eef", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return _text(robot)


def derive_ur5e() -> str:
    kinematics = _yaml(UR / "ur5e" / "default_kinematics.yaml")["kinematics"]
    limits = yaml.load(UR_LIMITS.read_text(encoding="utf-8"), Loader=_DegreesLoader)["joint_limits"]  # noqa: S506
    robot = ElementTree.Element("robot", name="ur5e")
    robot.append(ElementTree.Comment(_header(
        f"UniversalRobots/Universal_Robots_ROS2_Description at {UR_COMMIT} (BSD 3-Clause, see LICENSE): "
        "config/ur5e/default_kinematics.yaml, config/ur5e/joint_limits.yaml and urdf/ur_macro.xacro")))
    ElementTree.SubElement(robot, "link", name="base")
    parent = "base"
    for joint_name, origin, link in zip(UR_JOINTS, UR_ORIGINS, UR_LINKS, strict=True):
        ElementTree.SubElement(robot, "link", name=link)
        joint = _joint(robot, f"{joint_name}_joint", "revolute", parent, link, *_kinematic(kinematics[origin]))
        limit = limits[f"{joint_name}_joint"]
        ElementTree.SubElement(joint, "limit", lower=_number(limit["min_position"]),
                               upper=_number(limit["max_position"]), effort=_number(limit["max_effort"]),
                               velocity=_number(limit["max_velocity"]))
        parent = link
    ElementTree.SubElement(robot, "link", name="flange")
    _joint(robot, "wrist_3-flange", "fixed", "wrist_3_link", "flange", (0.0, 0.0, 0.0),
           (0.0, -math.pi / 2.0, -math.pi / 2.0))
    ElementTree.SubElement(robot, "link", name="tool0")
    _joint(robot, "flange-tool0", "fixed", "flange", "tool0", (0.0, 0.0, 0.0), (math.pi / 2.0, 0.0, math.pi / 2.0))
    return _text(robot)


def derived() -> dict[Path, str]:
    """Each URDF this script writes, and its text."""
    out = {XARM / f"{source.model}.urdf": derive_xarm(source) for source in XARM_MODELS}
    out[UR / "ur5e.urdf"] = derive_ur5e()
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    args = parser.parse_args(argv)
    stale = []
    for path, text in derived().items():
        if not args.check:
            path.write_text(text, encoding="utf-8")
            print(f"wrote {path}")
            continue
        have = path.read_text(encoding="utf-8") if path.is_file() else ""
        if have != text:
            sys.stdout.writelines(difflib.unified_diff(have.splitlines(True), text.splitlines(True), str(path),
                                                       "derived"))
            stale.append(path.name)
    if stale:
        print(f"{', '.join(stale)} not what scripts/derive_twin_urdfs.py writes; run it.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
