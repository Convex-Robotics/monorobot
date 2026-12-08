"""Forward kinematics read straight from a URDF, with numpy only: for checking URDF files and for fake solvers.

Written apart from ``monorobot.hal.kinematics``, so a test can check a file without the code under test.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def rotation_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF's fixed-axis roll, pitch, yaw: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw),
                              math.sin(yaw))
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def rotation_about(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    xyz: np.ndarray
    rpy: tuple[float, float, float]
    axis: np.ndarray
    limits: tuple[float, float] | None


def _floats(text: str | None) -> tuple[float, ...]:
    return tuple(float(v) for v in (text or "0 0 0").split())


class UrdfChain:
    """Every joint of a URDF's ``<robot>`` (none from a ``<transmission>``), by the link it moves."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.by_child: dict[str, Joint] = {}
        for element in list(ElementTree.parse(path).getroot()):
            if element.tag != "joint":
                continue
            origin, axis, limit = element.find("origin"), element.find("axis"), element.find("limit")
            joint = Joint(
                name=str(element.get("name")), kind=str(element.get("type")),
                parent=str(element.find("parent").get("link")),   # type: ignore[union-attr]
                child=str(element.find("child").get("link")),     # type: ignore[union-attr]
                xyz=np.array(_floats(None if origin is None else origin.get("xyz"))),
                rpy=_floats(None if origin is None else origin.get("rpy")),  # type: ignore[arg-type]
                axis=np.array(_floats("0 0 1" if axis is None else axis.get("xyz"))),
                limits=None if limit is None or limit.get("lower") is None
                else (float(limit.attrib["lower"]), float(limit.attrib["upper"])),
            )
            self.by_child[joint.child] = joint
        self.joints = {joint.name: joint for joint in self.by_child.values()}

    def path_to(self, link: str) -> list[Joint]:
        """The joints from the root to ``link``, root first."""
        found: list[Joint] = []
        while link in self.by_child:
            joint = self.by_child[link]
            found.append(joint)
            link = joint.parent
        return found[::-1]

    def transform(self, link: str, angles: Mapping[str, float] | None = None) -> np.ndarray:
        """The 4x4 transform from the root link to ``link``, with each named joint at its angle (others at 0)."""
        angles = angles or {}
        out = np.eye(4)
        for joint in self.path_to(link):
            step = np.eye(4)
            step[:3, :3] = rotation_rpy(*joint.rpy)
            step[:3, 3] = joint.xyz
            out = out @ step
            if joint.kind in ("revolute", "continuous"):
                turn = np.eye(4)
                turn[:3, :3] = rotation_about(joint.axis, float(angles.get(joint.name, 0.0)))
                out = out @ turn
        return out

    def position(self, link: str, angles: Mapping[str, float] | None = None) -> np.ndarray:
        return self.transform(link, angles)[:3, 3]


__all__ = ["Joint", "UrdfChain", "rotation_about", "rotation_rpy"]
