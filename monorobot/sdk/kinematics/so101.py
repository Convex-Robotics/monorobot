"""The SO-101 follower's kinematics and a checked pose planner, for apps.

Degrees in, millimetres for targets, metres for frames, ``z = 0`` at the table (the underside of the
arm's base). ``SO101Kinematics`` reads the URDF the engine ships; ``SO101Planner`` solves a pose for
a target and refuses (``PlanError``) any pose or path it would not send:

- the tip within ``fk_tolerance_mm`` of its target, by these kinematics and by the engine's own
  (``monorobot.hal.kinematics.URDFChainKinematics``, ikpy on the same URDF);
- the gripper leaning at most ``max_tilt_deg[kind]`` from pointing straight down;
- every joint inside ``ENVELOPE_DEG`` (10 degrees inside the URDF limits, the pan at most 60 each way);
- each ``CHECK_FRAMES`` point (the elbow, the wrist, the base of the gripper and the gripper's tip)
  ``floor_mm`` above the table, at the pose and along the straight joint-space line to the next one.

Heights are the URDF's, so they hold only as far as the arm's calibration is right; only these four
points are checked, not the links' whole bodies nor an item in the gripper.
"""

from __future__ import annotations

import importlib.util
import math
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from monorobot.sdk.motion import Segment

JOINTS: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")

# Every target stays 10 degrees inside the follower's URDF limits, and the base turns at most 60
# degrees either way.
ENVELOPE_DEG: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-60.0, 60.0),
    "shoulder_lift": (-90.0, 90.0),
    "elbow_flex": (-86.8, 86.8),
    "wrist_flex": (-85.0, 85.0),
    "wrist_roll": (-147.0, 152.0),
}

# The points kept above the table: the origins of these URDF frames, the same ones the follower's own
# fold to rest checks.
CHECK_FRAMES: tuple[str, ...] = ("lower_arm_link", "wrist_link", "gripper_link", "gripper_frame_link")
POINT_NAMES: dict[str, str] = {"lower_arm_link": "elbow", "wrist_link": "wrist", "gripper_link": "base of the gripper",
                               "gripper_frame_link": "gripper's tip"}
TIP_FRAME = "gripper_frame_link"

# How far the gripper may lean from pointing straight down, per kind of pose. "pose" has no tilt check.
MAX_TILT_DEG: dict[str, float] = {"grasp": 10.0, "descent": 15.0, "dip": 15.0, "hover": 20.0, "drop": 25.0,
                                  "push": 25.0}
FLOOR_MM = 15.0             # none of the CHECK_FRAMES points ever comes closer to the table than this
FK_TOLERANCE_MM = 5.0       # a solved pose must put the tip this close to its target
START_SLACK_MM = 3.0        # leaving a low start pose, a part may dip this much below where it starts
TILT_WEIGHT = 20.0          # IK: 1 mm off the target costs as much as about 3 degrees of lean
PATH_STEP_DEG = 1.0         # paths are checked at least every degree


class PlanError(ValueError):
    """A pose or a path the planner won't use; its text is one line a person can read."""


def urdf_path() -> Path:
    """The SO-101 URDF the engine ships, found without importing the follower's driver code."""
    spec = importlib.util.find_spec("monorobot.hal.adapters.hf_so101")
    if spec is None or not spec.submodule_search_locations:
        raise PlanError("this monorobot has no SO-101 adapter, so the arm's shape is unknown")
    path = Path(next(iter(spec.submodule_search_locations))) / "urdf" / "so101_new_calib.urdf"
    if not path.is_file():
        raise PlanError(f"the SO-101 URDF is missing from this monorobot ({path.name})")
    return path


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _axis_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def _vector(element: ET.Element | None, name: str, default: str) -> np.ndarray:
    text = element.get(name, default) if element is not None else default
    return np.array([float(v) for v in text.split()])


def _inside_envelope(joints_deg: Sequence[float], eps: float = 1e-6) -> bool:
    return len(joints_deg) == len(JOINTS) and all(
        ENVELOPE_DEG[n][0] - eps <= float(v) <= ENVELOPE_DEG[n][1] + eps for n, v in zip(JOINTS, joints_deg))


class SO101Kinematics:
    """Forward kinematics of every link on the chain from the base to the gripper's tip, read from the URDF.

    Degrees in, metres out, the base frame's z = 0 at the underside of the base (the table).
    """

    def __init__(self, urdf: Path | None = None) -> None:
        self.urdf = Path(urdf) if urdf is not None else urdf_path()
        root = ET.parse(self.urdf).getroot()
        by_child: dict[str, dict[str, Any]] = {}
        for joint in root.iter("joint"):
            parent, child = joint.find("parent"), joint.find("child")
            if parent is None or child is None:
                continue
            origin, axis = joint.find("origin"), joint.find("axis")
            by_child[child.get("link", "")] = {
                "name": joint.get("name", ""),
                "type": joint.get("type", ""),
                "parent": parent.get("link", ""),
                "xyz": _vector(origin, "xyz", "0 0 0"),
                "rpy": _vector(origin, "rpy", "0 0 0"),
                "axis": _vector(axis, "xyz", "0 0 1"),
            }
        chain: list[str] = []
        link = TIP_FRAME
        while link in by_child and len(chain) <= len(by_child):
            chain.append(link)
            link = by_child[link]["parent"]
        self._chain = chain[::-1]
        self._joints = by_child
        moving = [by_child[c]["name"] for c in self._chain if by_child[c]["type"] != "fixed"]
        if moving != list(JOINTS):
            raise PlanError(f"the URDF's chain moves {moving}, not {list(JOINTS)}")
        missing = [f for f in CHECK_FRAMES if f not in self._chain]
        if missing:
            raise PlanError(f"the URDF has no link {missing[0]}")
        self._fixed = {}
        for c in self._chain:
            j = by_child[c]
            m = np.eye(4)
            m[:3, :3] = _rpy_matrix(*j["rpy"])
            m[:3, 3] = j["xyz"]
            self._fixed[c] = m
        pan = by_child[self._chain[0]]
        self.pan_axis_xy: tuple[float, float] = (float(pan["xyz"][0]), float(pan["xyz"][1]))   # metres

    def frames(self, joints_deg: Sequence[float]) -> dict[str, np.ndarray]:
        """Each link's 4x4 transform from the base, in metres, for the five joints in degrees."""
        angles = dict(zip(JOINTS, (math.radians(float(v)) for v in joints_deg)))
        t = np.eye(4)
        out: dict[str, np.ndarray] = {}
        for c in self._chain:
            j = self._joints[c]
            t = t @ self._fixed[c]
            if j["type"] != "fixed":
                r = np.eye(4)
                r[:3, :3] = _axis_matrix(j["axis"], angles[j["name"]])
                t = t @ r
            out[c] = t
        return out

    def tip(self, joints_deg: Sequence[float]) -> np.ndarray:
        """The gripper's tip frame (4x4, metres)."""
        return self.frames(joints_deg)[TIP_FRAME]

    def heights_mm(self, joints_deg: Sequence[float]) -> np.ndarray:
        """The height above the table of each ``CHECK_FRAMES`` point, in that order, in millimetres."""
        frames = self.frames(joints_deg)
        return np.array([frames[f][2, 3] * 1000.0 for f in CHECK_FRAMES])


def _engine_fk(urdf: Path) -> Callable[[Sequence[float]], np.ndarray]:
    """The engine's own FK of the tip (ikpy on the same URDF), to check each solved pose independently."""
    from monorobot.hal.kinematics import URDFChainKinematics

    kin = URDFChainKinematics(urdf, list(JOINTS), target_frame=TIP_FRAME)
    return lambda joints_deg: np.asarray(kin.fk([math.radians(float(v)) for v in joints_deg]), dtype=float)


class SO101Planner:
    """Solves and checks poses and paths: see the module's text for every rule.

    ``kind`` names what a pose is for and sets how far the gripper may lean: ``grasp`` 10 degrees,
    ``descent`` and ``dip`` 15, ``hover`` 20, ``drop`` and ``push`` 25, ``pose`` no tilt check.
    ``max_tilt_deg`` changes or adds kinds.
    """

    def __init__(self, kinematics: SO101Kinematics | None = None, *, floor_mm: float = FLOOR_MM,
                 fk_tolerance_mm: float = FK_TOLERANCE_MM, max_tilt_deg: Mapping[str, float] | None = None) -> None:
        self.kin = kinematics or SO101Kinematics()
        self.floor_mm = float(floor_mm)
        self.fk_tolerance_mm = float(fk_tolerance_mm)
        self.max_tilt_deg: dict[str, float] = {**MAX_TILT_DEG, **{k: float(v) for k, v in (max_tilt_deg or {}).items()}}
        self._engine_fk = _engine_fk(self.kin.urdf)

    def _tilt_limit(self, kind: str) -> float | None:
        if kind == "pose":
            return None
        if kind not in self.max_tilt_deg:
            kinds = ", ".join([*self.max_tilt_deg, "pose"])
            raise ValueError(f"{kind!r} is not a kind of pose (one of {kinds})")
        return self.max_tilt_deg[kind]

    # ---- poses

    def tilt_deg(self, joints_deg: Sequence[float]) -> float:
        """How far the gripper leans from pointing straight down, in degrees."""
        z = self.kin.tip(joints_deg)[:3, 2]
        return math.degrees(math.acos(max(-1.0, min(1.0, -float(z[2])))))

    def solve(self, xyz_mm: Sequence[float], *, kind: str, pan_hint_deg: float,
              roll_deg: float = 0.0) -> tuple[float, ...]:
        """Joints (degrees) that put the tip at ``xyz_mm`` pointing down as far as the arm allows, checked.

        ``pan_hint_deg`` is where the IK starts the base's turn. Raises ``PlanError``.
        """
        from scipy.optimize import least_squares

        self._tilt_limit(kind)
        target = np.asarray(xyz_mm, dtype=float) / 1000.0
        down = np.array([0.0, 0.0, -1.0])
        lo = [ENVELOPE_DEG[n][0] for n in JOINTS[:4]]
        hi = [ENVELOPE_DEG[n][1] for n in JOINTS[:4]]

        def residual(x: np.ndarray) -> np.ndarray:
            t = self.kin.tip([*x, roll_deg])
            return np.concatenate([(t[:3, 3] - target) * 1000.0, (t[:3, 2] - down) * TILT_WEIGHT])

        best = None
        guesses = ((pan_hint_deg, 0.0, 30.0, 60.0), (pan_hint_deg, 20.0, 0.0, 70.0), (pan_hint_deg, -20.0, 40.0, 85.0))
        for guess in guesses:
            start = np.clip(np.array(guess), lo, hi)
            result = least_squares(residual, start, bounds=(lo, hi), xtol=1e-10, ftol=1e-10)
            if best is None or result.cost < best.cost:
                best = result
        assert best is not None
        joints = tuple(round(float(v), 4) for v in best.x) + (float(roll_deg),)
        self.check_pose(joints, xyz_mm, kind=kind)
        return joints

    def reachable(self, xyz_mm: Sequence[float], *, kind: str = "hover") -> bool:
        """Whether ``solve`` finds a checked pose for ``xyz_mm``, with the pan started toward the target."""
        try:
            self.solve(xyz_mm, kind=kind, pan_hint_deg=self._pan_toward_deg(xyz_mm))
        except PlanError:
            return False
        return True

    def _pan_toward_deg(self, xyz_mm: Sequence[float]) -> float:
        ax, ay = (v * 1000.0 for v in self.kin.pan_axis_xy)
        # A positive pan turns the arm to its right (toward -y).
        pan = -math.degrees(math.atan2(float(xyz_mm[1]) - ay, float(xyz_mm[0]) - ax))
        lo, hi = ENVELOPE_DEG[JOINTS[0]]
        return min(max(pan, lo), hi)

    def check_pose(self, joints_deg: Sequence[float], xyz_mm: Sequence[float] | None = None, *,
                   kind: str = "pose") -> None:
        """Refuses (``PlanError``) a pose outside the envelope or too low, and, given ``xyz_mm``, one off its
        target or leaning too far for its ``kind``."""
        if not _inside_envelope(joints_deg):
            raise PlanError(f"{kind}: {[round(float(v), 1) for v in joints_deg]} is outside the envelope")
        if xyz_mm is not None:
            limit = self._tilt_limit(kind)
            target = np.asarray(xyz_mm, dtype=float)
            ours = float(np.linalg.norm(self.kin.tip(joints_deg)[:3, 3] * 1000.0 - target))
            if ours > self.fk_tolerance_mm:
                raise PlanError(f"{kind}: the arm can't reach it (the tip ends {ours:.1f} mm away)")
            theirs = float(np.linalg.norm(self._engine_fk(joints_deg)[:3, 3] * 1000.0 - target))
            if theirs > self.fk_tolerance_mm:
                raise PlanError(f"{kind}: the engine's kinematics put the tip {theirs:.1f} mm away")
            tilt = self.tilt_deg(joints_deg)
            if limit is not None and tilt > limit:
                raise PlanError(f"{kind}: the gripper would lean {tilt:.0f} degrees (at most {limit:.0f})")
        heights = self.kin.heights_mm(joints_deg)
        if float(heights.min()) < self.floor_mm - 1e-6:
            point = POINT_NAMES[CHECK_FRAMES[int(np.argmin(heights))]]
            raise PlanError(f"{kind}: the {point} would be {heights.min():.0f} mm above the table "
                            f"(at least {self.floor_mm:.0f})")

    # ---- paths

    def lowest_on_path(self, a_deg: Sequence[float], b_deg: Sequence[float]) -> np.ndarray:
        """The lowest height (mm) of each checked point on the straight joint-space line from ``a_deg`` to ``b_deg``."""
        a_ = np.asarray(a_deg, dtype=float)
        b_ = np.asarray(b_deg, dtype=float)
        n = max(2, int(math.ceil(float(np.max(np.abs(b_ - a_))) / PATH_STEP_DEG)) + 1)
        low = np.full(len(CHECK_FRAMES), np.inf)
        for t in np.linspace(0.0, 1.0, n):
            low = np.minimum(low, self.kin.heights_mm(a_ + (b_ - a_) * t))
        return low

    def check_path(self, a_deg: Sequence[float], b_deg: Sequence[float], label: str) -> None:
        """Refuses a straight joint-space line, sampled every degree, that takes a checked point under the floor."""
        low = self.lowest_on_path(a_deg, b_deg)
        if float(low.min()) < self.floor_mm - 1e-6:
            point = POINT_NAMES[CHECK_FRAMES[int(np.argmin(low))]]
            raise PlanError(f"{label}: the {point} would pass {low.min():.0f} mm above the table")

    def check_start(self, start_deg: Sequence[float], goal_deg: Sequence[float]) -> None:
        """The glide from the arm's start pose to ``goal_deg``: each ``CHECK_FRAMES`` point stays above the
        floor, or, when it starts lower, no lower than it starts (less ``START_SLACK_MM``)."""
        floor = np.minimum(self.kin.heights_mm(start_deg), self.floor_mm) - START_SLACK_MM
        low = self.lowest_on_path(start_deg, goal_deg)
        if np.any(low < floor - 1e-6):
            point = POINT_NAMES[CHECK_FRAMES[int(np.argmin(low - floor))]]
            raise PlanError(f"from where the arm is now, the way there would take the {point} into the table")

    def check_motion(self, start_deg: Sequence[float], segments: Iterable[Segment], label: str) -> None:
        """Every segment's goal passes ``check_pose`` and every line between goals passes ``check_path``."""
        here = tuple(start_deg)
        for seg in segments:
            self.check_pose(seg.goal_deg, kind=seg.label)
            self.check_path(here, seg.goal_deg, f"{label}, {seg.label}")
            here = seg.goal_deg
