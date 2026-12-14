"""FK/IK for arm adapters, in radians, on lerobot's placo-based ``RobotKinematics`` (an optional extra) or on ikpy.

placo takes degrees, and its ``inverse_kinematics`` is a single Jacobian step.
"""

from __future__ import annotations

import importlib.util
import io
import sys
import threading
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


class KinematicsExtraNotInstalled(ImportError):
    """Raised when lerobot's kinematics extras aren't installed."""

def _require_kinematics() -> None:
    """``find_spec`` raises when a dotted path crosses a non-package, so any error counts as missing."""
    import importlib.util

    def _spec(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except (ImportError, ValueError, AttributeError):
            return False

    from monorobot.install_hints import install_hint

    if not _spec("placo"):
        raise KinematicsExtraNotInstalled(
            "SO-101 kinematics (FK/IK) requires `lerobot[kinematics]`. "
            + install_hint("hf_so101_ik")
        )
    if not _spec("lerobot.model.kinematics"):
        raise KinematicsExtraNotInstalled(
            "lerobot is installed but `lerobot.model.kinematics` is not importable. "
            + install_hint("hf_so101_ik", lead="Upgrade with:")
        )

def pose_from_xyz_quat(position: Sequence[float], quat_xyzw: Sequence[float] | None) -> np.ndarray:
    """Build a 4x4 homogeneous transform from (xyz metres, quat_xyzw); ``None`` = identity rotation."""
    from scipy.spatial.transform import Rotation

    T = np.eye(4, dtype=float)
    T[:3, 3] = np.asarray(position, dtype=float)
    if quat_xyzw is not None:
        T[:3, :3] = Rotation.from_quat(np.asarray(quat_xyzw, dtype=float)).as_matrix()
    return T

def xyz_quat_from_pose(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a 4x4 homogeneous transform into (position_xyz, quat_xyzw)."""
    from scipy.spatial.transform import Rotation

    position = np.asarray(pose[:3, 3], dtype=float).copy()
    quat_xyzw = Rotation.from_matrix(pose[:3, :3]).as_quat()  # scipy returns xyzw
    return position, np.asarray(quat_xyzw, dtype=float)

class RobotKinematicsWrapper:
    """Radians-in, radians-out FK/IK on top of lerobot's placo-based solver.

    Placo resolves mesh paths relative to the URDF's directory, so the URDF must sit next to its ``assets/`` folder.
    ``joint_names`` are in joint-vector order and usually exclude the gripper, which the HAL drives separately.
    """

    def __init__(
        self,
        urdf_path: Path | str,
        joint_names: list[str],
        *,
        target_frame: str = "gripper_frame_link",
    ) -> None:
        _require_kinematics()
        from lerobot.model.kinematics import RobotKinematics

        urdf_abs = str(Path(urdf_path).resolve())
        if not Path(urdf_abs).is_file():
            raise FileNotFoundError(f"URDF not found: {urdf_abs}")

        self._kin = RobotKinematics(
            urdf_abs,
            target_frame_name=target_frame,
            joint_names=list(joint_names),
        )
        self.joint_names = list(joint_names)
        self.target_frame = target_frame
        self.urdf_path = urdf_abs

    def fk(self, joints_rad: Sequence[float]) -> np.ndarray:
        """The 4x4 world to end-effector transform for joints in radians, ordered as ``joint_names``."""
        q = np.asarray(joints_rad, dtype=float)
        if q.shape != (len(self.joint_names),):
            raise ValueError(
                f"fk() expects {len(self.joint_names)} joints, got shape {q.shape}"
            )
        q_deg = np.rad2deg(q)
        T = np.asarray(self._kin.forward_kinematics(q_deg), dtype=float)
        return T

    def frame_heights(self, joints_rad: Sequence[float], frames: Sequence[str]) -> np.ndarray:
        """Height (z, metres, in the base frame) of each URDF frame in ``frames`` for these joints."""
        self.fk(joints_rad)  # poses the model, so every frame is up to date
        robot = self._kin.robot
        return np.array([float(robot.get_T_world_frame(name)[2, 3]) for name in frames])

    def ik_step(
        self,
        target_pose: np.ndarray,
        q_init_rad: Sequence[float],
        *,
        orientation_weight: float = 0.01,
    ) -> np.ndarray:
        """One Jacobian IK step toward ``target_pose`` from ``q_init_rad``; one step per control tick."""
        target_pose = np.asarray(target_pose, dtype=float)
        if target_pose.shape != (4, 4):
            raise ValueError(f"target_pose must be a 4x4 matrix, got shape {target_pose.shape}")
        q0 = np.asarray(q_init_rad, dtype=float)
        if q0.shape != (len(self.joint_names),):
            raise ValueError(
                f"q_init_rad must have {len(self.joint_names)} elements, got shape {q0.shape}"
            )
        q_next_deg = self._kin.inverse_kinematics(
            np.rad2deg(q0),
            target_pose,
            orientation_weight=orientation_weight,
            # lerobot 0.7 runs 8 placo steps a call by default; one keeps a step a tick and ik_converge's stall check.
            max_iters=1,
        )
        return np.deg2rad(np.asarray(q_next_deg, dtype=float))

    def ik_converge(
        self,
        target_pose: np.ndarray,
        q_init_rad: Sequence[float],
        *,
        orientation_weight: float = 0.01,
        max_iters: int = 200,
        pos_tol_m: float = 1e-4,
        joint_stall_tol_rad: float = 1e-6,
        singularity_perturbation_rad: float = 0.01,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """Repeat ``ik_step`` until the position error is below ``pos_tol_m``.

        Placo stalls at singular configurations (the SO-101's all-zeros home). When a step moves no joint by more
        than ``joint_stall_tol_rad``, the joints get a random perturbation of ``singularity_perturbation_rad``.
        ``orientation_weight`` 0.0 is position-only, which suits 5-DoF arms. Returns ``(joints_rad, iterations_used,
        final_pos_error_m)``; ``iterations_used < max_iters`` means the tolerance was met.
        """
        if rng is None:
            rng = np.random.default_rng(0)

        q = np.asarray(q_init_rad, dtype=float).copy()
        pos_err = float(np.linalg.norm(self.fk(q)[:3, 3] - target_pose[:3, 3]))
        if pos_err < pos_tol_m:
            return q, 0, pos_err

        for i in range(1, max_iters + 1):
            q_next = self.ik_step(
                target_pose, q, orientation_weight=orientation_weight
            )
            pos_err = float(np.linalg.norm(self.fk(q_next)[:3, 3] - target_pose[:3, 3]))
            if pos_err < pos_tol_m:
                return q_next, i, pos_err
            if np.max(np.abs(q_next - q)) < joint_stall_tol_rad:
                q = q_next + rng.uniform(
                    -singularity_perturbation_rad,
                    singularity_perturbation_rad,
                    size=q_next.shape,
                )
                continue
            q = q_next

        return q, max_iters, pos_err

    def plan_cartesian_path(
        self,
        pose_start: np.ndarray,
        pose_end: np.ndarray,
        num_waypoints: int,
    ) -> list[np.ndarray]:
        """``num_waypoints`` 4x4 poses (both ends included) on a straight line; see ``cartesian_path``."""
        return cartesian_path(pose_start, pose_end, num_waypoints)


def cartesian_path(pose_start: np.ndarray, pose_end: np.ndarray, num_waypoints: int) -> list[np.ndarray]:
    """``num_waypoints`` 4x4 poses (both ends included) on a straight line; orientation is slerped."""
    from scipy.spatial.transform import Rotation, Slerp

    if num_waypoints < 2:
        raise ValueError(f"num_waypoints must be >= 2, got {num_waypoints}")

    p_start = np.asarray(pose_start[:3, 3], dtype=float)
    p_end = np.asarray(pose_end[:3, 3], dtype=float)
    R_start = Rotation.from_matrix(pose_start[:3, :3])
    R_end = Rotation.from_matrix(pose_end[:3, :3])
    slerp = Slerp([0.0, 1.0], Rotation.concatenate([R_start, R_end]))

    alphas = np.linspace(0.0, 1.0, num_waypoints)
    path: list[np.ndarray] = []
    for alpha in alphas:
        T = np.eye(4, dtype=float)
        T[:3, :3] = slerp(alpha).as_matrix()
        T[:3, 3] = p_start + alpha * (p_end - p_start)
        path.append(T)
    return path


def _urdf_chain(urdf_path: Path, target_frame: str) -> tuple[list[str], list[str]]:
    """``(elements, joint_types)`` of the chain from the root link to ``target_frame``, as ikpy's ``base_elements``."""
    root = ET.parse(urdf_path).getroot()
    if target_frame not in {link.get("name") for link in root.iter("link")}:
        raise ValueError(f"{urdf_path.name} has no link {target_frame!r}")
    by_child: dict[str, tuple[str, str, str]] = {}
    for joint in root.iter("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        if parent is None or child is None:
            continue   # a <joint> inside <transmission>
        by_child[child.get("link", "")] = (joint.get("name", ""), joint.get("type", ""), parent.get("link", ""))
    elements: list[str] = []
    kinds: list[str] = []
    link = target_frame
    while link in by_child and len(kinds) <= len(by_child):   # the bound stops a cycle
        name, kind, parent_link = by_child[link]
        if elements:
            elements.append(link)
        elements.append(name)
        kinds.append(kind)
        link = parent_link
    elements.append(link)
    return elements[::-1], kinds[::-1]


_XACRO = "{http://www.ros.org/wiki/xacro}"


def _chain_only(urdf_path: Path, elements: Sequence[str]) -> io.BytesIO:
    root = ET.parse(urdf_path).getroot()
    keep = set(elements)
    for child in list(root):
        # A leftover top-level xacro element (the myCobot descriptions keep an unused <xacro:property>): ikpy 4.5 and
        # later refuse any xacro element. An expression left to expand (${...}) is still refused by ikpy.
        if child.tag.startswith(_XACRO) or (child.tag in ("link", "joint") and child.get("name") not in keep):
            root.remove(child)
    return io.BytesIO(ET.tostring(root))


_ikpy_lock = threading.Lock()


def ikpy_chain_class() -> Any:
    """``ikpy.chain.Chain``, with ikpy's package file left unrun.

    ikpy 4.1's ``ikpy/__init__.py`` starts a thread that fetches an analytics picture from ``static.scarf.sh`` on
    import. The package is registered from its spec without running that file; its modules use nothing it defines.
    """
    with _ikpy_lock:
        if "ikpy" not in sys.modules:
            spec = importlib.util.find_spec("ikpy")
            if spec is not None and spec.submodule_search_locations is not None:
                package = importlib.util.module_from_spec(spec)
                sys.modules["ikpy"] = package
                try:
                    from ikpy._version import __version__

                    package.__version__ = __version__
                except ImportError:
                    pass
        from ikpy.chain import Chain
    return Chain


class URDFChainKinematics:
    """FK/IK on one URDF chain with ikpy, radians in and out, with no placo or lerobot.

    ikpy's optimiser runs to convergence and keeps every joint within the URDF's limits, or within
    ``joint_limits_rad`` (one ``(lo, hi)`` pair per joint) when given. ``joint_names`` are the chain's movable joints,
    root first, checked against the URDF.
    """

    def __init__(
        self,
        urdf_path: Path | str,
        joint_names: Sequence[str],
        *,
        target_frame: str = "gripper_frame_link",
        joint_limits_rad: Sequence[tuple[float, float]] | None = None,
    ) -> None:
        Chain = ikpy_chain_class()  # noqa: N806 - the class, named as ikpy names it

        urdf = Path(urdf_path).resolve()
        if not urdf.is_file():
            raise FileNotFoundError(f"URDF not found: {urdf}")
        elements, kinds = _urdf_chain(urdf, target_frame)
        joints = elements[1::2]
        movable = [name for name, kind in zip(joints, kinds, strict=True) if kind != "fixed"]
        if movable != list(joint_names):
            raise ValueError(f"the chain to {target_frame!r} moves {movable}, not {list(joint_names)}")
        # ikpy's links: the root, then one per joint. Only the movable joints are solved for.
        mask = [False] + [kind != "fixed" for kind in kinds]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # ikpy warns about URDF tags it doesn't use
            # Only the chain's own links and joints: ikpy follows a link's first child past the last element, so a
            # tip frame with children (a gripper's fingers on the flange) would otherwise not end the chain.
            self._chain: Any = Chain.from_urdf_file(_chain_only(urdf, elements), base_elements=elements,
                                                    active_links_mask=mask)
        self._active = np.array(mask, dtype=bool)
        # ikpy's link i (i >= 1) ends at the child link of the chain's joint i; link 0 is the root link. The chain's
        # elements end with its last joint, whose child is the target frame.
        self._link_index = {link: index for index, link in enumerate([*elements[0::2], target_frame][:len(kinds) + 1])}
        if joint_limits_rad is not None:
            bounds = [(float(lo), float(hi)) for lo, hi in joint_limits_rad]
            if len(bounds) != len(movable) or not all(np.isfinite(b).all() and b[0] < b[1] for b in bounds):
                raise ValueError(f"joint_limits_rad must be {len(movable)} finite (lo, hi) pairs, lo below hi, "
                                 f"got {list(joint_limits_rad)!r}")
            links = [link for link, active in zip(self._chain.links, mask, strict=True) if active]
            for link, bound in zip(links, bounds, strict=True):
                link.bounds = bound
        self.joint_names = list(joint_names)
        self.target_frame = target_frame
        self.urdf_path = str(urdf)

    def _full(self, joints_rad: Sequence[float]) -> np.ndarray:
        q = np.asarray(joints_rad, dtype=float)
        if q.shape != (len(self.joint_names),):
            raise ValueError(f"expected {len(self.joint_names)} joints, got shape {q.shape}")
        full = np.zeros(len(self._active))
        full[self._active] = q
        return full

    def fk(self, joints_rad: Sequence[float]) -> np.ndarray:
        """The 4x4 base to end-effector transform for joints in radians, ordered as ``joint_names``."""
        return np.asarray(self._chain.forward_kinematics(self._full(joints_rad)), dtype=float)

    def frame_heights(self, joints_rad: Sequence[float], frames: Sequence[str]) -> np.ndarray:
        """Height (z, metres) of each named link frame on the chain, in the chain's root frame, for these joints.

        Raises ``ValueError`` naming a frame that is not a link of the chain.
        """
        missing = [name for name in frames if name not in self._link_index]
        if missing:
            raise ValueError(f"{missing[0]!r} is not a link of the chain to {self.target_frame!r}: "
                             f"its links are {list(self._link_index)}")
        poses = self._chain.forward_kinematics(self._full(joints_rad), full_kinematics=True)
        return np.array([float(np.asarray(poses[self._link_index[name]])[2, 3]) for name in frames])

    def ik_converge(
        self,
        target_pose: np.ndarray,
        q_init_rad: Sequence[float],
        *,
        orientation_weight: float = 0.01,
        max_iters: int = 200,
        pos_tol_m: float = 1e-4,
        **_: Any,
    ) -> tuple[np.ndarray, int, float]:
        """Solve for ``target_pose`` from ``q_init_rad``: ``(joints_rad, iterations_used, final_pos_error_m)``.

        ``iterations_used`` is 1 when the position is within ``pos_tol_m``, else ``max_iters``.
        """
        target_pose = np.asarray(target_pose, dtype=float)
        if target_pose.shape != (4, 4):
            raise ValueError(f"target_pose must be a 4x4 matrix, got shape {target_pose.shape}")
        full = self._chain.inverse_kinematics_frame(
            target_pose,
            initial_position=self._full(q_init_rad),
            orientation_mode="all" if orientation_weight > 0 else None,
        )
        q = np.asarray(full, dtype=float)[self._active]
        pos_err = float(np.linalg.norm(self.fk(q)[:3, 3] - target_pose[:3, 3]))
        return q, (1 if pos_err < pos_tol_m else max_iters), pos_err

    def plan_cartesian_path(
        self,
        pose_start: np.ndarray,
        pose_end: np.ndarray,
        num_waypoints: int,
    ) -> list[np.ndarray]:
        """``num_waypoints`` 4x4 poses (both ends included) on a straight line; see ``cartesian_path``."""
        return cartesian_path(pose_start, pose_end, num_waypoints)
