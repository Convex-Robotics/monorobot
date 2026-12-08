"""The kinematic twins (``monorobot.hal.adapters.sim_arms``): their rows, their limits, their kinematics checked
against numbers worked out here on their own, how they move, and an app made for the real arm running on each."""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from monorobot.detect.store import RobotStore, sim_robot_id
from monorobot.detect.types import ROBOT_TYPES, effective_type, stands_in_for
from monorobot.hal import registry, sim
from monorobot.hal.adapters.sim_arms import ADAPTERS_BY_SLUG, SimArmAdapter
from monorobot.hal.adapters.sim_arms.twin import kinematics
from monorobot.hal.base import ArmRobot
from monorobot.hal.sim import state
from monorobot.robot_types import families
from monorobot.sdk.app import App
from monorobot.sdk.app_config import AppConfig
from monorobot.sdk.bindings import RunSettings, RunSettingsError, apply_run_settings
from monorobot.serve import run_plan
from monorobot.serve import sim as serve_sim
from tests.robots.rigs.sim_arms import far, slow_speed, target

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
ADAPTERS = REPO / "monorobot" / "hal" / "adapters"
TWINS = {
    "sim_agilex_piper": "agilex_piper",
    "sim_ufactory_xarm6": "ufactory_xarm6",
    "sim_ufactory_xarm7": "ufactory_xarm7",
    "sim_ufactory_lite6": "ufactory_lite6",
    "sim_franka_fr3": "franka_fr3",
    "sim_universal_robots_ur5e": "universal_robots_ur5e",
}
# A pose of each arm away from its singular ones, where a short straight line is reachable.
WORK = {
    "sim_agilex_piper": [0.0, 1.2, -1.2, 0.0, 0.6, 0.0],
    "sim_ufactory_xarm6": [0.0, -0.3, -0.8, 0.0, 1.1, 0.0],
    "sim_ufactory_xarm7": [0.0, -0.3, 0.0, 0.8, 0.0, 1.1, 0.0],
    "sim_ufactory_lite6": [0.0, 0.4, 1.4, 0.0, 1.0, 0.0],
    "sim_franka_fr3": [0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4],
    "sim_universal_robots_ur5e": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
}
FAST = 50.0      # time_scale: the twins move this much faster than real time in these tests


def _twin(slug: str, tmp_path: Path, **kwargs: Any) -> SimArmAdapter:
    cls = registry.get_adapter_class(slug)
    settings = {"robot_id": "twin-1", "state_dir": str(tmp_path), "time_scale": FAST, **kwargs}
    return cls(**settings)


@pytest.fixture
def connected(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    twin = _twin(request.param, tmp_path)
    assert twin.connect() is True
    try:
        yield twin
    finally:
        twin.disconnect()


_each = pytest.mark.parametrize("connected", sorted(TWINS), indirect=True)


# ---------------------------------------------------------------------------------------------- rows and limits


def test_the_twins_are_these_six_in_their_own_family() -> None:
    twins = {slug for slug, rt in ROBOT_TYPES.items() if rt.family == "sim_arms"}
    assert twins == set(TWINS) == set(ADAPTERS_BY_SLUG)
    [family] = [f for f in families() if f.family == "sim_arms"]
    assert (family.position, family.extra, family.extras) == (150, "", ())


@pytest.mark.parametrize(("slug", "real"), sorted(TWINS.items()))
def test_a_twin_s_row_is_its_real_row_simulated(slug: str, real: str) -> None:
    twin, arm = ROBOT_TYPES[slug], ROBOT_TYPES[real]
    assert (twin.simulated, twin.stands_in_for, twin.connect, twin.add_by_hand) == (True, real, "sim", ("sim",))
    assert (twin.maker, twin.extra, twin.usb_ids, twin.preview, twin.machines) == (None, "", (), False, ())
    assert (twin.role, twin.joints, twin.capabilities, twin.kind) == (arm.role, arm.joints, arm.capabilities, arm.kind)
    # A Stop freezes a twin where it is, motors on: that is "stops", whatever the real arm does.
    assert twin.stop_effect == "stops"
    assert twin.name == f"Simulated {arm.name}" and twin.model == arm.model
    assert (twin.macos, twin.linux) == ("by_hand", "by_hand")
    assert stands_in_for(slug) == real and effective_type(slug) == real


def test_the_twins_use_ports_5660_to_5699() -> None:
    from monorobot import robot_types

    ports = [port for slug, adapter in robot_types.adapters().items() if slug in TWINS for port in adapter.hal_ports]
    assert len(ports) == len(set(ports)) == 2 * len(TWINS)
    assert all(5660 <= port <= 5699 for port in ports)


@pytest.mark.parametrize(("slug", "real"), sorted(TWINS.items()))
def test_a_twin_s_capabilities_are_exactly_its_real_driver_s(slug: str, real: str) -> None:
    twin, driver = registry.get_adapter_class(slug), registry.get_adapter_class(real)
    assert twin.CAPABILITIES == driver.CAPABILITIES
    assert twin.CAPABILITIES is not driver.CAPABILITIES
    assert twin.STANDS_IN_FOR == real and issubclass(twin, ArmRobot)


@pytest.mark.parametrize("slug", sorted(TWINS))
def test_a_twin_s_arm_is_clamped_to_its_real_driver_s_limits(slug: str, tmp_path: Path) -> None:
    caps = registry.get_adapter_class(TWINS[slug]).CAPABILITIES
    twin = _twin(slug, tmp_path)
    lo, hi = twin._arm.clamp([-1e6] * caps["dof"]), twin._arm.clamp([1e6] * caps["dof"])
    assert np.radians(lo) == pytest.approx(caps["joint_limits_lo"], abs=1e-12)
    assert np.radians(hi) == pytest.approx(caps["joint_limits_hi"], abs=1e-12)
    bounds = [link.bounds for link, on in zip(kinematics(twin.DESCRIPTION)._chain.links,
                                              kinematics(twin.DESCRIPTION)._active, strict=True) if on]
    assert bounds == list(zip(caps["joint_limits_lo"], caps["joint_limits_hi"], strict=True))


@pytest.mark.parametrize("slug", sorted(TWINS))
def test_a_new_twin_starts_at_its_real_driver_s_home(slug: str) -> None:
    home = list(registry.get_adapter_class(slug).DESCRIPTION.home_rad)
    assert sim.start_pose_deg(slug) == pytest.approx(np.degrees(home).tolist())
    assert serve_sim.new_arm_fields(slug)["joints_deg"] == pytest.approx(np.degrees(home).tolist(), abs=1e-3)


def test_the_home_poses_are_the_real_drivers_defaults() -> None:
    from monorobot.hal.adapters.franka import adapter as franka
    from monorobot.hal.adapters.universal_robots import adapter as ur

    homes = {slug: registry.get_adapter_class(slug).DESCRIPTION.home_rad for slug in TWINS}
    assert homes["sim_franka_fr3"] == franka.HOME_RAD
    assert homes["sim_universal_robots_ur5e"] == ur.HOME_RAD
    for slug in ("sim_agilex_piper", "sim_ufactory_xarm6", "sim_ufactory_xarm7", "sim_ufactory_lite6"):
        assert set(homes[slug]) == {0.0}, slug       # these drivers' home_joints default to all zeros


def _real_driver(real: str) -> Any:
    """The real driver, built offline: none of them reaches for its arm before connect."""
    cls = registry.get_adapter_class(real)
    return cls(channel="can0") if real == "agilex_piper" else cls(host="192.0.2.10")


def _home_speed(arm: Any, monkeypatch: pytest.MonkeyPatch) -> float:
    seen: list[float] = []
    monkeypatch.setattr(arm, "move_joints", lambda joints, speed=0.5: seen.append(speed) or True)
    assert arm.move_to_home() is True
    [speed] = seen
    return speed


@pytest.mark.parametrize(("slug", "real"), sorted(TWINS.items()))
def test_a_twin_moves_at_its_real_driver_s_default_speeds(slug: str, real: str, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    twin, arm = _twin(slug, tmp_path), _real_driver(real)
    assert _home_speed(twin, monkeypatch) == _home_speed(arm, monkeypatch)
    takes = set(inspect.signature(type(arm).__init__).parameters)
    for name in ("max_speed", "max_tool_speed_m_s"):
        if name in takes:
            assert getattr(twin, name) == getattr(arm, name), name
    for name, value in (("max_speed", 0.5), ("max_tool_speed_m_s", 0.1), ("home_joints", list(twin._home))):
        if name in takes:
            _twin(slug, tmp_path, **{name: value})
        else:       # a settings file made for the twin fits the real arm: the twin refuses what the arm does
            with pytest.raises(ValueError, match="takes no such setting"):
                _twin(slug, tmp_path, **{name: value})


def test_the_piper_and_fr3_twins_speeds_are_their_drivers() -> None:
    from monorobot.hal.adapters.franka import adapter as franka

    piper = registry.get_adapter_class("sim_agilex_piper").DESCRIPTION
    assert (piper.max_speed, piper.max_tool_speed_m_s, piper.home_speed) == (0.5, 0.2, 0.1)
    fr3 = registry.get_adapter_class("sim_franka_fr3").DESCRIPTION
    assert (fr3.max_speed, fr3.home_speed, fr3.settings) == (1.0, 0.5, frozenset())
    assert fr3.max_tool_speed_m_s == pytest.approx(franka.TRANSLATION_SPEED_M_S * 0.1)    # 3 m/s times dynamics 0.1


def test_the_fr3_twin_takes_as_long_as_the_real_fr3_at_its_defaults(tmp_path: Path) -> None:
    """The real FR3 runs a joint move at speed times dynamics (0.1) of each joint's own limit, so the twin's move
    time matches the driver's estimate (less the driver's short ramp for accelerating), joint by joint."""
    from monorobot.hal.adapters.franka import adapter as franka

    twin = _twin("sim_franka_fr3", tmp_path)
    home = list(franka.HOME_RAD)
    for joint in range(7):
        travel = [0.0] * 7
        travel[joint] = 0.5
        moved = [a + b for a, b in zip(home, travel, strict=True)]
        real = franka.joint_move_seconds(tuple(travel), 0.5 * 0.1)
        ramp = franka.JOINT_SPEEDS_RAD_S[joint] / franka.JOINT_ACCELERATION_RAD_S2
        assert twin.joint_move_seconds(home, moved, 0.5) == pytest.approx(real - ramp)
    assert twin.joint_move_seconds(home, [a + 0.5 for a in home], 0.5) == pytest.approx(10.0)  # joint 2: 1.0 rad/s
    assert twin.DESCRIPTION.max_move_s == franka.MAX_MOVE_S


def test_the_fr3_twin_moves_each_joint_at_its_own_speed(tmp_path: Path) -> None:
    """At speed 0.5 and dynamics 0.1, 0.3 rad takes 2 s on joint 5 (3.0 rad/s) and 6 s on joint 2 (1.0 rad/s)."""
    scale = 10.0
    twin = _twin("sim_franka_fr3", tmp_path, time_scale=scale)
    assert twin.connect() is True
    took = {}
    try:
        for joint in (4, 1):
            goal = list(twin.get_joint_positions())
            goal[joint] += 0.3
            began = time.monotonic()
            assert twin.move_joints(goal, speed=0.5) is True
            took[joint] = (time.monotonic() - began) * scale
            assert twin.get_joint_positions() == pytest.approx(goal, abs=1e-9)
    finally:
        twin.disconnect()
    assert took[4] >= 1.9 and took[1] >= 5.9
    assert took[1] - took[4] > 2.0


def test_a_twin_without_a_role_gets_an_arm_id(tmp_path: Path) -> None:
    assert sim_robot_id(None, []) == "sim-arm-1"
    assert sim_robot_id(None, ["sim-arm-1", "sim-follower-2"]) == "sim-arm-2"
    assert RobotStore(tmp_path / "robots.json").next_sim_id(ROBOT_TYPES["sim_ufactory_xarm6"].role) == "sim-arm-1"


# ---------------------------------------------------------------------------------------------- kinematics


def _rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF's fixed-axis roll, pitch, yaw: Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw),
                              math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _frame(xyz: tuple[float, ...], rpy: tuple[float, ...]) -> np.ndarray:
    frame = np.eye(4)
    frame[:3, :3] = _rpy(*rpy)
    frame[:3, 3] = xyz
    return frame


def _about_z(angle: float) -> np.ndarray:
    return _frame((0.0, 0.0, 0.0), (0.0, 0.0, angle))


def _chain(origins: list[tuple[tuple[float, ...], tuple[float, ...]]], q: list[float],
           after: list[tuple[tuple[float, ...], tuple[float, ...]]] = ()) -> np.ndarray:
    """Each joint's origin, then its turn about z; then the fixed frames ``after``."""
    pose = np.eye(4)
    for (xyz, rpy), angle in zip(origins, q, strict=True):
        pose = pose @ _frame(xyz, rpy) @ _about_z(angle)
    for xyz, rpy in after:
        pose = pose @ _frame(xyz, rpy)
    return pose


def _xarm_origins(model: str) -> list[tuple[tuple[float, ...], tuple[float, ...]]]:
    """Read from the maker's kinematics file, not from the URDF written from it."""
    path = ADAPTERS / "ufactory_xarm" / "description" / f"{model}_default_kinematics.yaml"
    joints = yaml.safe_load(path.read_text(encoding="utf-8"))["kinematics"]
    return [((j["x"], j["y"], j["z"]), (j["roll"], j["pitch"], j["yaw"])) for j in joints.values()]


def _urdf_origin(urdf: Path, joint: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    found = ElementTree.parse(urdf).getroot().find(f"joint[@name='{joint}']")
    assert found is not None, joint
    origin = found.find("origin")
    assert origin is not None
    return (tuple(float(v) for v in origin.get("xyz", "0 0 0").split()),
            tuple(float(v) for v in origin.get("rpy", "0 0 0").split()))


def _ur5e_dh(q: list[float]) -> np.ndarray:
    """The UR5e's published Denavit-Hartenberg parameters, chained in the standard convention."""
    a = (0.0, -0.425, -0.3922, 0.0, 0.0, 0.0)
    d = (0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996)
    alpha = (math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0)
    pose = np.eye(4)
    for theta, ai, di, al in zip(q, a, d, alpha, strict=True):
        ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(al), math.sin(al)
        pose = pose @ np.array([[ct, -st * ca, st * sa, ai * ct], [st, ct * ca, -ct * sa, ai * st],
                                [0.0, sa, ca, di], [0.0, 0.0, 0.0, 1.0]])
    return pose


def _by_hand(slug: str, q: list[float]) -> np.ndarray:
    if slug == "sim_universal_robots_ur5e":
        return _ur5e_dh(q)
    if slug.startswith("sim_ufactory_"):
        return _chain(_xarm_origins(slug.removeprefix("sim_ufactory_")), q)
    if slug == "sim_agilex_piper":
        urdf = ADAPTERS / "agilex_piper" / "urdf" / "piper_description.urdf"
        return _chain([_urdf_origin(urdf, f"joint{i}") for i in range(1, 7)], q)
    urdf = ADAPTERS / "franka" / "description" / "fr3.urdf"
    tail = [_urdf_origin(urdf, name) for name in ("fr3_joint8", "fr3_hand_joint", "fr3_hand_tcp_joint")]
    return _chain([_urdf_origin(urdf, f"fr3_joint{i}") for i in range(1, 8)], q, tail)


def _poses(slug: str) -> list[list[float]]:
    description = registry.get_adapter_class(slug).DESCRIPTION
    rng = np.random.default_rng(7)
    lo, hi = np.array(description.limits_rad).T
    wide = [list(rng.uniform(np.maximum(lo, -2.5), np.minimum(hi, 2.5))) for _ in range(3)]
    return [list(description.home_rad), WORK[slug], *wide]


@pytest.mark.parametrize("slug", sorted(TWINS))
def test_a_twin_s_tip_is_where_its_origins_chained_by_hand_put_it(slug: str) -> None:
    kin = kinematics(registry.get_adapter_class(slug).DESCRIPTION)
    for q in _poses(slug):
        assert kin.fk(q)[:3, 3] == pytest.approx(_by_hand(slug, q)[:3, 3], abs=1e-3), q


def test_the_piper_and_fr3_twins_tips_are_where_the_makers_say() -> None:
    """Numbers from the makers' documents, not from the URDFs the twins load, so a wrong tip frame or zero offset in
    a vendored URDF fails here. The Piper at all joints zero: its SDK reports the flange (link6) at x 56.127 mm,
    z 213.266 mm. The FR3 at its home pose: libfranka's end effector with the Franka Hand (fr3_hand_tcp) at about
    (0.307, 0, 0.487) m, the hand pointing straight down."""
    piper = kinematics(registry.get_adapter_class("sim_agilex_piper").DESCRIPTION).fk([0.0] * 6)
    assert piper[:3, 3] == pytest.approx([0.0561, 0.0, 0.2133], abs=1e-3)
    fr3 = registry.get_adapter_class("sim_franka_fr3").DESCRIPTION
    home = kinematics(fr3).fk(list(fr3.home_rad))
    assert home[:3, 3] == pytest.approx([0.307, 0.0, 0.487], abs=1e-3)
    assert home[:3, 2] == pytest.approx([0.0, 0.0, -1.0], abs=1e-6)       # the hand's approach axis points down
    assert home[:3, 0] == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)        # its fingers open across y


def test_the_ur5e_twin_s_tool_frame_turns_as_the_published_parameters_say() -> None:
    kin = kinematics(registry.get_adapter_class("sim_universal_robots_ur5e").DESCRIPTION)
    for q in _poses("sim_universal_robots_ur5e"):
        assert kin.fk(q)[:3, :3] == pytest.approx(_ur5e_dh(q)[:3, :3], abs=1e-6)


def test_the_ur5e_twin_reaches_as_far_as_its_driver_says() -> None:
    from monorobot.hal.adapters.universal_robots import adapter as ur

    kin = kinematics(registry.get_adapter_class("sim_universal_robots_ur5e").DESCRIPTION)
    shoulder = np.array([0.0, 0.0, 0.1625])
    stretched = kin.fk([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])[:3, 3]
    reach = float(np.linalg.norm(stretched - shoulder))
    assert reach == pytest.approx(ur.MODELS["universal_robots_ur5e"].reach_m, abs=0.05)


def test_urdf_chain_kinematics_ends_at_a_tip_with_children_and_keeps_to_given_limits() -> None:
    from monorobot.hal.kinematics import URDFChainKinematics

    urdf = ADAPTERS / "agilex_piper" / "urdf" / "piper_description.urdf"
    joints = [f"joint{i}" for i in range(1, 7)]
    plain = URDFChainKinematics(urdf, joints, target_frame="link6")
    assert len(plain._chain.links) == 7              # the origin and joints 1 to 6: not the fingers after link6
    narrow = [(-0.2, 0.2), (0.0, 3.14), (-2.967, 0.0), (-1.745, 1.745), (-1.22, 1.22), (-2.0944, 2.0944)]
    bounded = URDFChainKinematics(urdf, joints, target_frame="link6", joint_limits_rad=narrow)
    turned = plain.fk([1.0, 1.2, -1.2, 0.0, 0.6, 0.0])         # joint 1 at 1 rad, past the narrow bound
    q, _, _ = bounded.ik_converge(turned, [0.0, 1.2, -1.2, 0.0, 0.6, 0.0], orientation_weight=0.0)
    assert -0.2 <= q[0] <= 0.2
    for bad in (narrow[:5], [(0.0, 0.0)] * 6, [(float("nan"), 1.0)] * 6):
        with pytest.raises(ValueError, match="joint_limits_rad"):
            URDFChainKinematics(urdf, joints, target_frame="link6", joint_limits_rad=bad)


def _derive_script() -> Any:
    spec = importlib.util.spec_from_file_location("derive_twin_urdfs", REPO / "scripts" / "derive_twin_urdfs.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["derive_twin_urdfs"] = module
    spec.loader.exec_module(module)
    return module


def test_the_written_urdfs_are_what_the_script_writes() -> None:
    for path, text in _derive_script().derived().items():
        assert path.read_text(encoding="utf-8") == text, path.name
    done = subprocess.run([sys.executable, "-I", str(REPO / "scripts" / "derive_twin_urdfs.py"), "--check"],
                          capture_output=True, text=True, cwd=REPO, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_script_reads_the_xacro_limits() -> None:
    script = _derive_script()
    text = (ADAPTERS / "ufactory_xarm" / "description" / "xarm7.urdf.xacro").read_text(encoding="utf-8")
    assert script.xacro_limits(text, "joint1") == (-2 * math.pi, 2 * math.pi)
    assert script.xacro_limits(text, "joint4") == (-0.19198, 3.927)
    assert script.xacro_limits(text, "joint6") == (-1.69297, math.pi)


# ---------------------------------------------------------------------------------------------- motion


@_each
def test_move_joints_gets_there_and_refuses_a_target_past_a_limit(connected: SimArmAdapter) -> None:
    goal = target(type(connected))
    assert connected.move_joints(goal, speed=1.0) is True
    assert connected.get_joint_positions() == pytest.approx(goal, abs=1e-9)
    lo = connected.CAPABILITIES["joint_limits_lo"]
    with pytest.raises(ValueError, match="joint 0"):
        connected.move_joints([lo[0] - 0.01, *goal[1:]])
    with pytest.raises(ValueError, match="numbers"):
        connected.move_joints(goal[:-1])
    assert connected.get_joint_positions() == pytest.approx(goal, abs=1e-9)
    assert connected.move_to_home() is True
    assert connected.get_joint_positions() == pytest.approx(list(connected.DESCRIPTION.home_rad), abs=1e-9)


@_each
def test_move_to_pose_runs_a_straight_line(connected: SimArmAdapter) -> None:
    slug = connected.DESCRIPTION.slug
    assert connected.move_joints(WORK[slug], speed=1.0) is True
    start, quat = connected.get_end_effector_pose()
    goal = start + np.array([-0.03, 0.03, 0.02])
    assert connected.move_to_pose(tuple(goal), speed=0.2) is True
    end, quat_end = connected.get_end_effector_pose()
    assert end == pytest.approx(goal, abs=1e-3)
    assert abs(float(np.dot(quat, quat_end))) == pytest.approx(1.0, abs=1e-4)   # None kept the orientation


@_each
def test_a_pose_out_of_reach_moves_nothing(connected: SimArmAdapter, monkeypatch: pytest.MonkeyPatch) -> None:
    slug = connected.DESCRIPTION.slug
    assert connected.move_joints(WORK[slug], speed=1.0) is True
    before = connected.get_joint_positions()
    reach = connected.CAPABILITIES["max_reach_m"]
    with pytest.raises(ValueError, match="reach"):
        connected.move_to_pose((reach + 0.1, 0.0, 0.2))
    with pytest.raises(ValueError, match="below the plane"):
        connected.move_to_pose((0.2, 0.0, -0.05))
    with pytest.raises(ValueError, match="length zero"):
        connected.move_to_pose((0.2, 0.0, 0.2), orientation=(0.0, 0.0, 0.0, 0.0))
    start, _ = connected.get_end_effector_pose()
    goal = tuple(float(v) for v in start + np.array([0.0, 0.0, 0.05]))
    kin = kinematics(connected.DESCRIPTION)
    solve = kin.ik_converge

    def missed(pose: np.ndarray, q: Any, **kwargs: Any) -> tuple[np.ndarray, int, float]:
        found, used, _ = solve(pose, q, **kwargs)
        return found, used, 0.01        # 10 mm off: out of reach

    def jumped(pose: np.ndarray, q: Any, **kwargs: Any) -> tuple[np.ndarray, int, float]:
        found, used, error = solve(pose, q, **kwargs)
        return np.asarray(found) + 0.5, used, error

    for fake in (missed, jumped):
        monkeypatch.setattr(kin, "ik_converge", fake)
        assert connected.move_to_pose(goal) is False
        assert connected.get_joint_positions() == pytest.approx(before, abs=1e-12)
    monkeypatch.setattr(kin, "ik_converge", solve)
    assert connected.move_to_pose(goal) is True


@_each
def test_a_stop_ends_a_move_and_the_latch_refuses_the_next(connected: SimArmAdapter) -> None:
    connected._arm.time_scale = 1.0
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("moved", connected.move_joints(
        far(type(connected)), speed=slow_speed(type(connected)))), daemon=True)
    thread.start()
    time.sleep(0.2)
    connected.emergency_stop()
    thread.join(2.0)
    assert not thread.is_alive() and out["moved"] is False
    stopped = connected.get_joint_positions()
    time.sleep(0.1)
    assert connected.get_joint_positions() == pytest.approx(stopped, abs=1e-12)
    assert ROBOT_TYPES[connected.DESCRIPTION.slug].stop_effect == "stops"      # the row says what it did
    connected._stop_and_latch()
    assert connected.move_to_home() is False
    assert connected.move_to_pose((0.1, 0.0, 0.3)) is False
    connected.disconnect()
    assert connected.connect() is False


@_each
def test_the_gripper_is_the_real_driver_s(connected: SimArmAdapter) -> None:
    stroke = connected.DESCRIPTION.gripper_stroke_m
    if stroke is None:
        assert connected.gripper_open() is False and connected.gripper_close() is False
        assert connected.gripper_get_width() == 0.0
        assert connected.get_telemetry().gripper == 0.0
        return
    assert connected.gripper_close() is True and connected.gripper_get_width() == 0.0
    assert connected.get_telemetry().gripper == 1.0
    assert connected.gripper_open(stroke / 2) is True
    assert connected.gripper_get_width() == pytest.approx(0.5)
    assert connected.gripper_open() is True and connected.gripper_get_width() == 1.0
    with pytest.raises(ValueError, match="width"):
        connected.gripper_open(stroke * 2)


@pytest.mark.parametrize("slug", sorted(TWINS))
def test_a_twin_keeps_its_pose_in_its_state_file(slug: str, tmp_path: Path) -> None:
    twin = _twin(slug, tmp_path)
    assert twin.connect() is True
    goal = target(type(twin))
    assert twin.move_joints(goal, speed=1.0) is True
    twin.disconnect()
    written = state.read_state(state.state_path("twin-1", tmp_path))
    assert written is not None and written["type"] == slug and written["torque"] == "off"
    again = _twin(slug, tmp_path)
    assert again.connect() is True
    assert again.get_joint_positions() == pytest.approx(goal, abs=1e-4)
    frame = again.get_telemetry()
    assert len(frame.joints) == len(ROBOT_TYPES[slug].joints) and frame.robot == slug
    again.disconnect()


def test_an_unplugged_or_unpowered_twin_does_not_connect(tmp_path: Path) -> None:
    path = state.state_path("twin-1", tmp_path)
    state.update_state(path, {"connected": False})
    assert _twin("sim_ufactory_xarm6", tmp_path).connect() is False
    state.update_state(path, {"connected": True, "powered": False})
    assert _twin("sim_ufactory_xarm6", tmp_path).connect() is False


@pytest.mark.parametrize("bad", [{"max_speed": 0}, {"max_speed": 1.5}, {"time_scale": -1},
                                 {"home_joints": [9.0] * 6}, {"robot_id": "a b"}])
def test_bad_settings_are_refused(bad: dict[str, Any], tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _twin("sim_ufactory_xarm6", tmp_path, **bad)


# ---------------------------------------------------------------------------------------------- apps


class _GoHome(App):
    """An app for the real arm: it moves home, reads the tip and ends."""

    def loop(self) -> None:
        assert self.robot.move_to_home() is True
        self.tip = self.robot.get_end_effector_pose()
        self.finish()


@pytest.mark.parametrize(("slug", "real"), sorted(TWINS.items()))
def test_an_app_for_the_real_arm_runs_on_its_twin(slug: str, real: str, tmp_path: Path) -> None:
    config = AppConfig.from_dict({"rate_hz": 30, "robot": {"type": real, "isolate": False,
                                                           "kwargs": {"host": "192.0.2.10"}}})
    kwargs = {"robot_id": "sim-arm-1", "state_dir": str(tmp_path), "time_scale": FAST}
    run = apply_run_settings(config, RunSettings(robot_type=slug, robots={slug: kwargs}), app_robots=[real])
    assert (run.robot.type, run.robot.kwargs) == (slug, kwargs)
    assert effective_type(run.robot.type) == real
    assert run_plan._plays(slug, real)
    app = _GoHome(run)
    assert app.run() == 0
    position, _ = app.tip
    home = list(registry.get_adapter_class(slug).DESCRIPTION.home_rad)
    assert position == pytest.approx(_by_hand(slug, home)[:3, 3], abs=1e-3)


def test_a_twin_does_not_stand_in_for_another_arm() -> None:
    config = AppConfig.from_dict({"robot": {"type": "ufactory_xarm7"}})
    with pytest.raises(RunSettingsError, match="doesn't run on sim_ufactory_xarm6"):
        apply_run_settings(config, RunSettings(robot_type="sim_ufactory_xarm6"), app_robots=["ufactory_xarm7"])


def test_the_cli_says_a_twin_is_simulated() -> None:
    from typer.testing import CliRunner

    from monorobot.cli.main import app as cli_app

    listed = CliRunner().invoke(cli_app, ["robot", "list"])
    assert listed.exit_code == 0, listed.output
    for slug in TWINS:
        assert f"  {slug}  (Simulated: it does not run the robot's own software)" in listed.output
    shown = CliRunner().invoke(cli_app, ["robot", "info", "sim_franka_fr3"])
    assert shown.exit_code == 0, shown.output
    assert "Simulated: it does not run the robot's own software" in shown.output
    assert "franka_fr3" in shown.output and "Preview" not in shown.output
