"""The general simulated arm (``monorobot.hal.sim``): its state file, its motion model, and serve keyed on the
type's ``simulated`` flag, not on a family name."""

from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path

import numpy as np
import pytest

from monorobot.detect.store import StoredRobot
from monorobot.detect.types import robot_type
from monorobot.hal import sim
from monorobot.hal.adapters.sim_so101.follower import SimSO101FollowerAdapter, default_pose
from monorobot.hal.adapters.sim_so101.leader import SimSO101LeaderAdapter
from monorobot.hal.sim import state
from monorobot.hal.sim.arm import SimArm, SimStateError, limits_arrays
from monorobot.serve import run_plan
from monorobot.serve import sim as serve_sim

SIX_LIMITS = [(-170.0, 170.0), (-120.0, 120.0), (-150.0, 150.0), (-180.0, 180.0), (-120.0, 120.0), (-360.0, 360.0)]


def _arm(tmp_path: Path, **kwargs: object) -> SimArm:
    args: dict[str, object] = {
        "slug": "sim_six", "label": "Simulated six", "robot_id": "six-1", "state_dir": tmp_path,
        "time_scale": 1.0, "start_pose_deg": np.zeros(6), "limits_deg": SIX_LIMITS,
    }
    args.update(kwargs)
    return SimArm(**args)  # type: ignore[arg-type]


def test_the_so101_state_module_is_the_general_one() -> None:
    old = importlib.import_module("monorobot.hal.adapters.sim_so101._state")
    from monorobot.hal.adapters.sim_so101 import _state

    assert old is state and _state is state
    assert state.default_state_dir().name == "sim"
    assert state.SCHEMA == "monorobot-sim/1"


def test_a_general_arm_clamps_to_its_own_limits_and_round_trips_its_state_file(tmp_path: Path) -> None:
    arm = _arm(tmp_path, start_pose_deg=np.array([500.0, 0, 0, 0, 0, -500.0]))
    assert arm.q.tolist() == [170.0, 0, 0, 0, 0, -360.0]
    arm.set_goal([0, 200, 0, 0, 0, 0])
    assert arm.goal.tolist() == [0, 120.0, 0, 0, 0, 0]
    written = arm.write()
    assert written["joints_deg"] == [170.0, 0, 0, 0, 0, -360.0]
    assert arm.path == tmp_path / "six-1.json"
    again = _arm(tmp_path)
    assert again.load() is not None
    assert again.q.tolist() == [170.0, 0, 0, 0, 0, -360.0]


def test_a_general_arm_ignores_a_pose_of_another_length(tmp_path: Path) -> None:
    state.update_state(state.state_path("six-1", tmp_path), {"joints_deg": [1.0, 2.0, 3.0, 4.0, 5.0]})
    arm = _arm(tmp_path)
    arm.load()
    assert arm.q.tolist() == [0.0] * 6


def test_a_general_arm_says_how_it_starts_when_the_file_holds_no_finite_pose(tmp_path: Path) -> None:
    state.update_state(state.state_path("six-1", tmp_path), {"joints_deg": [float("nan")] + [0.0] * 5})
    with pytest.raises(SimStateError, match="from its starting pose"):
        _arm(tmp_path).load()
    with pytest.raises(SimStateError, match="at home"):
        _arm(tmp_path, start_words="at home").load()


def test_a_general_arm_without_power_raises_its_own_words(tmp_path: Path) -> None:
    arm = _arm(tmp_path, unanswered=lambda label: f"{label}: silent")
    arm.session, arm.unpowered = True, True
    with pytest.raises(ConnectionError, match="Simulated six: silent"):
        arm.check()


@pytest.mark.parametrize("limits", [[], [(1.0, 0.0)], [(float("nan"), 1.0)]])
def test_limits_must_be_finite_pairs(limits: list[tuple[float, float]]) -> None:
    with pytest.raises(ValueError, match="joint limits"):
        limits_arrays(limits)


def test_a_new_simulated_so101_starts_folded_at_rest() -> None:
    rest = [float(v) for v in default_pose(None)]
    assert sim.start_pose_deg("sim_so101_follower") == rest
    assert sim.start_pose_deg("sim_so101_leader") == rest
    assert list(SimSO101FollowerAdapter.START_POSE_DEG) == rest
    assert list(SimSO101LeaderAdapter.START_POSE_DEG) == rest
    assert serve_sim.new_arm_fields("sim_so101_leader")["joints_deg"] == rest


def test_only_a_simulated_type_has_a_start_pose() -> None:
    with pytest.raises(ValueError, match="not a simulated robot type"):
        sim.start_pose_deg("hf_so101_follower")
    with pytest.raises(ValueError, match="not a simulated robot type"):
        sim.start_pose_deg("no_such_robot")


def _run_robot(slug: str) -> run_plan.RunRobot:
    robot = StoredRobot(id="sim-arm-1", type=slug, name="Arm", via="sim", role_source="type", state="rest",
                        state_since=1, added_at=1, last_seen_at=1)
    return run_plan._run_robot(run_plan._Member(role="main", robot=robot, payload={}), slug, [])


def test_a_twin_of_another_arm_runs_by_its_id_without_the_so101_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    real = robot_type("universal_robots_ur5e")
    assert real is not None
    twin = dataclasses.replace(real, slug="sim_universal_robots_ur5e", family="sim_arms", simulated=True,
                               stands_in_for=real.slug, connect="sim", add_by_hand=("sim",))
    looked_up = run_plan.robot_type
    monkeypatch.setattr(run_plan, "robot_type", lambda slug: twin if slug == twin.slug else looked_up(slug))
    run = _run_robot(twin.slug)
    assert run.kwargs == {"robot_id": "sim-arm-1"}


def test_the_so101_twin_still_runs_with_its_settings() -> None:
    follower = _run_robot("sim_so101_follower")
    assert follower.kwargs == {"robot_id": "sim-arm-1", "connect_mode": "configure", "on_exit": "rest"}
    leader = _run_robot("sim_so101_leader")
    assert leader.kwargs == {"robot_id": "sim-arm-1"}
