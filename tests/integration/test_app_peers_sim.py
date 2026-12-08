"""Integration test: a teleop app runs with ``monorobot start`` on the simulated SO-101 pair."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from monorobot.hal.adapters.hf_so101.follower import REST_POSE_DEG
from monorobot.hal.adapters.sim_so101._state import update_state
from tests.sandbox import sandboxed_env

pytestmark = [
    pytest.mark.timeout(120),
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX driver processes"),
]

REPO_ROOT = Path(__file__).resolve().parents[2]
APP = REPO_ROOT / "tests" / "fixtures" / "teleop_sim"
REST = [0.0, REST_POSE_DEG["shoulder_lift"], REST_POSE_DEG["elbow_flex"], REST_POSE_DEG["wrist_flex"], 0.0]
LEADER_START = [30.0, *REST[1:]]   # 30 degrees round from the follower, which starts folded at rest


def _state(sim_dir: Path, robot_id: str) -> dict:
    return json.loads((sim_dir / f"{robot_id}.json").read_text())


def test_a_teleop_app_moves_the_follower_after_the_leader(child_home: Path) -> None:
    sim_dir = child_home / ".monorobot" / "sim"
    update_state(sim_dir / "sim-leader-1.json", {
        "type": "sim_so101_leader", "joints_deg": LEADER_START, "gripper": 0.5, "torque": "off", "held": False,
    })

    done = subprocess.run(
        [sys.executable, "-m", "monorobot", "start", str(APP)],
        cwd=REPO_ROOT, env=sandboxed_env(child_home, MONOROBOT_SIM_ONLY="1"),
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90,
    )
    output = done.stdout + done.stderr

    assert done.returncode == 0, output
    assert "App: bringing up leader 'sim_so101_leader'" in output
    assert "follower driver:" in output and "leader driver:" in output
    assert "gliding onto it" in output
    # Never a goal a real SO-101 would jump to.
    assert "single goal" not in output

    follower, leader = _state(sim_dir, "sim-follower-1"), _state(sim_dir, "sim-leader-1")
    assert follower["held"] is True   # on_exit: hold, where it ended
    moved = max(abs(a - b) for a, b in zip(follower["joints_deg"], REST, strict=True))
    assert moved > 10.0, follower
    gap = max(abs(a - b) for a, b in zip(follower["joints_deg"], leader["joints_deg"], strict=True))
    assert gap < 5.0, (follower, leader)


def test_this_machines_bindings_reach_the_leader_by_its_type(child_home: Path, tmp_path: Path) -> None:
    """The copy's robot.yaml gives the leader no ``robot_id``: the follower copies it only if the binding reached it."""
    copy = tmp_path / "teleop_copy"
    shutil.copytree(APP, copy, ignore=shutil.ignore_patterns("__pycache__"))
    robot_yaml = copy / "robot.yaml"
    robot_yaml.write_text(robot_yaml.read_text().replace("kwargs: {robot_id: sim-leader-1, ", "kwargs: {"))
    assert "sim-leader-1" not in robot_yaml.read_text()

    leader_dir = tmp_path / "leader-sim"
    update_state(leader_dir / "sim-leader-7.json", {
        "type": "sim_so101_leader", "joints_deg": LEADER_START, "gripper": 0.5, "torque": "off", "held": False,
    })
    bindings = child_home / ".monorobot" / "bindings.yaml"
    bindings.parent.mkdir(parents=True, exist_ok=True)
    bindings.write_text(
        f"robots:\n  sim_so101_leader:\n    kwargs:\n      robot_id: sim-leader-7\n      state_dir: {leader_dir}\n"
    )

    done = subprocess.run(
        [sys.executable, "-m", "monorobot", "start", str(copy)],
        cwd=REPO_ROOT, env=sandboxed_env(child_home, MONOROBOT_SIM_ONLY="1"),
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90,
    )
    output = done.stdout + done.stderr

    assert done.returncode == 0, output
    shown = f"settings for its leader: robot_id=sim-leader-7, state_dir={leader_dir}"
    assert "Using this machine's sim_so101_leader " + shown in " ".join(output.split()), output
    assert not (child_home / ".monorobot" / "sim" / "sim-leader-1.json").exists()
    follower, leader = _state(child_home / ".monorobot" / "sim", "sim-follower-1"), _state(leader_dir, "sim-leader-7")
    moved = max(abs(a - b) for a, b in zip(follower["joints_deg"], REST, strict=True))
    assert moved > 10.0, follower
    gap = max(abs(a - b) for a, b in zip(follower["joints_deg"], leader["joints_deg"], strict=True))
    assert gap < 5.0, (follower, leader)
