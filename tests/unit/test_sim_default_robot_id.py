"""A simulated robot set with no ``robot_id`` gets one, as a real robot does: its type."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from monorobot.cli.init import init_project
from monorobot.cli.main import app as cli_app
from monorobot.hal.adapters.sim_arms.twins import SimXArm6Adapter
from monorobot.hal.adapters.sim_so101.follower import SimSO101FollowerAdapter
from monorobot.hal.adapters.sim_so101.leader import SimSO101LeaderAdapter
from monorobot.paths import monorobot_home

pytestmark = pytest.mark.timeout(120)

_FINISHING_MAIN = '''
from monorobot.sdk.app import App

class Short(App):
    def loop(self):
        if self.tick >= 3:
            self.finish()
'''


@pytest.mark.parametrize(("cls", "slug"), [
    (SimSO101FollowerAdapter, "sim_so101_follower"),
    (SimSO101LeaderAdapter, "sim_so101_leader"),
    (SimXArm6Adapter, "sim_ufactory_xarm6"),
])
def test_a_simulated_robot_s_id_defaults_to_its_type(cls: type, slug: str, tmp_path: Path) -> None:
    adapter = cls(state_dir=tmp_path)
    assert adapter._arm.robot_id == slug
    assert adapter._arm.path == tmp_path / f"{slug}.json"
    assert cls("sim-arm-2", state_dir=tmp_path)._arm.robot_id == "sim-arm-2"


def test_robot_set_a_simulated_arm_then_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = init_project("my_app", parent=tmp_path)
    (project / "main.py").write_text(_FINISHING_MAIN)
    monkeypatch.chdir(project)
    runner = CliRunner()
    chosen = runner.invoke(cli_app, ["robot", "set", "sim_so101_follower"])
    assert chosen.exit_code == 0, chosen.output
    robot = yaml.safe_load((project / "robot.yaml").read_text())["robot"]
    assert robot["type"] == "sim_so101_follower" and "robot_id" not in (robot.get("kwargs") or {})

    started = runner.invoke(cli_app, ["start", str(project)])
    assert started.exit_code == 0, started.output
    state = json.loads((monorobot_home() / "sim" / "sim_so101_follower.json").read_text())
    assert state["torque"] == "off"
