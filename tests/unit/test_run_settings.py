"""The run settings file serve writes for each run, and the run variables an app gets under serve."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from examples.custom_robot.fake_arm import FakeArm  # also registers the fake_arm slug
from monorobot.cli.main import app as cli_app
from monorobot.devices import registry as device_registry
from monorobot.hal import registry
from monorobot.hal.device_supervisor import DeviceSupervisor
from monorobot.hal.supervisor import AdapterSupervisor
from monorobot.packaging.manifest import SCHEMA_ALSO_USES, AlsoUses, Compat, Manifest
from monorobot.sdk.app import App
from monorobot.sdk.app_config import AppConfig
from monorobot.sdk.bindings import (
    BindingError,
    RunSettings,
    RunSettingsError,
    apply_run_settings,
    bind,
    load_bindings,
    load_run_settings,
    machine_settings,
)
from tests.unit.app_device_helpers import CountingCamera

pytestmark = pytest.mark.unit

runner = CliRunner()

GOLDEN = Path(__file__).parent / "fixtures" / "run_settings"       # what serve writes (test_serve_run_plan)
FOLLOWER_PORT = "/dev/cu.usbmodem5B3D0502141"
LEADER_PORT = "/dev/cu.usbmodem5B3D0485231"

TELEOP = {
    "rate_hz": 60,
    "robot": {"type": "hf_so101_follower", "isolate": True, "kwargs": {"use_default_calibration": True}},
    "also_uses": [{"name": "leader", "type": "hf_so101_leader", "required": True, "isolate": True,
                   "kwargs": {"use_default_calibration": True}}],
}
REPLAY = {
    "rate_hz": 30,
    "robot": {"type": "hf_so101_follower", "isolate": False,
              "kwargs": {"use_default_calibration": True, "max_relative_target": 10}},
    "also_uses": [{"name": "leader", "type": "hf_so101_leader", "required": False, "isolate": False}],
}
REPLAY_ROBOTS = ["hf_so101_follower", "lynxmotion_al5d"]
SEEN = {
    "robot": {"type": "hf_so101_follower"},
    "devices": [
        {"name": "camera", "type": "camera", "required": True, "kwargs": {"device_index": 0}},
        {"name": "mic", "type": "microphone", "required": False},
        {"name": "side", "type": "camera", "required": False, "kwargs": {"device_index": 1}},
    ],
}


def _config(data: dict[str, Any]) -> AppConfig:
    return AppConfig.from_dict(yaml.safe_load(yaml.safe_dump(data)))     # a fresh copy each time


def _file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "run.binding.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _golden(name: str) -> str:
    return (GOLDEN / f"{name}.yaml").read_text(encoding="utf-8").replace("{legacy}", "/calibration/legacy.json")


def _golden_settings(tmp_path: Path, name: str) -> RunSettings:
    return load_run_settings(_file(tmp_path, _golden(name)))


def test_a_run_settings_file_reads_whole(tmp_path: Path) -> None:
    settings = load_run_settings(_file(tmp_path, """\
run:
  isolate: true
  robot_type: sim_so101_follower
  peers:
    leader: {type: sim_so101_leader}
robots:
  sim_so101_follower:
    kwargs: {robot_id: sim-follower-1, connect_mode: configure, on_exit: rest}
  sim_so101_leader:
    kwargs: {robot_id: sim-leader-1}
devices:
  wrist: {kwargs: {device_index: 1}}
  side: {}
"""))
    assert settings == RunSettings(
        isolate=True, robot_type="sim_so101_follower", peers={"leader": "sim_so101_leader"},
        robots={
            "sim_so101_follower": {"robot_id": "sim-follower-1", "connect_mode": "configure", "on_exit": "rest"},
            "sim_so101_leader": {"robot_id": "sim-leader-1"},
        },
        devices={"wrist": {"device_index": 1}, "side": {}},
    )


def test_a_bindings_file_reads_as_robot_settings_alone(tmp_path: Path) -> None:
    path = _file(tmp_path, "robots:\n  hf_so101_follower:\n    kwargs: {port: /dev/tty.mine}\n")
    assert load_run_settings(path) == RunSettings(robots={"hf_so101_follower": {"port": "/dev/tty.mine"}})
    assert load_run_settings(_file(tmp_path, "")) == RunSettings()
    with pytest.raises(BindingError, match="nope.yaml not found"):
        load_run_settings(tmp_path / "nope.yaml")


def test_load_bindings_still_reads_only_the_robots(tmp_path: Path) -> None:
    """An older engine reads a run settings file as a bindings file and ignores the new sections."""
    path = _file(tmp_path, _golden("sim_teleop_pair"))
    assert load_bindings(path) == {
        "sim_so101_follower": {"robot_id": "sim-follower-1", "connect_mode": "configure", "on_exit": "rest"},
        "sim_so101_leader": {"robot_id": "sim-leader-1"},
    }


@pytest.mark.parametrize("name", sorted(path.stem for path in GOLDEN.glob("*.yaml")))
def test_every_file_serve_writes_reads_back(tmp_path: Path, name: str) -> None:
    settings = _golden_settings(tmp_path, name)
    assert settings.isolate is True
    assert settings.robots
    assert settings.devices is not None


@pytest.mark.parametrize(("text", "message"), [
    ("- robots\n", "must start with `robots:`"),
    ("run: [isolate]\n", "`run:` must hold"),
    ("run: {isolate: yes please}\n", "`run.isolate` must be true or false"),
    ("run: {robot_type: Not A Type}\n", "`run.robot_type` must be a robot type"),
    ("run: {robot_type: 7}\n", "`run.robot_type` must be a robot type"),
    ("run: {peers: [leader]}\n", "`run.peers` must be"),
    ("run: {peers: {leader: {}}}\n", "`run.peers.leader` must hold `type:`"),
    ("run: {peers: {leader: {type: ../x}}}\n", "`run.peers.leader.type` must be a robot type"),
    ("devices: [wrist]\n", "`devices:` must be"),
    ("devices: {wrist: {kwargs: [1]}}\n", "`devices.wrist` must hold `kwargs:`"),
    ("devices: {wrist: 1}\n", "`devices.wrist` must hold `kwargs:`"),
    ("robots: {hf_so101_follower: {kwargs: [port]}}\n", "`hf_so101_follower.kwargs` must be"),
    ("run: {isolate: [true\n", "is not valid YAML"),
])
def test_a_file_of_the_wrong_shape_is_refused(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(BindingError, match=message.replace("[", r"\[").replace(".", r"\.")):
        load_run_settings(_file(tmp_path, text))


def test_this_machines_bindings_are_robot_settings_only() -> None:
    bind("hf_so101_leader", {"port": LEADER_PORT})
    assert machine_settings() == RunSettings(robots={"hf_so101_leader": {"port": LEADER_PORT}})


def test_isolate_applies_to_the_robot_and_every_peer() -> None:
    effective = apply_run_settings(_config(REPLAY), RunSettings(isolate=True))
    assert effective.robot.isolate is True
    assert [peer.isolate for peer in effective.also_uses] == [True]


def test_the_same_type_takes_its_settings_key_by_key(tmp_path: Path) -> None:
    settings = _golden_settings(tmp_path, "real_teleop_pair")
    effective = apply_run_settings(_config(TELEOP), settings, app_robots=["hf_so101_follower"])
    assert effective.robot.type == "hf_so101_follower"
    assert effective.robot.kwargs == {
        "port": FOLLOWER_PORT, "robot_id": "usb-5B3D050214", "use_default_calibration": True,
        "connect_mode": "configure", "on_exit": "rest",
    }
    leader = effective.also_uses[0]
    assert (leader.type, leader.kwargs) == ("hf_so101_leader", {
        "port": LEADER_PORT, "robot_id": "usb-5B3D048523", "use_default_calibration": True,
    })


def test_a_simulated_stand_in_replaces_the_type_and_its_settings(tmp_path: Path) -> None:
    config = _config(REPLAY)
    effective = apply_run_settings(config, _golden_settings(tmp_path, "sim_teleop_pair"), app_robots=REPLAY_ROBOTS)
    assert effective.robot.type == "sim_so101_follower"
    assert effective.robot.kwargs == {"robot_id": "sim-follower-1", "connect_mode": "configure", "on_exit": "rest"}
    leader = effective.also_uses[0]
    assert (leader.type, leader.kwargs, leader.required) == ("sim_so101_leader", {"robot_id": "sim-leader-1"}, False)
    assert config.robot.type == "hf_so101_follower"
    assert config.robot.kwargs == {"use_default_calibration": True, "max_relative_target": 10}
    assert config.also_uses[0].type == "hf_so101_leader"


def test_another_of_the_apps_robots_replaces_the_type_and_its_settings(tmp_path: Path) -> None:
    effective = apply_run_settings(_config(REPLAY), _golden_settings(tmp_path, "replay_al5d"), app_robots=REPLAY_ROBOTS)
    assert effective.robot.type == "lynxmotion_al5d"
    assert effective.robot.kwargs == {"port": "/dev/cu.usbserial-A9X1"}
    assert effective.also_uses == []


@pytest.mark.parametrize("robot_type", ["lynxmotion_al5d", "unitree_go2", "sim_so101_leader"])
def test_a_type_the_app_does_not_run_on_is_refused(robot_type: str) -> None:
    reason = f"this app doesn't run on {robot_type}: its robots are hf_so101_follower"
    with pytest.raises(RunSettingsError, match=reason):
        apply_run_settings(_config(TELEOP), RunSettings(robot_type=robot_type), app_robots=["hf_so101_follower"])


def test_a_stand_in_for_a_robot_the_app_does_not_run_on_is_refused() -> None:
    with pytest.raises(RunSettingsError, match="doesn't run on sim_so101_follower"):
        apply_run_settings(_config({"robot": {"type": "lynxmotion_al5d"}}),
                           RunSettings(robot_type="sim_so101_follower"), app_robots=["lynxmotion_al5d"])


def test_a_peer_may_only_become_a_stand_in_for_its_own_type() -> None:
    reason = "the app's leader can't be a sim_so101_follower: it is a hf_so101_leader"
    with pytest.raises(RunSettingsError, match=reason):
        apply_run_settings(_config(TELEOP), RunSettings(peers={"leader": "sim_so101_follower"}))
    with pytest.raises(RunSettingsError, match="this app uses no robot named helper"):
        apply_run_settings(_config(TELEOP), RunSettings(peers={"helper": "sim_so101_leader"}))
    effective = apply_run_settings(_config(TELEOP), RunSettings(
        peers={"leader": "sim_so101_leader"}, robots={"sim_so101_leader": {"robot_id": "sim-leader-2"}},
    ))
    leader = effective.also_uses[0]
    assert (leader.type, leader.kwargs) == ("sim_so101_leader", {"robot_id": "sim-leader-2"})


def test_a_peer_the_run_leaves_out_reads_as_null(tmp_path: Path) -> None:
    text = "run:\n  peers:\n    leader: null\n    helper: {type: lynxmotion_al5d}\n"
    settings = load_run_settings(_file(tmp_path, text))
    assert settings == RunSettings(peers={"helper": "lynxmotion_al5d"}, left_out=frozenset({"leader"}))


def test_a_peer_the_run_leaves_out_is_dropped_and_a_required_one_is_refused() -> None:
    left_out = RunSettings(left_out=frozenset({"leader"}), robots={"hf_so101_leader": {"port": LEADER_PORT}})
    effective = apply_run_settings(_config(REPLAY), left_out)
    assert effective.also_uses == []
    assert effective.robot.type == "hf_so101_follower"
    with pytest.raises(RunSettingsError, match="the app needs its leader, so the run can't leave it out"):
        apply_run_settings(_config(TELEOP), left_out)
    with pytest.raises(RunSettingsError, match="this app uses no robot named helper"):
        apply_run_settings(_config(REPLAY), RunSettings(left_out=frozenset({"helper"})))


def test_a_peer_of_the_same_type_takes_its_settings_by_type() -> None:
    effective = apply_run_settings(_config(TELEOP), RunSettings(robots={"hf_so101_leader": {"port": LEADER_PORT}}))
    assert effective.robot.kwargs == {"use_default_calibration": True}
    assert effective.also_uses[0].kwargs == {"use_default_calibration": True, "port": LEADER_PORT}


def test_devices_take_their_settings_and_an_optional_camera_not_named_is_left_out() -> None:
    effective = apply_run_settings(_config(SEEN), RunSettings(devices={"camera": {"device_index": 3}}))
    assert [(dev.name, dev.kwargs) for dev in effective.devices] == [
        ("camera", {"device_index": 3}),
        ("mic", {}),                       # not a camera: the run settings map cameras only
    ]


def test_a_required_camera_not_named_is_refused() -> None:
    with pytest.raises(RunSettingsError, match="no camera for the app's camera, which it needs"):
        apply_run_settings(_config(SEEN), RunSettings(devices={"side": {"device_index": 1}}))


def test_without_a_devices_section_no_device_is_left_out() -> None:
    effective = apply_run_settings(_config(SEEN), RunSettings(robots={"hf_so101_follower": {"port": FOLLOWER_PORT}}))
    assert [(dev.name, dev.kwargs) for dev in effective.devices] == [
        ("camera", {"device_index": 0}), ("mic", {}), ("side", {"device_index": 1}),
    ]


def test_changes_says_whether_the_settings_touch_the_app() -> None:
    config = _config(TELEOP)
    assert not RunSettings().changes(config)
    assert not RunSettings(robots={"lynxmotion_al5d": {"port": "/dev/x"}}).changes(config)
    assert RunSettings(robots={"hf_so101_leader": {"port": LEADER_PORT}}).changes(config)
    assert RunSettings(isolate=True).changes(config)
    assert RunSettings(devices={}).changes(config)
    assert RunSettings(left_out=frozenset({"leader"})).changes(config)


class _Seen(App):
    default_rate_hz = 100

    def setup(self) -> None:
        self.devices_seen = {name: dev.device_index for name, dev in self.robot.devices.items()}

    def loop(self) -> None:
        if self.tick >= 2:
            self.finish()


@pytest.fixture
def counting(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """An app on ``fake_arm`` (in this process) with a required and an optional camera, both ``CountingCamera``."""
    monkeypatch.setattr(CountingCamera, "built", 0)
    monkeypatch.setattr(CountingCamera, "opened", 0)
    real = device_registry.device_class
    monkeypatch.setattr(device_registry, "device_class", lambda t: CountingCamera if t == "camera" else real(t))
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump({
        "rate_hz": 100, "robot": {"type": "fake_arm", "isolate": False},
        "devices": [
            {"name": "wrist", "type": "camera", "required": False, "kwargs": {"device_index": 0}},
            {"name": "room", "type": "camera", "required": True, "kwargs": {"device_index": 1}},
        ],
    }))
    return path


def test_an_optional_camera_the_run_settings_do_not_name_is_never_opened(counting: Path) -> None:
    app = _Seen.from_config(counting, run_settings=RunSettings(devices={"room": {"device_index": 4}}))
    assert app.run() == 0
    assert app.devices_seen == {"room": 4}
    assert (CountingCamera.built, CountingCamera.opened) == (1, 1)


def test_a_required_camera_the_run_settings_do_not_name_fails_the_start(counting: Path) -> None:
    with pytest.raises(RunSettingsError, match="no camera for the app's room"):
        _Seen.from_config(counting, run_settings=RunSettings(devices={"wrist": {"device_index": 4}}))
    assert (CountingCamera.built, CountingCamera.opened) == (0, 0)


class _CountedLeader(FakeArm):
    built = 0

    def __init__(self, **kwargs: Any) -> None:
        type(self).built += 1
        super().__init__(name="counted_leader")
        self.kwargs = kwargs


class _Peers(App):
    default_rate_hz = 100

    def setup(self) -> None:
        self.peers_seen = sorted(self.peers)

    def loop(self) -> None:
        if self.tick >= 2:
            self.finish()


@pytest.fixture
def counted_leader(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """An app on ``fake_arm`` with an optional leader, ``counted_leader``, whose robot.yaml names a port."""
    monkeypatch.setattr(_CountedLeader, "built", 0)
    registry.register_adapter("counted_leader", _CountedLeader, cmd_port=6391, tel_port=6392, override=True)
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump({
        "rate_hz": 100, "robot": {"type": "fake_arm", "isolate": False},
        "also_uses": [{"name": "leader", "type": "counted_leader", "required": False, "isolate": False,
                       "kwargs": {"port": LEADER_PORT}}],
    }))
    yield path
    registry.unregister_adapter("counted_leader")


def test_an_optional_peer_the_run_leaves_out_is_never_built(
    counted_leader: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    settings = load_run_settings(_file(tmp_path, "run:\n  isolate: false\n  peers:\n    leader: null\n"))
    with caplog.at_level("INFO", logger="monorobot.sdk.app"):
        app = _Peers.from_config(counted_leader, run_settings=settings)
    assert "App: leader is left out of this run; running without it" in caplog.messages
    assert app.config.also_uses == []
    assert app.run() == 0
    assert (app.peers_seen, _CountedLeader.built) == ([], 0)

    app = _Peers.from_config(counted_leader)
    assert app.run() == 0
    assert (app.peers_seen, _CountedLeader.built) == (["leader"], 1)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record what ``monorobot start`` hands ``from_config`` and what that config becomes; the app never runs."""
    calls: list[dict[str, Any]] = []

    def from_config(cls, path, **kwargs):
        config = AppConfig.load(path)
        if kwargs.get("run_settings") is not None:
            config = apply_run_settings(config, kwargs["run_settings"])
        calls.append({"path": Path(path), "config": config, **kwargs})
        return SimpleNamespace(run=lambda: None)

    monkeypatch.setattr("monorobot.sdk.app.App.from_config", classmethod(from_config))
    return calls


def _replay(tmp_path: Path, *, manifest: bool) -> Path:
    """A replay app's folder: its robots come from manifest.json (an installed app) or pyproject.toml (a dev folder)."""
    folder = tmp_path / "replay"
    folder.mkdir()
    (folder / "main.py").write_text("from monorobot.sdk.app import App\n\n\nclass Replay(App):\n    pass\n")
    (folder / "robot.yaml").write_text(yaml.safe_dump(REPLAY))
    if manifest:
        Manifest(
            name="replay", version="0.1.0", compat=Compat(robots=REPLAY_ROBOTS, python=">=3.12", monorobot=">=0.2.0"),
            also_uses=[AlsoUses("leader", "hf_so101_leader", False)], schema=SCHEMA_ALSO_USES,
        ).save(folder / "manifest.json")
    else:
        (folder / "pyproject.toml").write_text(
            '[project]\nname = "replay"\n\n[tool.monorobot]\nrobots = ["lynxmotion_al5d"]\n'
        )
    return folder


@pytest.mark.parametrize("manifest", [True, False])
def test_start_runs_the_app_on_a_simulated_stand_in(tmp_path: Path, started: list, manifest: bool) -> None:
    folder = _replay(tmp_path, manifest=manifest)
    run_file = _file(tmp_path, _golden("sim_teleop_pair"))
    result = runner.invoke(cli_app, ["start", str(folder), "--binding", str(run_file)])
    assert result.exit_code == 0, result.output
    config = started[0]["config"]
    assert (config.robot.type, config.robot.isolate) == ("sim_so101_follower", True)
    assert config.robot.kwargs == {"robot_id": "sim-follower-1", "connect_mode": "configure", "on_exit": "rest"}
    assert (config.also_uses[0].type, config.also_uses[0].kwargs) == ("sim_so101_leader", {"robot_id": "sim-leader-1"})
    assert "Running it on sim_so101_follower (robot.yaml names hf_so101_follower)" in result.output
    assert "Running its leader on sim_so101_leader (robot.yaml names hf_so101_leader)" in result.output


@pytest.mark.parametrize("manifest", [True, False])
def test_start_runs_the_app_on_another_of_its_robots(tmp_path: Path, started: list, manifest: bool) -> None:
    folder = _replay(tmp_path, manifest=manifest)
    result = runner.invoke(cli_app, ["start", str(folder), "--binding", str(_file(tmp_path, _golden("replay_al5d")))])
    assert result.exit_code == 0, result.output
    assert started[0]["config"].robot.type == "lynxmotion_al5d"
    assert started[0]["config"].robot.kwargs == {"port": "/dev/cu.usbserial-A9X1"}
    assert started[0]["config"].also_uses == []
    assert "Leaving out its leader: this run has none" in result.output


def test_start_refuses_a_robot_the_app_does_not_run_on(tmp_path: Path, started: list) -> None:
    folder = _replay(tmp_path, manifest=True)
    run_file = _file(tmp_path, "run:\n  robot_type: unitree_go2\nrobots:\n  unitree_go2:\n    kwargs: {}\n")
    result = runner.invoke(cli_app, ["start", str(folder), "--binding", str(run_file)])
    assert result.exit_code == 2, result.output
    assert started == []
    reason = "this app doesn't run on unitree_go2: its robots are hf_so101_follower, lynxmotion_al5d"
    assert reason in result.output
    assert len([line for line in result.output.splitlines() if line.strip()]) == 1, result.output


def test_start_refuses_a_required_camera_the_run_leaves_out(tmp_path: Path, started: list) -> None:
    folder = tmp_path / "seen"
    folder.mkdir()
    (folder / "main.py").write_text("from monorobot.sdk.app import App\n\n\nclass Seen(App):\n    pass\n")
    (folder / "robot.yaml").write_text(yaml.safe_dump(SEEN))
    result = runner.invoke(cli_app, ["start", str(folder), "--binding", str(_file(tmp_path, "devices: {}\n"))])
    assert result.exit_code == 2, result.output
    assert "no camera for the app's camera, which it needs" in result.output
    assert started == []


def test_start_gives_a_peer_this_machines_settings_for_its_type(tmp_path: Path, started: list) -> None:
    folder = _replay(tmp_path, manifest=True)
    bind("hf_so101_leader", {"port": LEADER_PORT})
    # The app names no port for its follower, and start never guesses one.
    result = runner.invoke(cli_app, ["start", str(folder)])
    assert result.exit_code == 2
    assert "hf_so101_follower has no port set, and none is ever guessed" in " ".join(result.output.split())
    assert started == []
    bind("hf_so101_follower", {"port": FOLLOWER_PORT})
    result = runner.invoke(cli_app, ["start", str(folder)])
    assert result.exit_code == 0, result.output
    config = started[0]["config"]
    assert config.also_uses[0].kwargs == {"port": LEADER_PORT}
    assert config.robot.kwargs == {"use_default_calibration": True, "max_relative_target": 10, "port": FOLLOWER_PORT}
    assert f"Using this machine's hf_so101_leader settings for its leader: port={LEADER_PORT}" in result.output


class _Spawned(Exception):
    """Raised instead of starting the driver process."""


@pytest.fixture
def supervisors(monkeypatch: pytest.MonkeyPatch) -> list[AdapterSupervisor]:
    """The supervisor ``load_adapter(isolate=True)`` builds; it never starts a process."""
    built: list[AdapterSupervisor] = []

    def start(self: AdapterSupervisor) -> None:
        built.append(self)
        raise _Spawned

    monkeypatch.setattr(AdapterSupervisor, "start", start)
    return built


def _argv_value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_the_heartbeat_variable_reaches_the_drivers_argv(
    monkeypatch: pytest.MonkeyPatch, supervisors: list[AdapterSupervisor],
) -> None:
    monkeypatch.delenv("MONOROBOT_HEARTBEAT_INTERVAL_S", raising=False)
    with pytest.raises(_Spawned):
        registry.load_adapter("fake_arm", isolate=True)
    assert float(_argv_value(supervisors[-1]._build_argv(), "--heartbeat-timeout-s")) == pytest.approx(6.0)

    monkeypatch.setenv("MONOROBOT_HEARTBEAT_INTERVAL_S", "0.5")
    with pytest.raises(_Spawned):
        registry.load_adapter("fake_arm", isolate=True)
    assert float(_argv_value(supervisors[-1]._build_argv(), "--heartbeat-timeout-s")) == pytest.approx(1.5)

    with pytest.raises(_Spawned):
        registry.load_adapter("fake_arm", isolate=True, heartbeat_interval_s=1.0)
    assert float(_argv_value(supervisors[-1]._build_argv(), "--heartbeat-timeout-s")) == pytest.approx(3.0)


@pytest.mark.parametrize("value", ["", "0", "-1", "soon", "nan", "inf"])
def test_a_heartbeat_variable_that_is_not_a_time_is_ignored(
    monkeypatch: pytest.MonkeyPatch, supervisors: list[AdapterSupervisor], value: str,
) -> None:
    monkeypatch.setenv("MONOROBOT_HEARTBEAT_INTERVAL_S", value)
    with pytest.raises(_Spawned):
        registry.load_adapter("fake_arm", isolate=True)
    assert float(_argv_value(supervisors[-1]._build_argv(), "--heartbeat-timeout-s")) == pytest.approx(6.0)


def test_drivers_get_at_least_the_ready_time_serve_gives(
    monkeypatch: pytest.MonkeyPatch, supervisors: list[AdapterSupervisor],
) -> None:
    monkeypatch.delenv("MONOROBOT_DRIVER_READY_TIMEOUT_S", raising=False)
    with pytest.raises(_Spawned):
        registry.load_adapter("fake_arm", isolate=True)
    assert supervisors[-1].ready_timeout_s == 30.0
    assert DeviceSupervisor(device_module="m", device_class="C", device_name="d").ready_timeout_s == 30.0

    monkeypatch.setenv("MONOROBOT_DRIVER_READY_TIMEOUT_S", "45")
    with pytest.raises(_Spawned):
        registry.load_adapter("fake_arm", isolate=True)
    assert supervisors[-1].ready_timeout_s == 45.0
    assert DeviceSupervisor(device_module="m", device_class="C", device_name="d").ready_timeout_s == 45.0
    with pytest.raises(_Spawned):
        registry.load_adapter("fake_arm", isolate=True, ready_timeout_s=3.0)
    assert supervisors[-1].ready_timeout_s == 3.0
