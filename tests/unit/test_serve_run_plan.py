"""Unit tests for ``monorobot.serve.run_plan``: the run checks in order, and the run settings file.

``MONOROBOT_SIM_ONLY=1`` stays set for every test; the ``past`` fixture lifts the interlock in the logic modules only.
"""

from __future__ import annotations

import inspect
import json
import os
import platform
import stat
import sys
from pathlib import Path
from typing import Any

import pytest
from ruamel.yaml import YAML

from monorobot import __version__, proc
from monorobot.detect.holders import Holder
from monorobot.detect.serial_open import PortBusy
from monorobot.detect.store import RobotStore, StoredRobot
from monorobot.hal.adapters.hf_so101.follower import connect_mode_value, rest_pose_value
from monorobot.hal.adapters.sim_so101 import _state
from monorobot.hal.registry import get_adapter_class
from monorobot.packaging.envs import AppEnv
from monorobot.packaging.install import INSTALL_RECORD
from monorobot.packaging.manifest import SCHEMA_ALSO_USES, AlsoUses, ApiKeySlot, Compat, Manifest, Permissions
from monorobot.paths import apps_root, monorobot_home
from monorobot.sdk.app_config import AppConfig
from monorobot.sdk.bindings import apply_run_settings, load_bindings, load_run_settings
from monorobot.serve.api import ApiError
from monorobot.serve.deps import ServeDeps
from monorobot.serve.robots import RobotsService
from monorobot.serve.role_check import PortChecks
from monorobot.serve.run_plan import (
    ActiveRun,
    CameraUse,
    KeyUse,
    RunPlan,
    RunRobot,
    new_run_id,
    plan_run,
    runs_dir,
    settings_yaml,
    write_run_settings,
)
from tests.unit.feetech_fakes import follower, leader
from tests.unit.usb_fakes import (
    HOLDER_PROGRAM,
    FakeProber,
    FakeProc,
    another_program_holding,
    arm_device,
    hold,
    holders_found_here,
    past_the_interlock,
)

pytestmark = pytest.mark.unit

GOLDEN = Path(__file__).parent / "fixtures" / "run_settings"
GOLDEN_FILES = (
    "real_teleop_pair", "sim_teleop_pair", "replay_al5d", "camera_mapping", "holding_follower",
    "seed_file", "seed_copy", "seed_default",
)
START = 1_791_800_000_000
RUN_ID = "r_0123456789ab"
FOLLOWER_SERIAL = "5B3D050214"
LEADER_SERIAL = "5B3D048523"
FOLLOWER_ID = f"usb-{FOLLOWER_SERIAL}"
LEADER_ID = f"usb-{LEADER_SERIAL}"
FOLLOWER_PORT = "/dev/cu.usbmodem5B3D0502141"
LEADER_PORT = "/dev/cu.usbmodem5B3D0485231"
AL5D_PORT = "/dev/cu.usbserial-A9X1"
REST_POSE = [0.0, -100.0, 95.0, 70.0, 0.0]

TELEOP_YAML = """\
rate_hz: 60
robot:
  type: hf_so101_follower
  isolate: true
  kwargs: {use_default_calibration: true}
also_uses:
  - name: leader
    type: hf_so101_leader
    required: true
    isolate: true
    kwargs: {use_default_calibration: true}
"""
REPLAY_YAML = """\
rate_hz: 30
robot:
  type: hf_so101_follower
  kwargs: {use_default_calibration: true, max_relative_target: 10}
also_uses:
  - name: leader
    type: hf_so101_leader
    required: false
"""
WAVE_YAML = """\
robot:
  type: hf_so101_follower
  kwargs: {use_default_calibration: true}
devices:
  - {name: camera, type: camera, required: false, kwargs: {device_index: 0}}
"""
SEEN_YAML = """\
robot:
  type: hf_so101_follower
devices:
  - {name: camera, type: camera, required: true, kwargs: {device_index: 0}}
  - {name: mic, type: microphone, required: false}
  - {name: side, type: camera, required: false, kwargs: {device_index: 1}}
"""
AL5D_YAML = """\
robot:
  type: lynxmotion_al5d
  kwargs: {port: /dev/ttyUSB0}
"""


def install(
    name: str, robot_yaml: str, robots: list[str], *, also: list[AlsoUses] | None = None,
    monorobot: str = ">=0.2.0", files: tuple[str, ...] = ("main.py", "robot.yaml"),
    api_keys: list[ApiKeySlot] | None = None,
) -> Path:
    folder = apps_root() / name
    folder.mkdir(parents=True)
    manifest = Manifest(
        name=name, version="0.1.0", compat=Compat(robots=robots, python=">=3.12", monorobot=monorobot),
        also_uses=list(also or []), schema=SCHEMA_ALSO_USES if also else "monorobot/1.0",
        api_keys=list(api_keys or []), permissions=Permissions(network=bool(api_keys)),
    )
    manifest.save(folder / "manifest.json")
    if "main.py" in files:
        (folder / "main.py").write_text("from monorobot import App\n")
    if "robot.yaml" in files:
        (folder / "robot.yaml").write_text(robot_yaml)
    (folder / INSTALL_RECORD).write_text(json.dumps({
        "schema": "monorobot-install/1", "source": "store", "owner": "convex-robotics", "version": "0.1.0",
        "via": "app",
    }))
    return folder


def install_teleop() -> Path:
    return install("teleop", TELEOP_YAML, ["hf_so101_follower"], also=[AlsoUses("leader", "hf_so101_leader", True)])


def install_replay() -> Path:
    return install("replay", REPLAY_YAML, ["hf_so101_follower", "lynxmotion_al5d"],
                   also=[AlsoUses("leader", "hf_so101_leader", False)])


class FakeBus:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def publish(self, topic: str, data: dict[str, Any]) -> None:
        self.events.append((topic, data))


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.store = RobotStore()
        self.bus = FakeBus()
        self.prober = FakeProber()
        self.robots = RobotsService(
            self.bus, self.store, ServeDeps(clock_ms=lambda: START, open_serial=self.prober.open_serial),
        )
        self.env = AppEnv("ready", key="0123456789ab", built_at=START, path=tmp_path / "env")
        self.busy_ports: set[str] = set()
        self.roles: dict[str, str | None] = {}
        self.freed: list[str] = []
        self.probed: list[str] = []
        self.environ = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path / "home"), "MONOROBOT_SIM_ONLY": "1"}


    def sim(self, robot_id: str, slug: str, *, connected: bool = True, **fields: Any) -> StoredRobot:
        fields.setdefault("role_source", "type")
        robot = StoredRobot(id=robot_id, type=slug, name=robot_id, via="sim",
                            added_at=START, last_seen_at=START, state_since=START, **fields)
        self.store.put(robot)
        if not connected:
            _state.update_state(_state.state_path(robot_id), {"type": slug, "connected": False})
        return robot

    def sim_pair(self) -> None:
        self.sim("sim-follower-1", "sim_so101_follower")
        self.sim("sim-leader-1", "sim_so101_leader")

    def usb(
        self, robot_id: str, slug: str, port: str, *, serial: str | None = None, location: str = "20-1.2",
        connected: bool = True, **fields: Any,
    ) -> StoredRobot:
        fields.setdefault("role_source", "type")
        robot = StoredRobot(
            id=robot_id, type=slug, name=robot_id, via="usb", port=port,
            usb={"serial_number": serial, "vid": "1a86", "pid": "55d3", "location": location},
            added_at=START, last_seen_at=START, state_since=START, **fields,
        )
        self.store.put(robot)
        self.robots.set_connected(robot_id, connected)
        return robot

    def real_pair(self) -> None:
        self.usb(FOLLOWER_ID, "hf_so101_follower", FOLLOWER_PORT, serial=FOLLOWER_SERIAL)
        self.usb(LEADER_ID, "hf_so101_leader", LEADER_PORT, serial=LEADER_SERIAL, location="20-1.3")


    def port_free(self, device: str) -> bool:
        self.freed.append(device)
        return device not in self.busy_ports

    def probe_role(self, robot: StoredRobot) -> str | None:
        self.probed.append(robot.id)
        return self.roles.get(robot.id)


    def plan(self, app: str = "teleop", robot_id: str = "sim-follower-1", also: dict[str, Any] | None = None,
             **kwargs: Any) -> RunPlan:
        kwargs.setdefault("port_free", self.port_free)
        kwargs.setdefault("probe_role", self.probe_role)
        kwargs.setdefault("envs", lambda name: self.env)
        kwargs.setdefault("environ", self.environ)
        kwargs.setdefault("run_id", RUN_ID)
        return plan_run(app, robot_id, also, robots=self.robots, **kwargs)

    def refused(self, *args: Any, **kwargs: Any) -> tuple[int, str, Any]:
        with pytest.raises(ApiError) as caught:
            self.plan(*args, **kwargs)
        error = caught.value
        return error.status, error.code, error.info

    def detail(self, *args: Any, **kwargs: Any) -> str:
        with pytest.raises(ApiError) as caught:
            self.plan(*args, **kwargs)
        return caught.value.detail


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    return World(tmp_path)


@pytest.fixture
def past(monkeypatch: pytest.MonkeyPatch) -> None:
    past_the_interlock(monkeypatch, "monorobot.serve.run_plan")


def calibration(tmp_path: Path, folder: str, name: str) -> Path:
    path = tmp_path / "calibration" / folder / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"shoulder_pan": {"id": 1, "homing_offset": 12}}))
    return path


def test_a_simulated_teleop_pair_plans_a_run(world: World) -> None:
    folder = install_teleop()
    world.sim_pair()
    plan = world.plan(also={"leader": "sim-leader-1"})
    assert (plan.run_id, plan.app, plan.key, plan.version) == (RUN_ID, "teleop", "convex-robotics/teleop", "0.1.0")
    assert (plan.app_dir, plan.env_state, plan.python) == (folder, "ready", world.tmp_path / "env" / "bin" / "python")
    assert plan.data_dir == monorobot_home() / "data" / "teleop"
    assert not plan.data_dir.exists()
    main, peer = plan.robot, plan.peers["leader"]
    assert (main.role, main.robot_id, main.type, main.app_type) == (
        "main", "sim-follower-1", "sim_so101_follower", "hf_so101_follower")
    assert (peer.role, peer.robot_id, peer.type, peer.app_type) == (
        "leader", "sim-leader-1", "sim_so101_leader", "hf_so101_leader")
    assert (main.stop_effect, peer.stop_effect) == ("holds", "released")
    assert (plan.connect_mode, plan.cameras) == ("configure", ())
    assert plan.robots == (main, peer)
    assert plan.argv() == [
        str(world.tmp_path / "env" / "bin" / "python"), "-m", "monorobot", "start", "teleop",
        "--binding", str(runs_dir() / f"{RUN_ID}.binding.yaml"), "--watch-stdin",
    ]
    assert world.freed == [] and world.probed == []


def test_a_stale_environment_passes_and_is_rebuilt_first(world: World) -> None:
    install_teleop()
    world.sim_pair()
    world.env = AppEnv("stale", key="0123456789ab", path=world.tmp_path / "old-env")
    plan = world.plan()
    assert (plan.env_state, plan.python) == ("stale", None)
    with pytest.raises(ValueError, match="stale"):
        plan.argv()
    new = world.tmp_path / "new-env" / "bin" / "python"
    assert plan.argv(new)[0] == str(new)


def test_run_ids_are_r_and_twelve_lowercase_hex() -> None:
    ids = {new_run_id() for _ in range(50)}
    assert len(ids) == 50
    assert all(len(i) == 14 and i.startswith("r_") and all(c in "0123456789abcdef" for c in i[2:]) for i in ids)


def test_the_app_checks(world: World) -> None:
    world.sim_pair()
    assert world.refused("teleop")[:2] == (404, "not_installed")
    assert world.refused("Not-An-App!")[:2] == (404, "not_installed")

    folder = install_teleop()
    (folder / "main.py").unlink()
    assert world.refused()[:2] == (409, "app_broken")
    assert "main.py is missing" in world.detail()
    (folder / "main.py").write_text("")
    (folder / "robot.yaml").write_text("robot: [not, a, mapping")
    assert world.refused()[:2] == (409, "app_broken")
    (folder / "robot.yaml").write_text(TELEOP_YAML)
    (folder / "manifest.json").write_text("{")
    assert world.refused()[:2] == (409, "app_broken")

    install("future", WAVE_YAML, ["hf_so101_follower"], monorobot=">=99.0.0")
    assert world.refused("future")[:2] == (409, "needs_update")
    assert __version__ in world.detail("future")


@pytest.mark.parametrize("state", ["missing", "building", "failed"])
def test_an_environment_that_isnt_set_up_is_env_missing(state: str, world: World) -> None:
    install_teleop()
    world.sim_pair()
    world.env = AppEnv(state)
    assert world.refused() == (409, "env_missing", {"name": "teleop", "state": state})


def test_also_names_a_robot_the_app_uses(world: World) -> None:
    install_teleop()
    world.sim_pair()
    status, code, _ = world.refused(also={"helper": "sim-leader-1"})
    assert (status, code) == (400, "bad_request")
    assert world.detail(also={"helper": "sim-leader-1"}).startswith("$.also.helper:")
    assert world.refused(also={"leader": 7})[:2] == (400, "bad_request")
    assert world.plan(also={"leader": None}).peers["leader"].robot_id == "sim-leader-1"


def test_unknown_robots(world: World) -> None:
    install_teleop()
    world.sim_pair()
    assert world.refused(robot_id="sim-follower-9")[:2] == (404, "robot_unknown")
    assert world.refused(also={"leader": "sim-leader-9"})[:2] == (404, "robot_unknown")


def test_under_the_interlock_only_simulated_robots_run(world: World) -> None:
    install_teleop()
    world.sim_pair()
    world.real_pair()
    for robot_id, also, refused in ((FOLLOWER_ID, None, FOLLOWER_ID),
                                    ("sim-follower-1", {"leader": LEADER_ID}, LEADER_ID)):
        with pytest.raises(ApiError) as caught:
            world.plan(robot_id=robot_id, also=also)
        assert (caught.value.status, caught.value.code, caught.value.detail) == (409, "robot_not_runnable", "sim only")
        assert caught.value.info == {"robot_id": refused}
    assert world.freed == [] and world.probed == []


def test_offline_robots(world: World) -> None:
    install_teleop()
    world.sim("sim-follower-1", "sim_so101_follower", connected=False)
    world.sim("sim-leader-1", "sim_so101_leader")
    assert world.refused(also={"leader": "sim-leader-1"}) == (409, "robot_offline", {"robot_id": "sim-follower-1"})
    world.sim("sim-follower-2", "sim_so101_follower")
    world.sim("sim-leader-2", "sim_so101_leader", connected=False)
    assert world.refused(robot_id="sim-follower-2", also={"leader": "sim-leader-2"}) == (
        409, "robot_offline", {"robot_id": "sim-leader-2"})


def _on(monkeypatch: pytest.MonkeyPatch, system: str, machine: str, python: tuple[int, int] = (3, 12)) -> None:
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr("monorobot.robot_types._schema.environment_python", lambda: python)


def test_a_robot_that_cant_run_here(world: World, past: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, "Darwin", "arm64")
    install("fr3-wave", AL5D_YAML.replace("lynxmotion_al5d", "franka_fr3"), ["franka_fr3"])
    world.store.put(StoredRobot(id="net-fr3-local", type="franka_fr3", name="FR3", via="address",
                                host="fr3.local"))
    assert world.refused("fr3-wave", "net-fr3-local") == (
        409, "robot_not_runnable", {"robot_id": "net-fr3-local"})
    assert world.detail("fr3-wave", "net-fr3-local") != "sim only"


def test_a_peer_that_cant_run_here_is_the_robot_named(
    world: World, past: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, "Darwin", "arm64")
    install("fr3-pair", TELEOP_YAML.replace("hf_so101_leader", "franka_fr3"), ["hf_so101_follower"],
            also=[AlsoUses("leader", "franka_fr3", True)])
    world.sim("sim-follower-1", "sim_so101_follower")
    world.store.put(StoredRobot(id="net-fr3-local", type="franka_fr3", name="FR3", via="address",
                                host="fr3.local"))
    assert world.refused("fr3-pair", "sim-follower-1", {"leader": "net-fr3-local"}) == (
        409, "robot_not_runnable", {"robot_id": "net-fr3-local"})
    assert world.freed == [] and world.probed == []


PEPPER_YAML = """\
rate_hz: 10
robot:
  type: softbank_pepper
  isolate: true
  kwargs: {ip: 10.9.9.9, joint_speed: 0.1, posture_speed: 0.1}
"""


def _pepper(world: World, *, host: str = "192.168.1.40", net_port: int | None = None) -> StoredRobot:
    robot = StoredRobot(id="net-pepper", type="softbank_pepper", name="Pepper", via="address", host=host,
                        net_port=net_port, role_source="type", added_at=START, last_seen_at=START, state_since=START)
    world.store.put(robot)
    return robot


class _Answers:
    def __init__(self, *silent: str) -> None:
        self.silent, self.tried = set(silent), []

    def __call__(self, host: str, port: int, timeout: float) -> None:
        self.tried.append((host, port, timeout))
        if host in self.silent:
            raise OSError("timed out")


def test_pepper_by_address_is_runnable_and_runs_with_its_host_and_port(world: World, past: None) -> None:
    install("receptionist", PEPPER_YAML, ["softbank_pepper"])
    _pepper(world)
    payload = world.robots.payload("net-pepper")
    assert payload["runnable"] is True and payload["connected"] is True
    answers = _Answers()
    plan = world.plan("receptionist", "net-pepper", tcp_connect=answers)
    assert answers.tried == [("192.168.1.40", 9559, 1.0)]
    assert plan.robot.kwargs == {"ip": "192.168.1.40", "port": 9559}
    assert plan.settings["robots"]["softbank_pepper"]["kwargs"] == {"ip": "192.168.1.40", "port": 9559}
    _pepper(world, net_port=9503)
    assert world.plan("receptionist", "net-pepper", tcp_connect=_Answers()).robot.kwargs["port"] == 9503


def test_pepper_that_does_not_answer_is_offline_with_the_reason(world: World, past: None) -> None:
    install("receptionist", PEPPER_YAML, ["softbank_pepper"])
    _pepper(world, host="10.0.0.9")
    with pytest.raises(ApiError) as caught:
        world.plan("receptionist", "net-pepper", tcp_connect=_Answers("10.0.0.9"))
    error = caught.value
    assert (error.status, error.code) == (409, "robot_offline")
    assert error.message == "Nothing answered at 10.0.0.9. Check that Pepper is on and on this network."
    assert error.info == {"robot_id": "net-pepper", "host": "10.0.0.9", "net_port": 9559, "reason": "no_answer"}


def test_the_answer_check_comes_just_before_the_key_check(world: World, past: None) -> None:
    install("receptionist", PEPPER_YAML, ["softbank_pepper"],
            api_keys=[ApiKeySlot(name="model", providers=["openrouter"], required=True)])
    _pepper(world, host="10.0.0.9")
    assert world.refused("receptionist", "net-pepper", tcp_connect=_Answers("10.0.0.9"))[1] == "robot_offline"
    assert world.refused("receptionist", "net-pepper", tcp_connect=_Answers())[1] == "needs_api_key"


def test_pepper_by_address_still_refuses_under_sim_only(world: World) -> None:
    install("receptionist", PEPPER_YAML, ["softbank_pepper"])
    _pepper(world)
    assert world.robots.payload("net-pepper")["runnable"] is False
    answers = _Answers()
    assert world.refused("receptionist", "net-pepper", tcp_connect=answers) == (
        409, "robot_not_runnable", {"robot_id": "net-pepper"})
    assert answers.tried == []


def test_pepper_and_the_network_arms_name_their_address_arguments() -> None:
    from monorobot.detect.types import ROBOT_TYPES

    named = {slug for slug, rt in ROBOT_TYPES.items() if rt.address_kwargs is not None}
    arms = {slug for slug in ROBOT_TYPES if slug.startswith("universal_robots_")}
    ufactory = {slug for slug, rt in ROBOT_TYPES.items() if rt.family == "ufactory_xarm"}
    assert len(arms) == 9
    assert ufactory == {"ufactory_xarm5", "ufactory_xarm6", "ufactory_xarm7", "ufactory_lite6", "ufactory_850"}
    host_only = {"franka_fr3", "franka_panda", "unitree_go2", "unitree_go2w", "unitree_g1_29dof",
                 "unitree_g1_23dof", "unitree_r1", "kinova_gen3_7dof", "kinova_gen3_6dof",
                 "trossen_wxai", "trossen_wxai_leader", "rainbow_rby1_a", "rainbow_rby1_m"}
    assert named == {"softbank_pepper", "aldebaran_nao6", "pollen_reachy_mini"} | arms | ufactory | host_only
    assert ROBOT_TYPES["softbank_pepper"].address_kwargs == ROBOT_TYPES["aldebaran_nao6"].address_kwargs == (
        "ip", "port")
    by_host = arms | ufactory | {"pollen_reachy_mini"}
    assert {ROBOT_TYPES[slug].address_kwargs for slug in by_host} == {("host", "net_port")}
    assert {ROBOT_TYPES[slug].default_net_port for slug in ufactory} == {502}
    assert ROBOT_TYPES["pollen_reachy_mini"].default_net_port == 8000
    assert {ROBOT_TYPES[slug].address_kwargs for slug in host_only} == {("host",)}
    assert {ROBOT_TYPES[slug].default_net_port for slug in host_only} == {None}


XARM_YAML = """\
rate_hz: 10
robot:
  type: ufactory_xarm6
  isolate: true
  kwargs: {host: 10.9.9.9, max_speed: 0.2}
"""


def test_an_xarm_by_address_runs_with_its_host_and_the_control_port(world: World, past: None) -> None:
    install("pick", XARM_YAML, ["ufactory_xarm6"])
    world.store.put(StoredRobot(id="net-xarm", type="ufactory_xarm6", name="xArm 6", via="address",
                                host="192.168.1.208", net_port=None, role_source="type", added_at=START,
                                last_seen_at=START, state_since=START))
    assert world.robots.payload("net-xarm")["runnable"] is True
    answers = _Answers()
    plan = world.plan("pick", "net-xarm", tcp_connect=answers)
    assert answers.tried == [("192.168.1.208", 502, 1.0)]
    assert plan.robot.kwargs == {"host": "192.168.1.208", "net_port": 502}


HOST_ONLY_YAML = """\
rate_hz: 10
robot:
  type: {slug}
  isolate: true
"""

# Each robot added by its host alone, and a computer it works on.
HOST_ONLY = [
    ("unitree_go2", "Darwin", "arm64"), ("unitree_go2w", "Linux", "x86_64"), ("unitree_g1_29dof", "Darwin", "arm64"),
    ("unitree_g1_23dof", "Linux", "x86_64"), ("unitree_r1", "Darwin", "arm64"), ("franka_fr3", "Linux", "x86_64"),
    ("franka_panda", "Linux", "x86_64"),
]


def _host_kwargs(slug: str) -> dict[str, Any]:
    """The host, and for a Unitree robot ``interface: None`` so robot.yaml can't point the run at another robot."""
    return {"host": "192.168.123.161", **({"interface": None} if slug.startswith("unitree_") else {})}


def _by_host(world: World, slug: str, host: str = "192.168.123.161", net_port: int | None = None) -> StoredRobot:
    robot = StoredRobot(id="net-robot", type=slug, name="Robot", via="address", host=host, net_port=net_port,
                        role_source="type", added_at=START, last_seen_at=START, state_since=START)
    world.store.put(robot)
    return robot


@pytest.mark.parametrize(("slug", "system", "machine"), HOST_ONLY)
def test_a_robot_added_by_its_host_runs_with_the_host_alone_and_nothing_is_tried(
    slug: str, system: str, machine: str, world: World, past: None, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _on(monkeypatch, system, machine)
    install("walk", HOST_ONLY_YAML.format(slug=slug), [slug])
    _by_host(world, slug)
    assert world.robots.payload("net-robot")["runnable"] is True
    answers = _Answers("192.168.123.161")
    with caplog.at_level("INFO", logger="monorobot.serve"):
        plan = world.plan("walk", "net-robot", tcp_connect=answers)
    assert answers.tried == []
    assert "net-robot at 192.168.123.161: checked by the driver when it connects" in caplog.text
    assert plan.robot.kwargs == _host_kwargs(slug)
    assert plan.settings["robots"][slug]["kwargs"] == _host_kwargs(slug)
    settings = load_run_settings(write_run_settings(plan))
    assert settings.robots[slug] == _host_kwargs(slug)


@pytest.mark.parametrize(("slug", "system", "machine"), HOST_ONLY)
def test_the_app_starts_its_driver_with_the_window_s_host(
    slug: str, system: str, machine: str, world: World, past: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, system, machine)
    folder = install("walk", HOST_ONLY_YAML.format(slug=slug) + "  kwargs: {host: 10.9.9.9}\n", [slug])
    _by_host(world, slug)
    plan = world.plan("walk", "net-robot", tcp_connect=_Answers())
    config = AppConfig.load(folder / "robot.yaml")
    effective = apply_run_settings(config, load_run_settings(write_run_settings(plan)), app_robots=[slug])
    assert (effective.robot.type, effective.robot.kwargs) == (slug, _host_kwargs(slug))
    inspect.signature(get_adapter_class(slug)).bind(**effective.robot.kwargs)


@pytest.mark.parametrize(("slug", "system", "machine"), [row for row in HOST_ONLY if row[0].startswith("unitree_")])
def test_an_interface_in_the_app_s_robot_yaml_never_beats_the_window_s_host(
    slug: str, system: str, machine: str, world: World, past: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Unitree driver given both joins DDS on ``interface``, which would drive whatever robot answers there."""
    _on(monkeypatch, system, machine)
    folder = install("walk", HOST_ONLY_YAML.format(slug=slug) + "  kwargs: {interface: en9, dds_domain: 3}\n",
                     [slug])
    _by_host(world, slug)
    plan = world.plan("walk", "net-robot", tcp_connect=_Answers())
    config = AppConfig.load(folder / "robot.yaml")
    effective = apply_run_settings(config, load_run_settings(write_run_settings(plan)), app_robots=[slug])
    assert effective.robot.kwargs == {"host": "192.168.123.161", "interface": None, "dds_domain": 3}
    driver = get_adapter_class(slug)(**effective.robot.kwargs)
    assert (driver.host, driver.interface, driver.dds_domain) == ("192.168.123.161", None, 3)


def test_a_port_stored_by_hand_never_reaches_a_host_only_driver(
    world: World, past: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, "Darwin", "arm64")
    install("walk", HOST_ONLY_YAML.format(slug="unitree_go2"), ["unitree_go2"])
    _by_host(world, "unitree_go2", net_port=8082)
    answers = _Answers()
    assert world.plan("walk", "net-robot", tcp_connect=answers).robot.kwargs == _host_kwargs("unitree_go2")
    assert answers.tried == []


@pytest.mark.parametrize(("slug", "system", "machine", "python"), [
    # cyclonedds has no wheel for the Go2's own computer, nor for Python 3.14.
    ("unitree_go2", "Linux", "arm64", (3, 12)),
    ("unitree_g1_29dof", "Darwin", "arm64", (3, 14)),
    # The Panda runs on Linux x86_64 only.
    ("franka_panda", "Darwin", "arm64", (3, 12)),
])
def test_a_host_only_robot_where_its_driver_does_not_work_is_not_runnable(
    slug: str, system: str, machine: str, python: tuple[int, int], world: World, past: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, system, machine, python)
    install("walk", HOST_ONLY_YAML.format(slug=slug), [slug])
    _by_host(world, slug)
    assert world.robots.payload("net-robot")["runnable"] is False
    answers = _Answers()
    assert world.refused("walk", "net-robot", tcp_connect=answers) == (
        409, "robot_not_runnable", {"robot_id": "net-robot"})
    assert answers.tried == []


def test_a_host_only_robot_still_refuses_under_sim_only(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, "Darwin", "arm64")
    install("walk", HOST_ONLY_YAML.format(slug="unitree_go2"), ["unitree_go2"])
    _by_host(world, "unitree_go2")
    assert world.robots.payload("net-robot")["runnable"] is False
    answers = _Answers()
    assert world.refused("walk", "net-robot", tcp_connect=answers) == (
        409, "robot_not_runnable", {"robot_id": "net-robot"})
    assert answers.tried == []


REACHY_YAML = """\
rate_hz: 10
robot:
  type: pollen_reachy_mini
  isolate: true
"""


def test_a_reachy_mini_by_address_runs_with_its_host_and_the_daemons_port(world: World, past: None) -> None:
    install("nod", REACHY_YAML, ["pollen_reachy_mini"])
    world.store.put(StoredRobot(id="net-reachy", type="pollen_reachy_mini", name="Reachy Mini", via="address",
                                host="localhost", net_port=None, role_source="type", added_at=START,
                                last_seen_at=START, state_since=START))
    assert world.robots.payload("net-reachy")["runnable"] is True
    answers = _Answers()
    plan = world.plan("nod", "net-reachy", tcp_connect=answers)
    assert answers.tried == [("localhost", 8000, 1.0)]
    assert plan.robot.kwargs == {"host": "localhost", "net_port": 8000}


def test_setup_role_and_calibration_refuse_and_driver_never_does(
    world: World, monkeypatch: pytest.MonkeyPatch, past: None,
) -> None:
    install_teleop()
    unsure = {"role": "unsure", "rule": None}
    world.sim("sim-follower-1", "sim_so101_follower", role_source="probe", detection=unsure)
    world.sim("sim-leader-1", "sim_so101_leader")
    assert world.refused() == (409, "robot_needs_setup", {"robot_id": "sim-follower-1", "reason": "role"})
    world.store.update("sim-follower-1", state="holding")
    assert world.robots.payload("sim-follower-1")["setup"] is None
    assert world.refused()[1:] == ("robot_needs_setup", {"robot_id": "sim-follower-1", "reason": "role"})
    world.store.update("sim-follower-1", role_source="user", state="rest")

    world.robots.driver_setup = lambda robot: {"reason": "driver", "job_id": None}
    assert world.robots.setup_reason("sim-follower-1") == "driver"
    assert world.plan().robot.robot_id == "sim-follower-1"

    world.robots.driver_setup = None
    monkeypatch.setattr("monorobot.serve.robots._PACKAGED_CALIBRATIONS", world.tmp_path / "none")
    world.real_pair()
    assert world.refused(robot_id=FOLLOWER_ID, also={"leader": LEADER_ID}) == (
        409, "robot_needs_setup", {"robot_id": FOLLOWER_ID, "reason": "calibration"})


def test_the_main_robot_must_be_one_of_the_apps(world: World) -> None:
    install("arm-only", AL5D_YAML, ["lynxmotion_al5d"])
    install_teleop()
    world.sim_pair()
    assert world.refused("arm-only") == (409, "wrong_robot", {"robots": ["lynxmotion_al5d"]})
    world.sim("sim-leader-2", "sim_so101_leader")
    assert world.refused("teleop", "sim-leader-2") == (409, "wrong_robot", {"robots": ["hf_so101_follower"]})


def test_two_robots_of_one_type_cant_share_a_run(world: World) -> None:
    both = ["hf_so101_follower", "hf_so101_leader"]
    install("mirror", REPLAY_YAML, both, also=[AlsoUses("leader", "hf_so101_leader", False)])
    world.sim("sim-leader-1", "sim_so101_leader")
    assert world.plan("mirror", "sim-leader-1").peers == {}
    world.sim("sim-leader-2", "sim_so101_leader")
    assert world.refused("mirror", "sim-leader-1") == (409, "wrong_robot", {"robots": both})


def needs(candidates: list[str], reason: str) -> tuple[int, str, dict[str, Any]]:
    return 409, "needs_robot", {"role": "leader", "type": "hf_so101_leader", "candidates": candidates, "reason": reason}


def test_a_required_peer_must_be_there(world: World) -> None:
    install_teleop()
    world.sim("sim-follower-1", "sim_so101_follower")
    assert world.refused() == needs([], "none")
    world.sim("sim-follower-2", "sim_so101_follower")
    assert world.refused(also={"leader": "sim-follower-2"}) == needs([], "none")
    world.sim("sim-leader-1", "sim_so101_leader")
    assert world.refused(also={"leader": "sim-follower-1"}) == needs(
        ["sim-leader-1"], "choose")


def test_also_is_filled_when_exactly_one_robot_can_be_it(world: World) -> None:
    install_teleop()
    world.sim("sim-follower-1", "sim_so101_follower")
    world.sim("sim-leader-1", "sim_so101_leader", connected=False)
    assert world.refused() == needs([], "none")
    world.sim("sim-leader-2", "sim_so101_leader")
    assert world.plan().peers["leader"].robot_id == "sim-leader-2"
    world.sim("sim-leader-3", "sim_so101_leader")
    assert world.refused() == needs(["sim-leader-2", "sim-leader-3"], "choose")
    assert world.plan(also={"leader": "sim-leader-3"}).peers["leader"].robot_id == "sim-leader-3"


def test_the_words_say_plug_one_in_or_choose_one(world: World) -> None:
    install_teleop()
    world.sim("sim-follower-1", "sim_so101_follower")
    with pytest.raises(ApiError) as none:
        world.plan()
    assert none.value.message == "Plug in the SO-101 leader to run teleop."
    world.sim("sim-leader-1", "sim_so101_leader")
    world.sim("sim-leader-2", "sim_so101_leader")
    with pytest.raises(ApiError) as choose:
        world.plan()
    assert choose.value.message == "Choose which SO-101 leader guides teleop."
    assert choose.value.detail == "no robot for its leader: 2 connected could be"


def test_a_real_follower_takes_the_real_leader_over_a_simulated_one(world: World, past: None) -> None:
    install_teleop()
    world.real_pair()
    world.sim_pair()
    plan = world.plan(robot_id=FOLLOWER_ID)
    assert (plan.peers["leader"].robot_id, plan.peers["leader"].type) == (LEADER_ID, "hf_so101_leader")
    assert world.freed == [FOLLOWER_PORT, LEADER_PORT]
    plan = world.plan(robot_id="sim-follower-1")
    assert (plan.peers["leader"].robot_id, plan.peers["leader"].type) == ("sim-leader-1", "sim_so101_leader")


def test_a_simulated_leader_stands_in_for_a_real_follower_only_when_named(world: World, past: None) -> None:
    install_teleop()
    world.usb(FOLLOWER_ID, "hf_so101_follower", FOLLOWER_PORT, serial=FOLLOWER_SERIAL)
    world.sim("sim-leader-1", "sim_so101_leader")
    assert world.refused(robot_id=FOLLOWER_ID) == needs([], "none")
    plan = world.plan(robot_id=FOLLOWER_ID, also={"leader": "sim-leader-1"})
    assert plan.peers["leader"].robot_id == "sim-leader-1"
    world.sim("sim-follower-1", "sim_so101_follower")
    world.usb(LEADER_ID, "hf_so101_leader", LEADER_PORT, serial=LEADER_SERIAL, location="20-1.3")
    world.store.remove("sim-leader-1")
    assert world.refused() == needs([], "none")
    assert world.plan(also={"leader": LEADER_ID}).peers["leader"].robot_id == LEADER_ID


def test_two_real_leaders_ask_which_and_the_simulated_one_is_never_offered(world: World, past: None) -> None:
    install_teleop()
    world.real_pair()
    world.usb("usb-5B3D099999", "hf_so101_leader", "/dev/cu.usbmodem5B3D0999991", serial="5B3D099999",
              location="20-1.4")
    world.sim("sim-leader-1", "sim_so101_leader")
    assert world.refused(robot_id=FOLLOWER_ID) == needs([LEADER_ID, "usb-5B3D099999"], "choose")
    for chosen in (LEADER_ID, "usb-5B3D099999", "sim-leader-1"):
        assert world.plan(robot_id=FOLLOWER_ID, also={"leader": chosen}).peers["leader"].robot_id == chosen
    world.robots.set_connected(LEADER_ID, False)
    assert world.plan(robot_id=FOLLOWER_ID).peers["leader"].robot_id == "usb-5B3D099999"


def test_a_named_leader_that_cant_be_it_lists_the_ones_of_the_main_robots_kind(world: World, past: None) -> None:
    install_teleop()
    world.real_pair()
    world.sim_pair()
    assert world.refused(robot_id=FOLLOWER_ID, also={"leader": "sim-follower-1"}) == needs([LEADER_ID], "choose")
    assert world.refused(also={"leader": FOLLOWER_ID}) == needs(["sim-leader-1"], "choose")


def test_an_optional_peer_is_left_out_when_none_or_two_could_be_it(world: World) -> None:
    install_replay()
    world.sim("sim-follower-1", "sim_so101_follower")
    assert world.plan("replay").peers == {}
    world.sim("sim-leader-1", "sim_so101_leader")
    assert list(world.plan("replay").peers) == ["leader"]
    world.sim("sim-leader-2", "sim_so101_leader")
    assert world.plan("replay").peers == {}
    assert world.plan("replay", also={"leader": "sim-leader-2"}).peers["leader"].robot_id == "sim-leader-2"


def test_an_optional_peer_of_the_other_kind_is_left_out_unless_named(world: World, past: None) -> None:
    install_replay()
    world.usb("usb-A9X1", "lynxmotion_al5d", AL5D_PORT, serial="A9X1")
    world.sim("sim-leader-1", "sim_so101_leader")
    plan = world.plan("replay", "usb-A9X1")
    assert (plan.peers, plan.settings["run"]["peers"]) == ({}, {"leader": None})
    assert world.plan("replay", "usb-A9X1", also={"leader": "sim-leader-1"}).peers["leader"].robot_id == "sim-leader-1"


def test_an_optional_peer_left_out_is_never_started_by_the_app(world: World) -> None:
    folder = install_replay()
    world.sim("sim-follower-1", "sim_so101_follower")
    plan = world.plan("replay")
    assert plan.settings["run"] == {"isolate": True, "robot_type": "sim_so101_follower", "peers": {"leader": None}}
    assert "peers:\n    leader: null\n" in settings_yaml(plan.settings)
    settings = load_run_settings(write_run_settings(plan))
    effective = apply_run_settings(AppConfig.load(folder / "robot.yaml"), settings,
                                   app_robots=["hf_so101_follower", "lynxmotion_al5d"])
    assert (effective.robot.type, effective.also_uses) == ("sim_so101_follower", [])
    world.sim("sim-leader-1", "sim_so101_leader")
    assert world.plan("replay").settings["run"]["peers"] == {"leader": {"type": "sim_so101_leader"}}


def test_a_real_follower_with_a_simulated_leader_runs(world: World, past: None) -> None:
    install_teleop()
    world.usb(FOLLOWER_ID, "hf_so101_follower", FOLLOWER_PORT, serial=FOLLOWER_SERIAL)
    world.sim("sim-leader-1", "sim_so101_leader")
    plan = world.plan(robot_id=FOLLOWER_ID, also={"leader": "sim-leader-1"})
    assert (plan.robot.type, plan.peers["leader"].type) == ("hf_so101_follower", "sim_so101_leader")
    assert plan.settings["run"] == {"isolate": True, "peers": {"leader": {"type": "sim_so101_leader"}}}
    assert world.freed == [FOLLOWER_PORT]


def test_one_app_per_robot(world: World) -> None:
    install_teleop()
    world.sim_pair()
    other = ActiveRun(id="r_aaaaaaaaaaaa", app="replay", robot_ids=("sim-follower-9", "sim-leader-1"))
    assert world.refused(active_runs=[other]) == (
        409, "robot_busy", {"robot_id": "sim-leader-1", "run_id": "r_aaaaaaaaaaaa", "app": "replay"})
    elsewhere = ActiveRun(id="r_bbbbbbbbbbbb", app="replay", robot_ids=("sim-follower-2",))
    assert world.plan(active_runs=[elsewhere]).robot.robot_id == "sim-follower-1"


def test_a_calibrate_or_park_job_holds_the_robot(world: World) -> None:
    install_teleop()
    world.sim_pair()
    for kind in ("calibrate", "park"):
        job = {"id": f"j_{kind}", "kind": kind, "target": "sim-leader-1", "state": "running"}
        assert world.refused(active_jobs=[job]) == (409, "robot_in_use", {"job_id": f"j_{kind}", "run_id": None})
        assert world.detail(active_jobs=[job]) == f"run: sim-leader-1 is in use by job j_{kind}"
    install_job = {"id": "j_install", "kind": "install", "target": "sim-leader-1", "state": "running"}
    assert world.plan(active_jobs=[install_job]).robot.robot_id == "sim-follower-1"


def test_a_port_another_program_holds_names_its_robot(world: World, past: None) -> None:
    install_teleop()
    world.real_pair()
    world.busy_ports = {LEADER_PORT}
    assert world.refused(robot_id=FOLLOWER_ID) == (409, "port_busy", {"robot_id": LEADER_ID})
    with pytest.raises(ApiError) as caught:
        world.plan(robot_id=FOLLOWER_ID)
    assert caught.value.message == f"Another program is using {LEADER_ID}'s USB port. Quit it, then try again."
    assert world.freed == [FOLLOWER_PORT, LEADER_PORT, FOLLOWER_PORT, LEADER_PORT]
    world.busy_ports = set()
    world.freed.clear()
    assert world.plan(robot_id=FOLLOWER_ID).peers["leader"].robot_id == LEADER_ID
    assert world.freed == [FOLLOWER_PORT, LEADER_PORT]


def test_a_generic_chip_is_checked_too(world: World, past: None) -> None:
    install_replay()
    world.usb("usb-A9X1", "lynxmotion_al5d", AL5D_PORT, serial="A9X1")
    world.busy_ports = {AL5D_PORT}
    assert world.refused("replay", "usb-A9X1") == (409, "port_busy", {"robot_id": "usb-A9X1"})


@pytest.mark.parametrize("slug", ["lynxmotion_al5d", "irobot_create2", "hf_so101_follower"])
def test_a_usb_robot_with_no_stored_port_is_offline_and_no_port_is_touched(
    slug: str, world: World, past: None,
) -> None:
    install("arm", AL5D_YAML.replace("lynxmotion_al5d", slug), [slug])
    world.usb("usb-A9X1", slug, None, serial="A9X1")       # type: ignore[arg-type]
    assert world.robots.payload("usb-A9X1")["connected"] is True
    assert world.refused("arm", "usb-A9X1") == (409, "robot_offline", {"robot_id": "usb-A9X1"})
    assert world.detail("arm", "usb-A9X1") == f"usb-A9X1 ({slug}) has no serial port, and none is ever guessed"
    with pytest.raises(ApiError) as caught:
        world.plan("arm", "usb-A9X1")
    assert caught.value.message == "usb-A9X1 has no USB port saved. Remove it from My robots, then add it again."
    assert world.freed == [] and world.probed == []


@pytest.mark.parametrize("slug", ["lynxmotion_al5d", "irobot_create2", "hf_so101_follower"])
def test_a_serial_type_saved_as_simulated_never_runs(slug: str, world: World, past: None) -> None:
    """Run as simulated, the app would open robot.yaml's own port, outside every port check."""
    install("arm", AL5D_YAML.replace("lynxmotion_al5d", slug), [slug])
    world.sim("odd-1", slug)
    assert world.refused("arm", "odd-1") == (409, "robot_offline", {"robot_id": "odd-1"})
    assert world.detail("arm", "odd-1") == f"odd-1 ({slug}) has no serial port, and none is ever guessed"
    assert world.freed == [] and world.probed == []


@pytest.mark.parametrize("slug", ["lynxmotion_al5d", "hf_so101_follower", "unitree_go2"])
def test_under_the_interlock_a_real_type_saved_as_simulated_is_refused_first(slug: str, world: World) -> None:
    install("arm", AL5D_YAML.replace("lynxmotion_al5d", slug), [slug])
    world.sim("odd-1", slug)
    with pytest.raises(ApiError) as caught:
        world.plan("arm", "odd-1")
    assert (caught.value.code, caught.value.detail, caught.value.info) == (
        "robot_not_runnable", "sim only", {"robot_id": "odd-1"})
    assert world.freed == [] and world.probed == []


def test_a_serial_type_saved_by_address_is_not_runnable(world: World, past: None) -> None:
    install("arm", AL5D_YAML, ["lynxmotion_al5d"])
    world.store.put(StoredRobot(id="net-al5d", type="lynxmotion_al5d", name="AL5D", via="address", host="al5d.local"))
    assert world.refused("arm", "net-al5d") == (409, "robot_not_runnable", {"robot_id": "net-al5d"})


def test_a_planned_usb_run_passes_starts_own_port_check(world: World, past: None) -> None:
    from monorobot.cli.main import _check_ports

    folder = install_replay()
    world.usb("usb-A9X1", "lynxmotion_al5d", AL5D_PORT, serial="A9X1")
    plan = world.plan("replay", "usb-A9X1")
    assert (plan.robot.port, plan.robot.kwargs["port"]) == (AL5D_PORT, AL5D_PORT)
    config = AppConfig.load(folder / "robot.yaml")
    settings = load_run_settings(write_run_settings(plan))
    effective = apply_run_settings(config, settings, app_robots=["hf_so101_follower", "lynxmotion_al5d"])
    assert (effective.robot.type, effective.robot.kwargs["port"]) == ("lynxmotion_al5d", AL5D_PORT)
    binding = plan.binding_path
    assert _check_ports(config, effective, settings, folder / "robot.yaml", binding) == (settings, {})


def test_the_role_is_probed_only_for_a_location_keyed_so101_board(world: World, past: None) -> None:
    install_teleop()
    install_replay()
    world.usb(FOLLOWER_ID, "hf_so101_follower", FOLLOWER_PORT, serial=FOLLOWER_SERIAL)
    world.usb("usb-loc-20-1-3", "hf_so101_leader", LEADER_PORT, location="20-1.3")
    world.plan(robot_id=FOLLOWER_ID)
    assert world.probed == ["usb-loc-20-1-3"]
    world.probed.clear()
    world.store.remove("usb-loc-20-1-3")
    world.usb("usb-loc-20-1-4", "lynxmotion_al5d", AL5D_PORT, location="20-1.4")
    world.plan("replay", "usb-loc-20-1-4")
    assert world.probed == []


@pytest.mark.parametrize("answer", ["leader", "unsure", None])
def test_the_role_re_check_with_a_fake_probe(answer: str | None, world: World, past: None) -> None:
    install("wave", WAVE_YAML, ["hf_so101_follower"])
    world.usb("usb-loc-20-1-2", "hf_so101_follower", FOLLOWER_PORT)
    world.roles["usb-loc-20-1-2"] = answer
    if answer == "leader":
        assert world.refused("wave", "usb-loc-20-1-2") == (
            409, "robot_needs_setup", {"robot_id": "usb-loc-20-1-2", "reason": "role"})
    else:
        assert world.plan("wave", "usb-loc-20-1-2").robot.robot_id == "usb-loc-20-1-2"


def test_the_role_re_check_through_the_real_probe(world: World, past: None) -> None:
    install("wave", WAVE_YAML, ["hf_so101_follower"])
    device = str(world.tmp_path / "cu.usbmodem201")
    Path(device).touch()
    world.usb("usb-loc-20-1-2", "hf_so101_follower", device, role_source="user")
    checks = PortChecks(world.robots, open_serial=world.prober.open_serial)

    def plan() -> RunPlan:
        return world.plan("wave", "usb-loc-20-1-2", port_free=checks.port_free, probe_role=checks.probe_and_note_role)

    world.robots.refresh()
    world.bus.events.clear()
    world.prober.boards[device] = follower()
    assert plan().robot.robot_id == "usb-loc-20-1-2"
    assert world.store.get("usb-loc-20-1-2").role_source == "user"

    world.prober.boards[device] = leader()
    with pytest.raises(ApiError) as caught:
        plan()
    assert (caught.value.code, caught.value.info) == (
        "robot_needs_setup", {"robot_id": "usb-loc-20-1-2", "reason": "role"})
    stored = world.store.get("usb-loc-20-1-2")
    assert (stored.type, stored.role_source) == ("hf_so101_follower", "probe")
    assert (stored.detection["role"], stored.detection["rule"]) == ("unsure", None)
    assert stored.detection["motors_answered"] == [1, 2, 3, 4, 5, 6]
    payload = world.robots.payload("usb-loc-20-1-2")
    assert (payload["state"], payload["setup"]) == ("needs_setup", {"reason": "role", "job_id": None})
    assert [d["robot"]["setup"] for _, d in world.bus.events][-1] == {"reason": "role", "job_id": None}
    opened = world.prober.total()
    with pytest.raises(ApiError) as caught:
        plan()
    assert (caught.value.code, caught.value.info) == (
        "robot_needs_setup", {"robot_id": "usb-loc-20-1-2", "reason": "role"})
    assert world.prober.total() == opened
    world.robots.patch("usb-loc-20-1-2", role="follower")
    world.prober.boards[device] = follower()
    assert plan().robot.robot_id == "usb-loc-20-1-2"


def test_the_real_port_checks_over_a_held_port(world: World, past: None) -> None:
    install("wave", WAVE_YAML, ["hf_so101_follower"])
    device = str(world.tmp_path / "cu.usbmodem201")
    Path(device).touch()
    world.prober.boards[device] = follower()
    world.usb("usb-loc-20-1-2", "hf_so101_follower", device)
    checks = PortChecks(world.robots, open_serial=world.prober.open_serial)
    with hold(device):
        assert checks.port_free(device) is False
        refused = world.refused("wave", "usb-loc-20-1-2", port_free=checks.port_free,
                                probe_role=checks.probe_and_note_role)
        assert refused == (409, "port_busy", {"robot_id": "usb-loc-20-1-2"})
    assert checks.port_free(device) is True
    with hold(device):
        assert world.refused("wave", "usb-loc-20-1-2", probe_role=checks.probe_and_note_role) == (
            409, "port_busy", {"robot_id": "usb-loc-20-1-2"})
        with pytest.raises(ApiError) as caught:
            world.plan("wave", "usb-loc-20-1-2", probe_role=checks.probe_and_note_role)
        assert caught.value.message == "Another program is using usb-loc-20-1-2's USB port. Quit it, then try again."
    assert all(port.fd is None for port in world.prober.ports)


def _held_port_world(world: World, device: str) -> PortChecks:
    install("wave", WAVE_YAML, ["hf_so101_follower"])
    world.prober.boards[device] = follower()
    world.usb("usb-loc-20-1-2", "hf_so101_follower", device)
    return PortChecks(world.robots, open_serial=world.prober.open_serial)


def _refusal(world: World, checks: PortChecks) -> ApiError:
    with pytest.raises(ApiError) as caught:
        world.plan("wave", "usb-loc-20-1-2", port_free=checks.port_free, probe_role=checks.probe_and_note_role)
    return caught.value


@holders_found_here
@pytest.mark.parametrize("kind", ["file", "pty"])
def test_a_run_is_refused_while_another_program_holds_the_arms_port_without_a_lock(
    world: World, past: None, child_home: Path, kind: str,
) -> None:
    """Plain lerobot, a serial terminal or ``cat`` open a port with neither an flock nor TIOCEXCL."""
    with arm_device(kind, world.tmp_path / "dev") as device:
        checks = _held_port_world(world, device)
        assert checks.port_free(device) is True
        with another_program_holding(device, world.tmp_path / "holder", child_home) as child:
            opened = world.prober.total()
            error = _refusal(world, checks)
            assert world.prober.total() == opened
        assert (error.status, error.code) == (409, "port_busy")
        assert error.info == {"robot_id": "usb-loc-20-1-2", "program": HOLDER_PROGRAM, "pid": child.pid}
        assert error.message == "Another program is using usb-loc-20-1-2's USB port. Quit it, then try again."
        assert error.detail == f"usb-loc-20-1-2: Another program is using {device}: {HOLDER_PROGRAM} (pid {child.pid})."
        assert world.plan("wave", "usb-loc-20-1-2", port_free=checks.port_free,
                          probe_role=checks.probe_and_note_role).robot.robot_id == "usb-loc-20-1-2"


def test_the_run_check_names_the_program_that_holds_the_port(
    world: World, past: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = str(world.tmp_path / "ttyACM0")
    Path(device).touch()
    checks = _held_port_world(world, device)
    proc = FakeProc(world.tmp_path / "proc")
    proc.process(4242, ["/usr/bin/python3", "/home/u/.venv/bin/lerobot-teleoperate", f"--robot.port={device}"],
                 comm="lerobot-teleope", opened=[device])
    proc.use(monkeypatch)
    error = _refusal(world, checks)
    assert (error.code, error.info) == (
        "port_busy", {"robot_id": "usb-loc-20-1-2", "program": "lerobot-teleoperate", "pid": 4242})
    assert world.prober.total() == 0
    with pytest.raises(PortBusy) as refused:
        checks.port_free(device)
    assert refused.value.holders == (Holder(4242, "lerobot-teleoperate"),)


def test_a_holder_the_role_re_check_meets_is_named_too(world: World, past: None) -> None:
    device = str(world.tmp_path / "ttyACM0")
    Path(device).touch()
    checks = _held_port_world(world, device)
    held = (Holder(4243, "screen"),)
    world.prober.errors[device] = PortBusy(device, f"Another program is using {device}: screen (pid 4243).", held)
    error = _refusal(world, PortChecks(world.robots, open_serial=world.prober.open_serial))
    assert (error.code, error.info) == ("port_busy", {"robot_id": "usb-loc-20-1-2", "program": "screen", "pid": 4243})
    with pytest.raises(ApiError) as caught:
        checks.recheck_role(world.store.get("usb-loc-20-1-2"))
    assert (caught.value.code, caught.value.info) == (
        "port_busy", {"robot_id": "usb-loc-20-1-2", "program": "screen", "pid": 4243})


def test_a_closing_serve_starts_no_run(world: World) -> None:
    install_teleop()
    world.sim_pair()
    assert world.refused(stopping=True) == (503, "shutting_down", None)


def test_a_required_camera_needs_one_on_the_robot(world: World) -> None:
    install("seen", SEEN_YAML, ["hf_so101_follower"])
    world.sim("sim-follower-1", "sim_so101_follower")
    assert world.refused("seen") == (409, "no_camera", {"role": "camera", "camera": None, "reason": "none"})
    world.store.update("sim-follower-1", cameras=[{"name": "wrist", "index": 2, "unique_id": None, "label": "Fake"}])
    assert world.plan("seen").cameras == (CameraUse(device="camera", camera="wrist", index=2),)


def test_a_camera_opens_where_serve_finds_it_by_unique_id(world: World) -> None:
    install("seen", SEEN_YAML, ["hf_so101_follower"])
    world.sim("sim-follower-1", "sim_so101_follower", cameras=[
        {"name": "wrist", "index": 1, "unique_id": "0x1420000080860b3a", "label": None},
    ])
    # The last scan found it at slot 0, not its stored 1.
    found = {"0x1420000080860b3a": 0}
    asked: list[dict[str, Any]] = []

    def camera_slot(entry: dict[str, Any]) -> int | None:
        asked.append(dict(entry))
        return found.get(entry["unique_id"])

    assert world.plan("seen", camera_slot=camera_slot).cameras == (CameraUse(device="camera", camera="wrist", index=0),)
    assert asked[0]["name"] == "wrist"
    found.clear()
    with pytest.raises(ApiError) as caught:
        world.plan("seen", camera_slot=camera_slot)
    assert (caught.value.status, caught.value.code) == (409, "no_camera")
    assert "wrist camera unplugged" in caught.value.detail


def test_two_broken_checks_give_the_earlier_code(world: World) -> None:
    install_teleop()
    world.sim("sim-follower-1", "sim_so101_follower", connected=False)
    world.sim("sim-leader-1", "sim_so101_leader")
    busy = ActiveRun(id="r_aaaaaaaaaaaa", app="replay", robot_ids=("sim-follower-1",))
    assert world.refused(active_runs=[busy], stopping=True)[1] == "robot_offline"
    world.env = AppEnv("missing")
    assert world.refused(robot_id="sim-follower-9", active_runs=[busy])[1] == "env_missing"


def test_under_the_interlock_a_usb_robot_reads_sim_only_never_offline(world: World) -> None:
    install_teleop()
    world.real_pair()
    world.sim("sim-leader-1", "sim_so101_leader")
    assert world.robots.payload(FOLLOWER_ID)["connected"] is False
    with pytest.raises(ApiError) as caught:
        world.plan(robot_id=FOLLOWER_ID, also={"leader": "sim-leader-1"})
    assert (caught.value.code, caught.value.detail) == ("robot_not_runnable", "sim only")


def golden(name: str, **values: str) -> str:
    text = (GOLDEN / f"{name}.yaml").read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    return text


def test_golden_a_real_teleop_pair(world: World, past: None) -> None:
    install_teleop()
    world.real_pair()
    plan = world.plan(robot_id=FOLLOWER_ID)
    assert settings_yaml(plan.settings) == golden("real_teleop_pair")
    assert plan.robot.calibration == plan.peers["leader"].calibration == "default"


def test_golden_a_simulated_teleop_pair(world: World) -> None:
    install_teleop()
    world.sim_pair()
    assert settings_yaml(world.plan().settings) == golden("sim_teleop_pair")


def test_golden_replay_on_an_al5d(world: World, past: None) -> None:
    install_replay()
    world.usb("usb-A9X1", "lynxmotion_al5d", AL5D_PORT, serial="A9X1")
    plan = world.plan("replay", "usb-A9X1")
    assert settings_yaml(plan.settings) == golden("replay_al5d")
    assert (plan.robot.type, plan.robot.app_type, plan.robot.stop_effect) == (
        "lynxmotion_al5d", "hf_so101_follower", "stops")


def test_golden_a_camera_mapping(world: World) -> None:
    install("seen", SEEN_YAML, ["hf_so101_follower"])
    world.sim("sim-follower-1", "sim_so101_follower", cameras=[
        {"name": "wrist", "index": 1, "unique_id": "0x1420000046d0825", "label": "Synthetic camera 1"},
    ])
    plan = world.plan("seen")
    assert settings_yaml(plan.settings) == golden("camera_mapping")
    assert plan.cameras == (CameraUse(device="camera", camera="wrist", index=1),)


def test_golden_a_holding_follower_attaches(world: World) -> None:
    install("wave", WAVE_YAML, ["hf_so101_follower"])
    world.sim("sim-follower-1", "sim_so101_follower", state="holding", rest_pose_deg=REST_POSE)
    plan = world.plan("wave")
    assert settings_yaml(plan.settings) == golden("holding_follower")
    assert plan.connect_mode == "attach"


def test_a_holding_leader_attaches_too(world: World) -> None:
    install_teleop()
    world.sim("sim-follower-1", "sim_so101_follower")
    world.sim("sim-leader-1", "sim_so101_leader", state="holding")
    plan = world.plan()
    assert plan.connect_mode == "configure"
    assert plan.peers["leader"].kwargs == {"robot_id": "sim-leader-1", "connect_mode": "attach"}


@pytest.mark.parametrize(("case", "own", "legacy", "arms", "how"), [
    ("seed_file", True, True, 1, "file"),
    ("seed_copy", False, True, 1, "copy"),
    ("seed_default", False, True, 2, "default"),
    ("seed_default", False, False, 1, "default"),
])
def test_golden_calibration_seeding(
    case: str, own: bool, legacy: bool, arms: int, how: str, world: World, past: None,
) -> None:
    install("wave", WAVE_YAML, ["hf_so101_follower"])
    world.usb(FOLLOWER_ID, "hf_so101_follower", FOLLOWER_PORT, serial=FOLLOWER_SERIAL, rest_pose_deg=REST_POSE)
    if arms == 2:
        world.usb("usb-OTHER", "hf_so101_follower", "/dev/cu.usbmodemOTHER1", serial="OTHER", location="20-1.5")
    if own:
        calibration(world.tmp_path, "robots/so_follower", FOLLOWER_ID)
    legacy_file = world.tmp_path / "calibration" / "robots" / "so_follower" / "hf_so101_follower.json"
    if legacy:
        calibration(world.tmp_path, "robots/so_follower", "hf_so101_follower")
    plan = world.plan("wave", FOLLOWER_ID)
    assert settings_yaml(plan.settings) == golden(case, legacy=str(legacy_file))
    assert plan.robot.calibration == how


def test_a_leader_is_seeded_from_its_own_default_file(world: World, past: None) -> None:
    install_teleop()
    world.real_pair()
    legacy = calibration(world.tmp_path, "teleoperators/so_leader", "hf_so101_leader")
    plan = world.plan(robot_id=FOLLOWER_ID)
    assert plan.peers["leader"].kwargs == {"port": LEADER_PORT, "robot_id": LEADER_ID, "calibration_path": str(legacy)}
    assert plan.robot.kwargs["use_default_calibration"] is True


def test_the_settings_file_is_private_and_reads_back(world: World, past: None) -> None:
    install_teleop()
    world.real_pair()
    plan = world.plan(robot_id=FOLLOWER_ID)
    path = write_run_settings(plan)
    assert path == runs_dir() / f"{RUN_ID}.binding.yaml" == plan.binding_path
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert YAML(typ="safe").load(path.read_text()) == plan.settings
    assert load_bindings(path) == {
        "hf_so101_follower": plan.robot.kwargs, "hf_so101_leader": plan.peers["leader"].kwargs,
    }
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def _fits_its_adapter(robot: RunRobot, tmp_path: Path) -> None:
    cls = get_adapter_class(robot.type)
    inspect.signature(cls).bind(**robot.kwargs)
    connect_mode_value(robot.kwargs.get("connect_mode", "configure"))
    rest_pose_value(robot.kwargs.get("rest_pose_deg"))
    # A simulated arm is built for real; nothing connects.
    if robot.type.startswith("sim_"):
        cls(**robot.kwargs, state_dir=tmp_path / "sim")


def test_the_settings_fit_the_so101_adapters(world: World, past: None) -> None:
    install_teleop()
    world.usb(FOLLOWER_ID, "hf_so101_follower", FOLLOWER_PORT, serial=FOLLOWER_SERIAL, rest_pose_deg=REST_POSE)
    world.usb(LEADER_ID, "hf_so101_leader", LEADER_PORT, serial=LEADER_SERIAL, location="20-1.3", state="holding")
    plan = world.plan(robot_id=FOLLOWER_ID)
    assert plan.robot.kwargs["connect_mode"] == "configure"
    assert plan.robot.kwargs["rest_pose_deg"] == REST_POSE
    assert plan.peers["leader"].kwargs["connect_mode"] == "attach"
    for robot in plan.robots:
        _fits_its_adapter(robot, world.tmp_path)


LEKIWI_YAML = """\
robot:
  type: lerobot_lekiwi
"""


@pytest.mark.parametrize("state", ["rest", "holding"])
def test_a_lekiwi_run_sends_only_what_its_constructor_takes(state: str, world: World, past: None) -> None:
    install("drive", LEKIWI_YAML, ["lerobot_lekiwi"])
    world.usb("usb-KIWI01", "lerobot_lekiwi", "/dev/cu.usbmodemKIWI1", serial="KIWI01", state=state,
              calibration_id="my-kiwi", rest_pose_deg=REST_POSE)
    plan = world.plan("drive", "usb-KIWI01")
    assert plan.robot.kwargs == {"port": "/dev/cu.usbmodemKIWI1", "robot_id": "my-kiwi", "on_exit": "rest"}
    taken = set(inspect.signature(get_adapter_class("lerobot_lekiwi")).parameters)
    assert set(plan.robot.kwargs) <= taken
    _fits_its_adapter(plan.robot, world.tmp_path)


def test_the_settings_fit_the_simulated_adapters(world: World) -> None:
    install_teleop()
    world.sim("sim-follower-1", "sim_so101_follower", state="holding", rest_pose_deg=REST_POSE)
    world.sim("sim-leader-1", "sim_so101_leader", state="holding")
    plan = world.plan()
    assert (plan.robot.kwargs["connect_mode"], plan.peers["leader"].kwargs["connect_mode"]) == ("attach", "attach")
    for robot in plan.robots:
        _fits_its_adapter(robot, world.tmp_path)


def test_the_spawn_environment_is_the_allowlist_plus_the_runs_variables(world: World) -> None:
    install_teleop()
    world.sim_pair()
    world.environ = {
        "PATH": "/usr/bin", "HOME": "/Users/someone", "LANG": "en_US.UTF-8", "LC_ALL": "C",
        "MONOROBOT_HOME": str(monorobot_home()), "MONOROBOT_SIM_ONLY": "1", "HF_HOME": "/hf",
        "GH_TOKEN": "gho_test1234567890", "GITHUB_TOKEN": "ghp_x", "MONOROBOT_GITHUB_TOKEN": "gho_test0987654321",
        "HF_TOKEN": "hf_" + "a" * 30, "RAS_SERVER_TOKEN": "rass_x", "TAURI_KEY": "k", "AWS_SECRET_ACCESS_KEY": "s",
        "MONOROBOT_TEST_SEAMS": "1", "MONOROBOT_GITHUB_API_URL": "http://127.0.0.1:1/api",
        "PYTHONPATH": "/somewhere", "VIRTUAL_ENV": "/venv",
    }
    env = world.plan().env
    run_vars = {
        "MONOROBOT_SERVE_REPORT": str(runs_dir() / f"{RUN_ID}.report.json"),
        "MONOROBOT_HEARTBEAT_INTERVAL_S": "0.5",
        "MONOROBOT_FORWARD_CHILD_LOGS": "1",
        "MONOROBOT_APP_DATA": str(monorobot_home() / "data" / "teleop"),
        "MONOROBOT_DRIVER_READY_TIMEOUT_S": "30",
        "MONOROBOT_RUN_INPUT": str(runs_dir() / f"{RUN_ID}.input.jsonl"),
        "PYTHONUNBUFFERED": "1",
        "MONOROBOT_API_KEYS": "{}",
    }
    assert {k: env[k] for k in run_vars} == run_vars
    outside = sorted(k for k in env if k not in run_vars and not proc._allowed(k))
    assert outside == (sorted(proc.BLOCKED_ON_LINUX) if sys.platform == "linux" else [])
    assert {"PATH", "HOME", "LANG", "LC_ALL", "MONOROBOT_HOME", "MONOROBOT_SIM_ONLY", "HF_HOME"} <= set(env)
    for name in ("GH_TOKEN", "GITHUB_TOKEN", "MONOROBOT_GITHUB_TOKEN", "HF_TOKEN", "RAS_SERVER_TOKEN", "TAURI_KEY",
                 "AWS_SECRET_ACCESS_KEY", "MONOROBOT_TEST_SEAMS", "MONOROBOT_GITHUB_API_URL", "PYTHONPATH",
                 "VIRTUAL_ENV"):
        assert name not in env, name
    values = set(env.values())
    assert not values & {"gho_test1234567890", "gho_test0987654321", "ghp_x", "rass_x"}


def test_the_spawn_environment_defaults_to_serves_own(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    install_teleop()
    world.sim_pair()
    monkeypatch.setenv("GH_TOKEN", "gho_test1234567890")
    env = world.plan(environ=None).env
    assert "GH_TOKEN" not in env
    assert env["MONOROBOT_HOME"] == os.environ["MONOROBOT_HOME"]


# Made up, in OpenRouter's shape.
OPENROUTER_KEY = "sk-or-v1-" + "0f1e2d3c4b5a6978" * 4
ANTHROPIC_KEY = "sk-ant-api03-" + "aB3_dE6-gH9jK2mN5pQ8" * 4 + "AA"
TELL_IT_YAML = """\
robot:
  type: hf_so101_follower
devices:
  - {name: camera, type: camera, required: true, kwargs: {device_index: 0}}
"""
MODEL = ApiKeySlot("model", ["anthropic", "openrouter"], True, "Plans each move.")
SPEECH = ApiKeySlot("speech", ["openai"], False, "Talks.")


def install_tell_it(*slots: ApiKeySlot, robot_yaml: str = WAVE_YAML) -> Path:
    return install("tell-it", robot_yaml, ["hf_so101_follower"], api_keys=list(slots or (MODEL, SPEECH)))


def key(provider: str = "openrouter", value: str = OPENROUTER_KEY, **more: Any) -> dict[str, Any]:
    return {"provider": provider, "value": value, **more}


def test_a_run_with_a_key_plans_its_use_and_names_only_names(world: World) -> None:
    install_tell_it()
    world.sim("sim-follower-1", "sim_so101_follower")
    plan = world.plan("tell-it", keys={"model": key(id="k_3f9a1c7be2d40a11", label="Work"), "speech": None})
    assert plan.api_keys == (KeyUse("model", "openrouter", "OPENROUTER_API_KEY", "k_3f9a1c7be2d40a11", "Work"),)
    assert json.loads(plan.env["MONOROBOT_API_KEYS"]) == {
        "model": {"provider": "openrouter", "env": "OPENROUTER_API_KEY"}}
    assert "OPENROUTER_API_KEY" not in plan.env
    assert OPENROUTER_KEY not in repr(plan) and OPENROUTER_KEY not in json.dumps(plan.env)
    assert OPENROUTER_KEY not in settings_yaml(plan.settings)
    from monorobot.serve.run_plan import key_env, key_line
    assert key_env(plan, {"model": key()}) == {"OPENROUTER_API_KEY": OPENROUTER_KEY}
    assert key_line(plan.api_keys[0]) == 'uses the openrouter key "Work" for model'
    assert key_line(KeyUse("model", "openrouter", "OPENROUTER_API_KEY")) == "uses an openrouter key for model"
    assert key_line(KeyUse("model", "gemini", "GEMINI_API_KEY")) == "uses a gemini key for model"


def test_a_run_of_an_app_without_keys_names_none_and_hides_serves_own(world: World) -> None:
    install_teleop()
    world.sim_pair()
    world.environ["MONOROBOT_API_KEYS"] = json.dumps({"model": {"provider": "openrouter", "env": "PATH"}})
    world.environ["OPENROUTER_API_KEY"] = OPENROUTER_KEY
    plan = world.plan(keys={})
    assert (plan.api_keys, plan.env["MONOROBOT_API_KEYS"]) == ((), "{}")
    assert "OPENROUTER_API_KEY" not in plan.env


@pytest.mark.parametrize("keys, where", [
    ([], "$.keys: expected an object"),
    ({f"s{i}": None for i in range(9)}, "$.keys: at most 8 slots"),
    ({"Model": None}, "$.keys: a slot name"),
    ({"weather": None}, "$.keys.weather: tell-it asks for no API key called weather"),
    ({"model": "sk-or-v1-0f1e2d3c4b5a69780f1e2d3c"}, "$.keys.model: expected an object or null"),
    ({"model": key(provider="openai")}, "$.keys.model: provider must be one of anthropic, openrouter"),
    ({"model": {"value": OPENROUTER_KEY}}, "$.keys.model: provider must be"),
    ({"model": key(value="short")}, "$.keys.model: value must be"),
    ({"model": key(value=OPENROUTER_KEY + " ")}, "$.keys.model: value must be"),
    ({"model": key(value=None)}, "$.keys.model: value must be"),
    ({"model": key(id="k 1")}, "$.keys.model: id must be"),
    ({"model": key(id="k" * 65)}, "$.keys.model: id must be"),
    ({"model": key(label="x" * 41)}, "$.keys.model: label must be"),
    ({"model": key(label="two\nlines")}, "$.keys.model: label must be"),
    ({"model": key(label=3)}, "$.keys.model: label must be"),
])
def test_each_bad_shape_of_keys_is_a_bad_request_without_the_value(
    world: World, keys: Any, where: str,
) -> None:
    install_tell_it()
    world.sim("sim-follower-1", "sim_so101_follower")
    with pytest.raises(ApiError) as caught:
        world.plan("tell-it", keys=keys)
    error = caught.value
    assert (error.status, error.code, error.message) == (400, "bad_request", "Bad request.")
    assert error.detail.startswith(where), error.detail
    assert OPENROUTER_KEY not in error.detail and "0f1e2d3c" not in error.detail


def test_keys_for_an_app_that_asks_for_none_are_a_bad_request(world: World) -> None:
    install_teleop()
    world.sim_pair()
    assert world.refused(keys={"model": key()})[:2] == (400, "bad_request")
    assert world.plan(keys={}).api_keys == ()


def test_two_slots_on_one_variable_need_the_same_key(world: World) -> None:
    install_tell_it(MODEL, ApiKeySlot("vision", ["openrouter"]))
    world.sim("sim-follower-1", "sim_so101_follower")
    other = "sk-or-v1-" + "a1b2c3d4e5f60789" * 4
    assert world.detail("tell-it", keys={"model": key(), "vision": key(value=other)}) == (
        "$.keys.vision: model and vision both go in OPENROUTER_API_KEY, with different keys")
    plan = world.plan("tell-it", keys={"model": key(), "vision": key()})
    assert [use.env for use in plan.api_keys] == ["OPENROUTER_API_KEY", "OPENROUTER_API_KEY"]


def test_the_shape_is_checked_with_the_other_bad_requests_before_the_robot(world: World) -> None:
    install_tell_it()
    assert world.refused("tell-it", robot_id="sim-follower-9", keys={"model": key(provider="openai")})[1] == (
        "bad_request")
    assert world.refused("tell-it", robot_id="sim-follower-9", keys={"model": key()})[1] == "robot_unknown"


def test_a_missing_required_key_is_the_last_check(world: World) -> None:
    install_tell_it(robot_yaml=TELL_IT_YAML)
    world.sim("sim-follower-1", "sim_so101_follower")
    busy = ActiveRun(id="r_aaaaaaaaaaaa", app="wave", robot_ids=("sim-follower-1",))
    assert world.refused("tell-it", active_runs=[busy])[1] == "robot_busy"
    assert world.refused("tell-it", stopping=True)[1] == "shutting_down"
    assert world.refused("tell-it")[1] == "no_camera"
    world.store.update("sim-follower-1", cameras=[{"name": "wrist", "index": 2, "unique_id": None, "label": "Fake"}])
    for keys in (None, {}, {"model": None}, {"speech": None, "model": None}):
        with pytest.raises(ApiError) as caught:
            world.plan("tell-it", keys=keys)
        error = caught.value
        assert (error.status, error.code, error.message) == (409, "needs_api_key", "This app needs an API key.")
        assert error.detail == "tell-it needs a key for model (anthropic or openrouter)"
        assert error.info == {"slots": [{"name": "model", "providers": ["anthropic", "openrouter"]}],
                              "reason": "missing"}
    plan = world.plan("tell-it", keys={"model": key("anthropic", ANTHROPIC_KEY)})
    assert [(use.slot, use.env) for use in plan.api_keys] == [("model", "ANTHROPIC_API_KEY")]


def test_needs_api_key_lists_every_missing_slot_in_manifest_order(world: World) -> None:
    weather = ApiKeySlot("weather", ["openweather"], env="OPENWEATHER_KEY")
    install_tell_it(weather, MODEL, SPEECH)
    world.sim("sim-follower-1", "sim_so101_follower")
    error = world.refused("tell-it")
    assert error[2] == {"slots": [{"name": "weather", "providers": ["openweather"]},
                                  {"name": "model", "providers": ["anthropic", "openrouter"]}], "reason": "missing"}
    assert world.detail("tell-it") == (
        "tell-it needs a key for weather (openweather) and model (anthropic or openrouter)")
    plan = world.plan("tell-it", keys={"weather": key("openweather", "w" * 32), "model": key()})
    assert json.loads(plan.env["MONOROBOT_API_KEYS"]) == {
        "weather": {"provider": "openweather", "env": "OPENWEATHER_KEY"},
        "model": {"provider": "openrouter", "env": "OPENROUTER_API_KEY"},
    }


def test_an_optional_slot_never_blocks(world: World) -> None:
    install_tell_it(SPEECH)
    world.sim("sim-follower-1", "sim_so101_follower")
    assert world.plan("tell-it").api_keys == ()
    assert world.plan("tell-it", keys={"speech": key("openai", "sk-proj-" + "aB3dE6gH9jK2mN5p" * 3)}).api_keys == (
        KeyUse("speech", "openai", "OPENAI_API_KEY"),)


def test_every_golden_file_is_used() -> None:
    assert sorted(p.stem for p in GOLDEN.glob("*.yaml")) == sorted(GOLDEN_FILES)


SET_YAML = """\
robot:
  type: {slug}
"""
RIGHT_SERIAL = "5A7A017927"
RIGHT_PORT = "/dev/cu.usbmodem5A7A0179271"
SET_ID = f"usb-set-{FOLLOWER_SERIAL}"


def _set(world: World, slug: str = "hf_so101_bimanual", *, set_id: str = SET_ID, left: str | None = FOLLOWER_PORT,
         right: str | None = RIGHT_PORT, left_id: str = FOLLOWER_ID, right_id: str = f"usb-{RIGHT_SERIAL}",
         right_usb: dict[str, Any] | None = None, **fields: Any) -> StoredRobot:
    robot = StoredRobot(
        id=set_id, type=slug, name="Pair", via="usb", role_source="type",
        devices=[
            {"setting": "left_port", "port": left, "calibration_id": left_id,
             "usb": {"serial_number": FOLLOWER_SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.2"}},
            {"setting": "right_port", "port": right, "calibration_id": right_id,
             "usb": right_usb or {"serial_number": RIGHT_SERIAL, "vid": "1a86", "pid": "55d3", "location": "20-1.3"}},
        ],
        added_at=START, last_seen_at=START, state_since=START, **fields,
    )
    world.store.put(robot)
    world.robots.set_connected(set_id, True)
    return robot


def _install_set(slug: str = "hf_so101_bimanual") -> None:
    install("pair", SET_YAML.format(slug=slug), [slug])


@pytest.mark.parametrize("state", ["rest", "holding"])
def test_a_follower_set_runs_with_each_arms_port_and_calibration_id(state: str, world: World, past: None) -> None:
    _install_set()
    _set(world, state=state, left_id="my-left-arm")
    plan = world.plan("pair", SET_ID)
    assert plan.robot.kwargs == {
        "left_port": FOLLOWER_PORT, "left_robot_id": "my-left-arm", "right_port": RIGHT_PORT,
        "right_robot_id": f"usb-{RIGHT_SERIAL}", "use_default_calibration": True, "on_exit": "rest",
    }
    assert plan.robot.port is None and plan.robot.calibration == "default"
    assert world.freed == [FOLLOWER_PORT, RIGHT_PORT]
    _fits_its_adapter(plan.robot, world.tmp_path)
    assert load_bindings(write_run_settings(plan))["hf_so101_bimanual"]["right_port"] == RIGHT_PORT


def test_a_leader_set_runs_with_no_on_exit(world: World, past: None) -> None:
    _install_set("hf_so101_bimanual_leader")
    _set(world, "hf_so101_bimanual_leader")
    plan = world.plan("pair", SET_ID)
    assert "on_exit" not in plan.robot.kwargs
    assert set(plan.robot.kwargs) == {"left_port", "left_robot_id", "right_port", "right_robot_id",
                                      "use_default_calibration"}
    _fits_its_adapter(plan.robot, world.tmp_path)


def test_a_sets_arm_with_no_file_of_its_own_is_seeded_from_its_terminal_default(world: World, past: None) -> None:
    _install_set()
    _set(world)
    calibration(world.tmp_path, "robots/so_follower", f"usb-{RIGHT_SERIAL}")
    legacy = calibration(world.tmp_path, "robots/so_follower", "hf_so101_bimanual_left")
    plan = world.plan("pair", SET_ID)
    assert plan.robot.kwargs["left_calibration_path"] == str(legacy)
    assert "right_calibration_path" not in plan.robot.kwargs
    assert plan.robot.kwargs["use_default_calibration"] is True
    assert plan.robot.calibration == "copy"
    _fits_its_adapter(plan.robot, world.tmp_path)
    _set(world, set_id="usb-set-OTHER", left="/dev/cu.a", right="/dev/cu.b", left_id="usb-A", right_id="usb-B",
         right_usb={"serial_number": "B", "vid": "1a86", "pid": "55d3", "location": "20-1.7"})
    assert "left_calibration_path" not in world.plan("pair", SET_ID).robot.kwargs


def test_a_set_never_gets_port_robot_id_connect_mode_or_a_rest_pose(world: World, past: None) -> None:
    _install_set()
    _set(world, state="holding", rest_pose_deg=REST_POSE)
    kwargs = world.plan("pair", SET_ID).robot.kwargs
    assert not {"port", "robot_id", "connect_mode", "rest_pose_deg", "calibration_path"} & set(kwargs)


def test_a_set_with_an_arm_out_or_busy_is_refused_and_names_the_arm(world: World, past: None) -> None:
    _install_set()
    _set(world, right=None)
    assert world.refused("pair", SET_ID) == (409, "robot_offline", {"robot_id": SET_ID, "setting": "right_port"})
    world.store.remove(SET_ID)
    _set(world, left=None, right=None)
    assert world.refused("pair", SET_ID) == (409, "robot_offline", {"robot_id": SET_ID, "setting": "left_port"})
    world.store.remove(SET_ID)
    _set(world)
    world.robots.set_connected(SET_ID, False, "right_port")
    assert world.refused("pair", SET_ID) == (409, "robot_offline", {"robot_id": SET_ID, "setting": "right_port"})
    world.robots.set_connected(SET_ID, False)
    assert world.refused("pair", SET_ID) == (409, "robot_offline", {"robot_id": SET_ID, "setting": "left_port"})
    world.robots.set_connected(SET_ID, True)
    world.busy_ports.add(RIGHT_PORT)
    status, code, info = world.refused("pair", SET_ID)
    assert (status, code, info["robot_id"], info["setting"]) == (409, "port_busy", SET_ID, "right_port")


@pytest.mark.parametrize("answer", ["leader", "unsure", None])
def test_a_sets_arm_known_by_its_socket_has_its_role_checked(answer: str | None, world: World, past: None) -> None:
    _install_set()
    _set(world, right_id="usb-loc-20-1-3", right_usb={"serial_number": None, "vid": "1a86", "pid": "55d3",
                                                      "location": "20-1.3"})
    world.roles["usb-loc-20-1-3"] = answer
    if answer == "leader":
        assert world.refused("pair", SET_ID) == (
            409, "robot_needs_setup", {"robot_id": SET_ID, "reason": "role", "setting": "right_port"})
    else:
        assert world.plan("pair", SET_ID).robot.robot_id == SET_ID
    assert world.probed == ["usb-loc-20-1-3"]
