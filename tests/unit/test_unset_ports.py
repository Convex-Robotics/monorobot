"""No default and no guessed serial port, on every OS. Nothing here opens or lists a port.

The first USB serial port may be another device: an RPLIDAR's CP2102 runs its motor on the open's DTR line, and on
Linux the first ``ttyACM`` is whichever arm was plugged in first.
"""

from __future__ import annotations

import re
import shlex
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from monorobot.detect.types import ROBOT_TYPES, needs_port

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
MAC, LINUX = "darwin", "linux"
SERIAL_TYPES = ("hf_so101_follower", "hf_so101_leader", "lynxmotion_al5d", "irobot_create2")
USB_TYPES = tuple(slug for slug, rt in ROBOT_TYPES.items() if rt.connect == "usb")
ONE_PORT_TYPES = tuple(slug for slug in USB_TYPES if ROBOT_TYPES[slug].device_kwargs == ("port",))
LISTINGS = {
    (MAC, True): "`ls /dev/cu.usbmodem*` lists the arms.",
    (LINUX, True): "`ls -l /dev/serial/by-id/` lists the arms.",
    (MAC, False): "`ls /dev/cu.usbserial*` lists the USB serial cables.",
    (LINUX, False): "`ls -l /dev/serial/by-id/` lists the USB serial ports.",
}
# Never /dev/ttyACM0 or /dev/ttyUSB0, which may be another device. One with a <part> is quoted for the shell.
EXAMPLES = {
    (MAC, True): "/dev/tty.usbmodem123",
    (LINUX, True): "'/dev/serial/by-id/usb-1a86_USB_Single_Serial_<serial>-if00'",
    (MAC, False): "'/dev/cu.usbserial-<id>'",
    (LINUX, False): "'/dev/serial/by-id/usb-FTDI_<cable>-if00-port0'",
}
PORT = "/dev/cu.usbserial-NOT-OPENED"


def test_the_types_driven_over_a_serial_port() -> None:
    assert set(SERIAL_TYPES) <= {slug for slug in ROBOT_TYPES if needs_port(slug)}
    assert sorted(slug for slug in ROBOT_TYPES if needs_port(slug)) == sorted(USB_TYPES)
    for slug in ("sim_so101_follower", "i2rt_yam_pro_follower", "unitree_go2", "softbank_pepper", "my_own_robot"):
        assert not needs_port(slug), slug


def _app(tmp_path: Path, robot: dict[str, Any], peers: list[dict[str, Any]] | None = None) -> Path:
    from monorobot.cli.init import init_project

    project = init_project("unset", parent=tmp_path)
    robot_yaml = project / "robot.yaml"
    config = yaml.safe_load(robot_yaml.read_text())
    config["robot"] = robot
    if peers:
        config["also_uses"] = peers
    robot_yaml.write_text(yaml.safe_dump(config))
    return project


@pytest.fixture
def never_imported(monkeypatch: pytest.MonkeyPatch) -> None:
    def ran(_spec: object) -> None:
        raise AssertionError("the app was imported")

    monkeypatch.setattr("monorobot.cli.main._run_in_app_env", lambda *a, **k: None)
    monkeypatch.setattr("monorobot.cli.main._imported", ran)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    from monorobot.sdk.app_config import AppConfig
    from monorobot.sdk.bindings import apply_run_settings

    calls: list[dict[str, Any]] = []

    def from_config(cls, path, **kwargs):
        config = AppConfig.load(path)
        if kwargs.get("run_settings") is not None:
            config = apply_run_settings(config, kwargs["run_settings"])
        calls.append({"config": config, **kwargs})
        return SimpleNamespace(run=lambda: None)

    monkeypatch.setattr("monorobot.cli.main._run_in_app_env", lambda *a, **k: None)
    monkeypatch.setattr("monorobot.sdk.app.App.from_config", classmethod(from_config))
    return calls


def _start(project: Path, *args: str) -> Any:
    from monorobot.cli.main import app

    return CliRunner().invoke(app, ["start", str(project), *args])


def _out(result: Any) -> str:
    return " ".join(result.output.split())


def _reached_the_app(result: Any) -> bool:
    return isinstance(result.exception, AssertionError) and "imported" in str(result.exception)


def _bind(slug: str, kwargs: dict[str, Any]) -> None:
    from monorobot.sdk.bindings import bind

    bind(slug, kwargs)


@pytest.mark.parametrize("platform", [MAC, LINUX])
@pytest.mark.parametrize("slug", ONE_PORT_TYPES)
def test_start_refuses_the_robot_with_no_port_and_says_what_to_set(
    platform: str, slug: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, never_imported: None,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    project = _app(tmp_path, {"type": slug, "kwargs": {"baud": 9600}})
    result = _start(project)
    assert result.exit_code == 2, result.output
    out = _out(result)
    arm_board = ROBOT_TYPES[slug].family == "hf_so101"     # the SO-101 and the SO-100 share the board
    example = EXAMPLES[(platform, arm_board)]
    assert f"robot.yaml: {slug} has no port set, and none is ever guessed." in out
    assert f"`monorobot robot set {slug} --kwarg port={example}` (in this app)" in out
    assert f"`monorobot robot bind {slug} --kwarg port={example}` (every app on this computer)" in out
    assert out.endswith(LISTINGS[(platform, arm_board)])
    assert "/dev/ttyUSB0" not in out and "/dev/ttyACM0" not in out
    assert "port=<" not in out                        # a bare <port> is a shell redirection when pasted

    binding = tmp_path / "binding.yaml"
    binding.write_text(f"robots:\n  {slug}:\n    kwargs: {{port: /dev/serial/by-id/usb-FTDI_TEST-if00-port0}}\n")
    assert _reached_the_app(_start(project, "--binding", str(binding)))


@pytest.mark.parametrize("platform", [MAC, LINUX])
@pytest.mark.parametrize("slug", [s for s in USB_TYPES if s not in ONE_PORT_TYPES])
def test_a_two_port_robot_with_no_ports_is_refused_by_its_first_port_s_name(
    platform: str, slug: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, never_imported: None,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    result = _start(_app(tmp_path, {"type": slug, "kwargs": {"baud": 9600}}))
    assert result.exit_code == 2, result.output
    first = ROBOT_TYPES[slug].device_kwargs[0]
    assert f"--kwarg {first}=" in _out(result) and "--kwarg port=" not in _out(result)


@pytest.mark.parametrize("platform", [MAC, LINUX])
@pytest.mark.parametrize("slug", SERIAL_TYPES)
def test_a_required_peer_with_no_port_is_told_to_set_its_own_entry_never_robot_set(
    platform: str, slug: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, never_imported: None,
) -> None:
    """`robot set` writes only the `robot:` block, where another type would replace the app's robot."""
    monkeypatch.setattr(sys, "platform", platform)
    project = _app(tmp_path, {"type": "sim_so101_follower", "kwargs": {}},
                   [{"name": "helper", "type": slug, "required": True, "kwargs": {}}])
    result = _start(project)
    assert result.exit_code == 2, result.output
    out = _out(result)
    example = EXAMPLES[(platform, slug.startswith("hf_so101"))]
    assert f"robot.yaml, its helper: {slug} has no port set, and none is ever guessed." in out
    assert f"Set its port in robot.yaml, in the `also_uses` entry named helper (`kwargs: {{port: {example}}}`)" in out
    assert f"`monorobot robot bind {slug} --kwarg port={example}` (every app on this computer)" in out
    assert "robot set" not in out
    _bind(slug, {"port": PORT})
    assert _reached_the_app(_start(project))


@pytest.mark.parametrize("platform", [MAC, LINUX])
def test_the_advice_for_the_templates_teleop_block_works(
    platform: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, never_imported: None,
) -> None:
    from monorobot.cli.init import init_project
    from monorobot.cli.main import app

    monkeypatch.setattr(sys, "platform", platform)
    project = init_project("teleop", parent=tmp_path)
    monkeypatch.chdir(project)
    runner = CliRunner()

    def follow(advice: str, port: str) -> Any:
        argv = shlex.split(advice)[1:]
        argv = [f"port={port}" if arg.startswith("port=") else arg for arg in argv]
        return runner.invoke(app, argv)

    out = _out(_start(project))
    robot_set = re.search(r"`(monorobot robot set hf_so101_follower [^`]*)`", out)
    assert robot_set is not None, out
    assert follow(robot_set.group(1), "/dev/tty.usbmodemFOLLOWER").exit_code == 0

    robot_yaml = project / "robot.yaml"
    text = robot_yaml.read_text()
    block = text[text.index("# also_uses:"):text.index("#     kwargs: {use_default_calibration: true}\n")]
    block += "#     kwargs: {use_default_calibration: true}\n"
    robot_yaml.write_text(text.replace(block, re.sub(r"(?m)^# ", "", block)))
    assert "also_uses:\n  - name: leader" in robot_yaml.read_text()

    result = _start(project)
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert "its leader: hf_so101_leader has no port set" in out and "robot set" not in out
    robot_bind = re.search(r"`(monorobot robot bind hf_so101_leader [^`]*)`", out)
    assert robot_bind is not None, out
    assert follow(robot_bind.group(1), "/dev/tty.usbmodemLEADER").exit_code == 0
    assert _reached_the_app(_start(project))
    config = yaml.safe_load(robot_yaml.read_text())
    assert config["robot"]["type"] == "hf_so101_follower"
    assert config["robot"]["kwargs"]["port"] == "/dev/tty.usbmodemFOLLOWER"
    assert config["also_uses"][0]["type"] == "hf_so101_leader"


@pytest.mark.parametrize(("port", "said"), [
    (None, "irobot_create2 has no port set"), ("", "irobot_create2 has no port set"),
    ("   ", "irobot_create2 has no port set"), (7, "irobot_create2's port isn't a serial port's name (got 7)"),
])
def test_start_refuses_a_port_that_names_none(port: Any, said: str, tmp_path: Path, never_imported: None) -> None:
    project = _app(tmp_path, {"type": "irobot_create2", "kwargs": {"port": port}})
    result = _start(project)
    assert result.exit_code == 2, result.output
    assert said in _out(result)


@pytest.mark.parametrize("blank", [None, ""])
def test_a_blank_machine_binding_over_robot_yamls_port_names_the_bindings(
    blank: Any, tmp_path: Path, never_imported: None,
) -> None:
    from monorobot.sdk.bindings import bindings_path

    project = _app(tmp_path, {"type": "irobot_create2", "kwargs": {"port": PORT}})
    _bind("irobot_create2", {"port": blank})
    result = _start(project)
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert f"{bindings_path().name}: irobot_create2 has no port set" in out
    assert f"This computer's settings for irobot_create2 replace robot.yaml's port, {PORT}." in out
    assert "`monorobot robot unbind irobot_create2 port`" in out
    assert "`monorobot robot bind irobot_create2 --kwarg port=" in out
    assert "robot set" not in out and "robot.yaml:" not in out


def test_a_run_settings_file_with_no_port_is_named(tmp_path: Path, never_imported: None) -> None:
    """A --binding that runs the robot as another type gives it that type's settings only."""
    project = _app(tmp_path, {"type": "hf_so101_follower", "kwargs": {"port": PORT}})
    (project / "pyproject.toml").write_text(
        '[project]\nname = "unset"\n\n[tool.monorobot]\nrobots = ["hf_so101_follower", "lynxmotion_al5d"]\n')
    binding = tmp_path / "run.binding.yaml"
    binding.write_text("run:\n  robot_type: lynxmotion_al5d\nrobots:\n  lynxmotion_al5d:\n    kwargs: {baud: 9600}\n")
    result = _start(project, "--binding", str(binding))
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert "run.binding.yaml: lynxmotion_al5d has no port set" in out
    assert "This run's settings for lynxmotion_al5d name no port. Name its port there" in out
    assert "robot set" not in out


def test_the_replay_app_runs_from_the_terminal_without_its_leader(
    tmp_path: Path, started: list[dict[str, Any]],
) -> None:
    project = tmp_path / "replay"
    shutil.copytree(REPO_ROOT / "tests" / "e2e" / "apps" / "replay", project)
    leader = yaml.safe_load((project / "robot.yaml").read_text())["also_uses"][0]
    assert (leader["required"], "port" in leader["kwargs"]) == (False, False)
    _bind("hf_so101_follower", {"port": PORT})
    result = _start(project)
    assert result.exit_code == 0, result.output
    out = _out(result)
    assert ("Leaving out its leader: hf_so101_leader has no port set, and none is ever guessed. "
            "The app runs without it") in out
    assert out.count("Leaving out its leader") == 1
    (call,) = started
    assert call["run_settings"].left_out == frozenset({"leader"})
    assert call["config"].also_uses == []
    assert call["config"].robot.kwargs["port"] == PORT


def test_an_optional_peer_with_its_port_still_runs(tmp_path: Path, started: list[dict[str, Any]]) -> None:
    project = _app(tmp_path, {"type": "hf_so101_follower", "kwargs": {"port": PORT}},
                   [{"name": "leader", "type": "hf_so101_leader", "required": False, "kwargs": {}}])
    _bind("hf_so101_leader", {"port": "/dev/cu.usbmodemLEADER"})
    result = _start(project)
    assert result.exit_code == 0, result.output
    assert "Leaving out" not in result.output
    assert [peer.name for peer in started[0]["config"].also_uses] == ["leader"]


@pytest.mark.parametrize(("robot", "peer", "said"), [
    ({"type": "hf_so101_follower", "kwargs": {"port": "/dev/cu.usbmodemA"}},
     {"name": "leader", "type": "hf_so101_leader", "required": True, "kwargs": {"port": "/dev/tty.usbmodemA"}},
     "its robot (hf_so101_follower) and its leader (hf_so101_leader) both name the port /dev/cu.usbmodemA"),
    ({"type": "i2rt_yam_pro_follower", "kwargs": {"channel": "can0"}},
     {"name": "leader", "type": "i2rt_yam_pro_leader", "required": True, "kwargs": {"channel": "can0"}},
     "its robot (i2rt_yam_pro_follower) and its leader (i2rt_yam_pro_leader) both name the CAN channel can0"),
])
def test_two_robots_on_one_device_are_refused(
    robot: dict[str, Any], peer: dict[str, Any], said: str, tmp_path: Path, never_imported: None,
) -> None:
    """A leader on the follower's port or CAN channel would get the other arm's commands or torques.

    On macOS a tty. and a cu. name are one device.
    """
    result = _start(_app(tmp_path, robot, [peer]))
    assert result.exit_code == 2, result.output
    assert said in _out(result)


@pytest.mark.parametrize("robot", [
    {"type": "sim_so101_follower", "kwargs": {}},
    {"type": "softbank_pepper", "kwargs": {"ip": "192.0.2.10"}},          # network: its `port` is NAOqi's TCP port
    {"type": "softbank_pepper", "kwargs": {"ip": "192.0.2.10", "port": 9559}},
    {"type": "unitree_go2", "kwargs": {}},
])
def test_start_leaves_robots_with_no_serial_port_alone(
    robot: dict[str, Any], tmp_path: Path, never_imported: None,
) -> None:
    assert _reached_the_app(_start(_app(tmp_path, robot)))


@pytest.mark.parametrize(("slug", "needed"), [
    ("hf_so101_follower", "`port`"), ("lynxmotion_al5d", "`port`"), ("irobot_create2", "`port`"),
    ("i2rt_yam_pro_follower", "`channel`"), ("i2rt_yam_pro_leader", "`channel`"), ("softbank_pepper", "`ip`"),
    ("sim_so101_follower", "`robot_id`"),
])
def test_the_legacy_run_refuses_a_robot_whose_driver_needs_a_setting(
    slug: str, needed: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env: Any,
) -> None:
    """`monorobot run` starts the robot with no settings, so it refuses before a HALServer starts, not a TypeError."""
    from monorobot.cli.main import app

    def started(*_a: Any, **_k: Any) -> None:
        raise AssertionError("a HALServer was started")

    monkeypatch.setattr("monorobot.cli.main._start_hal_server_thread", started)
    monkeypatch.setattr("monorobot.cli.main._load_app_entry", started)
    switch_env(MONOROBOT_SIM_ONLY=None)
    (tmp_path / "main.py").write_text("def run(robot):\n    raise AssertionError('ran')\n")
    result = CliRunner().invoke(app, ["run", str(tmp_path), "--robot", slug])
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert f"`monorobot run` starts {slug} with no settings, and its driver needs {needed}" in out
    assert "Make the app an `App` with a robot.yaml that names it (`monorobot init` makes one)" in out
    assert "then run it with `monorobot start`." in out
    assert "Traceback" not in result.output


def test_the_legacy_run_under_the_interlock_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.cli.main import app

    monkeypatch.setattr("monorobot.cli.main._load_app_entry", lambda *_a: pytest.fail("the app was loaded"))
    result = CliRunner().invoke(app, ["run", str(tmp_path), "--robot", "irobot_create2"])
    assert result.exit_code == 2, result.output
    assert "irobot_create2 is not a simulated robot" in _out(result)


@pytest.mark.parametrize(("slug", "kwargs"), [
    ("irobot_create2", {}),
    ("lynxmotion_al5d", {}),
    ("hf_so101_follower", {}),
    ("irobot_create2", {"port": ""}),
    ("lynxmotion_al5d", {"port": None}),
    ("hf_so101_leader", {"port": "  "}),
    ("hf_so101_follower", {"port": ""}),       # the follower's own check: lerobot raises nothing for these
    ("hf_so101_follower", {"port": None}),
])
def test_load_adapter_never_builds_one_with_no_port(
    slug: str, kwargs: dict[str, Any], monkeypatch: pytest.MonkeyPatch, switch_env: Any,
) -> None:
    import serial
    import serial.tools.list_ports

    from monorobot.hal.registry import load_adapter

    def touched(*_a: Any, **_k: Any) -> None:
        raise AssertionError("a serial port was listed or opened")

    monkeypatch.setattr(serial, "Serial", touched)
    monkeypatch.setattr(serial.tools.list_ports, "comports", touched)
    switch_env(MONOROBOT_SIM_ONLY=None)
    with pytest.raises((TypeError, ValueError), match="port"):
        load_adapter(slug, **kwargs)


FOLLOWER, LEADER = "/dev/cu.usbmodemFOLLOWERX", "/dev/cu.usbmodemLEADERX"


def _pair(tmp_path: Path, *, required: bool = True, leader_port: str | None = LEADER) -> Path:
    leader_kwargs = {} if leader_port is None else {"port": leader_port}
    return _app(tmp_path, {"type": "hf_so101_follower", "kwargs": {"port": FOLLOWER}},
                [{"name": "leader", "type": "hf_so101_leader", "required": required, "kwargs": leader_kwargs}])


def test_a_machine_binding_that_puts_two_robots_on_one_port_is_named(tmp_path: Path, never_imported: None) -> None:
    from monorobot.sdk.bindings import bindings_path

    project = _pair(tmp_path)
    _bind("hf_so101_leader", {"port": FOLLOWER.replace("/dev/cu.", "/dev/tty.")})
    result = _start(project)
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert (f"{bindings_path().name}: its robot (hf_so101_follower) and its leader (hf_so101_leader) both name "
            f"the port {FOLLOWER}, set by this computer's settings for hf_so101_leader (robot.yaml names {LEADER} "
            "for its leader).") in out
    assert "`monorobot robot bind hf_so101_leader --kwarg port=" in out
    assert "`monorobot robot unbind hf_so101_leader port`" in out
    assert "robot.yaml:" not in out and "robot set" not in out


def test_a_run_settings_file_that_puts_two_robots_on_one_port_is_named(tmp_path: Path, never_imported: None) -> None:
    project = _pair(tmp_path)
    binding = tmp_path / "pair.binding.yaml"
    binding.write_text(f"robots:\n  hf_so101_leader:\n    kwargs: {{port: {FOLLOWER}}}\n")
    result = _start(project, "--binding", str(binding))
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert (f"pair.binding.yaml: its robot (hf_so101_follower) and its leader (hf_so101_leader) both name the port "
            f"{FOLLOWER}, set by this run's settings for hf_so101_leader. Give each robot its own port there.") in out
    assert "robot.yaml:" not in out


def test_an_optional_peer_on_the_robots_port_is_refused_not_left_out(tmp_path: Path, never_imported: None) -> None:
    result = _start(_pair(tmp_path, required=False, leader_port=FOLLOWER))
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert ("robot.yaml: its robot (hf_so101_follower) and its leader (hf_so101_leader) both name the port "
            f"{FOLLOWER}") in out
    assert "Leaving out" not in out


def test_a_by_id_link_and_its_device_are_one_port(tmp_path: Path, never_imported: None) -> None:
    device = tmp_path / "ttyACM9"
    device.touch()
    link = tmp_path / "usb-1a86_USB_Single_Serial_TEST-if00"
    link.symlink_to(device)
    project = _app(tmp_path / "app", {"type": "hf_so101_follower", "kwargs": {"port": str(link)}},
                   [{"name": "leader", "type": "hf_so101_leader", "required": True, "kwargs": {"port": str(device)}}])
    result = _start(project)
    assert result.exit_code == 2, result.output
    assert f"both name the port {device.resolve()}." in _out(result)


def test_a_machine_binding_that_blanks_an_optional_peers_port_says_so(
    tmp_path: Path, started: list[dict[str, Any]],
) -> None:
    project = _pair(tmp_path, required=False)
    _bind("hf_so101_leader", {"port": None})
    result = _start(project)
    assert result.exit_code == 0, result.output
    assert ("Leaving out its leader: hf_so101_leader has no port set, and none is ever guessed (this computer's "
            f"settings for hf_so101_leader replace robot.yaml's port, {LEADER}; `monorobot robot unbind "
            "hf_so101_leader port` uses robot.yaml's again). The app runs without it") in _out(result)
    assert started[0]["config"].also_uses == []


def test_a_run_settings_file_that_blanks_an_optional_peers_port_says_so(
    tmp_path: Path, started: list[dict[str, Any]],
) -> None:
    project = _pair(tmp_path, required=False)
    binding = tmp_path / "pair.binding.yaml"
    binding.write_text("robots:\n  hf_so101_leader:\n    kwargs: {port: ''}\n")
    result = _start(project, "--binding", str(binding))
    assert result.exit_code == 0, result.output
    out = _out(result)
    assert "Leaving out its leader: hf_so101_leader has no port set, and none is ever guessed (this run's settings " \
           "for hf_so101_leader in " in out
    assert "pair.binding.yaml name no port). The app runs without it" in out


UNFILLED = "/dev/serial/by-id/usb-FTDI_<cable>-if00-port0"


def test_an_unfilled_example_in_robot_yaml_is_refused(tmp_path: Path, never_imported: None) -> None:
    result = _start(_app(tmp_path, {"type": "irobot_create2", "kwargs": {"port": UNFILLED}}))
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert f"robot.yaml: irobot_create2's port is still an example to fill in, {UNFILLED}." in out
    assert "`monorobot robot set irobot_create2 --kwarg port=" in out


def test_an_unfilled_example_bound_on_this_computer_names_the_bindings(tmp_path: Path, never_imported: None) -> None:
    from monorobot.sdk.bindings import bindings_path

    project = _app(tmp_path, {"type": "irobot_create2", "kwargs": {}})
    _bind("irobot_create2", {"port": UNFILLED})
    result = _start(project)
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert (f"{bindings_path().name}: irobot_create2's port is still an example to fill in, {UNFILLED}. This "
            "computer's settings for irobot_create2 set that port.") in out
    assert "`monorobot robot unbind irobot_create2 port`" in out


def test_with_a_run_settings_file_the_advice_names_it_not_robot_bind(tmp_path: Path, never_imported: None) -> None:
    """With --binding this computer's bindings are not read for the run, so `robot bind` would do nothing."""
    project = _app(tmp_path, {"type": "irobot_create2", "kwargs": {}})
    binding = tmp_path / "other.binding.yaml"
    binding.write_text("robots:\n  lynxmotion_al5d:\n    kwargs: {port: /dev/cu.usbserial-OTHER}\n")
    result = _start(project, "--binding", str(binding))
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert "robot.yaml: irobot_create2 has no port set" in out
    assert "`monorobot robot set irobot_create2 --kwarg port=" in out
    assert "other.binding.yaml for this run (`robots:`, `irobot_create2:`, `kwargs: {port: " in out
    assert "robot bind" not in out
