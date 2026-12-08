"""`monorobot start` with a robot that names two devices, a serial port or a CAN channel per arm. Nothing here opens
or lists a port or a CAN channel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from monorobot.detect.types import ROBOT_TYPES
from monorobot.robot_types import load

pytestmark = pytest.mark.unit

PAIR, SINGLE, CAN_PAIR, CAN_SINGLE = "test_pair_usb", "test_single_usb", "test_pair_can", "test_single_can"
LEFT, RIGHT = "/dev/cu.usbmodemLEFTARM", "/dev/cu.usbmodemRIGHTARM"      # names only: nothing here opens a port

DECLARATION = '''family = "test_two_devices"
position = 9000
extra = ""
extras = []

[shared]
kind = "arm"
macos = "by_hand"
linux = "by_hand"
add_by_hand = []
stop_effect = "holds"
capabilities = ["arm"]
joints = ["left_base", "right_base"]

[[robot]]
slug = "test_pair_usb"
name = "Test arm pair"
model = "T2"
connect = "usb"
device_kwargs = ["left_port", "right_port"]
adapter = "tests.fake_driver:TestArmAdapter"
hal_ports = [6101, 6102]

[[robot]]
slug = "test_single_usb"
name = "Test single arm"
model = "T1"
connect = "usb"
adapter = "tests.fake_driver:TestArmAdapter"
hal_ports = [6103, 6104]

[[robot]]
slug = "test_pair_can"
name = "Test CAN pair"
model = "C2"
connect = "can"
device_kwargs = ["right_channel", "left_channel"]
adapter = "tests.fake_driver:TestArmAdapter"
hal_ports = [6105, 6106]

[[robot]]
slug = "test_single_can"
name = "Test CAN arm"
model = "C1"
connect = "can"
adapter = "tests.fake_driver:TestArmAdapter"
hal_ports = [6107, 6108]
'''


@pytest.fixture(autouse=True)
def two_device_types(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Add the test types to the table for this test only."""
    folder = tmp_path_factory.mktemp("declarations")
    (folder / "test_two_devices.toml").write_text(DECLARATION, encoding="utf-8")
    (family,) = load(folder)
    for rt in family.robots:
        monkeypatch.setitem(ROBOT_TYPES, rt.slug, rt)


@pytest.fixture(autouse=True)
def never_imported(monkeypatch: pytest.MonkeyPatch) -> None:
    """``start`` stops before the app: importing it fails the test (so no driver could open a device)."""
    def ran(_spec: object) -> None:
        raise AssertionError("the app was imported")

    monkeypatch.setattr("monorobot.cli.main._run_in_app_env", lambda *a, **k: None)
    monkeypatch.setattr("monorobot.cli.main._imported", ran)


def _app(tmp_path: Path, robot: dict[str, Any], peers: list[dict[str, Any]] | None = None) -> Path:
    from monorobot.cli.init import init_project

    project = init_project("devices", parent=tmp_path)
    robot_yaml = project / "robot.yaml"
    config = yaml.safe_load(robot_yaml.read_text())
    config["robot"] = robot
    if peers:
        config["also_uses"] = peers
    robot_yaml.write_text(yaml.safe_dump(config))
    return project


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


def test_the_test_types_name_their_devices() -> None:
    from monorobot.detect.types import device_kwargs, needs_port

    assert device_kwargs(PAIR) == ("left_port", "right_port") and needs_port(PAIR)
    assert device_kwargs(SINGLE) == ("port",)
    assert device_kwargs(CAN_PAIR) == ("right_channel", "left_channel") and not needs_port(CAN_PAIR)
    assert device_kwargs(CAN_SINGLE) == ("channel",)


def test_a_two_port_type_with_both_ports_set_runs(tmp_path: Path) -> None:
    result = _start(_app(tmp_path, {"type": PAIR, "kwargs": {"left_port": LEFT, "right_port": RIGHT}}))
    assert _reached_the_app(result), result.output


@pytest.mark.parametrize(("kwargs", "missing"), [
    ({"right_port": RIGHT}, "left_port"),
    ({"left_port": LEFT}, "right_port"),
    ({"left_port": LEFT, "right_port": "  "}, "right_port"),
    ({}, "left_port"),
    ({"port": LEFT}, "left_port"),                     # `port` is not one of its settings
])
def test_a_two_port_type_missing_a_port_is_refused_and_told_which(
    kwargs: dict[str, Any], missing: str, tmp_path: Path,
) -> None:
    result = _start(_app(tmp_path, {"type": PAIR, "kwargs": kwargs}))
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert f"robot.yaml: {PAIR} has no {missing} set, and none is ever guessed." in out
    assert f"`monorobot robot set {PAIR} --kwarg {missing}=" in out
    assert f"`monorobot robot bind {PAIR} --kwarg {missing}=" in out
    assert "--kwarg port=" not in out


def test_a_two_port_type_told_the_second_port_once_the_first_is_set(tmp_path: Path) -> None:
    project = _app(tmp_path, {"type": PAIR, "kwargs": {}})
    assert f"{PAIR} has no left_port set" in _out(_start(project))
    _bind(PAIR, {"left_port": LEFT})
    out = _out(_start(project))
    assert f"{PAIR} has no right_port set" in out and "left_port" not in out.split("guessed", 1)[0]
    _bind(PAIR, {"right_port": RIGHT})
    assert _reached_the_app(_start(project))


def test_an_unfilled_example_in_the_second_port_is_refused(tmp_path: Path) -> None:
    example = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_<serial>-if00"
    result = _start(_app(tmp_path, {"type": PAIR, "kwargs": {"left_port": LEFT, "right_port": example}}))
    assert result.exit_code == 2, result.output
    assert f"{PAIR}'s right_port is still an example to fill in, {example}." in _out(result)


def test_a_blank_machine_binding_over_one_port_names_the_bindings(tmp_path: Path) -> None:
    from monorobot.sdk.bindings import bindings_path

    project = _app(tmp_path, {"type": PAIR, "kwargs": {"left_port": LEFT, "right_port": RIGHT}})
    _bind(PAIR, {"right_port": ""})
    result = _start(project)
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert f"{bindings_path().name}: {PAIR} has no right_port set" in out
    assert f"This computer's settings for {PAIR} replace robot.yaml's right_port, {RIGHT}." in out
    assert f"`monorobot robot unbind {PAIR} right_port`" in out


def test_an_optional_two_port_peer_with_a_port_missing_is_left_out(tmp_path: Path) -> None:
    from monorobot.cli import main

    seen: list[Any] = []
    real = main._check_ports

    def check(*args: Any, **kwargs: Any) -> Any:
        found = real(*args, **kwargs)
        seen.append(found[1])
        return found

    project = _app(tmp_path, {"type": SINGLE, "kwargs": {"port": LEFT}},
                   [{"name": "pair", "type": PAIR, "required": False, "kwargs": {"left_port": RIGHT}}])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(main, "_check_ports", check)
        result = _start(project)
    assert _reached_the_app(result), result.output
    assert seen == [{"pair": f"{PAIR} has no right_port set, and none is ever guessed"}]


def test_two_robots_on_one_port_through_left_port_and_port_are_refused(tmp_path: Path) -> None:
    project = _app(tmp_path, {"type": PAIR, "kwargs": {"left_port": LEFT, "right_port": RIGHT}},
                   [{"name": "helper", "type": SINGLE, "required": True,
                     "kwargs": {"port": LEFT.replace("/dev/cu.", "/dev/tty.")}}])
    result = _start(project)
    assert result.exit_code == 2, result.output
    assert (f"robot.yaml: its robot ({PAIR}) and its helper ({SINGLE}) both name the port {LEFT}. "
            "Give each robot its own port.") in _out(result)


def test_a_machine_binding_that_puts_a_peer_on_an_arms_port_is_named(tmp_path: Path) -> None:
    from monorobot.sdk.bindings import bindings_path

    project = _app(tmp_path, {"type": PAIR, "kwargs": {"left_port": LEFT, "right_port": RIGHT}},
                   [{"name": "helper", "type": SINGLE, "required": True,
                     "kwargs": {"port": "/dev/cu.usbmodemHELPER"}}])
    _bind(PAIR, {"right_port": "/dev/cu.usbmodemHELPER"})
    result = _start(project)
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert (f"{bindings_path().name}: its robot ({PAIR}) and its helper ({SINGLE}) both name the port "
            f"/dev/cu.usbmodemHELPER, set by this computer's settings for {PAIR} (robot.yaml names {RIGHT} for its "
            "robot's right_port).") in out
    assert f"`monorobot robot bind {PAIR} --kwarg right_port=" in out
    assert f"`monorobot robot unbind {PAIR} right_port`" in out


def test_one_robot_naming_one_port_twice_is_refused(tmp_path: Path) -> None:
    project = _app(tmp_path, {"type": PAIR, "kwargs": {
        "left_port": LEFT, "right_port": LEFT.replace("/dev/cu.", "/dev/tty.")}})
    result = _start(project)
    assert result.exit_code == 2, result.output
    assert (f"robot.yaml: its robot ({PAIR}) names the port {LEFT} twice, as left_port and right_port. Its "
            "left_port and right_port must each name their own port.") in _out(result)


def test_a_by_id_link_and_its_device_in_one_robot_are_one_port(tmp_path: Path) -> None:
    device = tmp_path / "ttyACM7"
    device.touch()
    link = tmp_path / "usb-1a86_USB_Single_Serial_TEST-if00"
    link.symlink_to(device)
    result = _start(_app(tmp_path / "app", {"type": PAIR, "kwargs": {"left_port": str(link),
                                                                     "right_port": str(device)}}))
    assert result.exit_code == 2, result.output
    assert f"names the port {device.resolve()} twice, as left_port and right_port." in _out(result)


def test_a_run_settings_file_that_puts_both_arms_on_one_port_is_named(tmp_path: Path) -> None:
    project = _app(tmp_path, {"type": PAIR, "kwargs": {"left_port": LEFT, "right_port": RIGHT}})
    binding = tmp_path / "pair.binding.yaml"
    binding.write_text(f"robots:\n  {PAIR}:\n    kwargs: {{right_port: {LEFT}}}\n")
    result = _start(project, "--binding", str(binding))
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert (f"pair.binding.yaml: its robot ({PAIR}) names the port {LEFT} twice, as left_port and right_port. Its "
            f"left_port and right_port must each name their own port, set by this run's settings for {PAIR}. "
            "Change one there.") in out
    assert "robot.yaml:" not in out


def test_a_machine_binding_that_puts_both_arms_on_one_port_is_named(tmp_path: Path) -> None:
    from monorobot.sdk.bindings import bindings_path

    project = _app(tmp_path, {"type": PAIR, "kwargs": {"left_port": LEFT, "right_port": RIGHT}})
    _bind(PAIR, {"left_port": RIGHT})
    result = _start(project)
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert (f"{bindings_path().name}: its robot ({PAIR}) names the port {RIGHT} twice, as left_port and "
            f"right_port.") in out
    assert f"(robot.yaml names {LEFT} for its robot's left_port)" in out
    assert f"`monorobot robot unbind {PAIR} left_port`" in out


def test_a_two_channel_type_naming_can0_twice_is_refused(tmp_path: Path) -> None:
    result = _start(_app(tmp_path, {"type": CAN_PAIR, "kwargs": {"right_channel": "can0", "left_channel": "can0"}}))
    assert result.exit_code == 2, result.output
    assert (f"robot.yaml: its robot ({CAN_PAIR}) names the CAN channel can0 twice, as right_channel and "
            "left_channel. Its right_channel and left_channel must each name their own CAN channel.") in _out(result)


def test_a_two_channel_type_on_two_channels_runs(tmp_path: Path) -> None:
    project = _app(tmp_path, {"type": CAN_PAIR, "kwargs": {"right_channel": "can0", "left_channel": "can1"}})
    assert _reached_the_app(_start(project))


def test_two_runs_robots_on_one_channel_through_left_channel_and_channel_are_refused(tmp_path: Path) -> None:
    project = _app(tmp_path, {"type": CAN_PAIR, "kwargs": {"right_channel": "can0", "left_channel": "can1"}},
                   [{"name": "leader", "type": CAN_SINGLE, "required": True, "kwargs": {"channel": "can1"}}])
    result = _start(project)
    assert result.exit_code == 2, result.output
    assert (f"robot.yaml: its robot ({CAN_PAIR}) and its leader ({CAN_SINGLE}) both name the CAN channel can1. "
            "Give each robot its own CAN channel.") in _out(result)


def test_a_machine_binding_that_puts_both_arms_on_one_channel_says_how_to_put_it_right(tmp_path: Path) -> None:
    project = _app(tmp_path, {"type": CAN_PAIR, "kwargs": {"right_channel": "can0", "left_channel": "can1"}})
    _bind(CAN_PAIR, {"left_channel": "can0"})
    result = _start(project)
    assert result.exit_code == 2, result.output
    out = _out(result)
    assert "names the CAN channel can0 twice, as right_channel and left_channel" in out
    assert f"`monorobot robot bind {CAN_PAIR} --kwarg left_channel='<interface>'`" in out
    assert f"`monorobot robot unbind {CAN_PAIR} left_channel`" in out


def test_a_two_channel_type_with_a_channel_left_out_is_not_refused_by_start(tmp_path: Path) -> None:
    """A CAN channel is never asked for by `start` (its driver says what is missing); only a shared one is."""
    assert _reached_the_app(_start(_app(tmp_path, {"type": CAN_PAIR, "kwargs": {"right_channel": "can0"}})))


@pytest.mark.parametrize("system", ["darwin", "linux"])
def test_a_two_port_type_with_the_new_apps_port_placeholder_left_is_refused(
    system: str, tmp_path: Path,
) -> None:
    from monorobot.cli.init import PLACEHOLDER_PORTS

    placeholder = PLACEHOLDER_PORTS[system]
    result = _start(_app(tmp_path, {"type": PAIR, "kwargs": {
        "left_port": LEFT, "right_port": RIGHT, "port": placeholder}}))
    assert result.exit_code == 2, result.output
    assert (f"robot.yaml: {PAIR}'s port is still the new app's placeholder, {placeholder}. {PAIR} names its serial "
            "ports in left_port and right_port, not port: remove its port.") in _out(result)


def test_an_optional_two_port_peer_with_the_port_placeholder_left_is_refused_not_left_out(tmp_path: Path) -> None:
    from monorobot.cli.init import PLACEHOLDER_PORTS

    placeholder = PLACEHOLDER_PORTS["darwin"]
    project = _app(tmp_path, {"type": SINGLE, "kwargs": {"port": "/dev/cu.usbmodemSINGLE"}},
                   [{"name": "pair", "type": PAIR, "required": False,
                     "kwargs": {"left_port": LEFT, "right_port": RIGHT, "port": placeholder}}])
    result = _start(project)
    assert result.exit_code == 2, result.output
    assert f"robot.yaml, its pair: {PAIR}'s port is still the new app's placeholder, {placeholder}." in _out(result)


def test_a_two_port_type_with_another_port_setting_still_runs(tmp_path: Path) -> None:
    """Only the new app's placeholder is refused in a `port` the type does not use."""
    project = _app(tmp_path, {"type": PAIR, "kwargs": {"left_port": LEFT, "right_port": RIGHT}})
    assert _reached_the_app(_start(project))


def test_a_machine_binding_that_puts_two_families_on_one_port_shows_one_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    monkeypatch.setattr(sys, "platform", "darwin")
    shared = "/dev/cu.usbserialSHARED"
    project = _app(tmp_path, {"type": "hf_so101_follower", "kwargs": {"port": "/dev/cu.usbmodemFOLLOWER"}},
                   [{"name": "arm", "type": "lynxmotion_al5d", "required": True,
                     "kwargs": {"port": "/dev/cu.usbserialARM"}}])
    _bind("hf_so101_follower", {"port": shared})
    _bind("lynxmotion_al5d", {"port": shared})
    result = _start(project)
    assert result.exit_code == 2, result.output
    assert ("Bind the right one with `monorobot robot bind hf_so101_follower --kwarg port='/dev/cu.usbserial-<id>'` "
            "or `monorobot robot bind lynxmotion_al5d --kwarg port='/dev/cu.usbserial-<id>'`, or use robot.yaml's "
            "again with `monorobot robot unbind hf_so101_follower port` and `monorobot robot unbind lynxmotion_al5d "
            "port`.") in _out(result)


# The engine's own OpenArm pairs: the leader pair's channels are checked as the follower pair's are.

OPENARM_PAIR, OPENARM_LEADER_PAIR = "enactic_openarm_bimanual", "enactic_openarm_bimanual_leader"


def test_the_openarm_leader_pair_naming_one_channel_twice_is_refused(tmp_path: Path) -> None:
    project = _app(tmp_path, {"type": OPENARM_LEADER_PAIR, "kwargs": {"right_channel": "can0", "left_channel": "can0"}})
    result = _start(project)
    assert result.exit_code == 2, result.output
    assert (f"robot.yaml: its robot ({OPENARM_LEADER_PAIR}) names the CAN channel can0 twice, as right_channel and "
            "left_channel.") in _out(result)


def test_the_openarm_pairs_on_one_channel_are_refused_and_on_four_run(tmp_path: Path) -> None:
    leader = {"name": "leader", "type": OPENARM_LEADER_PAIR, "required": True,
              "kwargs": {"right_channel": "can1", "left_channel": "can2"}}
    project = _app(tmp_path / "shared", {"type": OPENARM_PAIR, "kwargs": {"right_channel": "can0",
                                                                          "left_channel": "can1"}}, [leader])
    result = _start(project)
    assert result.exit_code == 2, result.output
    assert (f"robot.yaml: its robot ({OPENARM_PAIR}) and its leader ({OPENARM_LEADER_PAIR}) both name the CAN "
            "channel can1. Give each robot its own CAN channel.") in _out(result)
    leader["kwargs"] = {"right_channel": "can2", "left_channel": "can3"}
    project = _app(tmp_path / "apart", {"type": OPENARM_PAIR, "kwargs": {"right_channel": "can0",
                                                                         "left_channel": "can1"}}, [leader])
    assert _reached_the_app(_start(project))
