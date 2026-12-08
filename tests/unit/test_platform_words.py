"""The engine's words and examples per OS."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from monorobot import words

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE = REPO_ROOT / "monorobot"
MAC, LINUX = "darwin", "linux"


@pytest.mark.source_tree
def test_this_mac_is_written_only_where_the_words_are_chosen_per_os() -> None:
    found = [
        f"{path.relative_to(REPO_ROOT)}:{number}"
        for path in sorted(ENGINE.rglob("*"))
        if path.is_file() and path.suffix in (".py", ".md", ".yaml", ".toml", ".txt")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "this Mac" in line
    ]
    assert found and all(entry.startswith("monorobot/words.py:") for entry in found), found


@pytest.mark.parametrize(("platform", "computer"), [
    (MAC, "this Mac"), (LINUX, "this computer"), ("win32", "this computer"),
])
def test_this_computer_in_each_oss_words(platform: str, computer: str) -> None:
    assert words.this_computer(platform) == computer


@pytest.mark.parametrize(("platform", "computer"), [(MAC, "this Mac"), (LINUX, "this computer")])
def test_the_engines_messages_name_this_computer_in_its_words(
    platform: str, computer: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.packaging.envs import _failure
    from monorobot.serve import publish
    from monorobot.serve.clips import _clip_gone
    from monorobot.serve.driver_python import DriverMissing
    from monorobot.serve.robots import RobotsService

    monkeypatch.setattr(sys, "platform", platform)
    assert RobotsService.unknown("usb-1").message == f"This robot isn't on {computer} anymore."
    assert _clip_gone("c_1").message == f"This clip isn't on {computer} anymore."
    assert str(DriverMissing("hf_so101")) == (
        f"no Python on {computer} can import the hf_so101 driver yet: get it ready first")
    assert publish.key_not_ready("missing") == f"No signing key is set up on {computer} yet"
    assert publish.key_not_ready("unregistered") == "The signing key is not on your GitHub account yet"
    failed = _failure("pick", ["Because feetech-servo-sdk==1.0.0 has no wheels with a matching platform tag and",
                               "Wheels are required for `feetech-servo-sdk` because building from source is disabled"])
    assert str(failed).startswith(f"feetech-servo-sdk has no ready-made package for {computer}, so pick can't")


@pytest.mark.parametrize(("platform", "said"), [
    (MAC, {"cmd_period": "stopped with Cmd+period.", "tray": "stopped from the menu bar.",
           "sleep": "stopped because the Mac is going to sleep."}),
    (LINUX, {"cmd_period": "stopped with Ctrl+period.", "tray": "stopped from the top bar.",
             "sleep": "stopped because the computer is going to sleep."}),
])
def test_a_runs_log_says_how_it_was_stopped_in_this_oss_words(
    platform: str, said: dict[str, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.serve.runs import STOPPED_BY, stopped_words

    monkeypatch.setattr(sys, "platform", platform)
    assert {source: stopped_words(source) for source in said} == said
    assert stopped_words("esc") == "stopped with Esc."
    assert all(stopped_words(source) != "stopped." for source in STOPPED_BY)


# On each OS a name no device can have, so an unedited app never drives whatever arm is plugged in.
PLACEHOLDERS = {MAC: "/dev/tty.usbmodemXXXX", LINUX: "/dev/serial/by-id/SET-YOUR-ROBOTS-PORT"}


@pytest.mark.parametrize("platform", [MAC, LINUX])
def test_a_new_apps_robot_yaml_names_a_placeholder_no_device_has(
    platform: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.cli.init import PLACEHOLDER_PORTS, init_project
    from monorobot.sdk.app_config import AppConfig

    monkeypatch.setattr(sys, "platform", platform)
    project = init_project("ported", parent=tmp_path)
    text = (project / "robot.yaml").read_text(encoding="utf-8")
    port = PLACEHOLDERS[platform]
    assert f"    port: {port}" in text and "{{" not in text
    assert AppConfig.load(project / "robot.yaml").robot.kwargs["port"] == port
    assert PLACEHOLDER_PORTS == PLACEHOLDERS
    # Why no device has it: udev names every by-id link after its bus ("usb-...", "pci-..."), and macOS ends a
    # usbmodem name in the interface's digit.
    assert not Path(PLACEHOLDERS[LINUX]).name.startswith(("usb-", "pci-", "platform-"))
    assert not PLACEHOLDERS[MAC][-1].isdigit()


@pytest.mark.parametrize("platform", [MAC, LINUX])
@pytest.mark.parametrize("which", ["robot", "peer"])
def test_start_refuses_the_placeholder_port_and_says_what_to_change(
    platform: str, which: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yaml
    from typer.testing import CliRunner

    from monorobot.cli.init import init_project
    from monorobot.cli.main import app

    monkeypatch.setattr(sys, "platform", platform)
    project = init_project("unset", parent=tmp_path)
    robot_yaml = project / "robot.yaml"
    config = yaml.safe_load(robot_yaml.read_text())
    port = PLACEHOLDERS[LINUX if platform == MAC else MAC]          # the other OS's placeholder is refused too
    if which == "peer":
        config["robot"]["kwargs"]["port"] = "/dev/ttyACM1"
        config["also_uses"] = [{"name": "leader", "type": "hf_so101_leader", "required": True,
                                "kwargs": {"port": port}}]
        slug = "hf_so101_leader"
    else:
        config["robot"]["kwargs"]["port"] = port
        slug = "hf_so101_follower"
    robot_yaml.write_text(yaml.safe_dump(config))
    monkeypatch.setattr("monorobot.cli.main._run_in_app_env", lambda *a, **k: None)

    def ran(_spec: object) -> None:
        raise AssertionError("the app was imported")

    monkeypatch.setattr("monorobot.cli.main._imported", ran)
    result = CliRunner().invoke(app, ["start", str(project)])
    assert result.exit_code == 2, result.output
    out = " ".join(result.output.split())
    assert f"{slug}'s port is still the new app's placeholder, {port}" in out
    assert f"`monorobot robot bind {slug} --kwarg port=" in out
    if which == "peer":     # `robot set` writes the robot: block only: a peer's port goes in its also_uses entry
        assert "robot.yaml, its leader:" in out and "the `also_uses` entry named leader" in out
        assert "robot set" not in out
    else:
        assert f"`monorobot robot set {slug} --kwarg port=" in out
    binding = tmp_path / "binding.yaml"
    binding.write_text(f"robots:\n  {slug}:\n    kwargs: {{port: /dev/ttyACM3}}\n")
    result = CliRunner().invoke(app, ["start", str(project), "--binding", str(binding)])
    assert isinstance(result.exception, AssertionError) and "imported" in str(result.exception), result.output


@pytest.mark.parametrize(("platform", "example"), [
    (MAC, "/dev/tty.usbmodem123"), (LINUX, "'/dev/serial/by-id/usb-1a86_USB_Single_Serial_<serial>-if00'"),
])
def test_a_bind_with_nothing_to_bind_shows_a_port_of_this_os(
    platform: str, example: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from monorobot.cli.main import app

    monkeypatch.setattr(sys, "platform", platform)
    result = CliRunner().invoke(app, ["robot", "bind", "hf_so101_follower"])
    assert result.exit_code == 2
    assert f"--kwarg port={example}`" in " ".join(result.output.split())


@pytest.mark.source_tree
def test_the_help_examples_name_a_linux_port_beside_the_macs() -> None:
    from monorobot import words
    from monorobot.cli import init, robot
    from monorobot.sdk import app_config, bindings, teleop

    for module in (init, robot, app_config, bindings, teleop, words):
        text = Path(module.__file__).read_text(encoding="utf-8")
        assert "/dev/serial/by-id/" in text, module.__name__
        for given in ("port=/dev/ttyACM", "--port /dev/ttyACM", "probe /dev/ttyACM", "port: /dev/ttyACM"):
            assert given not in text, (module.__name__, given)
    docs = "\n".join((REPO_ROOT / name).read_text(encoding="utf-8")
                     for name in ("README.md", "docs/linux.md", "docs/write-an-app.md"))
    assert docs.count("/dev/serial/by-id/") >= 4
    assert "port=/dev/ttyACM" not in docs and "# on Linux: /dev/ttyACM" not in docs
    assert words.port_example("/dev/tty.usbmodem123", "linux") == (
        "'/dev/serial/by-id/usb-1a86_USB_Single_Serial_<serial>-if00'")


@pytest.mark.parametrize("over_ssh", [True, False])
def test_no_camera_over_ssh_on_linux_names_the_video_group(over_ssh: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from monorobot.cli.main import app

    monkeypatch.setattr("monorobot.devices.scan.scan_cameras", lambda *_a, **_k: [])
    monkeypatch.setattr(sys, "platform", LINUX)
    for name in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"):
        monkeypatch.delenv(name, raising=False)
    if over_ssh:
        monkeypatch.setenv("SSH_CONNECTION", "192.168.1.2 50000 192.168.1.3 22")
    out = " ".join(CliRunner().invoke(app, ["device", "scan", "--cameras"]).output.split())
    assert "None found." in out
    assert ("`sudo usermod -aG video $USER`" in out) is over_ssh
    assert "System Settings" not in out
