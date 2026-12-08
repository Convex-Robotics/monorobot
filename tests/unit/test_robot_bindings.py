"""This machine's robot settings and how ``monorobot start`` lays them over an app's robot.yaml."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from monorobot.cli.init import init_project, placeholder_port
from monorobot.cli.main import app as cli_app
from monorobot.sdk.app import App
from monorobot.sdk.app_config import AppConfig
from monorobot.sdk.bindings import (
    BindingError,
    apply_run_settings,
    bind,
    binding_for,
    bindings_path,
    load_bindings,
    unbind,
)

runner = CliRunner()

PORT = "/dev/tty.usbmodemMINE"


def test_nothing_is_bound_until_something_is() -> None:
    assert not bindings_path().exists()
    assert load_bindings() == {}
    assert binding_for("hf_so101_follower") == {}


def test_bind_adds_settings_and_keeps_the_others() -> None:
    assert bind("hf_so101_follower", {"port": PORT}) == {"port": PORT}
    assert bind("hf_so101_follower", {"use_default_calibration": True}) == {
        "port": PORT, "use_default_calibration": True,
    }
    assert bind("hf_so101_follower", {"port": "/dev/tty.other"})["port"] == "/dev/tty.other"
    bind("lynxmotion_al5d", {"port": "/dev/tty.al5d"})
    assert load_bindings() == {
        "hf_so101_follower": {"port": "/dev/tty.other", "use_default_calibration": True},
        "lynxmotion_al5d": {"port": "/dev/tty.al5d"},
    }
    text = bindings_path().read_text()
    assert text.startswith("# Robot settings for this machine, written by `monorobot robot bind`.")
    assert "When `monorobot start` runs an app for one of these robots here" in text
    assert "replaces the same setting in the app's robot.yaml" in text


def test_bind_keeps_what_was_written_by_hand() -> None:
    path = bindings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# my arms\n"
        "robots:\n"
        "  hf_so101_follower:\n"
        "    kwargs:\n"
        "      port: /dev/tty.old   # the left one\n"
    )
    bind("hf_so101_follower", {"use_default_calibration": True})
    text = path.read_text()
    assert text.startswith("# my arms\n")
    assert "port: /dev/tty.old   # the left one" in text
    assert binding_for("hf_so101_follower") == {"port": "/dev/tty.old", "use_default_calibration": True}


def test_unbind_one_setting_or_the_whole_robot() -> None:
    bind("hf_so101_follower", {"port": PORT, "use_default_calibration": True})
    bind("lynxmotion_al5d", {"port": "/dev/tty.al5d"})
    assert unbind("hf_so101_follower", ["use_default_calibration"]) == ["use_default_calibration"]
    assert binding_for("hf_so101_follower") == {"port": PORT}
    assert unbind("hf_so101_follower") == ["port"]
    assert load_bindings() == {"lynxmotion_al5d": {"port": "/dev/tty.al5d"}}
    assert unbind("lynxmotion_al5d", ["port"]) == ["port"]
    assert load_bindings() == {}


def test_unbind_names_what_is_not_bound() -> None:
    with pytest.raises(KeyError, match="hf_so101_follower"):
        unbind("hf_so101_follower")
    bind("hf_so101_follower", {"port": PORT})
    before = bindings_path().read_text()
    with pytest.raises(KeyError, match="calibration_path"):
        unbind("hf_so101_follower", ["port", "calibration_path"])
    assert bindings_path().read_text() == before


@pytest.mark.parametrize(
    "text",
    [
        "robots: [broken\n",
        "- just\n- a list\n",
        "robots: [a, b]\n",
        "robots:\n  hf_so101_follower: /dev/tty.x\n",
        "robots:\n  hf_so101_follower:\n    kwargs: [port]\n",
    ],
)
def test_a_broken_file_is_an_error_and_is_left_alone(text: str) -> None:
    path = bindings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    with pytest.raises(BindingError, match=r"bindings\.yaml"):
        load_bindings()
    with pytest.raises(BindingError):
        bind("hf_so101_follower", {"port": PORT})
    assert path.read_text() == text


def test_an_empty_file_binds_nothing() -> None:
    path = bindings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    assert load_bindings() == {}
    path.write_text("robots:\n")
    assert load_bindings() == {}
    assert bind("hf_so101_follower", {"port": PORT}) == {"port": PORT}


class _Plain(App):
    def loop(self) -> None:
        pass


def test_from_config_lays_the_binding_over_robot_yaml(tmp_path: Path) -> None:
    project = init_project("bound", parent=tmp_path)
    yaml_path = project / "robot.yaml"

    plain = _Plain.from_config(yaml_path)
    template_port = placeholder_port()
    assert plain.config.robot.kwargs == {"port": template_port, "use_default_calibration": True}

    bound = _Plain.from_config(yaml_path, robot_kwargs={"port": PORT, "max_relative_target": 5})
    assert bound.config.robot.kwargs == {
        "port": PORT,                        # the binding wins
        "use_default_calibration": True,     # not bound: the app's value
        "max_relative_target": 5,            # bound only: added
    }
    assert f"port: {template_port}" in yaml_path.read_text()


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record what ``monorobot start`` hands ``from_config``; the app never runs."""
    calls: list[dict[str, Any]] = []

    def from_config(cls, path, **kwargs):
        calls.append({"path": Path(path), **kwargs})
        return SimpleNamespace(run=lambda: None)

    monkeypatch.setattr("monorobot.sdk.app.App.from_config", classmethod(from_config))
    return calls


def _effective(call: dict[str, Any]) -> AppConfig:
    """The config the real ``from_config`` builds from what ``start`` handed it."""
    config = AppConfig.load(call["path"])
    settings = call.get("run_settings")
    return apply_run_settings(config, settings) if settings is not None else config


def test_start_uses_this_machines_settings_for_the_apps_robot(tmp_path: Path, started: list) -> None:
    project = init_project("pick", parent=tmp_path)
    bind("hf_so101_follower", {"port": PORT})
    bind("lynxmotion_al5d", {"port": "/dev/tty.al5d"})

    result = runner.invoke(cli_app, ["start", str(project)])
    assert result.exit_code == 0, result.output
    assert [call["path"] for call in started] == [project.resolve() / "robot.yaml"]
    assert _effective(started[0]).robot.kwargs == {"port": PORT, "use_default_calibration": True}
    assert f"Using this machine's hf_so101_follower settings: port={PORT}" in result.output
    assert "lynxmotion_al5d" not in result.output


def test_start_without_a_binding_runs_the_app_as_it_is(tmp_path: Path, started: list) -> None:
    project = init_project("pick", parent=tmp_path)
    robot_yaml = project / "robot.yaml"                      # its maker set the port (a new app's is refused)
    robot_yaml.write_text(robot_yaml.read_text().replace(placeholder_port(), PORT))
    bind("lynxmotion_al5d", {"port": "/dev/tty.al5d"})
    result = runner.invoke(cli_app, ["start", str(project)])
    assert result.exit_code == 0, result.output
    assert started == [{"path": project.resolve() / "robot.yaml"}]
    assert "Using" not in result.output


def test_start_with_a_binding_file_uses_it_instead_of_this_machines(tmp_path: Path, started: list) -> None:
    project = init_project("pick", parent=tmp_path)
    bind("hf_so101_follower", {"port": PORT, "use_default_calibration": False})
    run_file = tmp_path / "run-binding.yaml"
    run_file.write_text("robots:\n  hf_so101_follower:\n    kwargs:\n      port: /dev/tty.forthisrun\n")

    result = runner.invoke(cli_app, ["start", str(project), "--binding", str(run_file)])
    assert result.exit_code == 0, result.output
    assert _effective(started[0]).robot.kwargs == {"port": "/dev/tty.forthisrun", "use_default_calibration": True}
    assert "Using the hf_so101_follower settings in" in result.output

    missing = runner.invoke(cli_app, ["start", str(project), "--binding", str(tmp_path / "nope.yaml")])
    assert missing.exit_code == 1
    assert "nope.yaml not found" in missing.output


def test_start_stops_on_a_broken_bindings_file(tmp_path: Path, started: list) -> None:
    project = init_project("pick", parent=tmp_path)
    bindings_path().parent.mkdir(parents=True, exist_ok=True)
    bindings_path().write_text("robots: [broken\n")
    result = runner.invoke(cli_app, ["start", str(project)])
    assert result.exit_code == 1
    assert "bindings.yaml is not valid YAML" in result.output
    assert "Fix or delete" in result.output
    assert started == []


def test_bind_list_and_unbind_from_the_command_line() -> None:
    empty = runner.invoke(cli_app, ["robot", "bindings"])
    assert empty.exit_code == 0, empty.output
    assert "No robot settings are bound on this machine." in empty.output

    bound = runner.invoke(cli_app, [
        "robot", "bind", "hf_so101_follower", "--kwarg", f"port={PORT}", "-k", "use_default_calibration=true",
    ])
    assert bound.exit_code == 0, bound.output
    assert "Bound hf_so101_follower on this machine" in bound.output
    assert re.search(rf"port\s+{PORT}\n", bound.output)
    assert re.search(r"use_default_calibration\s+true\n", bound.output)
    assert "warning" not in bound.output
    assert binding_for("hf_so101_follower") == {"port": PORT, "use_default_calibration": True}

    listed = runner.invoke(cli_app, ["robot", "bindings"])
    assert listed.exit_code == 0, listed.output
    assert re.search(rf"hf_so101_follower\s+port={PORT}, use_default_calibration=true\n", listed.output)
    assert "replaces the same setting in an app's robot.yaml" in listed.output

    one = runner.invoke(cli_app, ["robot", "unbind", "hf_so101_follower", "use_default_calibration"])
    assert one.exit_code == 0, one.output
    assert "Unbound use_default_calibration for hf_so101_follower" in one.output
    every = runner.invoke(cli_app, ["robot", "unbind", "hf_so101_follower"])
    assert every.exit_code == 0, every.output
    assert "Unbound port for hf_so101_follower" in every.output
    assert load_bindings() == {}

    again = runner.invoke(cli_app, ["robot", "unbind", "hf_so101_follower"])
    assert again.exit_code == 1
    assert "nothing is bound for hf_so101_follower" in again.output


def test_bind_refuses_an_unknown_robot_or_nothing_to_bind() -> None:
    unknown = runner.invoke(cli_app, ["robot", "bind", "never_registered", "--kwarg", "port=/dev/x"])
    assert unknown.exit_code == 1
    assert "unknown robot never_registered" in unknown.output
    nothing = runner.invoke(cli_app, ["robot", "bind", "hf_so101_follower"])
    assert nothing.exit_code == 2
    assert "say what to bind" in nothing.output
    assert not bindings_path().exists()


def test_bind_warns_about_a_setting_the_robot_does_not_take() -> None:
    result = runner.invoke(cli_app, ["robot", "bind", "hf_so101_follower", "--kwarg", "prot=/dev/x"])
    assert result.exit_code == 0, result.output
    assert "warning: hf_so101_follower has no setting prot" in result.output
    assert "monorobot robot unbind hf_so101_follower prot" in result.output


def test_unbind_of_a_setting_that_is_not_bound() -> None:
    bind("hf_so101_follower", {"port": PORT})
    result = runner.invoke(cli_app, ["robot", "unbind", "hf_so101_follower", "cameras"])
    assert result.exit_code == 1
    assert "hf_so101_follower has no bound setting cameras" in result.output
    assert binding_for("hf_so101_follower") == {"port": PORT}


def test_robot_set_says_when_a_binding_overrides_what_it_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("myapp", parent=tmp_path)
    monkeypatch.chdir(project)
    bind("hf_so101_follower", {"port": PORT})
    result = runner.invoke(cli_app, ["robot", "set", "hf_so101_follower", "--kwarg", "port=/dev/tty.yours"])
    assert result.exit_code == 0, result.output
    assert "warning: this machine binds port for hf_so101_follower" in result.output
    quiet = runner.invoke(cli_app, ["robot", "set", "hf_so101_follower", "--kwarg", "use_default_calibration=false"])
    assert quiet.exit_code == 0, quiet.output
    assert "warning" not in quiet.output
