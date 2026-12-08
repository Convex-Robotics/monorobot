"""Integration: init, build, install and start, end to end through the CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from monorobot.cli.init import init_project
from monorobot.cli.main import app as cli_app
from tests.unit.mrbot_helpers import a_set_port  # noqa: F401

pytestmark = pytest.mark.integration

runner = CliRunner()


def test_full_lifecycle_init_build_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same root as conftest's $MONOROBOT_HOME; also keeps anything reading Path.home() inside tmp_path.
    monkeypatch.setattr("pathlib.Path.home", staticmethod(lambda: tmp_path))

    project = init_project("lifecycle_app", parent=tmp_path)
    (project / "weights").mkdir()
    (project / "weights" / "policy.pt").write_bytes(b"\xAA\xBB" * 64)

    monkeypatch.chdir(project)
    result = runner.invoke(cli_app, ["build"])
    assert result.exit_code == 0, result.output
    dist = project / "dist"
    mrbots = list(dist.glob("*.mrbot"))
    assert len(mrbots) == 1, list(dist.iterdir())
    tarball = mrbots[0]
    assert tarball.name == "lifecycle_app-0.1.0.mrbot"

    result = runner.invoke(cli_app, ["install", str(tarball)])
    assert result.exit_code == 0, result.output

    installed = tmp_path / ".monorobot" / "apps" / "lifecycle_app"
    assert installed.is_dir()
    assert (installed / "main.py").is_file()
    assert (installed / "robot.yaml").is_file()
    assert (installed / "weights" / "policy.pt").is_file()
    assert (installed / "manifest.json").is_file()


def test_install_of_broken_mrbot_gives_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("pathlib.Path.home", staticmethod(lambda: tmp_path))
    bogus = tmp_path / "bogus.mrbot"
    bogus.write_bytes(b"not-a-tarball")
    result = runner.invoke(cli_app, ["install", str(bogus)])
    assert result.exit_code != 0
    lower = result.output.lower()
    assert "not a valid .mrbot" in lower or "not a monorobot" in lower


def test_start_resolves_bare_name_to_installed_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("pathlib.Path.home", staticmethod(lambda: tmp_path))
    project = init_project("startable", parent=tmp_path)
    from monorobot.packaging.build import build_mrbot
    from monorobot.packaging.install import install_mrbot
    mrbot = build_mrbot(project)
    install_mrbot(mrbot, apps_root=tmp_path / ".monorobot" / "apps")

    workdir = tmp_path / "somewhere_else"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    result = runner.invoke(cli_app, ["start", "startable"])
    # Exits non-zero at the SO-101 adapter (no lerobot), but the banner shows the
    # app was resolved from the installed path.
    assert "Starting" in result.output, result.output
    assert "startable" in result.output.lower() or "MyRobotApp" in result.output


def test_start_does_not_hijack_relative_path_with_dot_slash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("pathlib.Path.home", staticmethod(lambda: tmp_path))
    project = init_project("foo", parent=tmp_path)
    from monorobot.packaging.build import build_mrbot
    from monorobot.packaging.install import install_mrbot
    mrbot = build_mrbot(project)
    install_mrbot(mrbot, apps_root=tmp_path / ".monorobot" / "apps")

    workdir = tmp_path / "elsewhere"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    result = runner.invoke(cli_app, ["start", "./foo"])
    assert result.exit_code != 0
    assert "no app found" in result.output.lower()


def test_build_from_non_project_dir_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    result = runner.invoke(cli_app, ["build", str(empty)])
    assert result.exit_code != 0
    assert "missing" in result.output.lower() or "not a scaffolded" in result.output.lower()
