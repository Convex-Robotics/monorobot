"""CLI tests for ``monorobot install`` (same-name apps), ``monorobot uninstall``, and running apps."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from monorobot.cli.init import init_project
from monorobot.cli.main import app
from monorobot.packaging import install as install_module
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.envs import Pointer, write_pointer
from monorobot.packaging.install import (
    AppRunningError,
    InstallOrigin,
    app_running,
    install_mrbot,
    is_running,
    read_manifest,
    read_origin,
    uninstall_app,
)
from monorobot.paths import app_data_dir, apps_root, cache_root, envs_root
from monorobot.store.pull import cached_download_origin
from tests.unit.mrbot_helpers import a_set_port  # noqa: F401

runner = CliRunner()


def _package(tmp_path: Path, name: str = "pick", *, author: str = "acme", version: str = "0.1.0") -> Path:
    project = init_project(name, parent=tmp_path / f"src-{author}-{version}")
    py = project / "pyproject.toml"
    py.write_text(py.read_text().replace('version = "0.1.0"', f'version = "{version}"'), encoding="utf-8")
    return build_mrbot(project, author_handle=author)


def test_install_refuses_another_authors_app_and_replaces_it_when_asked(tmp_path: Path) -> None:
    assert runner.invoke(app, ["install", str(_package(tmp_path, author="acme"))]).exit_code == 0
    theirs = str(_package(tmp_path, author="zed"))

    refused = runner.invoke(app, ["install", theirs, "--force"])
    assert refused.exit_code == 1
    assert "error: you already have pick 0.1.0 from a .mrbot file by acme" in refused.output
    assert "this one is from a .mrbot file by zed" in refused.output
    assert "Pass --replace" in refused.output

    replaced = runner.invoke(app, ["install", theirs, "--replace"])
    assert replaced.exit_code == 0, replaced.output
    assert "Installed pick 0.1.0" in replaced.output
    assert "previous" in replaced.output and "pick.backup" in replaced.output


def test_uninstall_asks_first_and_removes_the_app_and_its_backup(tmp_path: Path) -> None:
    store = InstallOrigin("store", owner="acme")
    install_mrbot(_package(tmp_path), origin=store)
    install_mrbot(_package(tmp_path, version="0.2.0"), origin=store, force=True)

    no_terminal = runner.invoke(app, ["uninstall", "pick"])
    assert no_terminal.exit_code == 1
    assert "re-run with --yes" in no_terminal.output
    assert (apps_root() / "pick").is_dir()

    result = runner.invoke(app, ["uninstall", "pick", "--yes"])
    assert result.exit_code == 0, result.output
    assert "pick 0.2.0 from acme/pick\n" in result.output
    assert "Uninstalled pick 0.2.0" in result.output
    assert "pick.backup" in result.output
    assert "monorobot pull acme/pick" in result.output
    assert os.listdir(apps_root()) == []


def test_uninstall_says_no_when_the_user_says_no(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install_mrbot(_package(tmp_path))
    monkeypatch.setattr("monorobot.cli.ui.confirm", lambda *_a, **_kw: False)
    result = runner.invoke(app, ["uninstall", "pick"])
    assert result.exit_code == 1
    assert "Cancelled. Nothing changed." in result.output
    assert (apps_root() / "pick" / "main.py").is_file()


def test_uninstall_of_an_app_that_is_not_installed_lists_the_installed_ones(tmp_path: Path) -> None:
    empty = runner.invoke(app, ["uninstall", "ghost", "--yes"])
    assert empty.exit_code == 1
    assert "error: ghost is not installed in" in empty.output
    assert "No apps are installed." in empty.output

    install_mrbot(_package(tmp_path, "pick"))
    install_mrbot(_package(tmp_path, "place"))
    result = runner.invoke(app, ["uninstall", "pick.backup", "--yes"])
    assert result.exit_code == 1
    assert "Installed apps: pick, place." in result.output
    assert runner.invoke(app, ["uninstall", "../apps", "--yes"]).exit_code == 2   # not an app name
    assert sorted(os.listdir(apps_root())) == ["pick", "place"]


def test_uninstall_by_store_name_checks_whose_app_it_is(tmp_path: Path) -> None:
    install_mrbot(_package(tmp_path), origin=InstallOrigin("store", owner="acme"))

    other = runner.invoke(app, ["uninstall", "zed/pick", "--yes"])
    assert other.exit_code == 1
    assert "the installed pick 0.1.0 is from acme/pick, not from zed/pick" in other.output
    assert (apps_root() / "pick").is_dir()

    versioned = runner.invoke(app, ["uninstall", "acme/pick@0.1.0", "--yes"])
    assert versioned.exit_code == 2

    result = runner.invoke(app, ["uninstall", "ACME/pick", "--yes"])
    assert result.exit_code == 0, result.output
    assert not (apps_root() / "pick").exists()


def test_uninstall_removes_its_python_environments_and_keeps_its_data(tmp_path: Path) -> None:
    package = _package(tmp_path)
    install_mrbot(package)
    env = envs_root() / "pick" / "a1b2c3d4e5f6"
    (env / "bin").mkdir(parents=True)
    write_pointer("pick", Pointer(active="a1b2c3d4e5f6"))
    (app_data_dir("pick")).mkdir(parents=True)
    (app_data_dir("pick") / "log.txt").write_text("kept")

    result = runner.invoke(app, ["uninstall", "pick", "--yes"])
    assert result.exit_code == 0, result.output
    assert not (envs_root() / "pick").exists()
    assert "environments" in result.output
    assert "Its data folder" in result.output and "is kept." in result.output
    assert (app_data_dir("pick") / "log.txt").read_text() == "kept"

    install_mrbot(package)
    result = runner.invoke(app, ["uninstall", "pick", "--yes"])   # never set up: no environments to remove
    assert result.exit_code == 0, result.output
    assert "environments" not in result.output


def test_uninstall_is_listed_after_install_in_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert result.output.index("install") < result.output.index("uninstall") < result.output.index("login")


def test_install_suggests_binding_your_port_until_one_is_bound(tmp_path: Path) -> None:
    """The template's robot.yaml names a port: the maker's, not yours."""
    from monorobot.sdk.bindings import bind

    first = runner.invoke(app, ["install", str(_package(tmp_path))])
    assert first.exit_code == 0, first.output
    assert "monorobot robot bind hf_so101_follower --kwarg port=<your port>" in first.output
    assert first.output.index("robot bind") < first.output.index("monorobot start pick")

    bind("hf_so101_follower", {"port": "/dev/tty.mine"})
    again = runner.invoke(app, ["install", str(_package(tmp_path, version="0.2.0")), "--force"])
    assert again.exit_code == 0, again.output
    assert "robot bind" not in again.output


def test_only_a_download_where_pull_keeps_it_installs_as_the_store_app(tmp_path: Path) -> None:
    """`pull --no-install` says to `monorobot install` its download later; that must not become another app."""
    pkg = _package(tmp_path)
    manifest = read_manifest(pkg)

    def placed(*parts: str, source: Path = pkg) -> Path:
        dest = cache_root() / "mrbot" / Path(*parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, dest)
        return dest

    origin = cached_download_origin(placed("acme", "pick", "0.1.0", "pick-0.1.0.mrbot"), manifest)
    assert origin is not None
    assert (origin.source, origin.owner, origin.version, len(origin.sha256)) == ("store", "acme", "0.1.0", 64)

    assert cached_download_origin(pkg, manifest) is None                                        # built here
    assert cached_download_origin(placed("zed", "pick", "0.1.0", "p.mrbot"), manifest) is None   # another maker's
    assert cached_download_origin(placed("acme", "pick", "0.2.0", "p.mrbot"), manifest) is None  # another version's
    assert cached_download_origin(placed("acme", "pick", "x", "0.1.0", "p.mrbot"), manifest) is None
    nobody = _package(tmp_path, author="")
    in_acmes_folder = placed("acme", "pick", "0.1.0", "n.mrbot", source=nobody)
    assert cached_download_origin(in_acmes_folder, read_manifest(nobody)) is None               # names no author


needs_flock = pytest.mark.skipif(install_module.fcntl is None, reason="no run lock on this system")


@needs_flock
def test_uninstall_refuses_a_running_app_before_asking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install_mrbot(_package(tmp_path))
    asked: list[str] = []
    monkeypatch.setattr("monorobot.cli.ui.confirm", lambda question, **_kw: asked.append(question) or True)
    with app_running("pick"):
        result = runner.invoke(app, ["uninstall", "pick"])
    assert result.exit_code == 1
    assert "error: pick is running. Stop it, then run the same command again. Nothing was changed" in result.output
    assert asked == []
    assert (apps_root() / "pick" / "main.py").is_file()


@needs_flock
def test_start_marks_an_installed_app_as_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install_mrbot(_package(tmp_path))
    dev = init_project("dev", parent=tmp_path / "work")
    seen: list[tuple[str, bool]] = []

    def from_config(cls, path, **_kwargs):
        def run() -> None:
            name = Path(path).parent.name
            seen.append((name, is_running(name)))
            if name == "pick":
                with pytest.raises(AppRunningError):
                    uninstall_app("pick")
        return SimpleNamespace(run=run)

    monkeypatch.setattr("monorobot.sdk.app.App.from_config", classmethod(from_config))
    for how in ("pick", str(apps_root() / "pick"), str(dev)):
        result = runner.invoke(app, ["start", how])
        assert result.exit_code == 0, result.output
    assert seen == [("pick", True), ("pick", True), ("dev", False)]   # a folder you work in is not an installed app
    assert not is_running("pick")
    assert read_origin(apps_root() / "pick").version == "0.1.0"


def test_rollback_goes_back_to_the_version_before_the_update_and_forward_again(tmp_path: Path) -> None:
    assert runner.invoke(app, ["install", str(_package(tmp_path))]).exit_code == 0
    updated = runner.invoke(app, ["install", "--force", str(_package(tmp_path, version="0.2.0"))])
    assert updated.exit_code == 0, updated.output

    back = runner.invoke(app, ["rollback", "pick"])
    assert back.exit_code == 0, back.output
    assert "Went back to pick 0.1.0" in back.output
    assert "0.2.0 kept as" in back.output and "pick.backup" in back.output
    assert "monorobot rollback pick" in back.output
    assert read_manifest_version(apps_root() / "pick") == "0.1.0"
    assert read_manifest_version(apps_root() / "pick.backup") == "0.2.0"

    forward = runner.invoke(app, ["rollback", "pick"])
    assert forward.exit_code == 0, forward.output
    assert "Went back to pick 0.2.0" in forward.output
    assert read_manifest_version(apps_root() / "pick") == "0.2.0"


def read_manifest_version(folder: Path) -> str:
    from monorobot.packaging.manifest import Manifest

    return Manifest.load(folder / "manifest.json").version


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env):
    from monorobot.packaging import envs

    from .fake_uv import write_fake_uv

    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS="1")          # the template app's SO-101 driver stays out
    fake = write_fake_uv(tmp_path / "fake-uv")
    monkeypatch.setenv(envs.UV_ENV, str(fake.path))
    envs.reset_marks()
    yield fake
    envs.reset_marks()


def test_rollback_switches_back_to_the_environment_the_app_had(tmp_path: Path, fake_uv) -> None:
    from monorobot.packaging import envs

    assert runner.invoke(app, ["install", "--env", str(_package(tmp_path))]).exit_code == 0
    old = envs.read_pointer("pick").active
    updated = runner.invoke(app, ["install", "--force", "--env", str(_package(tmp_path, version="0.2.0"))])
    assert updated.exit_code == 0, updated.output
    new = envs.read_pointer("pick").active
    assert old and new and old != new

    back = runner.invoke(app, ["rollback", "pick"])
    assert back.exit_code == 0, back.output
    assert envs.read_pointer("pick") == Pointer(active=old, previous=new)
    status = envs.env_status("pick")
    assert (status.state, status.key) == ("ready", old)
    assert "environment" in back.output and old in back.output

    forward = runner.invoke(app, ["rollback", "pick"])
    assert forward.exit_code == 0, forward.output
    assert envs.read_pointer("pick") == Pointer(active=new, previous=old)
    assert envs.env_status("pick").state == "ready"


def test_rollback_says_when_the_earlier_environment_is_gone_and_its_fix_keeps_the_undo(tmp_path: Path, fake_uv) -> None:
    """`monorobot env` sets the environment up from the installed copy, so the newer version stays in pick.backup."""
    from monorobot.packaging import envs

    assert runner.invoke(app, ["install", "--env", str(_package(tmp_path))]).exit_code == 0
    old = envs.read_pointer("pick").active
    assert runner.invoke(app, ["install", "--force", "--env", str(_package(tmp_path, version="0.2.0"))]).exit_code == 0
    shutil.rmtree(envs_root() / "pick" / old)

    back = runner.invoke(app, ["rollback", "pick"])
    assert back.exit_code == 0, back.output
    assert read_manifest_version(apps_root() / "pick") == "0.1.0"
    assert "Its earlier Python environment is gone. Set it up again with `monorobot env pick`, or open it" in (
        " ".join(back.output.split()))
    assert envs.env_status("pick").state == "stale"

    set_up = runner.invoke(app, ["env", "pick"])
    assert set_up.exit_code == 0, set_up.output
    assert envs.env_status("pick").state == "ready"
    assert read_manifest_version(apps_root() / "pick") == "0.1.0"
    assert read_manifest_version(apps_root() / "pick.backup") == "0.2.0"

    forward = runner.invoke(app, ["rollback", "pick"])
    assert forward.exit_code == 0, forward.output
    assert read_manifest_version(apps_root() / "pick") == "0.2.0"
    assert read_manifest_version(apps_root() / "pick.backup") == "0.1.0"


def test_env_sets_up_the_installed_copy_and_never_installs_it_again(tmp_path: Path, fake_uv) -> None:
    from monorobot.packaging import envs

    missing = runner.invoke(app, ["env", "pick"])
    assert missing.exit_code == 1
    assert "error: pick is not installed in" in missing.output and "No apps are installed." in missing.output

    assert runner.invoke(app, ["install", str(_package(tmp_path))]).exit_code == 0
    assert runner.invoke(app, ["install", "--force", str(_package(tmp_path, version="0.2.0"))]).exit_code == 0
    folder = (apps_root() / "pick").stat().st_ino
    assert envs.env_status("pick").state == "missing"

    result = runner.invoke(app, ["env", "pick"])
    assert result.exit_code == 0, result.output
    assert "Its Python environment is ready" in result.output and "monorobot start pick" in result.output
    status = envs.env_status("pick")
    assert status.state == "ready" and status.python is not None
    assert (apps_root() / "pick").stat().st_ino == folder                    # the same copy, not a new one
    assert read_manifest_version(apps_root() / "pick.backup") == "0.1.0"

    again = runner.invoke(app, ["env", "pick"])
    assert again.exit_code == 0, again.output
    assert envs.read_pointer("pick").active == status.key


def test_rollback_of_an_app_without_an_environment_says_nothing_about_one(tmp_path: Path) -> None:
    assert runner.invoke(app, ["install", str(_package(tmp_path))]).exit_code == 0
    assert runner.invoke(app, ["install", "--force", str(_package(tmp_path, version="0.2.0"))]).exit_code == 0
    back = runner.invoke(app, ["rollback", "pick"])
    assert back.exit_code == 0, back.output
    assert "environment" not in back.output.lower()


def test_rollback_refusals_say_why(tmp_path: Path) -> None:
    missing = runner.invoke(app, ["rollback", "pick"])
    assert missing.exit_code == 1
    assert "error: pick is not installed in" in missing.output and "No apps are installed." in missing.output

    install_mrbot(_package(tmp_path))
    no_backup = runner.invoke(app, ["rollback", "pick"])
    assert no_backup.exit_code == 1
    assert "pick has no earlier version to go back to. Only an update keeps one" in no_backup.output
    assert sorted(os.listdir(apps_root())) == ["pick"]


@needs_flock
def test_rollback_refuses_a_running_app(tmp_path: Path) -> None:
    install_mrbot(_package(tmp_path))
    install_mrbot(_package(tmp_path, version="0.2.0"), replace=True)
    with app_running("pick"):
        result = runner.invoke(app, ["rollback", "pick"])
    assert result.exit_code == 1
    assert "error: pick is running. Stop it, then run the same command again. Nothing was changed" in result.output
    assert read_manifest_version(apps_root() / "pick") == "0.2.0"
