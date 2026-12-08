"""``rollback_app``: go back to the version before the last update, and forward again."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging import install as install_module
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import (
    AppRunningError,
    InstallError,
    InstallOrigin,
    NoBackupError,
    app_running,
    install_mrbot,
    read_origin,
    rollback_app,
)
from monorobot.packaging.manifest import MANIFEST_FILENAME, Manifest

needs_flock = pytest.mark.skipif(install_module.fcntl is None, reason="no run lock on this system")


def _package(tmp_path: Path, version: str) -> Path:
    project = init_project("pick", parent=tmp_path / f"src-{version}")
    py = project / "pyproject.toml"
    py.write_text(py.read_text().replace('version = "0.1.0"', f'version = "{version}"'), encoding="utf-8")
    (project / "README.md").write_text(f"pick {version}\n", encoding="utf-8")
    return build_mrbot(project, author_handle="acme")


def _version(path: Path) -> str:
    return Manifest.load(path / MANIFEST_FILENAME).version


@pytest.fixture
def apps(tmp_path: Path) -> Path:
    return tmp_path / "apps"


@pytest.fixture
def updated(tmp_path: Path, apps: Path) -> Path:
    store = InstallOrigin("store", owner="acme", via="app", robot_id="sim-follower-1")
    install_mrbot(_package(tmp_path, "0.1.0"), apps_root=apps, origin=store)
    install_mrbot(_package(tmp_path, "0.2.0"), apps_root=apps, origin=store, replace=True)
    return apps


def test_rollback_swaps_the_app_and_its_backup(updated: Path) -> None:
    app = rollback_app("pick", apps_root=updated)

    assert (app.name, app.version) == ("pick", "0.1.0")
    assert app.path == updated / "pick" and app.backup == updated / "pick.backup"
    assert _version(updated / "pick") == "0.1.0"
    assert (updated / "pick" / "README.md").read_text() == "pick 0.1.0\n"
    assert _version(updated / "pick.backup") == "0.2.0"
    assert read_origin(updated / "pick").via == "app"
    assert sorted(os.listdir(updated)) == ["pick", "pick.backup"]


def test_a_second_rollback_returns_to_the_newer_version(updated: Path) -> None:
    rollback_app("pick", apps_root=updated)
    app = rollback_app("pick", apps_root=updated)
    assert app.version == "0.2.0"
    assert _version(updated / "pick.backup") == "0.1.0"
    assert sorted(os.listdir(updated)) == ["pick", "pick.backup"]


def test_rollback_without_a_backup_is_refused(tmp_path: Path, apps: Path) -> None:
    install_mrbot(_package(tmp_path, "0.1.0"), apps_root=apps)
    with pytest.raises(NoBackupError, match="no earlier version") as excinfo:
        rollback_app("pick", apps_root=apps)
    assert isinstance(excinfo.value, InstallError) and excinfo.value.name == "pick"
    assert os.listdir(apps) == ["pick"]


def test_rollback_of_an_app_that_is_not_installed(apps: Path) -> None:
    for name in ("ghost", "../apps", "pick.backup"):
        with pytest.raises(InstallError, match="is not installed") as excinfo:
            rollback_app(name, apps_root=apps)
        assert not isinstance(excinfo.value, NoBackupError)


@needs_flock
def test_rollback_is_refused_while_the_app_runs(updated: Path) -> None:
    with app_running("pick", apps_root=updated):
        with pytest.raises(AppRunningError, match="pick is running"):
            rollback_app("pick", apps_root=updated)
    assert _version(updated / "pick") == "0.2.0"
    assert _version(updated / "pick.backup") == "0.1.0"


def test_a_failed_rename_puts_everything_back(updated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_replace = Path.replace
    calls: list[str] = []

    def replace(self: Path, target):
        calls.append(self.name)
        if self.name == "pick.backup":
            raise OSError("simulated failure moving the backup into place")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(InstallError, match="simulated failure.*Nothing was changed"):
        rollback_app("pick", apps_root=updated)

    assert calls[:2] == ["pick", "pick.backup"]
    assert _version(updated / "pick") == "0.2.0"
    assert _version(updated / "pick.backup") == "0.1.0"
    assert sorted(os.listdir(updated)) == ["pick", "pick.backup"]


def test_a_failed_last_rename_puts_everything_back(updated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_replace = Path.replace

    def replace(self: Path, target):
        if self.name == "current" and Path(target).name == "pick.backup":
            raise OSError("simulated failure on the last rename")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(InstallError, match="Nothing was changed"):
        rollback_app("pick", apps_root=updated)
    assert _version(updated / "pick") == "0.2.0"
    assert _version(updated / "pick.backup") == "0.1.0"
    assert sorted(os.listdir(updated)) == ["pick", "pick.backup"]


def test_a_linked_app_moves_as_the_link(tmp_path: Path, apps: Path) -> None:
    old, new = tmp_path / "work-old", tmp_path / "work-new"
    for folder, version in ((old, "0.1.0"), (new, "0.2.0")):
        folder.mkdir()
        (folder / MANIFEST_FILENAME).write_text(Manifest(name="pick", version=version).to_json())
    apps.mkdir()
    (apps / "pick").symlink_to(new)
    (apps / "pick.backup").symlink_to(old)

    app = rollback_app("pick", apps_root=apps)
    assert app.version == "0.1.0"
    assert os.readlink(apps / "pick") == str(old)
    assert os.readlink(apps / "pick.backup") == str(new)
    assert sorted(os.listdir(old)) == sorted(os.listdir(new)) == [MANIFEST_FILENAME]
