"""Where an installed app came from (``.monorobot-install.json``), same-name apps from someone else, and uninstall."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tarfile
from io import BytesIO
from pathlib import Path

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging import install as install_module
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import (
    INSTALL_RECORD,
    AppRunningError,
    InstallError,
    InstallOrigin,
    NameClashError,
    app_running,
    check_install_target,
    install_mrbot,
    installed_app,
    installed_apps,
    is_running,
    read_origin,
    uninstall_app,
)


def _package(tmp_path: Path, *, author: str = "", name: str = "pick", version: str = "0.1.0", tag: str = "") -> Path:
    project = init_project(name, parent=tmp_path / f"src-{author or 'none'}-{version}{tag}")
    py = project / "pyproject.toml"
    py.write_text(py.read_text().replace('version = "0.1.0"', f'version = "{version}"'), encoding="utf-8")
    (project / "README.md").write_text(f"by {author or 'nobody'}\n", encoding="utf-8")
    return build_mrbot(project, author_handle=author)


@pytest.fixture
def apps(tmp_path: Path) -> Path:
    return tmp_path / "apps"


def test_a_file_install_records_its_source_and_author(tmp_path: Path, apps: Path) -> None:
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    record = json.loads((dest / INSTALL_RECORD).read_text())
    assert record["schema"] == "monorobot-install/1"
    assert (record["source"], record["owner"], record["version"]) == ("file", "acme", "0.1.0")
    assert record["installed_at"]
    assert read_origin(dest) == InstallOrigin(
        "file", owner="acme", version="0.1.0", installed_at=record["installed_at"],
    )


def test_a_store_install_records_the_publisher_and_signer(tmp_path: Path, apps: Path) -> None:
    origin = InstallOrigin("store", owner="acme", signed_by="member", sha256="e" * 64)
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps, origin=origin)
    got = read_origin(dest)
    assert (got.source, got.owner, got.signed_by, got.sha256, got.version) == (
        "store", "acme", "member", "e" * 64, "0.1.0",
    )


def test_an_install_from_before_the_record_falls_back_to_its_manifest(tmp_path: Path, apps: Path) -> None:
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    (dest / INSTALL_RECORD).unlink()
    assert read_origin(dest) == InstallOrigin("unknown", owner="acme", version="0.1.0")
    (dest / INSTALL_RECORD).write_text("{not json")
    assert read_origin(dest).source == "unknown"
    (dest / "manifest.json").unlink()
    assert read_origin(dest) == InstallOrigin("unknown")


def test_a_package_carrying_the_record_is_refused(tmp_path: Path, apps: Path) -> None:
    """The record is monorobot's: a package must not be able to claim a different origin."""
    original = _package(tmp_path, author="acme")
    forged = tmp_path / "forged.mrbot"
    with tarfile.open(original, "r:gz") as src, tarfile.open(forged, "w:gz") as dst:
        for member in src.getmembers():
            dst.addfile(member, src.extractfile(member) if member.isfile() else None)
        data = json.dumps({"schema": "monorobot-install/1", "source": "store", "owner": "someone"}).encode()
        info = tarfile.TarInfo(INSTALL_RECORD)
        info.size = len(data)
        dst.addfile(info, BytesIO(data))
    with pytest.raises(InstallError, match="a name monorobot keeps for itself"):
        install_mrbot(forged, apps_root=apps)
    assert not (apps / "pick").exists()


def test_another_authors_app_of_the_same_name_is_refused_even_with_force(tmp_path: Path, apps: Path) -> None:
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    theirs = _package(tmp_path, author="zed")
    with pytest.raises(NameClashError) as caught:
        install_mrbot(theirs, apps_root=apps, force=True)
    message = str(caught.value)
    assert "you already have pick 0.1.0 from a .mrbot file by acme" in message
    assert "this one is from a .mrbot file by zed" in message
    assert "--replace" in message
    assert caught.value.installed.owner == "acme" and caught.value.incoming.owner == "zed"
    assert (dest / "README.md").read_text() == "by acme\n"


def test_replace_other_swaps_in_the_other_app_and_keeps_a_backup(tmp_path: Path, apps: Path) -> None:
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    install_mrbot(_package(tmp_path, author="zed"), apps_root=apps, replace_other=True)
    assert (dest / "README.md").read_text() == "by zed\n"
    assert read_origin(dest).owner == "zed"
    assert (apps / "pick.backup" / "README.md").read_text() == "by acme\n"


def test_store_and_file_installs_of_one_author_are_different_sources(tmp_path: Path, apps: Path) -> None:
    """A file only claims its author; replacing a signed store app with it takes --replace."""
    install_mrbot(_package(tmp_path, author="acme"), apps_root=apps, origin=InstallOrigin("store", owner="acme"))
    with pytest.raises(NameClashError, match="from acme/pick, and this one is from a .mrbot file by acme"):
        install_mrbot(_package(tmp_path, author="acme", tag="b"), apps_root=apps, force=True)


def test_the_same_app_still_updates_with_force(tmp_path: Path, apps: Path) -> None:
    store = InstallOrigin("store", owner="acme")
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps, origin=store)
    newer = _package(tmp_path, author="acme", version="0.2.0")
    newer_store = InstallOrigin("store", owner="ACME")   # handles compare like GitHub logins
    with pytest.raises(InstallError, match="already exists. Pass --force") as caught:
        install_mrbot(newer, apps_root=apps, origin=newer_store)
    assert not isinstance(caught.value, NameClashError)
    install_mrbot(newer, apps_root=apps, origin=newer_store, force=True)
    assert read_origin(dest).version == "0.2.0"
    unsigned = tmp_path / "loop"
    install_mrbot(_package(unsigned, name="loop"), apps_root=apps)
    install_mrbot(_package(unsigned, name="loop", version="0.2.0"), apps_root=apps, force=True)


def test_an_install_from_before_the_record_updates_from_its_author_only(tmp_path: Path, apps: Path) -> None:
    store = InstallOrigin("store", owner="acme")
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps, origin=store)
    (dest / INSTALL_RECORD).unlink()
    with pytest.raises(NameClashError, match=r"you already have pick 0\.1\.0 by acme, and this one is from zed/pick"):
        check_install_target("pick", InstallOrigin("store", owner="zed"), apps_root=apps, force=True)
    install_mrbot(
        _package(tmp_path, author="acme", version="0.2.0"), apps_root=apps,
        origin=InstallOrigin("store", owner="acme"), force=True,
    )
    assert read_origin(dest).source == "store"


def test_the_check_runs_before_any_download(tmp_path: Path, apps: Path) -> None:
    assert check_install_target("pick", InstallOrigin("store", owner="acme"), apps_root=apps) is None
    install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    with pytest.raises(NameClashError):
        check_install_target("pick", InstallOrigin("store", owner="acme"), apps_root=apps)
    found = check_install_target("pick", InstallOrigin("store", owner="acme"), apps_root=apps, replace_other=True)
    assert found is not None and found.source == "file"


def test_another_app_appearing_during_the_install_is_checked_again(
    tmp_path: Path, apps: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.packaging import install as install_mod

    theirs = _package(tmp_path, author="zed")
    real_verify = install_mod._verify_weights

    pending = [theirs]

    def install_theirs_meanwhile(project: Path, entries) -> None:
        real_verify(project, entries)
        if pending:
            install_mrbot(pending.pop(), apps_root=apps)

    monkeypatch.setattr(install_mod, "_verify_weights", install_theirs_meanwhile)
    with pytest.raises(NameClashError):
        install_mrbot(_package(tmp_path, author="acme"), apps_root=apps, force=True)
    monkeypatch.undo()
    assert read_origin(apps / "pick").owner == "zed"
    assert not list(apps.glob(".pick.*"))


def test_installed_apps_lists_apps_only(tmp_path: Path, apps: Path) -> None:
    install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    install_mrbot(_package(tmp_path, author="acme", version="0.2.0"), apps_root=apps, force=True)
    install_mrbot(_package(tmp_path, author="acme", name="place"), apps_root=apps)
    (apps / ".pick.x1.installing").mkdir()
    (apps / "notes.txt").write_text("not an app")
    assert [a.name for a in installed_apps(apps_root=apps)] == ["pick", "place"]
    pick = installed_app("pick", apps_root=apps)
    assert pick is not None and pick.version == "0.2.0" and pick.backup == apps / "pick.backup"
    assert installed_apps(apps_root=tmp_path / "nothing-here") == []


def test_uninstall_removes_the_app_and_its_backup(tmp_path: Path, apps: Path) -> None:
    install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    install_mrbot(_package(tmp_path, author="acme", version="0.2.0"), apps_root=apps, force=True)
    install_mrbot(_package(tmp_path, author="acme", name="place"), apps_root=apps)
    removed = uninstall_app("pick", apps_root=apps)
    assert removed.version == "0.2.0" and removed.origin.owner == "acme"
    assert sorted(os.listdir(apps)) == ["place"]


def test_uninstall_deletes_read_only_folders_an_app_made(tmp_path: Path, apps: Path) -> None:
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    locked = dest / "data"
    locked.mkdir()
    (locked / "run.log").write_text("x")
    locked.chmod(0o500)
    uninstall_app("pick", apps_root=apps)
    assert os.listdir(apps) == []


@pytest.mark.parametrize("mode", [0o000, 0o300, 0o100])
def test_uninstall_deletes_folders_an_app_made_unreadable(tmp_path: Path, apps: Path, mode: int) -> None:
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    deep = dest / "cache" / "deep"
    deep.mkdir(parents=True)
    (deep / "x.bin").write_bytes(b"x")
    deep.chmod(0o000)
    (dest / "cache").chmod(mode)
    uninstall_app("pick", apps_root=apps)
    assert os.listdir(apps) == []


def test_an_update_drops_a_backup_with_unreadable_folders(tmp_path: Path, apps: Path) -> None:
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    (dest / "cache").mkdir()
    (dest / "cache" / "x.bin").write_bytes(b"x")
    (dest / "cache").chmod(0o000)
    install_mrbot(_package(tmp_path, author="acme", version="0.2.0"), apps_root=apps, force=True)
    install_mrbot(_package(tmp_path, author="acme", version="0.3.0"), apps_root=apps, force=True)
    assert read_origin(apps / "pick").version == "0.3.0"
    assert read_origin(apps / "pick.backup").version == "0.2.0"
    assert sorted(os.listdir(apps)) == ["pick", "pick.backup"]


needs_flock = pytest.mark.skipif(install_module.fcntl is None, reason="no run lock on this system")


@needs_flock
def test_a_running_app_is_never_removed_or_replaced(tmp_path: Path, apps: Path) -> None:
    install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    newer = _package(tmp_path, author="acme", version="0.2.0")
    other = _package(tmp_path, author="zed")

    with app_running("pick", apps_root=apps), app_running("pick", apps_root=apps):
        assert is_running("pick", apps_root=apps)
        assert not is_running("place", apps_root=apps)
        with pytest.raises(AppRunningError, match="^pick is running. Stop it, then run the same command again"):
            uninstall_app("pick", apps_root=apps)
        with pytest.raises(AppRunningError):
            check_install_target("pick", InstallOrigin("file", owner="acme"), apps_root=apps, force=True)
        with pytest.raises(AppRunningError):
            install_mrbot(newer, apps_root=apps, force=True)
        with pytest.raises(AppRunningError):
            install_mrbot(other, apps_root=apps, replace_other=True)
        assert read_origin(apps / "pick").version == "0.1.0"
        assert os.listdir(apps) == ["pick"]

    assert not is_running("pick", apps_root=apps)
    install_mrbot(newer, apps_root=apps, force=True)
    uninstall_app("pick", apps_root=apps)
    assert os.listdir(apps) == []


@needs_flock
def test_an_app_started_during_an_install_is_not_replaced(
    tmp_path: Path, apps: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    runs = contextlib.ExitStack()
    verify = install_module._verify_weights

    def start_it_meanwhile(*args, **kwargs):
        runs.enter_context(app_running("pick", apps_root=apps))
        return verify(*args, **kwargs)

    monkeypatch.setattr(install_module, "_verify_weights", start_it_meanwhile)
    with runs, pytest.raises(AppRunningError, match="pick is running"):
        install_mrbot(_package(tmp_path, author="acme", version="0.2.0"), apps_root=apps, force=True)
    assert read_origin(apps / "pick").version == "0.1.0"
    assert os.listdir(apps) == ["pick"]


@needs_flock
def test_an_app_does_not_start_while_it_is_being_replaced(tmp_path: Path, apps: Path) -> None:
    install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    with install_module._not_running("pick", apps):
        with pytest.raises(AppRunningError, match="pick is being installed or removed right now"):
            with app_running("pick", apps_root=apps):
                pass


@needs_flock
def test_the_running_mark_goes_away_with_the_process(tmp_path: Path, apps: Path) -> None:
    install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    code = (
        "import sys\nfrom pathlib import Path\nfrom monorobot.packaging.install import app_running\n"
        "with app_running('pick', apps_root=Path(sys.argv[1])):\n"
        "    print('running', flush=True)\n    sys.stdin.read()\n"
    )
    with subprocess.Popen(
        [sys.executable, "-c", code, str(apps)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as proc:
        try:
            assert proc.stdout is not None and proc.stdout.readline().strip() == "running"
            assert is_running("pick", apps_root=apps)
        finally:
            proc.kill()
    assert not is_running("pick", apps_root=apps)
    uninstall_app("pick", apps_root=apps)


@pytest.mark.parametrize("name", ["ghost", "../apps", "pick.backup", ".pick.x.installing", "", "Pick"])
def test_uninstall_refuses_anything_that_is_not_an_installed_app(tmp_path: Path, apps: Path, name: str) -> None:
    install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    install_mrbot(_package(tmp_path, author="acme", version="0.2.0"), apps_root=apps, force=True)
    (apps / ".pick.x.installing").mkdir()
    with pytest.raises(InstallError, match="is not installed"):
        uninstall_app(name, apps_root=apps)
    assert (apps / "pick" / "main.py").is_file() and (apps / "pick.backup").is_dir()


def test_uninstalling_a_linked_app_removes_only_the_link(tmp_path: Path, apps: Path) -> None:
    project = init_project("linked", parent=tmp_path / "work")
    apps.mkdir(parents=True)
    (apps / "linked").symlink_to(project, target_is_directory=True)
    uninstall_app("linked", apps_root=apps)
    assert not os.path.lexists(apps / "linked")
    assert (project / "main.py").is_file()


def test_updating_a_linked_app_twice_never_touches_the_linked_folder(tmp_path: Path, apps: Path) -> None:
    project = init_project("pick", parent=tmp_path / "work")
    apps.mkdir(parents=True)
    (apps / "pick").symlink_to(project, target_is_directory=True)
    install_mrbot(_package(tmp_path), apps_root=apps, force=True)
    assert (apps / "pick.backup").is_symlink()
    install_mrbot(_package(tmp_path, version="0.2.0"), apps_root=apps, force=True)
    assert not (apps / "pick.backup").is_symlink()
    assert read_origin(apps / "pick").version == "0.2.0"
    assert (project / "main.py").is_file() and (project / "robot.yaml").is_file()


def test_the_record_keeps_how_and_for_which_robot_it_was_installed(tmp_path: Path, apps: Path) -> None:
    origin = InstallOrigin("store", owner="acme", via="app", robot_id="usb-5B3D050214")
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps, origin=origin)
    record = json.loads((dest / INSTALL_RECORD).read_text())
    assert (record["via"], record["robot_id"]) == ("app", "usb-5B3D050214")
    got = read_origin(dest)
    assert (got.via, got.robot_id, got.owner, got.version) == ("app", "usb-5B3D050214", "acme", "0.1.0")


def test_a_command_line_install_reads_as_cli_with_no_robot(tmp_path: Path, apps: Path) -> None:
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    got = read_origin(dest)
    assert (got.via, got.robot_id) == ("cli", "")


@pytest.mark.parametrize(
    ("fields", "via", "robot_id"),
    [
        ({}, "cli", ""),
        ({"via": "app"}, "app", ""),
        ({"via": "phone", "robot_id": "sim-follower-1"}, "cli", "sim-follower-1"),
        ({"robot_id": "../../etc"}, "cli", ""),
    ],
)
def test_older_or_odd_records_fill_the_new_fields(
    tmp_path: Path, apps: Path, fields: dict[str, str], via: str, robot_id: str,
) -> None:
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    record = json.loads((dest / INSTALL_RECORD).read_text())
    for key in ("via", "robot_id"):
        record.pop(key)
    record.update(fields)
    (dest / INSTALL_RECORD).write_text(json.dumps(record))
    got = read_origin(dest)
    assert (got.source, got.owner, got.version, got.via, got.robot_id) == ("file", "acme", "0.1.0", via, robot_id)


def test_a_wrong_type_in_a_new_field_reads_as_its_default(tmp_path: Path, apps: Path) -> None:
    dest, _ = install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    record = json.loads((dest / INSTALL_RECORD).read_text())
    record.update(via=1, robot_id=7)
    (dest / INSTALL_RECORD).write_text(json.dumps(record))
    got = read_origin(dest)
    assert (got.source, got.via, got.robot_id) == ("file", "cli", "")


def test_uninstall_keeps_the_apps_data_folder(tmp_path: Path, apps: Path) -> None:
    from monorobot.paths import app_data_dir

    install_mrbot(_package(tmp_path, author="acme"), apps_root=apps)
    install_mrbot(_package(tmp_path, author="acme", version="0.2.0"), apps_root=apps, replace=True)
    data = app_data_dir("pick")
    data.mkdir(parents=True)
    (data / "recording.json").write_text("[1, 2, 3]")

    uninstall_app("pick", apps_root=apps)
    assert os.listdir(apps) == []
    assert (data / "recording.json").read_text() == "[1, 2, 3]"


def test_engine_paths_follow_the_monorobot_home(tmp_path: Path) -> None:
    from monorobot.paths import app_data_dir, envs_root, monorobot_home

    assert monorobot_home() == tmp_path / ".monorobot"
    assert app_data_dir("pick") == tmp_path / ".monorobot" / "data" / "pick"
    assert envs_root() == tmp_path / ".monorobot" / "envs"
