"""Remix: copy an installed app into a folder of your own, as a new app that credits it."""

from __future__ import annotations

import errno
import json
import os
import stat
import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from monorobot.cli.init import init_project
from monorobot.cli.main import app as cli
from monorobot.packaging import remix as remix_module
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import INSTALL_RECORD, InstallOrigin, NotInstalledError, install_mrbot, read_manifest
from monorobot.packaging.manifest import MANIFEST_FILENAME
from monorobot.packaging.remix import (
    BadRemixFolder,
    BadRemixName,
    RemixDiskFull,
    RemixError,
    RemixFolderExists,
    license_note,
    remix_app,
    remix_pyproject,
    toml_string,
)
from monorobot.paths import apps_root, monorobot_home
from monorobot.store.errors import DiskFullError

pytestmark = pytest.mark.unit

runner = CliRunner()
STORE = InstallOrigin("store", owner="acme", signed_by="acme", via="app")
COMMIT = "607a30d783dfa663caf39e06633721c8d4cfcd7e"

SEED = """\
[project]
name = "pick"
version = "{version}"
description = "Pick things up."
requires-python = ">=3.12"
dependencies = ["monorobot"]

[tool.monorobot]
publisher = "Acme-Robots"
author = "acme"
description = "Pick things up."
license = "{license}"
whats_new = "First version."

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
"""


def _project(root: Path, name: str = "pick", version: str = "0.1.0", *, pyproject: str | None = None) -> Path:
    project = init_project(name, parent=root / f"src-{name}-{version}")
    py = project / "pyproject.toml"
    py.write_text(pyproject or py.read_text().replace('version = "0.1.0"', f'version = "{version}"'),
                  encoding="utf-8")
    (project / "modules").mkdir()
    (project / "modules" / "helper.py").write_text("SPEED = 1\n", encoding="utf-8")
    (project / "weights").mkdir()
    (project / "weights" / "model.bin").write_bytes(b"\x00" * 64)
    (project / "README.md").write_text(f"# {name} {version}\n", encoding="utf-8")
    return project


def _install(root: Path, name: str = "pick", version: str = "0.1.0", *, origin: InstallOrigin = STORE,
             author: str = "acme", pyproject: str | None = None) -> Path:
    path, _ = install_mrbot(
        build_mrbot(_project(root, name, version, pyproject=pyproject), author_handle=author), origin=origin,
    )
    return path


def _files(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() or p.is_symlink()}


@pytest.fixture
def mine(tmp_path: Path) -> Path:
    return tmp_path / "robots"


def test_remix_copies_the_app_without_what_the_engine_and_builds_added(tmp_path: Path, mine: Path) -> None:
    installed = _install(tmp_path)
    for junk in ("__pycache__/main.cpython-312.pyc", "modules/__pycache__/helper.cpython-312.pyc",
                 "dist/pick-0.1.0.mrbot", ".DS_Store", "modules/stale.pyc"):
        (installed / junk).parent.mkdir(parents=True, exist_ok=True)
        (installed / junk).write_bytes(b"junk")
    (installed / "modules" / "dist").mkdir()
    (installed / "modules" / "dist" / "keep.txt").write_text("only the top dist/ is a build's\n")
    secret = tmp_path / "secret.txt"
    secret.write_text("not the app's\n")
    (installed / "outside").symlink_to(secret)
    (installed / "modules" / "helper.py").chmod(0o444)
    (installed / "main.py").chmod(0o755)

    result = remix_app("pick", mine, "pick-mine")

    assert result.path == mine.resolve() / "pick-mine"
    assert _files(result.path) == {
        "main.py", "robot.yaml", "pyproject.toml", "README.md", ".gitignore", "modules/helper.py",
        "modules/dist/keep.txt", "weights/model.bin",
    }
    assert not (result.path / MANIFEST_FILENAME).exists() and not (result.path / INSTALL_RECORD).exists()
    assert (result.path / "README.md").read_text() == "# pick 0.1.0\n"
    assert (result.path / "weights" / "model.bin").read_bytes() == b"\x00" * 64
    helper = os.stat(result.path / "modules" / "helper.py").st_mode
    assert helper & stat.S_IWUSR, "every file of the copy is yours to change"
    assert os.stat(result.path / "main.py").st_mode & stat.S_IXUSR
    assert os.listdir(mine) == ["pick-mine"], "the hidden work folder is gone"
    assert (installed / MANIFEST_FILENAME).is_file(), "the installed app is untouched"


def test_weights_referenced_on_hugging_face_stay_referenced_not_copied(tmp_path: Path, mine: Path) -> None:
    installed = _install(tmp_path)
    manifest = json.loads((installed / MANIFEST_FILENAME).read_text())
    manifest["schema"] = "monorobot/1.1"
    manifest["weights"].append({
        "path": "weights/Policy.safetensors", "size": 4, "sha256": "b" * 64,
        "url": f"https://huggingface.co/acme/pick/resolve/{COMMIT}/policy.safetensors",
    })
    (installed / MANIFEST_FILENAME).write_text(json.dumps(manifest))
    (installed / "weights" / "Policy.safetensors").write_bytes(b"hub!")

    result = remix_app("pick", mine, "pick-mine")

    assert _files(result.path / "weights") == {"model.bin"}


def test_an_app_folder_that_is_a_link_copies_what_it_points_to(tmp_path: Path, mine: Path) -> None:
    installed = _install(tmp_path)
    elsewhere = tmp_path / "dev" / "pick"
    elsewhere.parent.mkdir()
    installed.rename(elsewhere)
    installed.symlink_to(elsewhere)

    result = remix_app("pick", mine, "pick-mine")

    assert "modules/helper.py" in _files(result.path)
    assert not (result.path / MANIFEST_FILENAME).exists()
    with pytest.raises(BadRemixFolder, match="inside the app"):
        remix_app("pick", elsewhere / "modules", "pick-mine")


def test_a_missing_folder_is_made(tmp_path: Path) -> None:
    _install(tmp_path)
    result = remix_app("pick", tmp_path / "new" / "robots", "pick-mine")
    assert result.path.is_dir() and (result.path / "main.py").is_file()


def test_a_store_app_is_credited_and_its_maker_left_out(tmp_path: Path, mine: Path) -> None:
    _install(tmp_path, version="0.3.2", author="", pyproject=SEED.format(version="0.3.2", license="MIT"))

    result = remix_app("pick", mine, "pick-mine")

    assert (result.remix_of, result.license_note) == ("acme/pick@0.3.2", None)
    doc = tomllib.loads((result.path / "pyproject.toml").read_text())
    assert (doc["project"]["name"], doc["project"]["version"]) == ("pick-mine", "0.1.0")
    tool = doc["tool"]["monorobot"]
    assert tool == {"remix_of": "acme/pick@0.3.2", "description": "Pick things up.", "license": "MIT",
                    "whats_new": "First version."}


def test_a_build_of_the_remix_records_remix_of_and_no_author(tmp_path: Path, mine: Path) -> None:
    _install(tmp_path, version="0.3.2", author="", pyproject=SEED.format(version="0.3.2", license="Apache-2.0"))
    result = remix_app("pick", mine, "pick-mine")

    package = build_mrbot(result.path)

    assert package.name == "pick-mine-0.1.0.mrbot"
    built = read_manifest(package)
    assert (built.name, built.version, built.remix_of, built.author.handle) == ("pick-mine", "0.1.0",
                                                                               "acme/pick@0.3.2", "")
    assert built.license == "Apache-2.0"


def test_an_app_from_a_file_credits_its_author_and_one_with_none_keeps_its_own_credit(
    tmp_path: Path, mine: Path,
) -> None:
    _install(tmp_path, "byfile", origin=InstallOrigin("file", owner="zed"), author="zed")
    assert remix_app("byfile", mine, "byfile-mine").remix_of == "zed/byfile@0.1.0"

    pyproject = SEED.format(version="0.2.0", license="MIT").replace('name = "pick"', 'name = "anon"').replace(
        'author = "acme"', 'remix_of = "acme/pick@0.1.0"')
    _install(tmp_path, "anon", "0.2.0", origin=InstallOrigin("file", owner=""), author="", pyproject=pyproject)
    result = remix_app("anon", mine, "anon-mine")
    assert result.remix_of == "acme/pick@0.1.0"
    assert tomllib.loads((result.path / "pyproject.toml").read_text())["tool"]["monorobot"]["remix_of"] \
        == "acme/pick@0.1.0"


def test_the_template_layout_gets_a_real_tool_table_where_its_comment_was() -> None:
    template = (Path(remix_module.__file__).parents[1] / "cli" / "templates" / "app_template" / "pyproject.toml")
    text = template.read_text().replace("{{PROJECT_NAME}}", "wave")

    edited, remix_of = remix_pyproject(text, name="wave-mine", remix_of="acme/wave@0.2.0")

    assert remix_of == "acme/wave@0.2.0"
    assert "# Store settings. Uncomment the lines you need.\n[tool.monorobot]\nremix_of = \"acme/wave@0.2.0\"\n" \
        "# robots = " in edited
    assert edited.count("[tool.monorobot]") == 1
    uncommented = edited.replace("# robots", "robots").replace("# whats_new", "whats_new")
    assert set(tomllib.loads(uncommented)["tool"]["monorobot"]) == {"remix_of", "robots", "whats_new"}
    assert edited.replace('name = "wave-mine"', 'name = "wave"').replace(
        '[tool.monorobot]\nremix_of = "acme/wave@0.2.0"\n', "# [tool.monorobot]\n") == text


@pytest.mark.parametrize(("text", "expected"), [
    # No tool table at all: one is added at the end.
    ('[project]\nname = "pick"\nversion = "1.2.0"\n',
     '[project]\nname = "pick-mine"\nversion = "0.1.0"\n\n[tool.monorobot]\nremix_of = "acme/pick@1.2.0"\n'),
    # A tool table with the maker in it, and a remix_of from before.
    ('[project]\nname = "pick"\nversion = "1.2.0"\n\n[tool.monorobot]\nauthor = "acme"\nremix_of = "old/x@1"\n'
     'publisher = "Acme"   # the org\nlicense = "MIT"\n',
     '[project]\nname = "pick-mine"\nversion = "0.1.0"\n\n[tool.monorobot]\nremix_of = "acme/pick@1.2.0"\n'
     'license = "MIT"\n'),
    # A name with quotes: quoted keys, a literal string, quotes in comments and a description that looks like keys.
    ('[project]\n"name" = \'pick\'  # the "app" name\ndescription = """\nname = "not this"\nversion = "1"\n"""\n'
     "'version' = \"1.2.0\"\n[tool.monorobot] # store\nauthor = 'acme'\n",
     '[project]\n"name" = "pick-mine"\ndescription = """\nname = "not this"\nversion = "1"\n"""\n'
     "'version' = \"0.1.0\"\n[tool.monorobot] # store\nremix_of = \"acme/pick@1.2.0\"\n"),
    # Dotted keys: the table made by `monorobot.*` under [tool] gets one more.
    ('project.name = "pick"\nproject.version = "1.2.0"\n[tool]\nmonorobot.author = "acme"\nmonorobot.gpu = "no"\n'
     '[tool.monorobot.weights]\n"weights/a.pt" = "hf://acme/pick/a.pt"\n',
     'project.name = "pick-mine"\nproject.version = "0.1.0"\n[tool]\nmonorobot.gpu = "no"\n'
     'monorobot.remix_of = "acme/pick@1.2.0"\n[tool.monorobot.weights]\n"weights/a.pt" = "hf://acme/pick/a.pt"\n'),
    # Arrays over several lines, Windows line ends, and a last line with no line end.
    ('[project]\r\nname = "pick"\r\ndependencies = [\r\n  "monorobot",  # [tool.monorobot]\r\n]\r\n'
     'version = "1.2.0"\r\n[tool.monorobot]\r\nauthor = "acme"',
     '[project]\r\nname = "pick-mine"\r\ndependencies = [\r\n  "monorobot",  # [tool.monorobot]\r\n]\r\n'
     'version = "0.1.0"\r\n[tool.monorobot]\r\nremix_of = "acme/pick@1.2.0"\r\n'),
])
def test_pyproject_layouts(text: str, expected: str) -> None:
    edited, remix_of = remix_pyproject(text, name="pick-mine", remix_of="acme/pick@1.2.0")
    assert edited == expected
    assert remix_of == "acme/pick@1.2.0"


@pytest.mark.parametrize("text", [
    'tool = 3\n[project]\nname = "pick"\nversion = "1.2.0"\n',
    '[project]\nname = "pick"\nversion = "1.2.0"\n[tool]\nmonorobot = {author = "acme"}\n',
    '[project]\nname = "pick"\nversion = "1.2.0"\n[[tool.monorobot]]\nauthor = "acme"\n',
])
def test_a_layout_the_edit_cant_follow_is_refused_not_written(text: str) -> None:
    with pytest.raises(RemixError, match="pyproject.toml"):
        remix_pyproject(text, name="pick-mine", remix_of="acme/pick@1.2.0", app="pick")


def test_toml_strings_read_back_as_written() -> None:
    for text in ['plain', 'with "quotes"', "back\\slash", "tab\tand\nnew line", "ü and 日本", "\x00\x7f"]:
        assert tomllib.loads(f"k = {toml_string(text)}")["k"] == text


@pytest.mark.parametrize("license_text", [
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "MPL-2.0", "mit", " Apache-2.0 ",
    "MIT OR GPL-3.0", "(MIT AND ISC)", "Apache-2.0 WITH LLVM-exception",
])
def test_open_licenses_give_no_note(license_text: str) -> None:
    assert license_note("pick", license_text) is None


def test_other_licenses_and_none_give_a_note() -> None:
    assert license_note("pick", "GPL-3.0") == (
        "The license of pick (GPL-3.0) may not allow changed copies. Check it before you share yours.")
    assert license_note("pick", "MIT AND GPL-3.0") is not None
    assert license_note("pick", "LICENSE") is not None
    assert license_note("pick", "") == (
        "pick names no license, so it may not allow changed copies. Check with its maker before you share yours.")
    long = license_note("pick", "Custom\x1b[31m" + "x" * 300)
    assert long is not None and "\x1b" not in long and len(long) < 200


def test_the_note_comes_with_the_copy_and_never_blocks_it(tmp_path: Path, mine: Path) -> None:
    _install(tmp_path, author="", pyproject=SEED.format(version="0.1.0", license="GPL-3.0"))
    result = remix_app("pick", mine, "pick-mine")
    assert result.path.is_dir()
    assert result.license_note is not None and "(GPL-3.0)" in result.license_note
    assert result.to_dict() == {"path": str(result.path), "remix_of": "acme/pick@0.1.0",
                                "license_note": result.license_note}


def test_an_app_that_isnt_installed(mine: Path) -> None:
    with pytest.raises(NotInstalledError):
        remix_app("pick", mine, "pick-mine")
    with pytest.raises(NotInstalledError):
        remix_app("../pick", mine, "pick-mine")
    assert not mine.exists()


@pytest.mark.parametrize("new_name", ["", "Pick", "1pick", "pick mine", "pick/mine", "../x", "a" * 65, "pick.mine"])
def test_a_new_name_that_isnt_an_app_name(tmp_path: Path, mine: Path, new_name: str) -> None:
    _install(tmp_path)
    with pytest.raises(BadRemixName):
        remix_app("pick", mine, new_name)
    assert not mine.exists()


def test_folders_that_cant_take_the_copy(tmp_path: Path) -> None:
    installed = _install(tmp_path)
    a_file = tmp_path / "a-file"
    a_file.write_text("x")
    for folder in (monorobot_home(), monorobot_home() / "mine", apps_root(), installed, installed / "modules",
                   a_file, a_file / "below"):
        with pytest.raises(BadRemixFolder):
            remix_app("pick", folder, "pick-mine")
    assert not (installed / "pick-mine").exists()


def _other_case(path: Path) -> Path:
    return path.with_name(path.name.swapcase())


def test_folders_spelled_in_another_case_are_still_the_engines_or_the_apps(tmp_path: Path) -> None:
    installed = _install(tmp_path)
    home = monorobot_home().resolve()
    if not _other_case(home).exists():
        pytest.skip("this disk is case-sensitive: another spelling is another folder")
    root = apps_root().resolve()
    for folder in (_other_case(home), _other_case(home) / "apps", _other_case(root), _other_case(root) / "new",
                   _other_case(root) / _other_case(installed).name / "modules"):
        with pytest.raises(BadRemixFolder, match="inside the engine's own folder"):
            remix_app("pick", folder, "pick-mine")
    assert sorted(os.listdir(root)) == ["pick"], "nothing was made in the apps folder"

    elsewhere = tmp_path / "dev" / "pick"
    elsewhere.parent.mkdir()
    installed.rename(elsewhere)
    installed.symlink_to(elsewhere)
    with pytest.raises(BadRemixFolder, match="inside the app being copied"):
        remix_app("pick", _other_case(elsewhere) / "modules", "pick-mine")
    assert not (elsewhere / "modules" / "pick-mine").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes anywhere")
def test_a_folder_that_cant_be_written_in(tmp_path: Path, mine: Path) -> None:
    _install(tmp_path)
    mine.mkdir()
    mine.chmod(0o500)
    try:
        with pytest.raises(BadRemixFolder, match="could not write"):
            remix_app("pick", mine, "pick-mine")
    finally:
        mine.chmod(0o700)
    assert os.listdir(mine) == []


def test_a_path_that_is_already_taken(tmp_path: Path, mine: Path) -> None:
    _install(tmp_path)
    (mine / "pick-mine").mkdir(parents=True)
    with pytest.raises(RemixFolderExists):
        remix_app("pick", mine, "pick-mine")
    (mine / "dangling").symlink_to(tmp_path / "nothing")
    with pytest.raises(RemixFolderExists):
        remix_app("pick", mine, "dangling")
    assert sorted(os.listdir(mine)) == ["dangling", "pick-mine"]
    assert os.listdir(mine / "pick-mine") == []


@pytest.mark.parametrize("damage", ["missing", "unreadable", "a folder"])
def test_an_installed_app_without_a_readable_pyproject(tmp_path: Path, mine: Path, damage: str) -> None:
    installed = _install(tmp_path)
    py = installed / "pyproject.toml"
    py.unlink()
    if damage == "unreadable":
        py.write_text("[project\nname = ")
    elif damage == "a folder":
        py.mkdir()
    with pytest.raises(RemixError, match="pyproject.toml") as caught:
        remix_app("pick", mine, "pick-mine")
    assert type(caught.value) is RemixError
    assert not mine.exists()


def test_a_full_disk_leaves_nothing_behind(tmp_path: Path, mine: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install(tmp_path)
    real = remix_module._copy_file

    def copy_then_fill_up(src: Path, dst: Path, mode: int, folder: Path) -> None:
        if src.name == "model.bin":
            raise remix_module._write_failure(OSError(errno.ENOSPC, "No space left on device"), folder)
        real(src, dst, mode, folder)

    monkeypatch.setattr(remix_module, "_copy_file", copy_then_fill_up)
    with pytest.raises(RemixDiskFull) as caught:
        remix_app("pick", mine, "pick-mine")
    assert isinstance(caught.value, DiskFullError) and caught.value.needed_bytes is None
    assert os.listdir(mine) == []


def test_the_command_makes_the_copy_in_the_current_folder(
    tmp_path: Path, mine: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(tmp_path, author="", pyproject=SEED.format(version="0.1.0", license="GPL-3.0"))
    mine.mkdir()
    monkeypatch.chdir(mine)

    result = runner.invoke(cli, ["remix", "pick", "pick-mine"])

    assert result.exit_code == 0, result.output
    assert "Made pick-mine, your own version of pick" in result.output
    assert "acme/pick@0.1.0" in result.output
    assert "may not allow changed copies" in result.output
    assert "monorobot push --private" in result.output
    assert (mine / "pick-mine" / "main.py").is_file()


def test_the_command_takes_a_folder_and_says_what_went_wrong(tmp_path: Path, mine: Path) -> None:
    _install(tmp_path)

    made = runner.invoke(cli, ["remix", "pick", "pick-mine", "--into", str(mine / "with space")])
    assert made.exit_code == 0, made.output
    assert f"cd '{mine.resolve() / 'with space' / 'pick-mine'}'" in made.output

    again = runner.invoke(cli, ["remix", "pick", "pick-mine", "--into", str(mine / "with space")])
    assert again.exit_code == 1 and "already exists" in again.output

    bad = runner.invoke(cli, ["remix", "pick", "Pick", "--into", str(mine)])
    assert bad.exit_code == 1 and "is not an app name" in bad.output

    missing = runner.invoke(cli, ["remix", "nope", "nope-mine", "--into", str(mine)])
    assert missing.exit_code == 1
    assert "nope is not installed" in missing.output and "Installed apps: pick." in missing.output
