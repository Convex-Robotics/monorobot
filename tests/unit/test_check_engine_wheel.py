"""``scripts/check_engine_wheel.py``: the engine wheel the desktop app bundles holds what the engine opens at run time.

Most tests build a small wheel here, then break one thing in it. One builds the real wheel from this checkout.
"""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scripts import check_engine_wheel as cew

REPO_ROOT = Path(__file__).resolve().parents[2]
VERSION = "0.2.0"
URDF = "monorobot/hal/adapters/hf_so101/urdf/so101_new_calib.urdf"
SO100_URDF = "monorobot/hal/adapters/hf_so101/urdf/so100_middle_zero.urdf"   # ships with no meshes
REACHY_URDF = "monorobot/hal/adapters/pollen_reachy_mini/description/reachy_mini_joints.urdf"   # no meshes either
MESHES = ("monorobot/hal/adapters/hf_so101/urdf/assets/base.stl",
          "monorobot/hal/adapters/hf_so101/urdf/assets/arm.stl")
EXTRAS = ("camera", "hf_so101", "dev")


def _files(version: str = VERSION) -> dict[str, bytes]:
    """A wheel's files that pass every check, but RECORD."""
    files: dict[str, bytes] = {
        "monorobot/__init__.py": b'"""monorobot."""\n',
        "monorobot/cli/main.py": b"app = None\n",
    }
    for name in cew.RUNTIME_FILES:
        files[name] = f"contents of {name}\n".encode()
    files[URDF] = (
        b'<robot name="so101"><link name="base"><visual><geometry><mesh filename="assets/base.stl"/></geometry>'
        b'</visual><collision><geometry><mesh filename="assets/base.stl"/></geometry></collision></link>'
        b'<link name="arm"><visual><geometry><mesh filename="./assets/arm.stl"/></geometry></visual></link></robot>'
    )
    files[SO100_URDF] = b'<robot name="so_arm100"><link name="base"/></robot>'
    files[REACHY_URDF] = b'<robot name="reachy_mini"><link name="body_foot_3dprint"/></robot>'
    for mesh in MESHES:
        files[mesh] = b"solid mesh\nendsolid mesh\n"
    for extra in EXTRAS:
        if extra != "dev":
            files[f"{cew.CONSTRAINTS_DIR}/constraints-{extra}.txt"] = f"# {extra}\n".encode()
    info = f"monorobot-{version}.dist-info"
    files[f"{info}/METADATA"] = (
        f"Metadata-Version: 2.4\nName: monorobot\nVersion: {version}\n"
        + "".join(f"Provides-Extra: {extra.replace('_', '-')}\n" for extra in EXTRAS)
    ).encode()
    files[f"{info}/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    files[f"{info}/entry_points.txt"] = b"[console_scripts]\nmonorobot = monorobot.cli.main:app\n"
    return files


def _digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def _wheel(folder: Path, files: dict[str, bytes], *, version: str = VERSION, record: bool = True,
           name: str | None = None) -> Path:
    files = dict(files)
    info = f"monorobot-{version}.dist-info"
    if record:
        rows = [f"{path},{_digest(data)},{len(data)}" for path, data in files.items()]
        files[f"{info}/RECORD"] = ("\n".join([*rows, f"{info}/RECORD,,"]) + "\n").encode()
    path = folder / (name or f"monorobot-{version}-py3-none-any.whl")
    with zipfile.ZipFile(path, "w") as archive:
        for member, data in files.items():
            archive.writestr(member, data)
    return path


def _results(path: Path, repo: Path | None = None, *, allow_untracked: bool = False) -> dict[str, cew.Result]:
    return {result.name: result for result in cew.run_checks(path, repo, allow_untracked=allow_untracked)}


def test_a_good_wheel_passes_every_check(tmp_path: Path) -> None:
    results = _results(_wheel(tmp_path, _files()))
    assert [name for name, result in results.items() if not result.ok] == []
    assert list(results) == ["name", "runtime files", "no test or cache files", "record", "no video codec"]
    assert "monorobot 0.2.0" in results["name"].text
    # The named files, both meshes and the two extras' constraint files (dev has none).
    assert results["runtime files"].text.startswith(f"{len(cew.RUNTIME_FILES) + 2 + 2} files")


def test_main_prints_one_line_per_check_and_exits_0(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cew.main([str(_wheel(tmp_path, _files())), "--no-git"]) == 0
    out = capsys.readouterr()
    assert out.out.splitlines() == [line for line in out.out.splitlines() if line.startswith("PASS ")]
    assert len(out.out.splitlines()) == 5
    assert "all 5 checks passed" in out.err


@pytest.mark.parametrize("missing", [
    "monorobot/hal/adapters/hf_so101/calibrations/follower_default.json",
    "monorobot/hal/adapters/hf_so101/calibrations/leader_default.json",
    URDF,
    "monorobot/cli/templates/app_template/robot.yaml",
    "monorobot/cli/templates/app_template/.gitignore",
    "monorobot/cli/templates/module_template/sync.py.tpl",
    "monorobot/packaging/constraints/constraints-base.txt",
    "monorobot/packaging/constraints/overrides.txt",
    MESHES[1],
])
def test_a_missing_runtime_file_fails(tmp_path: Path, missing: str, capsys: pytest.CaptureFixture[str]) -> None:
    files = _files()
    del files[missing]
    path = _wheel(tmp_path, files)
    result = _results(path)["runtime files"]
    assert not result.ok
    assert missing in result.text
    assert cew.main([str(path), "--no-git"]) == 1
    assert f"FAIL runtime files: missing {missing}" in capsys.readouterr().out


def test_an_extra_without_its_constraint_file_fails(tmp_path: Path) -> None:
    files = _files()
    del files[f"{cew.CONSTRAINTS_DIR}/constraints-hf_so101.txt"]
    result = _results(_wheel(tmp_path, files))["runtime files"]
    assert not result.ok
    assert "no constraint file for the extras hf-so101" in result.text


def test_an_empty_runtime_file_fails(tmp_path: Path) -> None:
    files = _files()
    files["monorobot/hal/adapters/hf_so101/calibrations/follower_default.json"] = b""
    result = _results(_wheel(tmp_path, files))["runtime files"]
    assert not result.ok and "empty: monorobot/hal/adapters/hf_so101/calibrations/follower_default.json" in result.text


def test_a_mesh_the_urdf_names_outside_the_wheel_fails(tmp_path: Path) -> None:
    files = _files()
    files[URDF] = b'<robot><link name="a"><visual><geometry><mesh filename="package://so101/a.stl"/>' \
                  b'</geometry></visual></link></robot>'
    result = _results(_wheel(tmp_path, files))["runtime files"]
    assert not result.ok and "names a mesh outside the wheel" in result.text


@pytest.mark.parametrize("extra", [
    "monorobot/__pycache__/main.cpython-312.pyc",
    "monorobot/serve/__pycache__/api.cpython-312.pyc",
    "monorobot/stale.pyc",
    "monorobot/tests/test_api.py",
    "monorobot/serve/test_routes.py",
    "monorobot/serve/routes_test.py",
    "monorobot/conftest.py",
    "monorobot/.pytest_cache/v/cache/nodeids",
    "monorobot/.DS_Store",
    "monorobot/cli/main.py.orig",
])
def test_a_test_or_cache_file_fails(tmp_path: Path, extra: str) -> None:
    files = _files()
    files[extra] = b"x"
    result = _results(_wheel(tmp_path, files))["no test or cache files"]
    assert not result.ok
    assert extra in result.text


@pytest.mark.parametrize("extra", ["tests/test_api.py", "conftest.py", "scripts/e2e_sim.py", "README.md"])
def test_a_file_beside_the_package_fails(tmp_path: Path, extra: str) -> None:
    files = _files()
    files[extra] = b"x"
    result = _results(_wheel(tmp_path, files))["no test or cache files"]
    assert not result.ok
    assert extra in result.text


def test_a_record_that_does_not_match_fails(tmp_path: Path) -> None:
    """Staging rewrites a constraint file; a RECORD left as it was is refused by installers, so here too."""
    files = _files()
    info = f"monorobot-{VERSION}.dist-info"
    rows = [f"{path},{_digest(data)},{len(data)}" for path, data in files.items()]
    files[f"{cew.CONSTRAINTS_DIR}/constraints-camera.txt"] = b"# camera, with the prebuilt wheel's hash\n"
    files[f"{info}/RECORD"] = ("\n".join([*rows, f"{info}/RECORD,,"]) + "\n").encode()
    result = _results(_wheel(tmp_path, files, record=False))["record"]
    assert not result.ok
    assert "sha256 or size differs from RECORD: monorobot/packaging/constraints/constraints-camera.txt" in result.text


def test_a_file_record_does_not_list_fails(tmp_path: Path) -> None:
    files = _files()
    info = f"monorobot-{VERSION}.dist-info"
    rows = [f"{path},{_digest(data)},{len(data)}" for path, data in files.items()]
    files["monorobot/added.py"] = b"x = 1\n"
    files[f"{info}/RECORD"] = ("\n".join([*rows, f"{info}/RECORD,,"]) + "\n").encode()
    result = _results(_wheel(tmp_path, files, record=False))["record"]
    assert not result.ok and "not in RECORD: monorobot/added.py" in result.text


def test_metadata_that_disagrees_with_the_file_name_fails(tmp_path: Path) -> None:
    path = _wheel(tmp_path, _files(version="0.2.1"), version="0.2.1", name="monorobot-0.2.0-py3-none-any.whl")
    result = _results(path)["name"]
    assert not result.ok and "METADATA says version 0.2.1, the file name 0.2.0" in result.text


def test_a_wheel_without_the_command_fails(tmp_path: Path) -> None:
    files = _files()
    files[f"monorobot-{VERSION}.dist-info/entry_points.txt"] = b"[console_scripts]\nother = x:y\n"
    del files["monorobot/__main__.py"]
    result = _results(_wheel(tmp_path, files))["name"]
    assert not result.ok
    assert "no console script" in result.text and "python -m monorobot can't run" in result.text


def test_not_a_wheel_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "monorobot-0.2.0-py3-none-any.whl"
    bad.write_bytes(b"not a zip")
    assert cew.main([str(bad), "--no-git"]) == 2
    assert cew.main([str(tmp_path / "missing.whl"), "--no-git"]) == 2
    assert "is not a wheel" in capsys.readouterr().err


def _git(repo: Path, *args: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env, timeout=30)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_the_tracked_files_check_finds_a_left_out_file_and_a_stray_one(tmp_path: Path) -> None:
    files = _files()
    repo = tmp_path / "repo"
    for name, data in files.items():
        if name.startswith("monorobot/"):
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_bytes(data)
    (repo / "pyproject.toml").write_text(f'[project]\nname = "monorobot"\nversion = "{VERSION}"\n')
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")

    good = _results(_wheel(tmp_path, files), repo)
    assert good["tracked files"].ok, good["tracked files"].text
    assert good["name"].ok, good["name"].text

    (repo / "monorobot/cli/templates/app_template/extra.txt").write_text("new\n")
    _git(repo, "add", "-A")
    stray = dict(files, **{"monorobot/scratch_notes.txt": b"local only\n"})
    (tmp_path / "second").mkdir()
    result = _results(_wheel(tmp_path / "second", stray), repo)["tracked files"]
    assert not result.ok
    assert "tracked by git but not in the wheel: monorobot/cli/templates/app_template/extra.txt" in result.text
    assert "in the wheel but not tracked by git: monorobot/scratch_notes.txt" in result.text

    # A new file not added yet (nor ignored) passes with --allow-untracked, as in a working tree in progress.
    (repo / "monorobot/scratch_notes.txt").write_text("local only\n")
    with_extra = dict(files, **{"monorobot/cli/templates/app_template/extra.txt": b"new\n"}, **stray)
    (tmp_path / "third").mkdir()
    wheel = _wheel(tmp_path / "third", with_extra)
    assert not _results(wheel, repo)["tracked files"].ok
    allowed = _results(wheel, repo, allow_untracked=True)["tracked files"]
    assert allowed.ok, allowed.text
    assert allowed.text.endswith("and no other, plus 1 new file git doesn't track yet")


def test_the_tracked_files_check_needs_a_checkout(tmp_path: Path) -> None:
    result = _results(_wheel(tmp_path, _files()), tmp_path)["tracked files"]
    assert not result.ok and "--no-git" in result.text


def test_a_checkout_at_another_version_fails(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "monorobot"\nversion = "0.3.0"\n')
    result = _results(_wheel(tmp_path, _files()), tmp_path)["name"]
    assert not result.ok and "says version 0.3.0, the wheel 0.2.0" in result.text


def _uv_cache_dir(uv: str) -> str | None:
    done = subprocess.run([uv, "cache", "dir"], capture_output=True, text=True, timeout=30, check=False,
                          stdin=subprocess.DEVNULL)
    return done.stdout.strip() or None if done.returncode == 0 else None


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
@pytest.mark.source_tree
def test_the_wheel_this_checkout_builds_passes(tmp_path: Path, child_home: Path) -> None:
    """New files not added to git yet are accepted (``--allow-untracked``). A release runs the check without it."""
    uv = shutil.which("uv") or "uv"
    cache = _uv_cache_dir(uv)       # hatchling, from the cache uv sync filled
    if cache is None:
        pytest.skip("uv has no cache folder")
    env = {k: v for k, v in os.environ.items() if not k.startswith("UV_") and k != "VIRTUAL_ENV"}
    env.update(HOME=str(child_home), UV_CACHE_DIR=cache, UV_NO_CONFIG="1",
               UV_PYTHON_DOWNLOADS="never", UV_OFFLINE="1")
    out = tmp_path / "dist"
    built = subprocess.run(
        [uv, "build", "--wheel", "--offline", "--python", sys.executable, "--out-dir", str(out), str(REPO_ROOT)],
        capture_output=True, text=True, env=env, timeout=300, check=False, stdin=subprocess.DEVNULL,
    )
    if built.returncode != 0:
        pytest.skip(f"uv build can't run offline here: {built.stderr.strip()[-300:]}")
    wheels = sorted(out.glob("monorobot-*-py3-none-any.whl"))
    assert len(wheels) == 1, wheels
    results = _results(wheels[0], REPO_ROOT, allow_untracked=True)
    assert {name: result.text for name, result in results.items() if not result.ok} == {}
    assert list(results) == ["name", "runtime files", "tracked files", "no test or cache files", "record",
                             "no video codec"]


@pytest.mark.parametrize("bundled", [
    "monorobot/video/libopenh264-2.7.0-mac-arm64.dylib",
    "monorobot/libopenh264-2.7.0-linux64.8.so",
    "monorobot/video/codecs/openh264-2.7.0.so.8",
    "monorobot/video/libopenh264-2.7.0-linux64.8.so.bz2",
])
def test_a_bundled_video_codec_fails(tmp_path: Path, bundled: str) -> None:
    """The OpenH264 library is downloaded by each user, never bundled. ``monorobot/video/openh264.py`` is ctypes
    code, not the library."""
    good = _results(_wheel(tmp_path, {**_files(), "monorobot/video/openh264.py": b"# ctypes code\n"}))
    assert good["no video codec"].ok
    results = _results(_wheel(tmp_path, {**_files(), bundled: b"\xcf\xfa\xed\xfe"}, name="other.whl"))
    assert not results["no video codec"].ok and bundled in results["no video codec"].text
