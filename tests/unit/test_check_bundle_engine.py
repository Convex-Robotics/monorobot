"""``scripts/check_bundle_engine.sh`` refuses to run anywhere near the real home, before it makes anything.

The full check downloads the engine's dependencies, so it is run by hand. These tests cover its refusals.
"""

from __future__ import annotations

import os
import pwd
import secrets
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_bundle_engine.sh"
# /bin/bash is version 3.2 on every Mac, and the script must work with it.
BASH = "/bin/bash" if Path("/bin/bash").exists() else shutil.which("bash")
REAL_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()

pytestmark = pytest.mark.skipif(BASH is None, reason="bash is not installed")


@pytest.fixture
def scratch_tmp(tmp_path: Path) -> Path:
    folder = tmp_path / "tmp"
    folder.mkdir()
    return folder


def _run(*args: str, home: Path, tmp: Path) -> subprocess.CompletedProcess[str]:
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(home), "TMPDIR": str(tmp), "LANG": "C"}
    return subprocess.run([str(BASH), str(SCRIPT), *args], capture_output=True, text=True, env=env, timeout=60,
                          stdin=subprocess.DEVNULL, check=False)


def test_the_script_parses() -> None:
    done = subprocess.run([str(BASH), "-n", str(SCRIPT)], capture_output=True, text=True, timeout=30, check=False)
    assert done.returncode == 0, done.stderr


def test_help_prints_the_header(child_home: Path, scratch_tmp: Path) -> None:
    done = _run("--help", home=child_home, tmp=scratch_tmp)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("Check the engine the way Robot App Store bundles and runs it")
    assert "MONOROBOT_SIM_ONLY=1" in done.stdout
    assert list(scratch_tmp.iterdir()) == []


def test_an_unknown_option_is_refused(child_home: Path, scratch_tmp: Path) -> None:
    done = _run("--live", home=child_home, tmp=scratch_tmp)
    assert done.returncode == 2
    assert "unknown option --live" in done.stderr
    assert list(scratch_tmp.iterdir()) == []


def test_a_scratch_folder_in_the_real_home_is_refused_before_it_is_made(child_home: Path, scratch_tmp: Path) -> None:
    inside = REAL_HOME / f"check-bundle-engine-test-{secrets.token_hex(6)}" / "root"
    done = _run("--root", str(inside), home=child_home, tmp=scratch_tmp)
    assert done.returncode == 2
    assert "inside the real home" in done.stderr
    assert not inside.parent.exists()
    assert list(scratch_tmp.iterdir()) == []


def test_a_scratch_folder_with_dot_dot_is_refused(child_home: Path, scratch_tmp: Path) -> None:
    sneaky = scratch_tmp / "missing" / ".." / ".." / "elsewhere"
    done = _run("--root", str(sneaky), home=child_home, tmp=scratch_tmp)
    assert done.returncode == 2
    assert "without .." in done.stderr
    assert list(scratch_tmp.iterdir()) == []
    assert not (scratch_tmp.parent / "elsewhere").exists()


def test_a_uv_cache_in_the_real_monorobot_folder_is_refused_before_anything_is_made(
        child_home: Path, scratch_tmp: Path) -> None:
    """The desktop app keeps its uv cache in ``~/.monorobot/cache/uv``: a check never writes there."""
    cache = REAL_HOME / ".monorobot" / "cache" / f"check-bundle-engine-test-{secrets.token_hex(6)}"
    root = scratch_tmp / "root"
    done = _run("--root", str(root), "--uv-cache", str(cache), home=child_home, tmp=scratch_tmp)
    assert done.returncode == 2
    assert "desktop app's own folder" in done.stderr
    assert not cache.exists()
    assert not root.exists()


def test_a_tmpdir_in_the_real_home_is_refused(child_home: Path) -> None:
    tmp_in_home = REAL_HOME / f"check-bundle-engine-test-{secrets.token_hex(6)}"
    done = _run(home=child_home, tmp=tmp_in_home)
    assert done.returncode == 2
    assert "inside the real home" in done.stderr
    assert not tmp_in_home.exists()
