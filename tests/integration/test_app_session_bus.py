"""On Linux, an app's child must not reach the desktop's session bus through ``XDG_RUNTIME_DIR``.

With ``XDG_RUNTIME_DIR`` set and ``DBUS_SESSION_BUS_ADDRESS`` unset, GLib, libdbus and sd-bus fall back to
``$XDG_RUNTIME_DIR/bus``. These tests run a private session bus there.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot import proc

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform != "linux", reason="Linux's session bus fallback"),
    pytest.mark.skipif(not (shutil.which("dbus-daemon") and shutil.which("gdbus")),
                       reason="needs dbus-daemon and gdbus"),
]

LIST_NAMES = ["call", "--session", "--dest", "org.freedesktop.DBus", "--object-path", "/org/freedesktop/DBus",
              "--method", "org.freedesktop.DBus.ListNames", "--timeout", "5"]


@pytest.fixture
def runtime() -> Iterator[Path]:
    folder = Path(tempfile.mkdtemp(prefix="xdg-", dir=os.environ.get("TMPDIR") or "/tmp"))   # short: a socket path
    folder.chmod(0o700)
    bus = subprocess.Popen(
        ["dbus-daemon", "--session", "--nofork", "--nopidfile", f"--address=unix:path={folder}/bus"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 10
        while not (folder / "bus").exists():
            assert bus.poll() is None, bus.stderr.read().decode() if bus.stderr else "dbus-daemon ended"
            assert time.monotonic() < deadline, "the private bus never came up"
            time.sleep(0.05)
        yield folder
    finally:
        bus.terminate()
        bus.wait(10)
        shutil.rmtree(folder, ignore_errors=True)


def _gdbus(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([shutil.which("gdbus") or "gdbus", *LIST_NAMES], env=env, capture_output=True, text=True,
                          timeout=30, check=False)


def test_with_only_xdg_runtime_dir_a_child_reaches_the_session_bus(runtime: Path) -> None:
    found = _gdbus({"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "XDG_RUNTIME_DIR": str(runtime)})
    assert found.returncode == 0, found.stderr
    assert "org.freedesktop.DBus" in found.stdout


def test_an_apps_environment_on_linux_never_reaches_it(runtime: Path) -> None:
    session = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/"),
               "XDG_RUNTIME_DIR": str(runtime), "DBUS_SESSION_BUS_ADDRESS": f"unix:path={runtime}/bus"}
    env = proc.child_env(environ=session)
    assert env["XDG_RUNTIME_DIR"] == str(runtime)
    refused = _gdbus(env)
    assert refused.returncode != 0
    assert "org.freedesktop.DBus" not in refused.stdout
