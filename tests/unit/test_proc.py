"""Unit tests for ``monorobot/proc.py``: child environments and the one ``killpg`` helper."""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import monorobot
from monorobot import proc

KEPT = {
    "PATH": "/usr/bin:/bin",
    "HOME": "/Users/you",
    "USER": "you",
    "LOGNAME": "you",
    "SHELL": "/bin/zsh",
    "TERM": "xterm-256color",
    "LANG": "en_US.UTF-8",
    "LC_ALL": "en_US.UTF-8",
    "LC_CTYPE": "UTF-8",
    "TMPDIR": "/var/folders/x/T/",
    "TZ": "Europe/Paris",
    "HF_HOME": "/Users/you/.cache/huggingface",
    "HF_LEROBOT_HOME": "/Users/you/.cache/huggingface/lerobot",
    "HF_LEROBOT_CALIBRATION": "/Users/you/.cache/huggingface/lerobot/calibration",
    "HTTPS_PROXY": "http://proxy:3128",
    "https_proxy": "http://proxy:3128",
    "NO_PROXY": "localhost",
    "all_proxy": "socks5://proxy:1080",
    "SSL_CERT_FILE": "/etc/ssl/cert.pem",
    "MONOROBOT_HOME": "/Users/you/.monorobot",
    "MONOROBOT_UV": "/opt/uv",
    "MONOROBOT_LOG_LEVEL": "DEBUG",
    "MONOROBOT_SIM_ONLY": "1",
}
# Never reach a child.
NEVER_INHERITED = {
    "GH_TOKEN": "gho_" + "a" * 36,
    "GITHUB_TOKEN": "ghp_" + "b" * 36,
    "MONOROBOT_GITHUB_TOKEN": "gho_" + "c" * 36,
    "MONOROBOT_SIGNING_KEY": "/Users/you/.ssh/monorobot_ed25519",
    "MONOROBOT_GITHUB_API_URL": "http://127.0.0.1:9/api",
    "MONOROBOT_GITHUB_UPLOAD_URL": "http://127.0.0.1:9/uploads",
    "MONOROBOT_TEST_SEAMS": "1",
    "HF_TOKEN": "hf_" + "d" * 34,
    "RAS_SERVER_URL": "http://127.0.0.1:8790",
    "RAS_SHELL_KEY": "x" * 43,
    "TAURI_SIGNING_PRIVATE_KEY": "secret",
    "AWS_SECRET_ACCESS_KEY": "secret",
    "PYTHONPATH": "/tmp/evil",
    "DYLD_INSERT_LIBRARIES": "/tmp/evil.dylib",
}
PARENT = {**KEPT, **NEVER_INHERITED}
DROPPED = tuple(NEVER_INHERITED)


ADDED = proc.BLOCKED_ON_LINUX if sys.platform == "linux" else {}


def test_child_env_keeps_the_allowlist_and_nothing_else() -> None:
    env = proc.child_env(environ=PARENT)
    assert env == {**{k: v for k, v in PARENT.items() if k not in DROPPED}, **ADDED}
    for name in DROPPED:
        assert name not in env


LINUX_SESSION = {
    "XDG_RUNTIME_DIR": "/run/user/1000",
    "PULSE_SERVER": "unix:/run/user/1000/pulse/native",
    "PIPEWIRE_RUNTIME_DIR": "/run/user/1000",
    "XDG_CACHE_HOME": "/home/you/.cache",
}
DISPLAY_AND_BUS = {
    "DISPLAY": ":0",
    "WAYLAND_DISPLAY": "wayland-0",
    "XAUTHORITY": "/run/user/1000/.mutter-Xwaylandauth.ABC123",
    "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
}


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_on_linux_a_child_gets_the_sound_server_and_the_cache_folder_never_the_display_or_the_bus(
    platform: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    env = proc.child_env(environ={**PARENT, **LINUX_SESSION, **DISPLAY_AND_BUS})
    blocked = proc.BLOCKED_ON_LINUX if platform == "linux" else {}
    if platform == "linux":
        assert {name: env.get(name) for name in LINUX_SESSION} == LINUX_SESSION
    else:
        assert not set(LINUX_SESSION) & set(env)
    # On Linux the bus and Wayland get addresses that can't connect, so a library's fallback to
    # $XDG_RUNTIME_DIR/bus or wayland-0 never fires.
    assert {name: env.get(name) for name in DISPLAY_AND_BUS} == {name: blocked.get(name) for name in DISPLAY_AND_BUS}
    assert {k: v for k, v in env.items() if k not in LINUX_SESSION and k not in blocked} == {
        k: v for k, v in PARENT.items() if k not in DROPPED}
    monkeypatch.setattr(sys, "platform", "linux")
    env = proc.child_env(environ=PARENT)
    assert not set(LINUX_SESSION) & set(env)
    assert {name: env[name] for name in proc.BLOCKED_ON_LINUX} == proc.BLOCKED_ON_LINUX
    assert proc.child_env({"WAYLAND_DISPLAY": "x"}, environ=PARENT)["WAYLAND_DISPLAY"] == "x"


def test_the_blocked_addresses_can_never_be_a_bus_or_a_display() -> None:
    """``/dev/null`` is a device, never a folder, so nothing can exist under it."""
    assert proc.BLOCKED_ON_LINUX["DBUS_SESSION_BUS_ADDRESS"].startswith("unix:path=/dev/null/")
    assert proc.BLOCKED_ON_LINUX["WAYLAND_DISPLAY"].startswith("/dev/null/")    # absolute: libwayland takes it as is


def test_child_env_reads_serves_own_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in PARENT.items():
        monkeypatch.setenv(name, value)
    env = proc.child_env()
    assert env["PATH"] == "/usr/bin:/bin" and env["HF_HOME"] == PARENT["HF_HOME"]
    for name in DROPPED:
        assert name not in env


def test_child_env_adds_the_extra_values_last() -> None:
    env = proc.child_env({"MONOROBOT_APP_DATA": "/Users/you/.monorobot/data/pick", "PYTHONUNBUFFERED": "1",
                          "MONOROBOT_UV": "/other/uv"}, environ=PARENT)
    assert env["MONOROBOT_APP_DATA"] == "/Users/you/.monorobot/data/pick"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["MONOROBOT_UV"] == "/other/uv"
    assert proc.child_env(None, environ={}) == ADDED


def test_a_spawned_child_sees_only_its_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GH_TOKEN", "gho_" + "z" * 36)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    script = "import json, os, sys; print(json.dumps([dict(os.environ), os.getpgrp(), os.getpid()]))"
    child = proc.spawn_group([sys.executable, "-c", script], env=proc.child_env({"EXTRA": "1"}), cwd=tmp_path,
                             stdout=subprocess.PIPE, text=True)
    out, _ = child.communicate(timeout=30)
    env, pgid, pid = json.loads(out)
    assert "GH_TOKEN" not in env and env["HF_HOME"] == str(tmp_path / "hf") and env["EXTRA"] == "1"
    assert pgid == pid == child.pid
    assert pgid != os.getpgrp()


def test_spawn_group_needs_an_environment() -> None:
    with pytest.raises(TypeError, match="child_env"):
        proc.spawn_group(["true"], env=None)  # type: ignore[arg-type]


def test_a_short_command_sees_only_its_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GH_TOKEN", "gho_" + "z" * 36)
    monkeypatch.setenv("MONOROBOT_GITHUB_TOKEN", "gho_" + "y" * 36)
    script = "import json, os, sys; print(json.dumps(dict(os.environ))); print(sys.stdin.read() == '')"
    done = proc.run([sys.executable, "-c", script], env=proc.child_env({"EXTRA": "1"}), timeout=30)
    env_line, stdin_line = done.stdout.splitlines()
    env = json.loads(env_line)
    assert done.returncode == 0 and stdin_line == "True"
    assert "GH_TOKEN" not in env and "MONOROBOT_GITHUB_TOKEN" not in env and env["EXTRA"] == "1"


def test_run_needs_an_environment_and_keeps_its_timeout() -> None:
    with pytest.raises(TypeError, match="child_env"):
        proc.run(["true"], env=None, timeout=1)  # type: ignore[arg-type]
    with pytest.raises(subprocess.TimeoutExpired):
        proc.run([sys.executable, "-c", "import time; time.sleep(30)"], env=proc.child_env(), timeout=0.5)


@pytest.mark.parametrize("pgid", [0, 1, -5])
def test_kill_group_refuses_groups_that_are_not_a_childs(pgid: int, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR, logger="monorobot.proc")
    assert proc.kill_group(pgid, signal.SIGTERM) is False
    assert any(r.levelno == logging.ERROR and str(pgid) in r.getMessage() for r in caplog.records)


def test_kill_group_refuses_its_own_group(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR, logger="monorobot.proc")
    assert proc.kill_group(os.getpgrp(), signal.SIGTERM) is False
    assert "own group" in caplog.text


def test_kill_group_stops_a_child_and_what_it_started(tmp_path: Path) -> None:
    pidfile = tmp_path / "grandchild.pid"
    script = (
        "import subprocess, sys, time\n"
        "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pidfile)!r}, 'w').write(str(g.pid))\n"
        "time.sleep(60)\n"
    )
    child = proc.spawn_group([sys.executable, "-c", script], env=proc.child_env())
    deadline = time.monotonic() + 20
    while not (pidfile.exists() and pidfile.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    grandchild = int(pidfile.read_text())
    assert proc.kill_group(child.pid, signal.SIGTERM) is True
    assert child.wait(timeout=10) == -signal.SIGTERM
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(grandchild, signal.SIGKILL)
        pytest.fail("the grandchild outlived its group")


def test_kill_group_answers_true_for_a_group_that_is_gone() -> None:
    child = proc.spawn_group([sys.executable, "-c", "pass"], env=proc.child_env())
    child.wait(timeout=30)
    assert proc.kill_group(child.pid, signal.SIGTERM) is True


_FORBIDDEN = re.compile(r"\bos\.killpg\b|\bkillpg\(|\bstart_new_session\b")
_MAY_USE = {"proc.py", "hal/supervisor.py", "hal/device_supervisor.py"}


def test_only_proc_signals_process_groups_and_starts_sessions() -> None:
    root = Path(monorobot.__file__).parent
    offenders = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel in _MAY_USE:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _FORBIDDEN.search(line):
                offenders.append(f"monorobot/{rel}:{number}: {line.strip()}")
    assert not offenders, "use monorobot.proc (spawn_group, kill_group):\n" + "\n".join(offenders)


_SPAWN = re.compile(r"\bsubprocess\.(?:run|Popen|call|check_call|check_output|getoutput|getstatusoutput)\("
                    r"|\bos\.(?:system|popen|exec\w*|spawn\w*|posix_spawn\w*)\(")
_SPAWN_SCOPE = ("serve", "packaging")
_SPAWN_EXCEPTIONS = {
    # ssh-keygen signs with the maker's ssh-agent (SSH_AUTH_SOCK), which the allowlist leaves out.
    "packaging/signing.py",
}


@pytest.mark.source_tree
def test_serve_and_packaging_start_children_only_through_proc() -> None:
    root = Path(monorobot.__file__).parent
    offenders = []
    for scope in _SPAWN_SCOPE:
        for path in sorted((root / scope).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            if rel in _SPAWN_EXCEPTIONS:
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if _SPAWN.search(line):
                    offenders.append(f"monorobot/{rel}:{number}: {line.strip()}")
    assert not offenders, "use monorobot.proc (run, spawn_group) with child_env():\n" + "\n".join(offenders)
    assert all((root / rel).is_file() for rel in _SPAWN_EXCEPTIONS)


def test_a_process_takes_back_the_signals_it_handles_that_its_parent_blocked() -> None:
    """A signal mask is inherited across exec, and Python never touches it: a handler for a signal the parent blocked
    never runs (on Linux the desktop shell blocks SIGTERM, SIGINT and SIGHUP)."""
    import threading

    seen: list[object] = []

    def in_a_thread() -> None:                      # a thread of its own: the test's own mask is left alone
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT, signal.SIGUSR1})
        seen.append(proc.unblock_signals((signal.SIGTERM, signal.SIGINT, signal.SIGHUP)))
        seen.append(signal.pthread_sigmask(signal.SIG_BLOCK, set()))
        seen.append(proc.unblock_signals((signal.SIGTERM,)))

    worker = threading.Thread(target=in_a_thread)
    worker.start()
    worker.join()
    was, mask, again = seen
    assert was == [signal.SIGINT, signal.SIGTERM]
    assert signal.SIGTERM not in mask and signal.SIGINT not in mask
    assert signal.SIGUSR1 in mask
    assert again == []
