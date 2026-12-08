"""Adapter handles must close even when isolated-server startup fails."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from monorobot.hal import subprocess_entry
from monorobot.hal.base import RobotBase


@pytest.fixture
def lifecycle(monkeypatch):
    state = SimpleNamespace(
        events=[], live=False, connect_ok=True, connect_error=None,
        server_error=None, run_error=None,
    )

    class FakeAdapter(RobotBase):
        def _do_connect(self):
            # Model a driver that acquires a powered handle before failing.
            state.events.append("connect")
            state.live = True
            if state.connect_error is not None:
                raise state.connect_error
            return state.connect_ok

        def _do_disconnect(self):
            state.events.append("disconnect")
            state.live = False

        def emergency_stop(self):
            pass

        def is_connected(self):
            return state.live

        def get_joint_positions(self):
            return []

        def get_telemetry(self):
            return {}

    class FakeServer:
        cmd_endpoint = "ipc:///tmp/entry-lifecycle-cmd"
        tel_endpoint = "ipc:///tmp/entry-lifecycle-tel"

        def __init__(self, **kwargs):
            assert kwargs["adapter"].is_connected()
            state.events.append("server_construct")
            if state.server_error is not None:
                raise state.server_error

        def run(self):
            state.events.append("server_run")
            if state.run_error is not None:
                raise state.run_error

        def shutdown(self):
            pass

    module = ModuleType("_test_entry_lifecycle_adapter")
    module.FakeAdapter = FakeAdapter
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(subprocess_entry, "RpcServer", FakeServer)
    monkeypatch.setattr(subprocess_entry, "_configure_logging", lambda: None)
    monkeypatch.setattr(subprocess_entry.signal, "signal", lambda *args: None)
    monkeypatch.setattr(
        subprocess_entry, "_cleanup_ipc_files",
        lambda *endpoints: state.events.append(("cleanup_ipc", endpoints)),
    )
    state.argv = [
        "--robot", "test_entry_lifecycle",
        "--adapter-module", module.__name__, "--adapter-class", "FakeAdapter",
    ]
    return state

def test_rpc_bind_failure_disconnects_already_connected_adapter(lifecycle):
    lifecycle.server_error = OSError("Address already in use")
    with pytest.raises(OSError, match="Address already in use"):
        subprocess_entry.main(lifecycle.argv)
    assert lifecycle.events == ["connect", "server_construct", "disconnect"]
    assert not lifecycle.live

@pytest.mark.parametrize("raised, expected_code", [(None, 5), (RuntimeError("partial startup"), 4)])
def test_unsuccessful_connect_closes_partially_acquired_handle(lifecycle, raised, expected_code):
    lifecycle.connect_ok = False
    lifecycle.connect_error = raised
    assert subprocess_entry.main(lifecycle.argv) == expected_code
    assert lifecycle.events == ["connect", "disconnect"]
    assert not lifecycle.live

def test_interrupted_connect_closes_partially_acquired_handle(lifecycle):
    lifecycle.connect_error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        subprocess_entry.main(lifecycle.argv)
    assert lifecycle.events == ["connect", "disconnect"]
    assert not lifecycle.live

@pytest.mark.parametrize("run_error", [None, RuntimeError("RPC loop failed")])
def test_running_server_keeps_disconnect_and_endpoint_cleanup(lifecycle, run_error):
    lifecycle.run_error = run_error
    if run_error:
        with pytest.raises(RuntimeError, match="RPC loop failed"):
            subprocess_entry.main(lifecycle.argv)
    else:
        assert subprocess_entry.main(lifecycle.argv) == 0
    assert lifecycle.events == [
        "connect", "server_construct", "server_run", "disconnect",
        ("cleanup_ipc", ("ipc:///tmp/entry-lifecycle-cmd", "ipc:///tmp/entry-lifecycle-tel")),
    ]
    assert not lifecycle.live

def test_putting_the_old_wakeup_fd_back_can_never_skip_the_disconnect(lifecycle, monkeypatch):
    """The SIGTERM wake-up (``signal.set_wakeup_fd``) is put back on the way out. If the old fd is no longer valid (an
    adapter's own event loop set one and closed it), that raises: the adapter still disconnects and the endpoints are
    still cleaned up, and no signal is left writing to the pair's closed fd."""
    wakeups: list[int] = []

    def set_wakeup_fd(fd: int, **_kwargs) -> int:
        wakeups.append(fd)
        if len(wakeups) == 1:
            return 7                    # an adapter's event loop set one before us
        if fd == 7:
            lifecycle.events.append("put back 7 failed")
            raise ValueError("the fd 7 is not a valid file descriptor")
        return -1

    monkeypatch.setattr(subprocess_entry.signal, "set_wakeup_fd", set_wakeup_fd)
    assert subprocess_entry.main(lifecycle.argv) == 0
    assert lifecycle.events == [
        "connect", "server_construct", "server_run", "disconnect",
        ("cleanup_ipc", ("ipc:///tmp/entry-lifecycle-cmd", "ipc:///tmp/entry-lifecycle-tel")),
        "put back 7 failed",
    ]
    assert wakeups[1:] == [7, -1]       # then none at all, before the pair closes


_SIGNALLED_ADAPTER = '''
import os, signal, time
from pathlib import Path
from monorobot.hal.base import RobotBase

class SignalledWhileConnecting(RobotBase):
    """Gets a SIGTERM halfway through connect(), as a stop that comes while the arm's driver starts."""

    def _do_connect(self):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.3)
        return True

    def _do_disconnect(self):
        Path(os.environ["DISCONNECTED_MARK"]).write_text("disconnected")

    def emergency_stop(self):
        pass

    def is_connected(self):
        return True

    def get_joint_positions(self):
        return []

    def get_telemetry(self):
        return {}
'''

_SIGNALLED_DEVICE = '''
import os, signal, time
from pathlib import Path
from monorobot.devices.base import Device

class SignalledWhileConnecting(Device):
    """Gets a SIGTERM halfway through connect(), as a stop that comes while a camera's process starts."""

    def connect(self):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.3)
        return True

    def disconnect(self):
        Path(os.environ["DISCONNECTED_MARK"]).write_text("disconnected")

    def is_connected(self):
        return True
'''


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("kind", ["driver", "device"])
def test_a_stop_while_it_connects_goes_through_its_handler_and_it_disconnects(
    tmp_path, child_home, kind: str,
) -> None:
    """Its handlers are in place before its signals are unblocked: a SIGTERM while the adapter (or device) loads and
    connects is noted, serving never begins, and it disconnects on the way out, never ended by the signal's default
    action half connected."""
    import subprocess

    from tests.sandbox import sandboxed_env

    script = tmp_path / "signalled.py"
    script.write_text(_SIGNALLED_ADAPTER if kind == "driver" else _SIGNALLED_DEVICE)
    mark = tmp_path / "disconnected"
    if kind == "driver":
        argv = ["-m", "monorobot.hal.subprocess_entry", "--robot", "signalled",
                "--adapter-module", f"@file:{script}", "--adapter-class", "SignalledWhileConnecting"]
    else:
        argv = ["-m", "monorobot.hal.device_subprocess_entry", "--device-module", f"@file:{script}",
                "--device-class", "SignalledWhileConnecting", "--kwargs-json", '{"name": "cam"}']
    done = subprocess.run(
        [sys.executable, *argv], cwd=tmp_path, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
        env=sandboxed_env(child_home, DISCONNECTED_MARK=str(mark), MONOROBOT_LOG_LEVEL="INFO",
                          PYTHONPATH=str(Path(subprocess_entry.__file__).resolve().parents[2])),
    )
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    assert "signal 15 received before serving began" in done.stderr
    assert mark.read_text() == "disconnected"
