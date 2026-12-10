"""Tests for AdapterSupervisor, the kwargs codec and the transport chooser, run against tiny inline scripts."""

from __future__ import annotations

import os
import sys
import textwrap
import time
from pathlib import Path
from unittest.mock import patch

import pytest

import monorobot.hal.supervisor as supervisor_module
from monorobot.hal.base import RobotBase
from monorobot.hal.supervisor import (
    DEFAULT_READY_TIMEOUT_S,
    AdapterProcessDied,
    AdapterSupervisor,
    SubprocessReadyTimeout,
    SubprocessStartFailure,
    SupervisorError,
    choose_transport,
    deserialize_adapter_kwargs,
    serialize_adapter_kwargs,
)
from tests.waiting import until


def test_kwargs_roundtrip_primitives():
    payload = {
        "port": "/dev/ttyUSB0", "baud": 9600, "use_default": True,
        "joints": [0.0, 0.1, 0.2], "meta": {"a": 1},
    }
    encoded = serialize_adapter_kwargs(payload)
    decoded = deserialize_adapter_kwargs(encoded)
    assert decoded == payload

def test_kwargs_roundtrip_path():
    payload = {"calibration_path": Path("/tmp/foo.json")}
    decoded = deserialize_adapter_kwargs(serialize_adapter_kwargs(payload))
    assert isinstance(decoded["calibration_path"], Path)
    assert decoded["calibration_path"] == Path("/tmp/foo.json")

def test_kwargs_nested_path():
    payload = {
        "config": {"file": Path("/etc/foo.yaml"), "level": 3}
    }
    decoded = deserialize_adapter_kwargs(serialize_adapter_kwargs(payload))
    assert isinstance(decoded["config"]["file"], Path)

def test_kwargs_rejects_arbitrary_object():
    class Weird: ...
    with pytest.raises(TypeError, match="Cannot serialize"):
        serialize_adapter_kwargs({"thing": Weird()})

def test_kwargs_empty_dict_roundtrip():
    assert deserialize_adapter_kwargs(serialize_adapter_kwargs({})) == {}

def test_choose_transport_macos_uses_tcp():
    with patch("monorobot.hal.supervisor.sys.platform", "darwin"):
        ep = choose_transport("my_arm", "cmd", 5571)
        assert ep == "tcp://127.0.0.1:5571"

def test_choose_transport_macos_no_port_uses_ephemeral():
    with patch("monorobot.hal.supervisor.sys.platform", "darwin"):
        assert choose_transport("my_arm", "cmd", None) == "tcp://127.0.0.1:*"

def test_choose_transport_windows_uses_tcp():
    with patch("monorobot.hal.supervisor.sys.platform", "win32"):
        ep = choose_transport("my_arm", "cmd", 6001)
        assert ep.startswith("tcp://")

def test_choose_transport_linux_uses_ipc():
    with patch("monorobot.hal.supervisor.sys.platform", "linux"), \
         patch.dict(os.environ, {"XDG_RUNTIME_DIR": "/tmp"}, clear=False):
        ep = choose_transport("my_arm", "cmd", 5571)
        assert ep.startswith("ipc:///")
        assert "my_arm" in ep and "cmd" in ep

def test_choose_transport_linux_falls_back_to_tcp_when_path_too_long():
    """The socket path would pass the OS's ~100-char sun_path limit and fail to bind."""
    with patch("monorobot.hal.supervisor.sys.platform", "linux"), \
         patch.dict(
             os.environ,
             {"XDG_RUNTIME_DIR": "/" + "a" * 90},
             clear=False,
         ):
        ep = choose_transport("my_arm_with_long_name", "cmd", 5571)
        assert ep.startswith("tcp://")

def _script_that_prints_ready_and_sleeps(seconds: float = 30.0) -> str:
    return textwrap.dedent(f"""
        import sys, time
        sys.stdout.write('HALSERVER_READY tcp://127.0.0.1:12345 tcp://127.0.0.1:12346\\n')
        sys.stdout.flush()
        time.sleep({seconds})
    """).strip()

def _script_that_exits_immediately_with_error() -> str:
    return textwrap.dedent("""
        import sys
        print('boom: adapter could not connect', file=sys.stderr)
        sys.exit(7)
    """).strip()

def _script_that_never_signals_ready() -> str:
    return textwrap.dedent("""
        import time
        # Never print READY; just sit.
        time.sleep(60)
    """).strip()

class _InlineSupervisor(AdapterSupervisor):
    def __init__(self, script: str, **kwargs):
        super().__init__(
            robot_name="test_bot",
            adapter_module="unused",
            adapter_class="Unused",
            **kwargs,
        )
        self._script = script

    def _build_argv(self):
        return [sys.executable, "-u", "-c", self._script]

def test_start_captures_ready_signal_and_endpoints():
    sup = _InlineSupervisor(_script_that_prints_ready_and_sleeps(30.0))
    endpoints = sup.start()
    try:
        assert sup.is_alive()
        assert endpoints.cmd == "tcp://127.0.0.1:12345"
        assert endpoints.tel == "tcp://127.0.0.1:12346"
    finally:
        sup.stop()

def test_stop_terminates_subprocess():
    sup = _InlineSupervisor(_script_that_prints_ready_and_sleeps(30.0))
    sup.start()
    exit_code = sup.stop()
    # -15 (SIGTERM) or 0 depending on timing; only check that it exited.
    assert exit_code is not None
    assert not sup.is_alive()

def test_start_raises_when_subprocess_exits_before_ready():
    sup = _InlineSupervisor(_script_that_exits_immediately_with_error())
    with pytest.raises(SubprocessStartFailure) as exc:
        sup.start()
    assert "code=7" in str(exc.value)
    assert "boom: adapter could not connect" in str(exc.value)

def test_start_raises_on_ready_timeout():
    sup = _InlineSupervisor(
        _script_that_never_signals_ready(),
        ready_timeout_s=0.5,
    )
    with pytest.raises(SubprocessReadyTimeout, match="did not signal ready"):
        sup.start()
    until(lambda: not sup.is_alive(), "the never-ready child to be gone")

class _ClockAfter:
    """The supervisor's ``time`` module, with ``monotonic()`` ``seconds`` ahead from its second call on.

    ``start()`` takes its deadline from the first call, so the child looks ``seconds`` slow to print its ready line.
    """

    def __init__(self, seconds: float) -> None:
        self._seconds = seconds
        self._calls = 0

    def monotonic(self) -> float:
        self._calls += 1
        return time.monotonic() + (self._seconds if self._calls > 1 else 0.0)

    def __getattr__(self, name: str):
        return getattr(time, name)


def test_the_default_wait_covers_a_slow_first_start(monkeypatch):
    """A fresh account's first start loads every native library and can take over 10 s."""
    assert DEFAULT_READY_TIMEOUT_S == RobotBase.READY_TIMEOUT_S == 30.0
    monkeypatch.setattr(supervisor_module, "time", _ClockAfter(15.0))
    sup = _InlineSupervisor(_script_that_prints_ready_and_sleeps(30.0))
    assert sup.ready_timeout_s == 30.0
    try:
        assert sup.start().cmd == "tcp://127.0.0.1:12345"
    finally:
        sup.stop()

    # The same start under a 10 s wait fails, so the clock above is what made it slow.
    monkeypatch.setattr(supervisor_module, "time", _ClockAfter(15.0))
    old = _InlineSupervisor(_script_that_prints_ready_and_sleeps(30.0), ready_timeout_s=10.0)
    with pytest.raises(SubprocessReadyTimeout, match=r"within 10\.0s"):
        old.start()


def test_a_hang_still_fails_after_the_default_wait_in_the_same_words(monkeypatch):
    monkeypatch.setattr(supervisor_module, "time", _ClockAfter(31.0))
    sup = _InlineSupervisor(_script_that_never_signals_ready())
    with pytest.raises(SubprocessReadyTimeout) as exc:
        sup.start()
    assert str(exc.value) == (
        "Adapter subprocess for 'test_bot' did not signal ready within 30.0s. If this robot is slow to start, "
        "raise ready_timeout_s in load_adapter() or READY_TIMEOUT_S on the adapter class."
    )
    assert not sup.is_alive()


def test_a_child_that_dies_while_it_starts_fails_at_once_not_after_the_wait():
    script = textwrap.dedent("""
        import sys, time
        print('importing the adapter', file=sys.stderr, flush=True)
        time.sleep(0.3)
        print('ImportError: no module named lerobot', file=sys.stderr, flush=True)
        sys.exit(3)
    """).strip()
    sup = _InlineSupervisor(script)
    assert sup.ready_timeout_s == 30.0
    began = time.monotonic()
    with pytest.raises(SubprocessStartFailure) as exc:
        sup.start()
    assert time.monotonic() - began < 10.0, "a child that exited waited for the ready timeout"
    assert exc.value.exit_code == 3
    assert "code=3" in str(exc.value)
    assert "ImportError: no module named lerobot" in str(exc.value)


def test_check_alive_or_raise_after_death():
    sup = _InlineSupervisor(_script_that_prints_ready_and_sleeps(30.0))
    sup.start()
    # From the supervisor's point of view a stopped child looks like a crash.
    sup.stop()
    with pytest.raises(AdapterProcessDied):
        sup.check_alive_or_raise()

def test_second_start_raises():
    sup = _InlineSupervisor(_script_that_prints_ready_and_sleeps(30.0))
    sup.start()
    try:
        with pytest.raises(SupervisorError, match="already started"):
            sup.start()
    finally:
        sup.stop()

def test_context_manager_starts_and_stops():
    sup = _InlineSupervisor(_script_that_prints_ready_and_sleeps(30.0))
    with sup:
        assert sup.is_alive()
    assert not sup.is_alive()

def test_stderr_tail_captures_last_lines():
    script = textwrap.dedent("""
        import sys, time
        for i in range(5):
            print(f'setup line {i}', file=sys.stderr, flush=True)
        sys.stdout.write('HALSERVER_READY tcp://127.0.0.1:1 tcp://127.0.0.1:2\\n')
        sys.stdout.flush()
        time.sleep(30)
    """).strip()
    sup = _InlineSupervisor(script)
    sup.start()
    try:
        # The reader thread catches up when it can.
        until(lambda: any("setup line" in line for line in sup.stderr_tail(10)), "the child's stderr lines")
    finally:
        sup.stop()

def test_the_child_watches_its_stdin_and_the_heartbeat_when_asked():
    plain = AdapterSupervisor(robot_name="r", adapter_module="m", adapter_class="C")._build_argv()
    assert "--watch-stdin" in plain
    assert "--heartbeat-timeout-s" not in plain
    timed = AdapterSupervisor(
        robot_name="r", adapter_module="m", adapter_class="C", heartbeat_timeout_s=2.5,
    )._build_argv()
    assert timed[timed.index("--heartbeat-timeout-s") + 1] == "2.5"

def test_stop_closes_the_watchdog_pipe_only_after_the_child_has_exited():
    sup = _InlineSupervisor(textwrap.dedent("""
        import os, signal, sys, time
        # Exit 9 if stdin closes first, 0 on SIGTERM.
        signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
        print('HALSERVER_READY tcp://127.0.0.1:1 tcp://127.0.0.1:2', flush=True)
        sys.stdin.read()
        os._exit(9)
    """).strip())
    sup.start()
    assert sup.stop() == 0
    assert sup.proc.stdin.closed


def test_stop_sees_the_child_end_as_it_ends_not_at_a_later_look():
    """``Popen.wait(timeout=...)`` polls with a sleep that grows to 50 ms, so ``stop()`` must wake on the exit itself.

    Each child ends 0.2 s after its SIGTERM, when those polls are 50 ms apart.
    """
    late = []
    for _ in range(3):
        sup = _InlineSupervisor(textwrap.dedent("""
            import os, signal, sys, time
            def term(*_):
                time.sleep(0.2)
                sys.stderr.write(f"EXITING {time.time()!r}\\n")
                sys.stderr.flush()
                os._exit(0)
            signal.signal(signal.SIGTERM, term)
            print('HALSERVER_READY tcp://127.0.0.1:1 tcp://127.0.0.1:2', flush=True)
            while True:
                time.sleep(1)
        """).strip())
        sup.start()
        assert sup.stop() == 0
        seen = time.time()
        exiting = float(next(line for line in sup.stderr_tail() if line.startswith("EXITING ")).split()[1])
        late.append((seen - exiting) * 1000)
    assert max(late) < 15, f"stop() saw each child's end this many ms after it ended: {late}"


def test_stop_still_waits_and_escalates_when_no_thread_can_start(monkeypatch):
    import threading

    real_start = threading.Thread.start

    def start(self):
        if self.name.startswith("exit-wait-"):
            raise RuntimeError("can't start new thread")
        return real_start(self)

    sup = _InlineSupervisor(_script_that_prints_ready_and_sleeps(30.0))
    sup.start()
    monkeypatch.setattr(threading.Thread, "start", start)
    assert sup.stop() is not None
    assert not sup.is_alive()
    assert sup.proc.stdin.closed
