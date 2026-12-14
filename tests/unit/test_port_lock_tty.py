"""Port ownership on a real tty, on a pseudo-terminal of the test's own. lerobot 0.7's bus (rustypot, on the Rust
serialport crate) opens the port with ``TIOCEXCL`` and an exclusive ``flock``; the stand-in here does the same.

A real port's ``TIOCEXCL`` ends at its last close, when the kernel frees its tty. A pseudo-terminal's slave has no
last close while its master is open, so on Linux its ``TIOCEXCL`` outlives the driver's close; a test that checks
the port is free again calls ``usb_fakes.last_close`` first.
"""

from __future__ import annotations

import errno
import fcntl
import os
import sys
import termios
import types
from collections.abc import Iterator

import pytest

from monorobot.detect import so101
from monorobot.detect.ports import port_busy
from monorobot.detect.serial_open import PortBusy, _open_port, busy_message, open_quiet
from monorobot.hal.adapters.hf_so101.follower import _lock_port, _port_was_busy

from .usb_fakes import PTY_SKIP, last_close, past_the_interlock, pseudo_terminal, pty_required, pty_skip_note

pytestmark = pytest.mark.unit


class _Held:
    """The adapter's bus with the tty open as lerobot 0.7 opens it (serialport's ``TTYPort::open``): ``TIOCEXCL``,
    then an exclusive ``flock``. Its file descriptor is out of the driver's reach, as rustypot's is."""

    def __init__(self, tty: str) -> None:
        self.fd = os.open(tty, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(self.fd, termios.TIOCEXCL)
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self.fd)
            raise
        self.bus = types.SimpleNamespace()

    def close(self) -> None:
        os.close(self.fd)


@pytest.fixture
def tty() -> Iterator[str]:
    with pseudo_terminal() as path:
        yield path


@pytest.fixture
def held(tty: str) -> Iterator[_Held]:
    holder = _Held(tty)
    warnings: list[str] = []
    try:
        _lock_port(holder.bus, tty, "SO-101", warn=warnings.append)
        assert warnings == []
        yield holder
    finally:
        holder.close()


@pytest.mark.skipif(not sys.platform.startswith("linux") or (os.geteuid() == 0 and not pty_required()),
                    reason="Linux's tty layer refuses a second open under TIOCEXCL (macOS's pseudo-terminals "
                           "don't, and root passes it); the flock below holds everywhere")
def test_a_second_open_of_the_held_tty_fails_with_ebusy(tty: str, held: _Held) -> None:
    with pytest.raises(OSError) as refused:
        os.open(tty, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    assert refused.value.errno == errno.EBUSY


def test_serve_reads_the_held_tty_as_busy(tty: str, monkeypatch: pytest.MonkeyPatch) -> None:
    past_the_interlock(monkeypatch)
    assert port_busy(tty) is False
    holder = _Held(tty)
    try:
        _lock_port(holder.bus, tty, "SO-101", warn=lambda _: None)
        assert port_busy(tty) is True
    finally:
        holder.close()
    last_close(tty)
    assert port_busy(tty) is False


def test_the_probes_open_answers_port_busy(tty: str, held: _Held) -> None:
    with pytest.raises(PortBusy) as refused:
        _open_port(tty, so101.BAUDRATE, so101.TIMEOUT_S)
    assert str(refused.value) == busy_message(tty)
    with pytest.raises(PortBusy):
        so101.probe(tty, open_serial=lambda port, baud, timeout: _open_port(port, baud, timeout))


def test_open_quiet_itself_answers_port_busy(tty: str, held: _Held, switch_env) -> None:
    """With the interlock off for this test only: it touches nothing but the test's own tty."""
    with pytest.raises(PortBusy, match="sim only"):
        open_quiet(tty)
    switch_env(MONOROBOT_SIM_ONLY=None)
    with pytest.raises(PortBusy) as refused:
        open_quiet(tty)
    assert str(refused.value) == busy_message(tty)


def test_a_second_driver_meets_the_first_ones_lock_at_its_open_and_reads_it_as_busy(tty: str, held: _Held) -> None:
    """The second open fails as lerobot 0.7's would (EBUSY from TIOCEXCL on Linux, the flock elsewhere); lerobot
    hands on rustypot's message alone, in an OSError with no errno, which the driver still reads as busy."""
    with pytest.raises(OSError) as refused:
        _Held(tty)
    assert refused.value.errno in (errno.EBUSY, errno.EAGAIN, errno.EWOULDBLOCK)
    texts = {errno.EBUSY: "Device or resource busy"}
    wrapped = ConnectionError(f"Could not connect on port '{tty}'.")
    wrapped.__cause__ = OSError(texts.get(refused.value.errno, "Unable to acquire exclusive lock on serial port"))
    assert _port_was_busy(wrapped)


def _no_pty() -> tuple[int, int]:
    raise FileNotFoundError(errno.ENOENT, "No such file or directory")


def test_without_a_pseudo_terminal_these_tests_skip_and_under_ras_require_pty_they_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "openpty", _no_pty)
    monkeypatch.delenv("RAS_REQUIRE_PTY", raising=False)
    with pytest.raises(pytest.skip.Exception, match=f"^{PTY_SKIP}: "):
        with pseudo_terminal():
            pass
    monkeypatch.setenv("RAS_REQUIRE_PTY", "1")
    with pytest.raises(pytest.fail.Exception, match=f"^{PTY_SKIP}, and RAS_REQUIRE_PTY=1 is set: "):
        with pseudo_terminal():
            pass


def test_the_run_ends_with_a_line_that_counts_the_skipped_pseudo_terminal_tests() -> None:
    def skipped(reason: str) -> types.SimpleNamespace:
        return types.SimpleNamespace(longrepr=("tests/unit/usb_fakes.py", 160, f"Skipped: {reason}"))

    reports = [skipped(f"{PTY_SKIP}: [Errno 2] No such file or directory"), skipped("needs a camera"),
               skipped(f"{PTY_SKIP}: [Errno 2] No such file or directory"), types.SimpleNamespace(longrepr=None)]
    note = pty_skip_note(reports)
    assert note is not None and note.startswith("2 tests skipped: no pseudo-terminal can be made here.")
    assert "RAS_REQUIRE_PTY=1" in note
    assert pty_skip_note([skipped("needs a camera")]) is None and pty_skip_note([]) is None
