"""Another program that opened an arm's port before us, with no lock.

``flock`` is advisory and ``TIOCEXCL`` refuses only later opens, so a program that opened the port first is looked
for in ``/proc/<pid>/fd`` on Linux and through libproc on macOS. On macOS a port's ``cu.`` and ``tty.`` nodes reach
one device, so a holder of either is found.
"""

from __future__ import annotations

import fcntl
import logging
import os
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot.detect import holders as holders_module
from monorobot.detect.holders import Holder, holders_text, port_holders
from monorobot.detect.ports import port_busy
from monorobot.detect.serial_open import PortBusy, _open_port
from monorobot.hal.adapters.hf_so101 import follower as follower_module
from monorobot.hal.adapters.hf_so101.follower import SO101PortBusy, _lock_port

from .usb_fakes import (
    HOLDER_PROGRAM,
    FakeProc,
    another_program_holding,
    arm_device,
    hold,
    holders_found_here,
    past_the_interlock,
)

pytestmark = pytest.mark.unit

on_macos = pytest.mark.skipif(sys.platform != "darwin", reason="macOS's libproc and its cu. and tty. nodes")


@pytest.fixture
def device(tmp_path: Path) -> str:
    path = tmp_path / "dev" / "ttyACM0"
    path.parent.mkdir()
    path.touch()
    return str(path)


def test_a_process_that_has_the_port_open_is_named_by_its_program(tmp_path: Path, device: str) -> None:
    proc = FakeProc(tmp_path / "proc")
    proc.process(4242, ["/usr/bin/python3", "/home/u/.venv/bin/lerobot-teleoperate", "--robot.port=/dev/ttyACM0"],
                 comm="lerobot-teleope", opened=["/dev/null", device])
    proc.process(4243, ["/usr/bin/screen", device, "1000000"], comm="screen", opened=[device])
    proc.process(4244, ["python3.12", "-m", "lerobot.scripts.teleoperate"], comm="python3.12", opened=[device])
    proc.process(4245, [], comm="cat", opened=[device])                  # no command line: the kernel's name
    proc.process(4246, ["/usr/bin/vim"], comm="vim", opened=[str(tmp_path / "dev")])
    proc.process(4247, ["/Library/Frameworks/Python.framework/Versions/3.12/Resources/Python.app/Contents/MacOS/Python",
                        "/Users/u/.venv/bin/lerobot-calibrate"], comm="Python", opened=[device])   # macOS's framework
    assert port_holders(device, proc=str(proc)) == [
        Holder(4242, "lerobot-teleoperate"), Holder(4243, "screen"),
        Holder(4244, "lerobot.scripts.teleoperate"), Holder(4245, "cat"), Holder(4247, "lerobot-calibrate"),
    ]
    assert str(Holder(4242, "lerobot-teleoperate")) == "lerobot-teleoperate (pid 4242)"
    assert holders_text([Holder(1, "a"), Holder(2, "b")]) == "a (pid 1), b (pid 2)"


def test_this_process_and_what_cant_be_read_are_left_out(tmp_path: Path, device: str) -> None:
    proc = FakeProc(tmp_path / "proc")
    proc.process(os.getpid(), ["python3", "-m", "pytest"], opened=[device])
    (proc.folder / "self").mkdir()
    (proc.folder / "4250").mkdir()                                                    # ended: no fd folder
    proc.process(4251, ["/usr/bin/python3"], comm="python3", opened=[device])        # an interpreter alone
    assert port_holders(device, proc=str(proc)) == [Holder(4251, "python3")]


def test_a_port_named_by_its_link_matches_what_the_kernel_shows(tmp_path: Path, device: str) -> None:
    """``/dev/serial/by-id/…`` is a link: the process's fd names the ``ttyACM`` it leads to."""
    link = tmp_path / "serial" / "by-id" / "usb-1a86_USB_Single_Serial_5B3D050214-if00"
    link.parent.mkdir(parents=True)
    link.symlink_to(device)
    proc = FakeProc(tmp_path / "proc")
    proc.process(4260, ["minicom", "-D", str(link)], comm="minicom", opened=[str(link)])
    assert port_holders(str(link), proc=str(proc)) == [Holder(4260, "minicom")]
    assert port_holders(device, proc=str(proc)) == [Holder(4260, "minicom")]


def test_a_missing_port_or_a_missing_proc_has_no_holders(tmp_path: Path, device: str) -> None:
    proc = FakeProc(tmp_path / "proc")
    proc.process(4270, ["cat"], opened=[device])
    assert port_holders(str(tmp_path / "dev" / "ttyACM9"), proc=str(proc)) == []
    assert port_holders(device, proc=str(tmp_path / "no-proc")) == []


def test_linux_reads_proc_macos_asks_libproc_and_elsewhere_nothing_is_read(
    monkeypatch: pytest.MonkeyPatch, device: str,
) -> None:
    asked: list[str] = []
    monkeypatch.setattr(holders_module, "_from_libproc", lambda port: asked.append(port) or [Holder(7, "screen")])
    monkeypatch.setattr(holders_module.sys, "platform", "darwin")
    assert holders_module._proc_root() is None
    assert port_holders(device) == [Holder(7, "screen")]
    assert asked == [device]
    monkeypatch.setattr(holders_module.sys, "platform", "win32")
    assert port_holders(device) == []
    monkeypatch.setattr(holders_module.sys, "platform", "linux")
    assert holders_module._proc_root() == "/proc"
    assert asked == [device]


def test_a_macos_lookup_that_hangs_falls_back_to_the_ports_lock_check_and_says_so_once(
    monkeypatch: pytest.MonkeyPatch, device: str, caplog: pytest.LogCaptureFixture,
) -> None:
    """libproc stats every file a process has open, and one on a network share whose server is gone can hang in the
    kernel. Past ``LOOKUP_DEADLINE_S`` the port's own lock check decides."""
    from monorobot.detect import libproc

    release = threading.Event()
    asked: list[int] = []

    def open_paths(pid: int) -> list[str]:
        asked.append(pid)
        release.wait(20)
        return [os.path.realpath(device)]

    monkeypatch.setattr(holders_module.sys, "platform", "darwin")
    monkeypatch.setattr(libproc, "pids", lambda: [4242])
    monkeypatch.setattr(libproc, "open_paths", open_paths)
    monkeypatch.setattr(libproc, "command_line", lambda pid: ["/usr/bin/screen", device])
    monkeypatch.setattr(libproc, "name", lambda pid: "screen")
    past_the_interlock(monkeypatch)

    def timed(call):
        got: list[object] = []
        started = time.monotonic()
        caller = threading.Thread(target=lambda: got.append(call()), daemon=True)
        caller.start()
        caller.join(3.0)
        return got, time.monotonic() - started

    try:
        with caplog.at_level(logging.WARNING, logger="monorobot.detect.holders"):
            got, took = timed(lambda: port_holders(device))
            assert got == [[]] and took < holders_module.LOOKUP_DEADLINE_S + 0.4, (got, took)
            got, took = timed(lambda: port_holders(device))
            assert got == [[]] and took < 0.1, (got, took)
            assert asked == [4242]
            assert timed(lambda: port_busy(device))[0] == [False]
            with hold(device):
                assert timed(lambda: port_busy(device))[0] == [True]
        said = [r.getMessage() for r in caplog.records if r.name == "monorobot.detect.holders"]
        assert len(said) == 1, said
        assert "pid 4242" in said[0] and "lock" in said[0]
    finally:
        release.set()
    deadline = time.monotonic() + 5
    while holders_module._stuck_lookup() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert port_holders(device) == [Holder(4242, "screen")]


def test_on_macos_a_ports_cu_and_tty_nodes_are_one_device(tmp_path: Path) -> None:
    """macOS makes two nodes for each serial port: ``cu.`` (serve's) and ``tty.`` (lerobot's examples)."""
    folder = Path(os.path.realpath(tmp_path)) / "dev"
    folder.mkdir()
    for name in ("cu.usbmodem5A7A0185681", "tty.usbmodem5A7A0185681", "cu.usbmodem1101", "ttys003"):
        (folder / name).touch()
    cu, tty = str(folder / "cu.usbmodem5A7A0185681"), str(folder / "tty.usbmodem5A7A0185681")
    assert holders_module._one_device(cu) == {cu, tty}
    assert holders_module._one_device(tty) == {cu, tty}
    assert holders_module._one_device(str(folder / "cu.usbmodem1101")) == {str(folder / "cu.usbmodem1101")}
    assert holders_module._one_device(str(folder / "ttys003")) == {str(folder / "ttys003")}


@pytest.fixture(params=["file", "pty"])
def arm(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[str]:
    with arm_device(request.param, tmp_path / "dev") as path:
        yield path


class _Bus:
    """The adapter's bus with the port open in this process, as lerobot 0.7 leaves it: rustypot keeps the file
    descriptor out of the driver's reach."""

    def __init__(self, path: str) -> None:
        self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)

    def close(self) -> None:
        os.close(self.fd)


@holders_found_here
def test_another_program_that_opened_the_port_first_is_found_and_named(
    arm: str, tmp_path: Path, child_home: Path,
) -> None:
    assert port_holders(arm) == []
    with another_program_holding(arm, tmp_path / "holder", child_home) as child:
        assert port_holders(arm) == [Holder(child.pid, HOLDER_PROGRAM)]
    assert port_holders(arm) == []


@holders_found_here
def test_serve_reads_a_port_another_program_opened_without_a_lock_as_busy(
    arm: str, tmp_path: Path, child_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    past_the_interlock(monkeypatch)
    assert port_busy(arm) is False
    with another_program_holding(arm, tmp_path / "holder", child_home):
        assert port_busy(arm) is True
    assert port_busy(arm) is False


@holders_found_here
def test_the_probes_open_refuses_a_port_another_program_holds_and_names_it(
    arm: str, tmp_path: Path, child_home: Path,
) -> None:
    with another_program_holding(arm, tmp_path / "holder", child_home) as child:
        with pytest.raises(PortBusy) as refused:
            _open_port(arm, 1_000_000, 0.02)
    assert refused.value.holders == (Holder(child.pid, HOLDER_PROGRAM),)
    assert str(refused.value) == f"Another program is using {arm}: {HOLDER_PROGRAM} (pid {child.pid})."


@holders_found_here
def test_the_drivers_lock_refuses_a_port_another_program_opened_first(
    arm: str, tmp_path: Path, child_home: Path,
) -> None:
    """``TIOCEXCL`` (lerobot 0.7 sets it at its open) refuses only later opens: a program that opened the port first
    is found among its holders. The driver sets no exclusive mode of its own, so none is left behind."""
    with another_program_holding(arm, tmp_path / "holder", child_home) as child:
        bus = _Bus(arm)
        try:
            with pytest.raises(SO101PortBusy) as refused:
                _lock_port(bus, arm, "SO-101", warn=lambda _: None)
        finally:
            bus.close()
        os.close(os.open(arm, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK))     # no exclusive mode left behind
    assert str(refused.value) == (
        f"Another program is using {arm}: {HOLDER_PROGRAM} (pid {child.pid}). Quit it, then try again.")
    bus = _Bus(arm)
    try:
        _lock_port(bus, arm, "SO-101", warn=lambda _: None)
    finally:
        bus.close()


def test_the_drivers_check_takes_no_lock_and_sets_no_exclusive_mode_of_its_own(
    device: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """lerobot 0.7's bus locks the port at its open; the driver only looks for other holders."""
    asked: list[object] = []
    monkeypatch.setattr(fcntl, "ioctl", lambda fd, request, *args: asked.append(request))
    monkeypatch.setattr(fcntl, "flock", lambda fd, how: asked.append(how))
    monkeypatch.setattr(follower_module, "port_holders", lambda port: [Holder(4242, HOLDER_PROGRAM)])
    bus = _Bus(device)
    try:
        with pytest.raises(SO101PortBusy, match=f"{HOLDER_PROGRAM} \\(pid 4242\\)"):
            _lock_port(bus, device, "SO-101", warn=lambda _: None)
        monkeypatch.setattr(follower_module, "port_holders", lambda port: [])
        _lock_port(bus, device, "SO-101", warn=lambda _: None)
    finally:
        bus.close()
    assert asked == []


@on_macos
@pytest.mark.parametrize(("held", "asked"), [("tty.", "cu."), ("cu.", "tty.")])
def test_on_macos_a_program_on_the_ports_twin_node_is_found_too(
    held: str, asked: str, tmp_path: Path, child_home: Path,
) -> None:
    """lerobot opened ``/dev/tty.usbmodem…`` (its docs' name) and serve checks ``/dev/cu.usbmodem…``: the same arm."""
    folder = tmp_path / "dev"
    folder.mkdir()
    for prefix in ("cu.", "tty."):
        (folder / f"{prefix}usbmodem5A7A0185681").touch()
    port = str(folder / f"{asked}usbmodem5A7A0185681")
    with another_program_holding(str(folder / f"{held}usbmodem5A7A0185681"), tmp_path / "holder", child_home) as child:
        assert port_holders(port) == [Holder(child.pid, HOLDER_PROGRAM)]
    assert port_holders(port) == []


@on_macos
def test_on_macos_another_accounts_processes_are_left_out() -> None:
    """launchd (pid 1) is root's: libproc tells this account nothing about its files, and the lookup goes on."""
    from monorobot.detect import libproc

    if os.geteuid() == 0:
        pytest.skip("run as root: every process can be read")
    assert 1 in libproc.pids()
    assert libproc.open_paths(1) is None
    assert os.getpid() in libproc.pids()
    assert libproc.open_paths(os.getpid()) is not None


@on_macos
def test_on_macos_a_holder_is_named_from_its_command_line(arm: str, tmp_path: Path, child_home: Path) -> None:
    """``sysctl(KERN_PROCARGS2)`` gives the command line, as /proc's ``cmdline`` does: the script python runs."""
    from monorobot.detect import libproc

    with another_program_holding(arm, tmp_path / "holder", child_home) as child:
        argv = libproc.command_line(child.pid)
        assert argv[1:] == [str(tmp_path / "holder" / HOLDER_PROGRAM), arm]
        assert os.path.realpath(arm) in (libproc.open_paths(child.pid) or [])
        assert libproc.name(child.pid).lower().startswith("python")
