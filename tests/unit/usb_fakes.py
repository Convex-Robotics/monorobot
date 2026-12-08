"""Fake USB serial ports for the USB watcher and the robot routes. No hardware.

A fake port's device is an empty file in the test's folder or the test's own ``pseudo_terminal()``, so the busy
check runs for real. ``past_the_interlock`` turns sim only off for the logic modules alone, so a real port can be
neither listed nor opened even if a test forgot a fake.
"""

from __future__ import annotations

import fcntl
import os
import stat
import subprocess
import sys
import termios
import threading
import types
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from monorobot import switches
from monorobot.detect import so101
from monorobot.detect.serial_open import PortBusy, port_error
from monorobot.detect.so101 import ProbeResult

from .feetech_fakes import FakeFeetechPort, FakeServo

# Linux shapes: an arm on the kernel's cdc_acm driver is ttyACM<n>, its place on the bus is the
# sysfs interface name, and udev links it under serial/by-id by its USB ids and serial number.
LINUX_LOCATION = "1-1.2:1.0"

CH343 = (0x1A86, 0x55D3)     # the SO-101 board's chip: probed on its own
CH340 = (0x1A86, 0x7523)     # a generic chip: only when the user asks
FTDI = (0x0403, 0x6015)      # the AL5D's SSC-32U
CP2102 = (0x10C4, 0xEA60)    # the RPLIDAR A1's USB adapter: no robot type uses it

# Modules whose view of the switches ``past_the_interlock`` changes. Nothing that opens a port is here.
LOGIC_MODULES = (
    "monorobot.detect.ports",
    "monorobot.detect.watcher",
    "monorobot.serve.robots",
    "monorobot.serve.server",
)


def past_the_interlock(monkeypatch: pytest.MonkeyPatch, *modules: str) -> None:
    """The robot logic in ``LOGIC_MODULES`` (and ``modules``) sees sim only off and the USB watcher on.

    The environment keeps ``MONOROBOT_SIM_ONLY=1``; ``switches.sim_only()`` itself stays true.
    """
    assert switches.sim_only(), "the interlock must be on before a test steps past it"
    view = types.SimpleNamespace(
        sim_only=lambda: False,
        usb_watch_enabled=lambda: True,
        fake_cameras=switches.fake_cameras,
    )
    for name in (*LOGIC_MODULES, *modules):
        monkeypatch.setattr(f"{name}.switches", view)


@dataclass
class FakePortInfo:
    """What pyserial's ``comports()`` gives for one port."""

    device: str
    vid: int | None = CH343[0]
    pid: int | None = CH343[1]
    serial_number: str | None = None
    location: str | None = None
    description: str = "USB Single Serial"
    manufacturer: str | None = None
    product: str | None = "USB Single Serial"


class FakeComports:
    """``comports()`` with a list a test changes between looks. Counts its calls."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.ports: list[FakePortInfo] = []
        self.calls = 0

    def __call__(self) -> list[FakePortInfo]:
        self.calls += 1
        return list(self.ports)

    def device(self, name: str) -> str:
        """A device path for ``name`` (``cu.usbmodem5B3D0502141``): an empty file in the test's folder."""
        path = self.folder / name
        path.touch()
        return str(path)

    def plug(
        self, name: str, *, serial: str | None = None, location: str | None = "20-1.2",
        ids: tuple[int, int] | None = CH343, device: str | None = None, **extra: Any,
    ) -> FakePortInfo:
        """List a port named ``name``: an empty file in the folder, or ``device`` (a ``pseudo_terminal()``)."""
        info = FakePortInfo(
            device=device if device is not None else self.device(name),
            vid=ids[0] if ids else None, pid=ids[1] if ids else None,
            serial_number=serial, location=location, **extra,
        )
        self.ports.append(info)
        return info

    def unplug(self, name: str) -> None:
        self.ports = [p for p in self.ports if os.path.basename(p.device) != name]

    def plug_linux(
        self, n: int = 0, *, serial: str | None = "5B3D050214", location: str | None = LINUX_LOCATION,
        ids: tuple[int, int] | None = CH343, device: str | None = None,
    ) -> FakePortInfo:
        """An arm as Linux lists it: ``ttyACM<n>``, its sysfs place (``1-1.2:1.0``), and a ``serial/by-id`` link.

        All in the test's folder: ``<folder>/ttyACM0`` and ``<folder>/serial/by-id/usb-1a86_USB_Single_Serial_
        <serial>-if00``, a relative link to it, moved to the new device on each plug, as udev does. pyserial
        lists the ``ttyACM`` device, never the link.
        """
        info = self.plug(f"ttyACM{n}", serial=serial, location=location, ids=ids, device=device,
                         description="USB Single Serial", product="USB Single Serial")
        if serial and ids:
            link = self.by_id(serial, ids)
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink():
                link.unlink()
            link.symlink_to(os.path.relpath(info.device, link.parent))
        return info

    def by_id(self, serial: str, ids: tuple[int, int] = CH343) -> Path:
        """The ``serial/by-id`` link udev makes for a board (in the test's folder)."""
        return self.folder / "serial" / "by-id" / f"usb-{ids[0]:04x}_USB_Single_Serial_{serial}-if00"


# Why a pseudo-terminal test skips; ``pty_skip_note`` counts these at the end of the run.
PTY_SKIP = "no pseudo-terminal can be made here"
# Set to 1 where these tests must run (the Linux CI job): a pseudo-terminal that can't be made fails the test.
REQUIRE_PTY_ENV = "RAS_REQUIRE_PTY"


def pty_required() -> bool:
    return os.environ.get(REQUIRE_PTY_ENV) == "1"


# The slave end ``openpty`` gave each open ``pseudo_terminal()``, by the slave's path: what ``last_close`` acts through.
_PTY_SLAVES: dict[str, int] = {}


@contextmanager
def pseudo_terminal() -> Iterator[str]:
    """A pseudo-terminal of the test's own: its slave's path, a real tty owned by this user with nothing behind it.

    Both ends stay open until the block ends, since the slave's path exists only while the master is open. The
    slave end is this process's, so ``detect.holders`` leaves it out. Skips the test where no pseudo-terminal can
    be made, and fails it there under ``RAS_REQUIRE_PTY=1``.
    """
    try:
        master, slave = os.openpty()
    except OSError as exc:
        # A sandboxed systemd job's private /dev (PrivateDevices with PrivateUsers) has a /dev/ptmx that
        # can't be opened: no pseudo-terminal there. The file variants of these tests run instead.
        if pty_required():
            pytest.fail(f"{PTY_SKIP}, and {REQUIRE_PTY_ENV}=1 is set: {exc}")
        pytest.skip(f"{PTY_SKIP}: {exc}")
    path = os.ttyname(slave)
    _PTY_SLAVES[path] = slave
    try:
        yield path
    finally:
        del _PTY_SLAVES[path]
        try:
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass
        os.close(slave)
        os.close(master)


def last_close(tty: str) -> None:
    """What the kernel does at a real port's last close, on a ``pseudo_terminal()``: its exclusive mode ends.

    ``TIOCEXCL`` marks the tty, not an open file, and a USB serial port's tty is freed at its last close. Linux
    counts a pseudo-terminal's master as one of the slave's opens, so the mark stays and the next open fails with
    ``EBUSY`` (macOS's pseudo-terminals don't refuse it). This clears the mark only, with ``TIOCNXCL``.
    """
    fcntl.ioctl(_PTY_SLAVES[tty], termios.TIOCNXCL)


@contextmanager
def arm_device(kind: str, folder: Path, name: str = "ttyACM0") -> Iterator[str]:
    """An arm's device for the access tests: ``pty`` (the test's own pseudo-terminal) or ``file`` (in ``folder``).

    Both refuse this user once ``deny``-ed; the file runs everywhere, the pseudo-terminal wherever one
    can be made (not in a sandboxed systemd job with PrivateDevices and PrivateUsers).
    """
    if kind == "pty":
        with pseudo_terminal() as path:
            yield path
        return
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.touch()
    try:
        yield str(path)
    finally:
        allow(str(path))


def deny(device: str) -> None:
    """This user may no longer open ``device`` (mode 000), as a ``root:dialout`` tty refuses one outside the group."""
    os.chmod(device, 0)


def allow(device: str) -> None:
    """This user may open ``device`` again (mode 600)."""
    os.chmod(device, stat.S_IRUSR | stat.S_IWUSR)


def can_be_denied() -> bool:
    """Whether a mode-000 file refuses this process (not for root, which ``access(2)`` lets through)."""
    return os.geteuid() != 0


@contextmanager
def hold(device: str) -> Iterator[None]:
    """Another program holding ``device``: an exclusive ``flock`` on it, as a running app takes."""
    fd = os.open(device, os.O_RDWR | os.O_NOCTTY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


@dataclass
class _LockedPort(FakeFeetechPort):
    """A fake port that holds its device file's lock until it is closed."""

    fd: int | None = None

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        super().close()


@dataclass
class FakeProber:
    """The watcher's probe: the real ``so101.probe`` against fake servos, per device.

    ``boards[device]`` are the servos behind that port (an empty dict: nothing answers).
    ``open_serial`` is also serve's ``ServeDeps.open_serial``, so every probe, the watcher's or a
    route's, passes through it: ``calls`` counts the attempts per device, ``ports`` the ports
    opened, and ``gate`` (cleared) holds every probe until it is set.
    """

    boards: dict[str, dict[int, FakeServo]] = field(default_factory=dict)
    errors: dict[str, BaseException] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)
    gate: threading.Event = field(default_factory=threading.Event)
    probing: threading.Event = field(default_factory=threading.Event)
    ports: list[FakeFeetechPort] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.gate.set()

    def __call__(self, device: str) -> ProbeResult:
        return self.probe(device)

    def probe(self, device: str, type: str | None = None) -> ProbeResult:   # noqa: A002 — the probe's own name
        return so101.probe(device, type=type, open_serial=self.open_serial)

    def open_serial(self, device: str, baud: int, timeout: float) -> FakeFeetechPort:
        """Stands in for ``serial_open.open_quiet`` (``ServeDeps.open_serial``), exclusive like it.

        The device file is locked while the fake port is open, so a port another program holds
        (``hold``) is ``PortBusy``, and a busy check meanwhile sees it held. A device this user may
        not open (``deny``) fails as the real open does: ``port_error`` makes it ``PortDenied``.
        """
        self.calls[device] = self.calls.get(device, 0) + 1
        self.probing.set()
        assert self.gate.wait(10), "a probe waited too long"
        if device in self.errors:
            raise self.errors[device]
        try:
            fd = os.open(device, os.O_RDWR | os.O_NOCTTY)
        except OSError as exc:
            raise port_error(device, exc) from exc
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise busy_error(device) from None
        port = _LockedPort(dict(self.boards.get(device, {})))
        port.fd = fd
        self.ports.append(port)
        return port

    def total(self) -> int:
        return sum(self.calls.values())


def busy_error(device: str) -> PortBusy:
    return PortBusy(device, f"Another program is using {device}.")


class FakeProc:
    """A stand-in for Linux's ``/proc`` in the test's folder: ``<pid>/fd/<n>`` links, ``cmdline`` and ``comm``.

    Each link names the real path of what the process opened, as the kernel's do. Pass ``str(fake)``
    as ``port_holders``' ``proc``, or ``use(monkeypatch)`` to make every caller read it.
    """

    def __init__(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder

    def __str__(self) -> str:
        return str(self.folder)

    def process(self, pid: int, argv: list[str], *, comm: str = "", opened: Iterable[str] = ()) -> Path:
        place = self.folder / str(pid)
        (place / "fd").mkdir(parents=True)
        (place / "cmdline").write_bytes(b"".join(arg.encode() + b"\0" for arg in argv))
        (place / "comm").write_text(f"{comm}\n")
        for n, path in enumerate(opened, start=3):
            os.symlink(os.path.realpath(path), place / "fd" / str(n))
        return place

    def use(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("monorobot.detect.holders._proc_root", lambda: str(self.folder))


# Another program that holds a port as plain lerobot, a serial terminal or ``cat`` do: opened, with no flock and
# no TIOCEXCL. A console script shows in /proc (and in macOS's KERN_PROCARGS2) as ``python <script> <args>``.
HOLDER_PROGRAM = "fake-lerobot-teleoperate"
# Where ``detect.holders`` finds a port's holders in a real system: Linux's /proc and macOS's libproc.
holders_found_here = pytest.mark.skipif(
    not (sys.platform.startswith("linux") or sys.platform == "darwin"),
    reason="only Linux's /proc and macOS's libproc name a port's holders",
)
_HOLDER_SCRIPT = """\
import os
import sys

fd = os.open(sys.argv[1], os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
print("ready", flush=True)
sys.stdin.read()
os.close(fd)
"""


@contextmanager
def another_program_holding(device: str, folder: Path, home: Path) -> Iterator[subprocess.Popen[str]]:
    """A real process of this account that has ``device`` open until the block ends: ``HOLDER_PROGRAM``."""
    from tests.sandbox import sandboxed_env

    folder.mkdir(parents=True, exist_ok=True)
    script = folder / HOLDER_PROGRAM
    script.write_text(_HOLDER_SCRIPT)
    child = subprocess.Popen(
        [sys.executable, str(script), device], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        env=sandboxed_env(home), cwd=folder,
    )
    try:
        assert child.stdout is not None and child.stdout.readline().strip() == "ready"
        yield child
    finally:
        if child.stdin is not None:
            child.stdin.close()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        if child.stdout is not None:
            child.stdout.close()


def pty_skip_note(skipped: Iterable[Any]) -> str | None:
    """The line the run ends with when pseudo-terminal tests skipped (``skipped``: pytest's skip reports), else None.

    Those tests hold the proof that a second open of a held tty fails with ``EBUSY``, so a run that skipped them
    says so where it can't be missed, not only in ``-rs``.
    """
    count = 0
    for report in skipped:
        longrepr = getattr(report, "longrepr", None)
        reason = longrepr[2] if isinstance(longrepr, tuple) and len(longrepr) == 3 else ""
        if PTY_SKIP in str(reason):
            count += 1
    if not count:
        return None
    return (f"{count} tests skipped: {PTY_SKIP}. The port lock's EBUSY proof on a real tty did not "
            f"run here; {REQUIRE_PTY_ENV}=1 makes this a failure.")


__all__ = [
    "CH340",
    "CH343",
    "FTDI",
    "LOGIC_MODULES",
    "FakeComports",
    "FakePortInfo",
    "FakeProber",
    "FakeProc",
    "HOLDER_PROGRAM",
    "LINUX_LOCATION",
    "PTY_SKIP",
    "REQUIRE_PTY_ENV",
    "allow",
    "another_program_holding",
    "arm_device",
    "busy_error",
    "can_be_denied",
    "deny",
    "hold",
    "holders_found_here",
    "last_close",
    "past_the_interlock",
    "pseudo_terminal",
    "pty_required",
    "pty_skip_note",
]
