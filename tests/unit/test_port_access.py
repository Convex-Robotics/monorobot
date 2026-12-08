"""A port this account may not open says so, with the one fix for this computer.

The ttys here are the test's own pseudo-terminals or files in its folder, denied with mode 000: nothing real is
opened.
"""

from __future__ import annotations

import errno
import shlex
from pathlib import Path

import pytest
import serial

from monorobot.detect import access
from monorobot.detect.access import (
    FIX_DIALOUT,
    FIX_REPLUG,
    FIX_RULE,
    RULE_LINES,
    RULE_NAME,
    AccessFix,
    access_fix,
    denied_errno,
    denied_message,
    port_access,
    rule_command,
    serial_access_fix,
)
from monorobot.detect.ports import list_ports
from monorobot.detect.serial_open import PortBusy, PortDenied, PortError, PortGone, _open_port, port_error

from .usb_fakes import FakeComports, allow, arm_device, can_be_denied, deny, past_the_interlock, pseudo_terminal

pytestmark = pytest.mark.unit

needs_denial = pytest.mark.skipif(not can_be_denied(), reason="root opens a mode-000 file anyway")


@needs_denial
def test_access_of_a_pseudo_terminal_follows_its_mode() -> None:
    with pseudo_terminal() as tty:
        assert port_access(tty) == "ok"
        deny(tty)
        assert port_access(tty) == "denied"
        allow(tty)
        assert port_access(tty) == "ok"


@needs_denial
def test_access_of_a_file_and_of_a_device_that_is_gone(tmp_path: Path) -> None:
    device = tmp_path / "ttyACM0"
    device.touch()
    assert port_access(str(device)) == "ok"
    deny(str(device))
    assert port_access(str(device)) == "denied"
    assert port_access(str(tmp_path / "ttyACM9")) == "ok"


@pytest.mark.parametrize(("exc", "kind"), [
    (OSError(errno.EACCES, "Permission denied"), PortDenied),
    (OSError(errno.EPERM, "Operation not permitted"), PortDenied),
    (PermissionError(errno.EACCES, "Permission denied"), PortDenied),
    (serial.SerialException(errno.EACCES, "could not open port /dev/ttyACM0: [Errno 13] Permission denied"),
     PortDenied),
    (OSError(errno.EBUSY, "Device or resource busy"), PortBusy),
    (serial.SerialException(errno.EAGAIN, "Could not exclusively lock port /dev/ttyACM0"), PortBusy),
    (OSError(errno.ENOENT, "No such file or directory"), PortGone),
    (OSError(errno.EIO, "Input/output error"), PortError),
])
def test_port_error_sorts_a_refusal_from_busy_and_gone(exc: BaseException, kind: type) -> None:
    error = port_error("/dev/ttyACM0", exc)
    assert type(error) is kind
    assert isinstance(error, PortError) and error.port == "/dev/ttyACM0"
    if kind is PortDenied:
        assert str(error).startswith("Your account isn't allowed to use this USB port.")
        assert "Another program" not in str(error)


@needs_denial
@pytest.mark.parametrize("kind", ["pty", "file"])
def test_opening_a_denied_device_is_port_denied(kind: str, tmp_path: Path) -> None:
    with arm_device(kind, tmp_path / "dev") as tty:
        deny(tty)
        with pytest.raises(PortDenied) as refused:
            _open_port(tty, 1_000_000, 0.02)
        assert refused.value.port == tty


def test_denied_errno_looks_down_the_chain() -> None:
    try:
        try:
            raise serial.SerialException(errno.EACCES, "Permission denied")
        except serial.SerialException as inner:
            raise ConnectionError("could not connect the bus") from inner
    except ConnectionError as outer:
        assert denied_errno(outer)
    assert not denied_errno(FileNotFoundError(errno.ENOENT, "gone"))
    assert not denied_errno(OSError(errno.EBUSY, "busy"))
    assert not denied_errno(None)


def test_on_linux_without_the_rule_the_fix_is_the_rule(tmp_path: Path) -> None:
    fix = access_fix("/dev/ttyACM0", platform="linux", rule_dirs=[str(tmp_path / "etc"), str(tmp_path / "lib")])
    assert fix == AccessFix(FIX_RULE, rule_command())
    assert fix.info() == {"fix": "rule", "command": rule_command()}


def test_on_linux_with_the_rule_installed_the_fix_is_dialout(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / RULE_NAME).write_text("\n".join(RULE_LINES) + "\n")
    fix = access_fix(str(tmp_path / "ttyACM0"), platform="linux", rule_dirs=[str(tmp_path / "etc"), str(lib)])
    assert fix == AccessFix(FIX_DIALOUT, "sudo usermod -aG dialout $USER")


def test_on_macos_the_fix_is_to_plug_it_in_again() -> None:
    assert access_fix("/dev/cu.usbmodem1", platform="darwin") == AccessFix(FIX_REPLUG, None)
    assert access_fix("/dev/cu.usbmodem1", platform="darwin").info() == {"fix": "replug", "command": None}


def test_the_rule_command_writes_the_rule_and_reloads_udev() -> None:
    command = rule_command()
    assert "\n" not in command
    words = shlex.split(command)
    assert words[:2] == ["printf", "%s\\n"]
    pipe = words.index("|")
    assert words[2:pipe] == [access.RULE_HEADER, *RULE_LINES]
    assert words[pipe + 1:] == [
        "sudo", "tee", f"/etc/udev/rules.d/{RULE_NAME}", ">/dev/null", "&&", "sudo", "udevadm", "control",
        "--reload-rules",
    ]


def test_the_rule_names_only_the_four_robot_chips() -> None:
    assert len(RULE_LINES) == 4
    ids = [(line.split('ATTRS{idVendor}=="')[1][:4], line.split('ATTRS{idProduct}=="')[1][:4]) for line in RULE_LINES]
    assert ids == [("1a86", "55d3"), ("1a86", "7523"), ("0403", "6015"), ("0403", "6001")]
    for line in RULE_LINES:
        assert 'SUBSYSTEM=="tty"' in line and 'TAG+="uaccess"' in line and 'GROUP="dialout"' in line
        assert 'MODE="0660"' in line and 'ENV{ID_MM_DEVICE_IGNORE}="1"' in line
        assert "0666" not in line


def test_the_words() -> None:
    assert denied_message() == "Your account isn't allowed to use this USB port."
    assert denied_message("Lefty") == "Your account isn't allowed to use Lefty's USB port."
    assert access.fix_words(AccessFix(FIX_REPLUG, None)) == "Unplug it and plug it in again."
    assert access.fix_words(AccessFix(FIX_DIALOUT, "sudo usermod -aG dialout $USER")) == (
        "Give your account USB access with this command, then log out and back in: sudo usermod -aG dialout $USER"
    )


def test_the_al5d_says_the_same_as_before() -> None:
    assert serial_access_fix("/dev/ttyUSB-missing", platform="linux") == (
        "sudo usermod -aG dialout $USER  (then log out and back in)"
    )
    assert serial_access_fix(None, platform="linux") == "sudo usermod -aG dialout $USER  (then log out and back in)"
    assert serial_access_fix("/dev/cu.usbserial-A1", platform="darwin") is None


def test_young_is_the_first_second() -> None:
    assert access.is_young(1000, 1999) and not access.is_young(1000, 2000) and not access.is_young(None, 5)


@needs_denial
@pytest.mark.parametrize("kind", ["pty", "file"])
def test_a_denied_port_is_listed_as_denied_and_never_opened(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    past_the_interlock(monkeypatch)
    comports = FakeComports(tmp_path)
    with arm_device(kind, tmp_path / "dev") as tty:
        comports.plug("ttyACM0", serial="5B3D050214", location="1-1.2:1.0", device=tty)
        opened: list[str] = []

        def busy_check(device: str) -> bool:
            opened.append(device)
            return False

        assert [(p.access, p.busy) for p in list_ports(comports, busy_check)] == [("ok", False)]
        assert opened == [tty]
        deny(tty)
        opened.clear()
        listed = list_ports(comports, busy_check)
        assert [(p.access, p.busy) for p in listed] == [("denied", False)]
        assert listed[0].to_dict()["access"] == "denied"
        assert opened == []
        # In its first second a refusal doesn't count: not ready yet, never denied.
        assert [p.access for p in list_ports(comports, busy_check, young=lambda port: True)] == ["ok"]
        assert opened == []


def test_under_the_interlock_no_port_is_listed(tmp_path: Path) -> None:
    comports = FakeComports(tmp_path)
    comports.plug("ttyACM0", serial="5B3D050214")
    assert list_ports(comports) == []


def test_the_calibration_helper_names_a_refused_port() -> None:
    from monorobot.hal.adapters.hf_so101.calibrate import ERROR_CODES, connect_error_code

    assert "port_denied" in ERROR_CODES
    refused = serial.SerialException(errno.EACCES, "could not open port /dev/ttyACM0: Permission denied")
    try:
        raise ConnectionError("Could not connect on port '/dev/ttyACM0'") from refused
    except ConnectionError as exc:
        assert connect_error_code(exc) == "port_denied"
    assert connect_error_code(FileNotFoundError(errno.ENOENT, "gone")) == "port_gone"
    assert connect_error_code(OSError(errno.EBUSY, "Device or resource busy")) == "port_busy"


def test_the_park_helper_names_a_refused_port(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.hal import park

    def refuse(port: str, *args: object, **kwargs: object) -> None:
        raise PortDenied(port, f"{denied_message()} ({port}: [Errno 13] Permission denied)")

    monkeypatch.setattr("monorobot.detect.serial_open.open_quiet", refuse)
    with pytest.raises(park.ParkError) as refused:
        park._check_port("/dev/ttyACM0")
    assert refused.value.code == "port_denied" and "port_denied" in park.ERROR_CODES
    assert refused.value.message.startswith("Your account isn't allowed to use this USB port.")


@pytest.mark.parametrize(("owner", "named"), [
    ("dialout", "dialout"), ("uucp", "uucp"),           # Debian, Ubuntu and Fedora; Arch
    ("root", "dialout"), ("plugdev", "dialout"), ("video", "dialout"), ("evil;rm -rf ~", "dialout"),
])
def test_the_dialout_command_names_only_a_serial_group(
    owner: str, named: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window shows this command to copy into a root shell, so it names only a serial group."""
    import grp

    device = tmp_path / "ttyACM0"
    device.write_text("")
    monkeypatch.setattr(grp, "getgrgid", lambda _gid: type("Group", (), {"gr_name": owner})())
    assert access.port_group(str(device)) == named
    assert access.dialout_command(str(device)) == f"sudo usermod -aG {named} $USER"
