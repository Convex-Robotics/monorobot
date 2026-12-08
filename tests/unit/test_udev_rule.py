"""The USB access rule and the script that installs it.

The script runs against a stand-in root (``RAS_TEST_ROOT``) and stand-in ``udevadm`` and ``usermod`` on the PATH:
nothing under the real ``/etc`` or ``/sys`` is touched, and nothing runs as root.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path

import pytest

from monorobot.detect.access import RULE_HEADER, RULE_LINES, RULE_NAME, RULE_USB_IDS, rule_command
from tests.sandbox import sandboxed_env

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
RULE_FILE = REPO / "scripts" / "linux" / RULE_NAME
SCRIPT = REPO / "scripts" / "linux" / "setup-usb-access.sh"
OLD_SCRIPT = REPO / "scripts" / "setup-udev.sh"
CREATE2_SCRIPT = REPO / "scripts" / "setup_create2.sh"
IDS = {("1a86", "55d3"), ("1a86", "7523"), ("0403", "6015"), ("0403", "6001")}

not_as_root = pytest.mark.skipif(os.geteuid() == 0, reason="the script works on the real system as root")


def _rules(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def _ids(line: str) -> tuple[str, str]:
    vid = re.search(r'ATTRS\{idVendor\}=="([0-9a-f]{4})"', line)
    pid = re.search(r'ATTRS\{idProduct\}=="([0-9a-f]{4})"', line)
    assert vid and pid, line
    return vid.group(1), pid.group(1)


def _script_rule() -> str:
    """The rule the script carries, between its RULE heredoc markers."""
    text = SCRIPT.read_text()
    found = re.search(r"cat <<'RULE'\n(.*?)\nRULE\n", text, re.S)
    assert found, "the script carries no rule"
    return found.group(1) + "\n"


def test_the_rule_names_exactly_the_four_robot_chips() -> None:
    lines = _rules(RULE_FILE.read_text())
    assert len(lines) == 4
    assert {_ids(line) for line in lines} == IDS
    assert set(RULE_USB_IDS) == IDS


def test_the_rule_never_opens_a_port_to_every_account() -> None:
    text = RULE_FILE.read_text()
    assert "0666" not in text and "0777" not in text
    for line in _rules(text):
        assert 'MODE="0660"' in line and 'GROUP="dialout"' in line
        assert 'SUBSYSTEM=="tty"' in line            # the tty node only, not every USB device


def test_the_rule_gives_the_seat_access_and_keeps_modemmanager_away() -> None:
    for line in _rules(RULE_FILE.read_text()):
        assert 'TAG+="uaccess"' in line
        assert 'ENV{ID_MM_DEVICE_IGNORE}="1"' in line


def test_the_rules_number_is_below_73_so_uaccess_applies() -> None:
    number = re.match(r"(\d+)-", RULE_FILE.name)
    assert number and int(number.group(1)) < 73
    assert RULE_FILE.name == "70-robot-app-store.rules"


def test_the_file_the_script_and_the_engine_hold_the_same_rule() -> None:
    assert _rules(RULE_FILE.read_text()) == list(RULE_LINES)
    assert _script_rule() == "\n".join([RULE_HEADER, *RULE_LINES]) + "\n"
    assert RULE_FILE.read_text().splitlines()[0] == RULE_HEADER
    for line in RULE_LINES:                               # the engine's one-line fix writes the same lines
        assert line in rule_command()


class Stage:
    """A stand-in root folder (etc/udev/rules.d, sys, usr/lib/udev/rules.d) and stand-in commands that log."""

    def __init__(self, folder: Path, child_home: Path) -> None:
        self.root = folder / "root"
        self.bin = folder / "bin"
        self.log = folder / "calls.log"
        self.home = child_home
        (self.root / "etc" / "udev" / "rules.d").mkdir(parents=True)
        (self.root / "sys" / "bus" / "usb" / "devices").mkdir(parents=True)
        self.bin.mkdir()
        for name in ("udevadm", "usermod"):
            tool = self.bin / name
            tool.write_text(f'#!/bin/sh\nprintf "%s\\n" "{name} $*" >> "{self.log}"\n')
            tool.chmod(0o755)

    @property
    def rule(self) -> Path:
        return self.root / "etc" / "udev" / "rules.d" / RULE_NAME

    def usb(self, name: str, vid: str, pid: str) -> Path:
        """A USB device in the stand-in sysfs, as /sys/bus/usb/devices/<name> lists it."""
        dev = self.root / "sys" / "devices" / "pci0000:00" / name
        dev.mkdir(parents=True)
        (dev / "idVendor").write_text(vid + "\n")
        (dev / "idProduct").write_text(pid + "\n")
        (self.root / "sys" / "bus" / "usb" / "devices" / name).symlink_to(dev)
        return dev.resolve()

    def run(
        self, *args: str, script: Path = SCRIPT, test_root: bool = True, **env: str,
    ) -> subprocess.CompletedProcess:
        extra = {"PATH": f"{self.bin}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}", **env}
        if test_root:
            extra["RAS_TEST_ROOT"] = str(self.root)
        child = sandboxed_env(self.home, **extra)
        if not test_root:
            child.pop("RAS_TEST_ROOT", None)
        return subprocess.run(["bash", str(script), *args], env=child, capture_output=True, text=True, timeout=60)

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []


@pytest.fixture
def stage(tmp_path: Path, child_home: Path) -> Stage:
    return Stage(tmp_path, child_home)


@not_as_root
def test_install_then_remove_leave_the_rule_then_nothing(stage: Stage) -> None:
    arm = stage.usb("1-1.2", "1a86", "55d3")
    create2 = stage.usb("1-1.3", "0403", "6001")
    stage.usb("1-1.4", "046d", "0825")                    # a webcam: never triggered
    stage.usb("1-1.5", "0403", "6010")                    # another FTDI chip: never triggered

    done = stage.run()
    assert done.returncode == 0, done.stderr
    assert stage.rule.read_text() == _script_rule()
    assert stat.S_IMODE(stage.rule.stat().st_mode) == 0o644
    assert sorted(p.name for p in stage.rule.parent.iterdir()) == [RULE_NAME]       # no temporary file left
    triggers = [f"udevadm trigger --action=change --parent-match={dev}" for dev in (arm, create2)]
    assert stage.calls() == ["udevadm control --reload-rules", *triggers]
    assert "Plug the robot in again." in done.stdout
    assert "brltty" not in done.stdout

    removed = stage.run("--remove")
    assert removed.returncode == 0, removed.stderr
    assert not stage.rule.exists()
    assert sorted(p.name for p in stage.rule.parent.iterdir()) == []
    assert stage.calls()[3:] == ["udevadm control --reload-rules", *triggers]

    again = stage.run("--remove")
    assert again.returncode == 0 and "Nothing to remove." in again.stdout
    assert len(stage.calls()) == 6                         # nothing reloaded or triggered for nothing


@not_as_root
def test_no_group_changes_unless_asked(stage: Stage) -> None:
    assert stage.run(SUDO_USER="maker").returncode == 0
    assert not [c for c in stage.calls() if c.startswith("usermod")]
    done = stage.run("--dialout", SUDO_USER="maker")
    assert done.returncode == 0, done.stderr
    assert [c for c in stage.calls() if c.startswith("usermod")] == ["usermod -aG dialout maker"]
    assert "Log out and back in" in done.stdout


@not_as_root
def test_with_no_board_plugged_in_nothing_is_triggered(stage: Stage) -> None:
    done = stage.run()
    assert done.returncode == 0, done.stderr
    assert stage.calls() == ["udevadm control --reload-rules"]
    assert "No robot board is plugged in now." in done.stdout


@not_as_root
def test_it_says_when_brltty_would_claim_a_ch340_board(stage: Stage) -> None:
    rules = stage.root / "usr" / "lib" / "udev" / "rules.d"
    rules.mkdir(parents=True)
    (rules / "85-brltty.rules").write_text('ENV{PRODUCT}=="1a86/7523/*", ENV{BRLTTY_BRAILLE_DRIVER}="bm"\n')
    done = stage.run()
    assert done.returncode == 0, done.stderr
    assert "brltty is installed, and it claims CH340 boards (1a86:7523)" in done.stdout
    assert "sudo apt remove brltty" in done.stdout


@not_as_root
def test_it_says_when_the_package_installs_the_rule_too(stage: Stage) -> None:
    lib = stage.root / "usr" / "lib" / "udev" / "rules.d"
    lib.mkdir(parents=True)
    (lib / RULE_NAME).write_text(_script_rule())
    done = stage.run()
    assert done.returncode == 0, done.stderr
    assert "The Robot App Store package installs this rule too." in done.stdout


@not_as_root
def test_remove_leaves_a_file_it_did_not_write(stage: Stage) -> None:
    stage.rule.write_text('SUBSYSTEM=="tty", MODE="0660"\n')
    done = stage.run("--remove")
    assert done.returncode == 2 and "was not written by this script" in done.stderr
    assert stage.rule.exists() and stage.calls() == []


@not_as_root
def test_without_sudo_and_outside_a_test_it_changes_nothing(stage: Stage) -> None:
    done = stage.run(test_root=False)
    assert done.returncode == 1 and "it needs sudo" in done.stdout
    assert stage.calls() == [] and not stage.rule.exists()


@not_as_root
def test_the_old_script_runs_the_new_one(stage: Stage) -> None:
    assert len([line for line in OLD_SCRIPT.read_text().splitlines() if not line.startswith("#!")]) == 2
    assert "linux/setup-usb-access.sh" in OLD_SCRIPT.read_text() and "0666\"" not in OLD_SCRIPT.read_text()
    done = stage.run(script=OLD_SCRIPT)
    assert done.returncode == 0, done.stderr
    assert stage.rule.read_text() == _script_rule()


@not_as_root
def test_it_names_a_rule_that_opens_these_boards_to_every_account(stage: Stage) -> None:
    """A 99-create2.rules left by an earlier setup_create2.sh wins over this rule's mode 0660."""
    old = stage.root / "etc" / "udev" / "rules.d" / "99-create2.rules"
    old.write_text('SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6001", SYMLINK+="create2", '
                   'MODE="0666"\n')
    camera = stage.root / "etc" / "udev" / "rules.d" / "99-camera.rules"
    camera.write_text('KERNEL=="video*", SUBSYSTEM=="video4linux", MODE="0666"\n')     # not one of these chips
    done = stage.run()
    assert done.returncode == 0, done.stderr
    assert f"{old} gives every account on this computer access to some of these boards (mode 0666)." in done.stdout
    assert f"sudo rm {old} && sudo udevadm control --reload-rules" in done.stdout
    assert str(camera) not in done.stdout
    assert old.exists()                                   # named, never removed unasked


def test_the_create2_setup_no_longer_opens_its_cable_to_every_account() -> None:
    text = CREATE2_SCRIPT.read_text()
    assert 'MODE="0666"' not in text and "linux/setup-usb-access.sh" in text
    assert subprocess.run(["bash", "-n", str(CREATE2_SCRIPT)], capture_output=True).returncode == 0


def test_the_create2_setup_picks_no_port_by_usb_ids() -> None:
    """A rule by USB ids (0403:6001, 0403:6015) would also match the AL5D's SSC-32U and any FTDI cable.

    By-id names carry each cable's serial number, so the script lists those and suggests no ttyUSB port.
    """
    text = CREATE2_SCRIPT.read_text()
    assert "SYMLINK" not in text and "udevadm trigger" not in text
    assert "sudo tee" not in text                               # it writes no rule of its own
    assert "CABLES=(/dev/serial/by-id/*FTDI*)" in text
    assert "sudo rm $OLD_RULE_FILE && sudo udevadm control --reload-rules" in text
    assert 'rm -f "$OLD_RULE_FILE"' not in text and "sudo rm \"$OLD_RULE_FILE\"" not in text
    assert "CREATE2_PORT='/dev/serial/by-id/usb-FTDI_<cable>-if00-port0'" in text      # quoted: no redirection
    assert "CREATE2_PORT=/dev/serial/by-id/usb-FTDI_<cable>" not in text
    assert "then unplug the cable and plug it in again" in text      # an old link stays until a replug
    assert "CREATE2_PORT=/dev/create2" not in text and "ls /dev/ttyUSB" not in text


def test_bad_options_are_refused(stage: Stage) -> None:
    done = stage.run("--everyone")
    assert done.returncode == 2 and "Usage:" in done.stderr
    done = stage.run("--remove", "--dialout")
    assert done.returncode == 2
    assert stage.calls() == [] and not stage.rule.exists()


def test_the_scripts_parse() -> None:
    for script in (SCRIPT, OLD_SCRIPT):
        assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0, script
    assert os.access(SCRIPT, os.X_OK)
