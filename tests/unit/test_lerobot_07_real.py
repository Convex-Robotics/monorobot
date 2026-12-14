"""lerobot 0.7's own serial bus (rustypot) on paths with no robot: the errors the SO-101 driver sorts.

rustypot raises an OSError with its message and no errno, and lerobot wraps it in a ConnectionError, so the driver
reads the message. Nothing here opens a serial port: a missing path, a file this account can't open, and a
pseudo-terminal whose lock another open holds. Skipped without the ``hf_so101`` extra.
"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path

import pytest

pytest.importorskip("rustypot")
motors = pytest.importorskip("lerobot.motors")

from monorobot.hal.adapters.hf_so101.calibrate import connect_error_code  # noqa: E402
from monorobot.hal.adapters.hf_so101.follower import _port_was_busy  # noqa: E402

from .usb_fakes import pseudo_terminal  # noqa: E402

pytestmark = pytest.mark.unit


def _bus(port: str):
    return motors.SerialMotorsBus(
        port=port, motors={"shoulder_pan": motors.Motor(1, "sts3215", motors.MotorNormMode.DEGREES)},
    )


def _refused(port: str) -> ConnectionError:
    with pytest.raises(ConnectionError) as refused:
        _bus(port).connect(handshake=False)
    cause = refused.value.__cause__
    assert isinstance(cause, OSError) and cause.errno is None, repr(cause)
    return refused.value


def test_a_missing_port_is_gone(tmp_path: Path) -> None:
    refused = _refused(str(tmp_path / "cu.usbmodem-none"))
    assert str(refused.__cause__) == "No such file or directory"
    assert connect_error_code(refused) == "port_gone"


@pytest.mark.skipif(os.geteuid() == 0, reason="root opens any file")
def test_a_port_this_account_cant_open_is_denied(tmp_path: Path) -> None:
    path = tmp_path / "cu.usbmodem-denied"
    path.touch()
    path.chmod(0)
    refused = _refused(str(path))
    assert str(refused.__cause__) == "Permission denied"
    assert connect_error_code(refused) == "port_denied"


def test_a_port_another_open_holds_the_lock_of_is_busy() -> None:
    """serialport takes TIOCEXCL, then the flock, on a pseudo-terminal of the test's own."""
    with pseudo_terminal() as tty:
        fd = os.open(tty, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            refused = _refused(tty)
        finally:
            os.close(fd)
    assert str(refused.__cause__) == "Unable to acquire exclusive lock on serial port"
    assert _port_was_busy(refused)
    assert connect_error_code(refused) == "port_busy"


def test_the_so_follower_builds_without_connecting(tmp_path: Path) -> None:
    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

    robot = SOFollower(SOFollowerRobotConfig(port=str(tmp_path / "none"), id="x", calibration_dir=tmp_path))
    assert not robot.is_connected
    assert robot.config.use_degrees is True and robot.config.max_relative_target is None
    assert type(robot.bus) is motors.SerialMotorsBus
