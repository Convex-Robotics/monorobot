"""Opening a serial port for a probe: exclusively, with DTR and RTS low, and never under the sim-only interlock."""

from __future__ import annotations

import errno
from typing import Any

from monorobot import switches
from monorobot.detect.access import DENIED_ERRNOS, denied_message
from monorobot.detect.holders import Holder, holders_text, port_holders

SIM_ONLY = "sim only"

# A write to a USB serial bridge never takes this long unless the device is wedged.
WRITE_TIMEOUT_S = 0.5

_BUSY_ERRNOS = frozenset({errno.EBUSY, errno.EAGAIN, errno.EWOULDBLOCK})
_GONE_ERRNOS = frozenset({errno.ENOENT, errno.ENXIO, errno.ENODEV})


class PortError(RuntimeError):
    """A serial port could not be used. ``port`` is its path; ``str()`` says why."""

    def __init__(self, port: str, detail: str) -> None:
        super().__init__(detail)
        self.port = port


class PortBusy(PortError):
    """Another program holds the port (``holders``, when known), or the sim-only interlock is on (``SIM_ONLY``)."""

    def __init__(self, port: str, detail: str, holders: tuple[Holder, ...] | list[Holder] = ()) -> None:
        super().__init__(port, detail)
        self.holders = tuple(holders)


class PortGone(PortError):
    pass


class PortDenied(PortError):
    pass


def busy_message(port: str, holders: tuple[Holder, ...] | list[Holder] = ()) -> str:
    return f"Another program is using {port}: {holders_text(holders)}." if holders else (
        f"Another program is using {port}.")


def held_by_another(port: str) -> PortBusy | None:
    holders = port_holders(port)
    return PortBusy(port, busy_message(port, holders), holders) if holders else None


def gone_message(port: str) -> str:
    return f"{port} is not there. Is it plugged in?"


def open_quiet(port: str, baud: int = 1_000_000, timeout: float = 0.02) -> Any:
    """Open ``port`` for a probe and return the ``serial.Serial``; reads time out after ``timeout`` s.

    Raises ``PortBusy`` (held, or the sim-only interlock), ``PortGone``, ``PortDenied`` or ``PortError``.
    """
    if switches.sim_only():
        raise PortBusy(port, SIM_ONLY)
    return _open_port(port, baud, timeout)


def _open_port(port: str, baud: int, timeout: float) -> Any:
    # flock cannot see a program that opened the port with no lock, and a probe's writes would reach its arm.
    held = held_by_another(port)
    if held is not None:
        raise held
    import serial

    ser = serial.Serial()          # no port given, so nothing is opened yet
    ser.port = port
    ser.baudrate = baud
    ser.timeout = timeout
    ser.write_timeout = WRITE_TIMEOUT_S
    ser.exclusive = True
    # pyserial raises DTR and RTS on open unless set low first, which resets a board such as an Arduino on a CH340.
    # On Linux the kernel still pulses them inside open(), so only boards with nothing to reset are probed unasked.
    ser.dtr = False
    ser.rts = False
    try:
        ser.open()
    except OSError as exc:         # serial.SerialException is an OSError
        raise port_error(port, exc) from exc
    return ser


def port_error(port: str, exc: BaseException) -> PortError:
    code = getattr(exc, "errno", None)
    if code in _BUSY_ERRNOS or "exclusively lock" in str(exc):
        return PortBusy(port, busy_message(port))
    if code in _GONE_ERRNOS:
        return PortGone(port, gone_message(port))
    if code in DENIED_ERRNOS or isinstance(exc, PermissionError):
        return PortDenied(port, f"{denied_message()} ({port}: {exc})")
    return PortError(port, f"Could not open {port}: {exc}")


__all__ = [
    "SIM_ONLY",
    "PortBusy",
    "PortDenied",
    "PortError",
    "PortGone",
    "busy_message",
    "gone_message",
    "held_by_another",
    "open_quiet",
    "port_error",
]
