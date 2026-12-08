"""One Dynamixel bus on protocol 2.0 through dynamixel-sdk: pings, reads, sync reads and guarded writes.

The only torque off is the private ``_torque_off``, for an arm driver's release at its rest pose; a Stop never
turns torque off. There is no reboot: a reboot turns torque off, and the arm drops. A failed read raises
``BusError``; it never reads as 0.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from monorobot.hal.adapters.dynamixel_bus import registers as reg
from monorobot.hal.adapters.dynamixel_bus.registers import Register

logger = logging.getLogger(__name__)

PROTOCOL = 2.0
# Writing these loses the servo or changes what it is.
NEVER_WRITTEN = frozenset({reg.MODEL_NUMBER.address, reg.FIRMWARE_VERSION.address, reg.ID.address,
                           reg.BAUD_RATE.address})
# Torque Enable has its own calls. Bus Watchdog is only read: a servo whose watchdog tripped refuses new goals.
NOT_RAM_WRITES = frozenset({reg.TORQUE_ENABLE.address, reg.BUS_WATCHDOG.address})


class BusError(RuntimeError):
    """A servo did not answer, answered with an error, or a write was refused."""


def _encode(value: int, size: int) -> list[int]:
    value &= (1 << (8 * size)) - 1
    return [(value >> (8 * i)) & 0xFF for i in range(size)]


def _signed(value: int, register: Register) -> int:
    if register.signed and value >= 1 << (8 * register.size - 1):
        return value - (1 << (8 * register.size))
    return value


class DynamixelBus:
    """One serial port of Dynamixel servos. Every call takes one lock, so a stop and a move never interleave their
    packets. ``sdk`` is the ``dynamixel_sdk`` module, imported by the driver."""

    def __init__(self, sdk: Any, port: str, baudrate: int, label: str) -> None:
        self._sdk = sdk
        self.port_name = port
        self.baudrate = baudrate
        self.label = label
        self.lock = threading.RLock()
        self._port: Any = None
        self._packets: Any = None

    @property
    def opened(self) -> bool:
        return self._port is not None

    def open(self) -> None:
        with self.lock:
            port = self._sdk.PortHandler(self.port_name)
            try:
                opened = port.openPort()
            except Exception as exc:  # noqa: BLE001 - pyserial and the OS fail their own ways
                raise BusError(f"{self.port_name} could not be opened: {exc}") from None
            if not opened:
                raise BusError(f"{self.port_name} could not be opened. Is the board plugged in, and is this its "
                               f"port?")
            try:
                set_baud = port.setBaudRate(self.baudrate)
            except Exception as exc:  # noqa: BLE001
                set_baud = False
                logger.debug("setting the baud rate raised: %s", exc)
            if not set_baud:
                self._close_port(port)
                raise BusError(f"{self.port_name} does not take {self.baudrate} bit/s")
            self._port = port
            self._packets = self._sdk.PacketHandler(PROTOCOL)

    def close(self) -> None:
        """Close the port. It sends nothing, so servos with torque on keep holding."""
        with self.lock:
            port, self._port, self._packets = self._port, None, None
            if port is not None:
                self._close_port(port)

    @staticmethod
    def _close_port(port: Any) -> None:
        try:
            port.closePort()
        except Exception:  # noqa: BLE001 - closing what is left
            logger.debug("closing the port failed", exc_info=True)

    def _ready(self) -> tuple[Any, Any]:
        if self._port is None or self._packets is None:
            raise BusError(f"{self.label}: the port is not open")
        return self._port, self._packets

    def _check(self, servo: int, what: str, result: int, error: int) -> None:
        _, packets = self._ready()
        if result != self._sdk.COMM_SUCCESS:
            raise BusError(f"servo {servo} did not answer {what}: {packets.getTxRxResult(result)}")
        if error:
            raise BusError(f"servo {servo} refused {what}: {packets.getRxPacketError(error)}")

    def ping(self, servo: int) -> int:
        """Return the servo's Model Number."""
        with self.lock:
            port, packets = self._ready()
            model, result, error = packets.ping(port, servo)
            self._check(servo, "a ping", result, error)
            return int(model)

    def read(self, servo: int, register: Register) -> int:
        """One register of one servo, signed where the register is."""
        with self.lock:
            port, packets = self._ready()
            reader = {1: packets.read1ByteTxRx, 2: packets.read2ByteTxRx, 4: packets.read4ByteTxRx}[register.size]
            value, result, error = reader(port, servo, register.address)
            self._check(servo, f"a read of {register.name}", result, error)
            return _signed(int(value), register)

    def sync_read(self, register: Register, servos: Sequence[int]) -> dict[int, int]:
        with self.lock:
            port, packets = self._ready()
            group = self._sdk.GroupSyncRead(port, packets, register.address, register.size)
            for servo in servos:
                group.addParam(servo)
            result = group.txRxPacket()
            if result != self._sdk.COMM_SUCCESS:
                missing = [s for s in servos if not group.isAvailable(s, register.address, register.size)]
                who = f"servo {missing[0]}" if missing else "a servo"
                raise BusError(f"{who} did not answer a read of {register.name}: {packets.getTxRxResult(result)}")
            out = {}
            for servo in servos:
                if not group.isAvailable(servo, register.address, register.size):
                    raise BusError(f"servo {servo} did not answer a read of {register.name}")
                out[servo] = _signed(int(group.getData(servo, register.address, register.size)), register)
            return out

    def startup_configuration(self, servo: int) -> int | None:
        """Startup Configuration, or None on firmware below V45, which lacks it."""
        with self.lock:
            firmware = self.read(servo, reg.FIRMWARE_VERSION)
            if firmware < reg.FIRMWARE_WITH_STARTUP:
                logger.info("%s: servo %d firmware V%d has no startup setting", self.label, servo, firmware)
                return None
            return self.read(servo, reg.STARTUP_CONFIGURATION)

    def timed_sync_read(self, register: Register, servos: Sequence[int]) -> tuple[dict[int, int], float]:
        """``sync_read`` and the seconds it took."""
        started = time.monotonic()
        values = self.sync_read(register, servos)
        return values, time.monotonic() - started

    def _write(self, servo: int, register: Register, value: int) -> None:
        port, packets = self._ready()
        writer = {1: packets.write1ByteTxRx, 2: packets.write2ByteTxRx, 4: packets.write4ByteTxRx}[register.size]
        result, error = writer(port, servo, register.address, value & ((1 << (8 * register.size)) - 1))
        self._check(servo, f"a write of {register.name}", result, error)

    def write_ram(self, servo: int, register: Register, value: int) -> None:
        """One RAM register of one servo; refuses EEPROM, Torque Enable and Bus Watchdog."""
        if register.eeprom or register.address in NOT_RAM_WRITES:
            raise BusError(f"{register.name} is not a RAM register this bus writes")
        with self.lock:
            self._write(servo, register, value)

    def sync_write(self, register: Register, values: Mapping[int, int]) -> None:
        """One RAM register of many servos in one packet, with no answer; the same refusals as ``write_ram``."""
        if register.eeprom or register.address in NOT_RAM_WRITES:
            raise BusError(f"{register.name} is not a RAM register this bus writes")
        with self.lock:
            port, packets = self._ready()
            group = self._sdk.GroupSyncWrite(port, packets, register.address, register.size)
            for servo, value in values.items():
                group.addParam(servo, _encode(int(value), register.size))
            result = group.txPacket()
            if result != self._sdk.COMM_SUCCESS:
                raise BusError(f"a write of {register.name} did not go out: {packets.getTxRxResult(result)}")

    def write_eeprom(self, servo: int, register: Register, value: int) -> None:
        """One EEPROM register of one servo, written only when its Torque Enable reads 0 just before."""
        if not register.eeprom:
            raise BusError(f"{register.name} is not an EEPROM register")
        if register.address in NEVER_WRITTEN:
            raise BusError(f"{register.name} is never written by the engine")
        if register.address == reg.OPERATING_MODE.address and value not in reg.WRITABLE_MODES:
            raise BusError(f"operating mode {value} is never written: only position (3) and current-based "
                           f"position (5)")
        with self.lock:
            if register.address == reg.STARTUP_CONFIGURATION.address:
                firmware = self.read(servo, reg.FIRMWARE_VERSION)
                if firmware < reg.FIRMWARE_WITH_STARTUP:
                    logger.info("%s: servo %d firmware V%d has no startup setting", self.label, servo, firmware)
                    return
            if self.read(servo, reg.TORQUE_ENABLE) != 0:
                raise BusError(f"servo {servo} has torque on, so its {register.name} is not written")
            self._write(servo, register, value)

    def write_eeprom_bit(self, servo: int, register: Register, number: int, on: bool, before: int) -> int:
        """Set or clear one bit, keeping the other bits of ``before``, the value read before any write of this
        connect. Writes only when the bit changes; returns the new value."""
        after = reg.with_bit(before, number, on)
        if after != before:
            self.write_eeprom(servo, register, after)
        return after

    def torque_on(self, servos: Iterable[int]) -> None:
        with self.lock:
            for servo in servos:
                self._write(servo, reg.TORQUE_ENABLE, 1)

    def _torque_off(self, servos: Iterable[int]) -> None:
        """The arm falls unless it rests: only an arm driver's release calls this, once the arm reads at rest."""
        with self.lock:
            for servo in servos:
                self._write(servo, reg.TORQUE_ENABLE, 0)


def ticks_to_rad(ticks: float) -> float:
    return (ticks - reg.ZERO_TICK) * 2 * math.pi / reg.TICKS_PER_TURN


def rad_to_ticks(rad: float) -> int:
    return int(round(rad * reg.TICKS_PER_TURN / (2 * math.pi) + reg.ZERO_TICK))


__all__ = ["NEVER_WRITTEN", "NOT_RAM_WRITES", "PROTOCOL", "BusError", "DynamixelBus", "rad_to_ticks",
           "ticks_to_rad"]
