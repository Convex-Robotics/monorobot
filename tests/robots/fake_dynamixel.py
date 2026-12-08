"""A stand-in for Dynamixel X-series servos on protocol 2.0 behind a stand-in ``dynamixel_sdk`` module, written from
the maker's control tables (``dynamixel_easy_sdk/control_table/*.model`` of the dynamixel-sdk 4.1.0 wheel) and the
ROBOTIS e-Manual, apart from the engine's own register map.
"""

from __future__ import annotations

import json
import math
import threading
import time
import types
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tests.robots.record import Recorder

STILL_TICKS = 2
COMM_SUCCESS = 0
COMM_TX_FAIL = -1001
COMM_RX_TIMEOUT = -3001
COMM_NOT_AVAILABLE = -9000
ERROR_DATA_LIMIT = 6      # protocol 2.0 status error: "Data Limit Error", a value past the servo's own limit
COMM_PORT_BUSY = -1000    # the maker SDK's: a packet while another is under way on the same port
ERROR_ACCESS = 7          # protocol 2.0 status error: "Access error"
# Position mode's valid Homing Offset and one turn of the encoder (the e-Manual).
VALID_OFFSET = 1024
ONE_TURN = 4096

# Address: (size, signed). From the XM430-W350 table; EEPROM is below 64.
TABLE: dict[int, tuple[int, bool]] = {
    0: (2, False), 6: (1, False), 7: (1, False), 8: (1, False), 9: (1, False), 10: (1, False), 11: (1, False),
    12: (1, False), 20: (4, True), 31: (1, False), 32: (2, False), 34: (2, False), 36: (2, False), 38: (2, False),
    44: (4, False), 48: (4, False), 52: (4, False), 60: (1, False), 63: (1, False), 64: (1, False), 65: (1, False),
    70: (1, False), 98: (1, True), 100: (2, True), 102: (2, True), 104: (4, True), 108: (4, False),
    112: (4, False), 116: (4, True), 122: (1, False), 126: (2, True), 128: (4, True), 132: (4, True),
    144: (2, False), 146: (1, False),
}
EEPROM_END = 64
NO_CURRENT_MODELS = {1060}            # XL430-W250: no 38 Current Limit, no 102 Goal Current
TWO_PI = 2 * math.pi


def rad(ticks: float) -> float:
    return (ticks - 2048) * TWO_PI / 4096


def ticks(radians: float) -> int:
    return int(round(radians * 4096 / TWO_PI + 2048))


@dataclass
class FakeServo:
    id: int
    model: int
    position: float = 2048.0               # ticks, in the servo's own frame
    firmware: int = 46
    drive_mode: int = 0
    operating_mode: int = 3
    secondary_id: int = 255
    min_position: int = 0
    max_position: int = 4095
    velocity_limit: int = 131
    return_delay: int = 250
    shutdown: int = 52
    startup: int = 0
    baud: int = 3
    error: float = 0.0                     # a shadow's ticks off its primary
    memory: dict[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        defaults = {0: self.model, 6: self.firmware, 7: self.id, 8: self.baud, 9: self.return_delay,
                    10: self.drive_mode, 11: self.operating_mode, 12: self.secondary_id, 20: 0, 31: 80, 32: 160,
                    34: 95, 36: 885, 38: 1193, 44: self.velocity_limit, 48: self.max_position,
                    52: self.min_position, 60: self.startup, 63: self.shutdown, 64: 0, 65: 0, 70: 0, 98: 0,
                    100: 885, 102: 0, 104: 0, 108: 0, 112: 0, 116: int(round(self.position)), 122: 0, 126: 0,
                    128: 0, 144: 120, 146: 31}
        self.memory = {**defaults, **self.memory}

    def has(self, address: int) -> bool:
        if address not in TABLE:
            return False
        if self.model in NO_CURRENT_MODELS and address in (38, 102):
            return False
        return not (address == 60 and self.firmware < 45)


class FakeDynamixelBus:
    """The servos on one port, by ID. ``shadow_takes_eeprom``: a write to a primary's ID reaches its shadow's EEPROM
    too, the worst case, since the e-Manual says EEPROM is not written through a Secondary ID.
    ``position_mode_rules``: the e-Manual's position mode rules, a Goal Position outside the position limits refused
    with a Data Limit Error and the reading kept within one turn plus a valid Homing Offset."""

    def __init__(self, servos: Iterable[FakeServo], *, shadow_takes_eeprom: bool = True,
                 position_mode_rules: bool = False) -> None:
        self.servos: dict[int, FakeServo] = {s.id: s for s in servos}
        self.shadow_takes_eeprom = shadow_takes_eeprom
        self.position_mode_rules = position_mode_rules
        self.silent: set[int] = set()
        self.block: dict[int, float] = {}
        # Ticks a loaded joint settles short of its goal: a position loop with no integral gain under gravity.
        self.sag: dict[int, float] = {}
        self.stuck_on: set[int] = set()
        self.lock = threading.RLock()
        self._at = time.monotonic()
        self.reboots: list[int] = []
        self.writes: list[tuple[int, int, int]] = []        # (id, address, value) as each servo took it
        self.port_open = False
        self._offset_ignored: set[int] = set()              # read without their Homing Offset
        # Used by ``fake_sdk_with_port_guard`` only: packets its port guard refused, and a hook run inside each packet.
        self.busy_refusals = 0
        self.in_packet: Any = None


    def _primary(self, servo: FakeServo) -> FakeServo | None:
        if servo.memory[12] == 255:
            return None
        return self.servos.get(servo.memory[12])

    def present(self, servo_id: int) -> float:
        with self.lock:
            self._advance()
            return self._present(self.servos[servo_id])

    def _present(self, servo: FakeServo) -> float:
        primary = self._primary(servo)
        if primary is None:
            return servo.position
        homing = servo.memory[20]
        sign = -1 if servo.memory[10] & 1 else 1
        return self._present(primary) + servo.error + sign * homing

    def _advance(self) -> None:
        now = time.monotonic()
        dt, self._at = now - self._at, now
        for servo in self.servos.values():
            if self._primary(servo) is not None or not servo.memory[64]:
                servo.memory[122] = 0
                continue
            goal = float(servo.memory[116]) - self.sag.get(servo.id, 0.0)
            speed = servo.memory[112] * 0.229 / 60.0 * 4096       # ticks per second; 0 is no limit
            gap = goal - servo.position
            step = abs(gap) if speed == 0 else min(abs(gap), speed * dt)
            moved = math.copysign(step, gap)
            block = self.block.get(servo.id)
            new = servo.position + moved
            if block is not None and min(servo.position, new) <= block <= max(servo.position, new) and gap != 0:
                new = block
            servo.position = new
            servo.memory[122] = 1 if abs(goal - new) > 0.5 else 0
        for servo in self.servos.values():
            primary = self._primary(servo)
            if primary is None:
                continue
            # A primary and its shadow turning the same way fight: both overload, and Shutdown turns their torque off.
            if primary.memory[64] and servo.memory[64] and (primary.memory[10] & 1) == (servo.memory[10] & 1):
                for fighter in (primary, servo):
                    fighter.memory[70] |= 1 << 5
                    fighter.memory[64] = 0

    def fault(self, servo_id: int, bit: int = 5) -> None:
        with self.lock:
            self._advance()
            servo = self.servos[servo_id]
            servo.memory[70] |= 1 << bit
            servo.memory[64] = 0

    def torque(self) -> dict[int, int]:
        with self.lock:
            self._advance()
            return {i: s.memory[64] for i, s in self.servos.items()}

    def positions(self) -> dict[int, float]:
        with self.lock:
            self._advance()
            return {i: self._present(s) for i, s in self.servos.items()}

    def turn_by_hand(self, servo_id: int, ticks: float) -> None:
        """Turn a servo's shaft ``ticks`` from outside. In position mode with the position mode rules, a shaft turned
        past either end of its one turn reads a whole turn away."""
        with self.lock:
            self._advance()
            servo = self.servos[servo_id]
            servo.position += ticks
            if self.position_mode_rules and servo.memory[11] == 3 and self._primary(servo) is None:
                offset = 0 if servo.id in self._offset_ignored else servo.memory[20]
                servo.position = (servo.position - offset) % ONE_TURN + offset

    def hold_at(self, joints: Mapping[int, float]) -> None:
        """Leave each primary of ``joints`` (id: ticks) holding there with torque on, as another run left it."""
        with self.lock:
            self._advance()
            for servo_id, at in joints.items():
                servo = self.servos[servo_id]
                servo.position = float(at)
                servo.memory[116] = int(round(at + self.sag.get(servo_id, 0.0)))
                for shadow in self._shadows(servo_id):
                    shadow.memory[116] = servo.memory[116]
            for servo in self.servos.values():
                servo.memory[64] = 1

    def value(self, servo_id: int, address: int) -> int:
        with self.lock:
            self._advance()
            return self._read(self.servos[servo_id], address)


    def _read(self, servo: FakeServo, address: int) -> int:
        if address == 132:
            return int(round(self._present(servo)))
        return servo.memory[address]

    def answers(self, servo_id: int) -> bool:
        return servo_id in self.servos and servo_id not in self.silent

    def ping(self, servo_id: int) -> tuple[int, int, int]:
        with self.lock:
            if not self.answers(servo_id):
                return 0, COMM_RX_TIMEOUT, 0
            return self.servos[servo_id].model, COMM_SUCCESS, 0

    def read(self, servo_id: int, address: int, size: int) -> tuple[int, int, int]:
        with self.lock:
            self._advance()
            if not self.answers(servo_id):
                return 0, COMM_RX_TIMEOUT, 0
            servo = self.servos[servo_id]
            if not servo.has(address) or TABLE[address][0] != size:
                return 0, COMM_SUCCESS, ERROR_ACCESS
            value = self._read(servo, address)
            return value & ((1 << (8 * size)) - 1), COMM_SUCCESS, 0

    def _take(self, servo: FakeServo, address: int, value: int) -> bool:
        if not servo.has(address):
            return False
        # A real servo refuses an EEPROM write while its torque is on.
        if address < EEPROM_END and servo.memory[64]:
            return False
        size, signed = TABLE[address]
        if signed and value >= 1 << (8 * size - 1):
            value -= 1 << (8 * size)
        if address == 64 and value and servo.memory[70]:
            return False                    # a faulted servo stays off until it is rebooted
        if address == 64 and not value and servo.id in self.stuck_on:
            return True
        servo.memory[address] = value
        self.writes.append((servo.id, address, value))
        if self.position_mode_rules and servo.memory[11] == 3 and (address == 11 or (address == 64 and value)):
            self._one_turn(servo)
        elif self.position_mode_rules and address == 11 and servo.id in self._offset_ignored:
            # Out of position mode: every other mode keeps the Homing Offset (the e-Manual's Homing Offset section).
            servo.position += servo.memory[20]
            self._offset_ignored.discard(servo.id)
        return True

    def _one_turn(self, servo: FakeServo) -> None:
        """Position mode's reading: the servo's own encoder within one turn, plus its Homing Offset when position
        mode keeps it (-1024 to 1024)."""
        if self._primary(servo) is not None:
            return
        offset = servo.memory[20]
        encoder = (servo.position - (0 if servo.id in self._offset_ignored else offset)) % ONE_TURN
        if -VALID_OFFSET <= offset <= VALID_OFFSET:
            servo.position = encoder + offset
            self._offset_ignored.discard(servo.id)
        else:
            servo.position = encoder
            self._offset_ignored.add(servo.id)

    def _past_limit(self, servo: FakeServo, address: int, value: int) -> bool:
        """With the position mode rules: a Goal Position past the servo's own limits, in position mode."""
        if not self.position_mode_rules or address != 116 or servo.memory[11] != 3:
            return False
        if value >= 1 << 31:
            value -= 1 << 32
        return not servo.memory[52] <= value <= servo.memory[48]

    def _shadows(self, servo_id: int) -> list[FakeServo]:
        return [s for s in self.servos.values() if s.memory[12] == servo_id and s.id != servo_id]

    def write(self, servo_id: int, address: int, size: int, value: int) -> tuple[int, int]:
        with self.lock:
            self._advance()
            if not self.answers(servo_id):
                return COMM_RX_TIMEOUT, 0
            servo = self.servos[servo_id]
            if address in TABLE and self._past_limit(servo, address, value):
                return COMM_SUCCESS, ERROR_DATA_LIMIT
            if address not in TABLE or TABLE[address][0] != size or not self._take(servo, address, value):
                return COMM_SUCCESS, ERROR_ACCESS
            for shadow in self._shadows(servo_id):
                if address >= EEPROM_END or self.shadow_takes_eeprom:
                    self._take(shadow, address, value)
            return COMM_SUCCESS, 0

    def sync_read(self, address: int, size: int, ids: Sequence[int]) -> tuple[int, dict[int, int]]:
        with self.lock:
            self._advance()
            out = {}
            for servo_id in ids:
                if not self.answers(servo_id):
                    return COMM_RX_TIMEOUT, out
                value, result, error = self.read(servo_id, address, size)
                if result != COMM_SUCCESS or error:
                    return COMM_RX_TIMEOUT, out
                out[servo_id] = value
            return COMM_SUCCESS, out

    def sync_write(self, address: int, size: int, values: Mapping[int, int]) -> int:
        with self.lock:
            for servo_id, value in values.items():
                if self.answers(servo_id):
                    self.write(servo_id, address, size, value)
            return COMM_SUCCESS

    def reboot(self, servo_id: int) -> tuple[int, int]:
        with self.lock:
            self.reboots.append(servo_id)
            servo = self.servos[servo_id]
            servo.memory[64] = 0
            servo.memory[70] = 0
            return COMM_SUCCESS, 0


    def moves(self, what: str, args: tuple) -> bool:
        """A torque change, a Goal Position more than ``STILL_TICKS`` away, a reboot or a factory reset."""
        if what in ("reboot", "factory_reset"):
            return True
        with self.lock:
            self._advance()
            if what == "write":
                servo_id, address, value = args
                return self._moves_one(servo_id, address, value)
            if what == "sync_write":
                address, values = args
                return any(self._moves_one(i, address, v) for i, v in values.items())
        return False

    def _moves_one(self, servo_id: int, address: int, value: int) -> bool:
        servo = self.servos.get(servo_id)
        if servo is None:
            return False
        targets = [servo, *self._shadows(servo_id)]
        if address == 64:
            return any(bool(value) != bool(s.memory[64]) for s in targets)
        if address == 116:
            if value >= 1 << 31:
                value -= 1 << 32
            return abs(value - self._present(servo)) > STILL_TICKS
        return False

    @staticmethod
    def limp(what: str, args: tuple) -> bool:
        """Torque off sent to any servo, or a reboot: it would let the arm drop."""
        if what in ("reboot", "factory_reset"):
            return True
        if what == "write":
            return args[1] == 64 and args[2] == 0
        if what == "sync_write":
            return args[0] == 64 and any(v == 0 for v in args[1].values())
        return False


def set_up_as(bus: FakeDynamixelBus, servos: Iterable[tuple[int, int, int, tuple[int, int] | None]]) -> None:
    """Each servo's setup as a driver wrote it: (id, Operating Mode, Drive Mode with its own direction bit, Min and
    Max Position Limit or None), the profile bit and the torque-by-goal bit cleared."""
    with bus.lock:
        for servo_id, mode, drive, limits in servos:
            memory = bus.servos[servo_id].memory
            memory[11], memory[10] = mode, drive & ~0b1100
            if limits is not None:
                memory[52], memory[48] = limits


def limp_since(recorder: Recorder, mark: int) -> list[str]:
    return [f"{s.what} {s.args!r}" for s in recorder.since(mark) if FakeDynamixelBus.limp(s.what, s.args)]


def fake_sdk_for(buses: Mapping[str, FakeDynamixelBus], recorder: Recorder | None = None) -> tuple[
        types.ModuleType, Recorder]:
    """A stand-in ``dynamixel_sdk`` module with one fake bus per port name, and the recorder of what was sent."""
    recorder = recorder or Recorder.still()

    def add(bus: FakeDynamixelBus, what: str, args: tuple) -> None:
        recorder.add("dxl", what, args, moves=bus.moves(what, args))

    class PortHandler:
        def __init__(self, port_name: str) -> None:
            self.port_name = port_name
            self.is_open = False
            self.baudrate = 1_000_000
            self.bus: FakeDynamixelBus | None = None

        def openPort(self) -> bool:  # noqa: N802 - the maker's names
            bus = buses.get(self.port_name)
            if bus is None:
                return False
            self.bus, self.is_open, bus.port_open = bus, True, True
            return True

        def setBaudRate(self, baudrate: int) -> bool:  # noqa: N802
            self.baudrate = baudrate
            return self.bus is not None

        def closePort(self) -> None:  # noqa: N802
            if self.bus is not None:
                self.bus.port_open = False
            self.is_open = False

    def _bus(port: PortHandler) -> FakeDynamixelBus:
        if port.bus is None or not port.is_open:
            raise RuntimeError("the port is not open")
        return port.bus

    class _Packets:
        def getProtocolVersion(self) -> float:  # noqa: N802
            return 2.0

        def getTxRxResult(self, result: int) -> str:  # noqa: N802
            return {COMM_SUCCESS: "[TxRxResult] Communication success!",
                    COMM_RX_TIMEOUT: "[TxRxResult] There is no status packet!",
                    COMM_TX_FAIL: "[TxRxResult] Failed transmit instruction packet!"}.get(result, f"result {result}")

        def getRxPacketError(self, error: int) -> str:  # noqa: N802
            words = {ERROR_ACCESS: "Access error!", ERROR_DATA_LIMIT: "The data value exceeds the limit value!"}
            return f"[RxPacketError] {words.get(error, f'error {error}')}"

        def ping(self, port: PortHandler, servo_id: int) -> tuple[int, int, int]:
            bus = _bus(port)
            recorder.add("dxl", "ping", (servo_id,), moves=False)
            return bus.ping(servo_id)

        def _read(self, port: PortHandler, servo_id: int, address: int, size: int) -> tuple[int, int, int]:
            bus = _bus(port)
            recorder.add("dxl", "read", (servo_id, address), moves=False)
            return bus.read(servo_id, address, size)

        def read1ByteTxRx(self, port: PortHandler, servo_id: int, address: int) -> tuple[int, int, int]:  # noqa: N802
            return self._read(port, servo_id, address, 1)

        def read2ByteTxRx(self, port: PortHandler, servo_id: int, address: int) -> tuple[int, int, int]:  # noqa: N802
            return self._read(port, servo_id, address, 2)

        def read4ByteTxRx(self, port: PortHandler, servo_id: int, address: int) -> tuple[int, int, int]:  # noqa: N802
            return self._read(port, servo_id, address, 4)

        def _write(self, port: PortHandler, servo_id: int, address: int, size: int, value: int) -> tuple[int, int]:
            bus = _bus(port)
            add(bus, "write", (servo_id, address, int(value)))
            return bus.write(servo_id, address, size, int(value))

        def write1ByteTxRx(self, port: PortHandler, servo_id: int, address: int, value: int) -> tuple[int, int]:  # noqa: N802
            return self._write(port, servo_id, address, 1, value)

        def write2ByteTxRx(self, port: PortHandler, servo_id: int, address: int, value: int) -> tuple[int, int]:  # noqa: N802
            return self._write(port, servo_id, address, 2, value)

        def write4ByteTxRx(self, port: PortHandler, servo_id: int, address: int, value: int) -> tuple[int, int]:  # noqa: N802
            return self._write(port, servo_id, address, 4, value)

        def reboot(self, port: PortHandler, servo_id: int) -> tuple[int, int]:
            bus = _bus(port)
            add(bus, "reboot", (servo_id,))
            return bus.reboot(servo_id)

        def factoryReset(self, port: PortHandler, servo_id: int, option: int) -> tuple[int, int]:  # noqa: N802
            bus = _bus(port)
            add(bus, "factory_reset", (servo_id, option))
            return COMM_SUCCESS, 0

    def PacketHandler(protocol_version: float) -> _Packets:  # noqa: N802
        assert protocol_version == 2.0, "these servos speak protocol 2.0"
        return _Packets()

    class GroupSyncRead:
        def __init__(self, port: PortHandler, packets: _Packets, start_address: int, data_length: int) -> None:
            self.port, self.address, self.length = port, start_address, data_length
            self.ids: list[int] = []
            self.data: dict[int, int] = {}

        def addParam(self, servo_id: int) -> bool:  # noqa: N802
            if servo_id in self.ids:
                return False
            self.ids.append(servo_id)
            return True

        def clearParam(self) -> None:  # noqa: N802
            self.ids, self.data = [], {}

        def txRxPacket(self) -> int:  # noqa: N802
            bus = _bus(self.port)
            recorder.add("dxl", "sync_read", (self.address, tuple(self.ids)), moves=False)
            result, self.data = bus.sync_read(self.address, self.length, self.ids)
            return result

        def isAvailable(self, servo_id: int, address: int, data_length: int) -> bool:  # noqa: N802
            return servo_id in self.data and address == self.address and data_length == self.length

        def getData(self, servo_id: int, address: int, data_length: int) -> int:  # noqa: N802
            return self.data.get(servo_id, 0) if self.isAvailable(servo_id, address, data_length) else 0

    class GroupSyncWrite:
        def __init__(self, port: PortHandler, packets: _Packets, start_address: int, data_length: int) -> None:
            self.port, self.address, self.length = port, start_address, data_length
            self.values: dict[int, int] = {}

        def addParam(self, servo_id: int, data: Sequence[int]) -> bool:  # noqa: N802
            if servo_id in self.values or len(data) > self.length:
                return False
            self.values[servo_id] = sum(int(b) << (8 * i) for i, b in enumerate(data))
            return True

        def clearParam(self) -> None:  # noqa: N802
            self.values = {}

        def txPacket(self) -> int:  # noqa: N802
            bus = _bus(self.port)
            add(bus, "sync_write", (self.address, dict(self.values)))
            return bus.sync_write(self.address, self.length, self.values)

    module = types.ModuleType("dynamixel_sdk")
    for name, value in {
        "PortHandler": PortHandler, "PacketHandler": PacketHandler, "GroupSyncRead": GroupSyncRead,
        "GroupSyncWrite": GroupSyncWrite, "COMM_SUCCESS": COMM_SUCCESS, "COMM_TX_FAIL": COMM_TX_FAIL,
        "COMM_RX_TIMEOUT": COMM_RX_TIMEOUT, "COMM_NOT_AVAILABLE": COMM_NOT_AVAILABLE,
    }.items():
        setattr(module, name, value)
    return module, recorder


def fake_sdk_with_port_guard(buses: Mapping[str, FakeDynamixelBus], recorder: Recorder | None = None) -> tuple[
        types.ModuleType, Recorder]:
    """``fake_sdk_for`` with the maker SDK's port guard (``protocol2_packet_handler.py`` txPacket: "if port.is_using:
    return COMM_PORT_BUSY"): a packet sent while another is under way on its port, from the same thread too, is refused
    and reaches no servo. ``bus.in_packet`` runs inside each packet, where a signal handler runs on a real port."""
    module, recorder = fake_sdk_for(buses, recorder)

    def packet(port: Any, what: str, args: tuple, busy: Any, send: Any) -> Any:
        bus = port.bus if port.is_open else None
        if bus is None:
            return send()                   # the stand-in's own refusal of a port that is not open
        if getattr(port, "is_using", False):
            bus.busy_refusals += 1
            return busy
        port.is_using = True
        try:
            if bus.in_packet is not None:
                bus.in_packet(what, args)
            return send()
        finally:
            port.is_using = False

    packets = type(module.PacketHandler(2.0))

    class GuardedPackets(packets):
        def getTxRxResult(self, result: int) -> str:  # noqa: N802 - the maker's names
            return "[TxRxResult] Port is in use!" if result == COMM_PORT_BUSY else super().getTxRxResult(result)

        def ping(self, port: Any, servo_id: int) -> tuple[int, int, int]:
            return packet(port, "ping", (servo_id,), (0, COMM_PORT_BUSY, 0), lambda: super(
                GuardedPackets, self).ping(port, servo_id))

        def _read(self, port: Any, servo_id: int, address: int, size: int) -> tuple[int, int, int]:
            return packet(port, "read", (servo_id, address), (0, COMM_PORT_BUSY, 0), lambda: super(
                GuardedPackets, self)._read(port, servo_id, address, size))

        def _write(self, port: Any, servo_id: int, address: int, size: int, value: int) -> tuple[int, int]:
            return packet(port, "write", (servo_id, address, int(value)), (COMM_PORT_BUSY, 0), lambda: super(
                GuardedPackets, self)._write(port, servo_id, address, size, value))

        def reboot(self, port: Any, servo_id: int) -> tuple[int, int]:
            return packet(port, "reboot", (servo_id,), (COMM_PORT_BUSY, 0), lambda: super(
                GuardedPackets, self).reboot(port, servo_id))

        def factoryReset(self, port: Any, servo_id: int, option: int) -> tuple[int, int]:  # noqa: N802
            return packet(port, "factory_reset", (servo_id, option), (COMM_PORT_BUSY, 0), lambda: super(
                GuardedPackets, self).factoryReset(port, servo_id, option))

    def PacketHandler(protocol_version: float) -> GuardedPackets:  # noqa: N802
        assert protocol_version == 2.0, "these servos speak protocol 2.0"
        return GuardedPackets()

    class GroupSyncRead(module.GroupSyncRead):
        def txRxPacket(self) -> int:  # noqa: N802
            self.data = {}                  # a refused read leaves no answer of an earlier one
            return packet(self.port, "sync_read", (self.address, tuple(self.ids)), COMM_PORT_BUSY,
                          super().txRxPacket)

    class GroupSyncWrite(module.GroupSyncWrite):
        def txPacket(self) -> int:  # noqa: N802
            return packet(self.port, "sync_write", (self.address, dict(self.values)), COMM_PORT_BUSY,
                          super().txPacket)

    guarded = types.ModuleType("dynamixel_sdk")
    for name in dir(module):
        if not name.startswith("__"):
            setattr(guarded, name, getattr(module, name))
    for name, value in {"PacketHandler": PacketHandler, "GroupSyncRead": GroupSyncRead,
                        "GroupSyncWrite": GroupSyncWrite, "COMM_PORT_BUSY": COMM_PORT_BUSY}.items():
        setattr(guarded, name, value)
    return guarded, recorder


# Each arm as its maker's config files leave it, with the profile bit (Drive Mode bit 2) set, since both makers run
# a time-based profile. Written from those files, not from the driver.

def _interbotix(models: Sequence[int], limits: Mapping[int, tuple[int, int]], reversed_ids: Iterable[int],
                pose: Sequence[float], gripper_mode: int) -> list[FakeServo]:
    """Interbotix X-series arms (``interbotix_xsarm_control/config/<model>.yaml``, ``modes.yaml``): IDs 1 to 9,
    servo 3 shadows 2 and 5 shadows 4; the arm in position mode with a time-based profile, the gripper in PWM."""
    reverse = set(reversed_ids)
    servos = []
    joint_of = {1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 4, 8: 5, 9: None}
    for servo_id in range(1, 10):
        joint = joint_of[servo_id]
        lo, hi = limits.get(servo_id, (0, 4095))
        servos.append(FakeServo(
            id=servo_id, model=models[servo_id - 1], position=float(ticks(pose[joint]) if joint is not None else 2048),
            drive_mode=(1 if servo_id in reverse else 0) | 0b100, operating_mode=gripper_mode if servo_id == 9 else 3,
            secondary_id={3: 2, 5: 4}.get(servo_id, 255), min_position=lo, max_position=hi, return_delay=0,
        ))
    return servos


WX250S_SLEEP = (0.0, -1.80, 1.55, 0.0, 0.8, 0.0)
VX300S_SLEEP = (0.0, -1.85, 1.55, 0.0, 0.8, 0.0)


def wx250s_servos(pose: Sequence[float] = WX250S_SLEEP) -> list[FakeServo]:
    """``wx250s.yaml``: XM430-W350 on 1 to 7, XL430-W250 on 8 and 9; shadows 3 and 5 reversed, and the wrist angle."""
    return _interbotix([1020] * 7 + [1060] * 2, {2: (819, 3345), 3: (819, 3345), 4: (648, 3094), 5: (648, 3094),
                                                 7: (910, 3447)}, (3, 5, 7), pose, 16)


def vx300s_servos(pose: Sequence[float] = VX300S_SLEEP) -> list[FakeServo]:
    """``vx300s.yaml``: XM540-W270 on 1 to 7, XM430-W350 on 8 and 9; the primaries 2 and 4 reversed, the shadows
    not, and the wrist angle."""
    return _interbotix([1120] * 7 + [1020] * 2, {2: (841, 2867), 3: (841, 2867), 4: (898, 3094), 5: (898, 3094),
                                                 7: (830, 3504)}, (2, 4, 7), pose, 16)


# The other X-series arms, each as its config YAML lists its servos (interbotix_xsarm_control/config/<model>.yaml at
# 0bb2b0e6d0e619bff02cf74dbd5af5681dcf80c9, ``motors:``) with the Model Numbers of the maker's servo tables
# (interbotix_xsarms_docs docs/_data/servos_<model>.csv): (ID, Model Number, Drive_Mode, Min and Max Position Limit,
# Secondary_ID), in ID order, the gripper last; and the YAML's sleep_positions, arm joints only. Typed from those
# files, not from the driver.
XL, XM, XM5 = 1060, 1020, 1120
FULL = (0, 4095)
XSARM_ROWS: dict[str, tuple[tuple[int, int, int, tuple[int, int], int], ...]] = {
    "interbotix_px100": ((1, XL, 0, FULL, 255), (2, XL, 1, (784, 3265), 255), (3, XL, 1, (671, 3094), 255),
                         (4, XL, 1, (910, 3447), 255), (5, XL, 0, FULL, 255)),
    "interbotix_px150": ((1, XL, 0, FULL, 255), (2, XL, 0, (762, 3311), 255), (3, XL, 1, (762, 3311), 2),
                         (4, XL, 0, (682, 3129), 255), (5, XL, 1, (682, 3129), 4), (6, XL, 1, (910, 3447), 255),
                         (7, XL, 0, FULL, 255), (8, XL, 0, FULL, 255)),
    "interbotix_rx150": ((1, XM, 0, FULL, 255), (2, XM, 1, (841, 3185), 255), (3, XM, 1, (887, 3129), 255),
                         (4, XL, 1, (910, 3447), 255), (5, XL, 0, FULL, 255), (6, XL, 0, FULL, 255)),
    "interbotix_rx200": ((1, XL, 0, FULL, 255), (2, XM, 0, (819, 3333), 255), (3, XM, 1, (819, 3333), 2),
                         (4, XM, 1, (819, 3106), 255), (5, XL, 1, (910, 3447), 255), (6, XL, 0, FULL, 255),
                         (7, XL, 0, FULL, 255)),
    "interbotix_wx200": ((1, XM, 0, FULL, 255), (2, XM, 0, (819, 3333), 255), (3, XM, 1, (819, 3333), 2),
                         (4, XM, 1, (819, 3106), 255), (5, XM, 1, (910, 3447), 255), (6, XL, 0, FULL, 255),
                         (7, XL, 0, FULL, 255)),
    "interbotix_wx250": ((1, XM, 0, FULL, 255), (2, XM, 0, (819, 3345), 255), (3, XM, 1, (819, 3345), 2),
                         (4, XM, 0, (648, 3094), 255), (5, XM, 1, (648, 3094), 4), (6, XM, 1, (910, 3447), 255),
                         (7, XL, 0, FULL, 255), (8, XL, 0, FULL, 255)),
    "interbotix_vx250": ((1, XM5, 0, FULL, 255), (2, XM5, 1, (887, 3185), 255), (3, XM5, 0, (887, 3185), 2),
                         (4, XM5, 1, (887, 3094), 255), (5, XM, 1, (910, 3447), 255), (6, XM, 0, FULL, 255),
                         (7, XM, 0, FULL, 255)),
    "interbotix_vx300": ((1, XM5, 0, FULL, 255), (2, XM5, 1, (841, 2867), 255), (3, XM5, 0, (841, 2867), 2),
                         (4, XM5, 1, (898, 3094), 255), (5, XM5, 0, (898, 3094), 4), (6, XM5, 1, (830, 3504), 255),
                         (7, XM, 0, FULL, 255), (8, XM, 0, FULL, 255)),
}
XSARM_SLEEP: dict[str, tuple[float, ...]] = {
    "interbotix_px100": (0.0, -1.88, 1.5, 0.8),
    "interbotix_px150": (0.0, -1.80, 1.55, 0.8, 0.0),
    "interbotix_rx150": (0.0, -1.80, 1.55, 0.8, 0.0),
    "interbotix_rx200": (0.0, -1.80, 1.55, 0.8, 0.0),
    "interbotix_wx200": (0.0, -1.88, 1.5, 0.8, 0.0),
    "interbotix_wx250": (0.0, -1.80, 1.55, 0.8, 0.0),
    "interbotix_vx250": (0.0, -1.76, 1.55, 0.8, 0.0),
    "interbotix_vx300": (0.0, -1.85, 1.55, 0.8, 0.0),
}


def xsarm_servos(slug: str, pose: Sequence[float] | None = None) -> list[FakeServo]:
    """One of the other X-series arms as its maker's setup leaves it (``XSARM_ROWS``): the arm in position mode with
    a time-based profile, the gripper in PWM (``modes.yaml``), at ``pose`` (the YAML's sleep pose by default). A
    shadow reads where its primary is."""
    rows = XSARM_ROWS[slug]
    pose = XSARM_SLEEP[slug] if pose is None else pose
    joint_of: dict[int, int] = {}
    joint = 0
    for servo_id, _, _, _, secondary in rows[:-1]:
        if secondary == 255:
            joint_of[servo_id] = joint
            joint += 1
        else:
            joint_of[servo_id] = joint_of[secondary]
    servos = []
    for servo_id, model, drive, (lo, hi), secondary in rows:
        index = joint_of.get(servo_id)
        servos.append(FakeServo(
            id=servo_id, model=model, position=float(ticks(pose[index]) if index is not None else 2048),
            drive_mode=drive | 0b100, operating_mode=16 if servo_id == rows[-1][0] else 3, secondary_id=secondary,
            min_position=lo, max_position=hi, return_delay=0,
        ))
    return servos


OMX_REST = (0.0, -1.57, 1.55, 1.57, 0.0)


def omx_f_servos(pose: Sequence[float] = OMX_REST) -> list[FakeServo]:
    """``omx_f.ros2_control.xacro``: IDs 11 to 16, XL430-W250 on 11 to 13, XL330-M288 on 14 to 16; Drive Mode 4
    (time-based) everywhere; joint 1 in extended position mode (4), joints 2 to 5 in position mode, the gripper in
    current-based position (5); limits on 12 (830 to 3129) and 13 (1024 to 3140)."""
    limits = {12: (830, 3129), 13: (1024, 3140)}
    servos = []
    for index, servo_id in enumerate(range(11, 17)):
        lo, hi = limits.get(servo_id, (0, 4095))
        servos.append(FakeServo(
            id=servo_id, model=1060 if servo_id <= 13 else 1200,
            position=float(ticks(pose[index]) if index < 5 else ticks(0.5)), drive_mode=4,
            operating_mode={11: 4, 16: 5}.get(servo_id, 3), min_position=lo, max_position=hi, return_delay=0,
            velocity_limit=265 if servo_id <= 13 else 445, shutdown=21 if servo_id == 16 else 52,
        ))
    return servos


def open_manipulator_x_servos(pose: Sequence[float] = (0.0, -1.0, 0.7, 0.3)) -> list[FakeServo]:
    """``open_manipulator_x_position.ros2_control.xacro``: IDs 11 to 15, XM430-W350 on all five; the joints in
    position mode (3) with Drive Mode 4 (time-based), the gripper in current-based position (5) with Drive Mode 5
    (reversed, time-based); no position limits. At ``pose`` (the maker's SRDF "home" by default), torque off."""
    return [FakeServo(id=servo_id, model=1020,
                      position=float(ticks(pose[servo_id - 11]) if servo_id <= 14 else 2048),
                      drive_mode=5 if servo_id == 15 else 4, operating_mode=5 if servo_id == 15 else 3,
                      return_delay=0)
            for servo_id in range(11, 16)]


def omx_l_servos(pose: Sequence[float] = (0.0, -1.0, 1.0, 1.0, 0.0)) -> list[FakeServo]:
    """``omx_l.ros2_control.xacro``: IDs 1 to 6, XL330-M288 on 1 to 5 and the XL330-M077 handle on 6 (the maker's
    hardware page); current mode (0) on the joints, the handle in current-based position (5); torque off."""
    return [FakeServo(id=servo_id, model=1190 if servo_id == 6 else 1200,
                      position=float(ticks(pose[servo_id - 1]) if servo_id <= 5 else ticks(0.3)), drive_mode=0,
                      operating_mode=5 if servo_id == 6 else 0, return_delay=0, velocity_limit=445)
            for servo_id in range(1, 7)]


# The Koch v1.1 arms as LeRobot 0.6.1's lerobot-calibrate leaves them (koch_follower.py 116-181, koch_leader.py
# 88-154): every servo in extended position mode (4), Return Delay Time 0, the calibration's Homing Offset and
# position limits, torque off. A LeRobot session's setup leaves the gripper or handle in current-based position mode
# (5) instead (koch_follower.py 175, koch_leader.py 150). Each table is one owner's calibration file:
# (Homing Offset, range_min, range_max, drive_mode) by motor.
KOCH_MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
KOCH_FOLLOWER_CALIBRATION: dict[str, tuple[int, int, int, int]] = {
    "shoulder_pan": (210, 0, 4095, 0), "shoulder_lift": (-340, 1060, 3010, 0), "elbow_flex": (95, 990, 3100, 0),
    "wrist_flex": (-870, 1100, 2990, 0), "wrist_roll": (512, 0, 4095, 0), "gripper": (-128, 1950, 2860, 0),
}
KOCH_LEADER_CALIBRATION: dict[str, tuple[int, int, int, int]] = {
    "shoulder_pan": (-75, 0, 4095, 0), "shoulder_lift": (430, 1010, 3060, 0), "elbow_flex": (-260, 1030, 3020, 1),
    "wrist_flex": (1180, 1120, 2950, 0), "wrist_roll": (-640, 0, 4095, 0), "gripper": (20, 1700, 2400, 0),
}
# LeRobot's half-turn homing: the pose held as every joint's middle reads tick 2047.
LEROBOT_MIDDLE = 2047
# The Operating Modes LeRobot leaves: extended position (4), and current-based position (5) on a gripper or handle
# after a session's setup.
LEROBOT_EXTENDED = 4
LEROBOT_CURRENT_POSITION = 5


def _koch(models: Sequence[int], calibration: Mapping[str, tuple[int, int, int, int]],
          pose: Sequence[float] | None, gripper_mode: int) -> list[FakeServo]:
    servos = []
    for index, name in enumerate(KOCH_MOTORS):
        offset, lo, hi, drive = calibration[name]
        at = LEROBOT_MIDDLE if pose is None else pose[index]
        servos.append(FakeServo(id=index + 1, model=models[index], position=float(at), drive_mode=drive,
                                operating_mode=gripper_mode if name == "gripper" else LEROBOT_EXTENDED,
                                min_position=lo, max_position=hi, return_delay=0, memory={20: offset}))
    return servos


def koch_follower_servos(pose: Sequence[float] | None = None, calibration: Mapping[str, tuple[int, int, int, int]]
                         = KOCH_FOLLOWER_CALIBRATION, *, gripper_mode: int = LEROBOT_EXTENDED) -> list[FakeServo]:
    """The Koch v1.1 follower: XL430-W250 on 1 and 2, XL330-M288 on 3 to 6, at ``pose`` (each servo's reading in
    ticks, its Homing Offset in; LeRobot's middle by default), its gripper in ``gripper_mode``."""
    return _koch([1060, 1060, 1200, 1200, 1200, 1200], calibration, pose, gripper_mode)


def koch_leader_servos(pose: Sequence[float] | None = None, calibration: Mapping[str, tuple[int, int, int, int]]
                       = KOCH_LEADER_CALIBRATION, *, gripper_mode: int = LEROBOT_EXTENDED) -> list[FakeServo]:
    """The Koch v1.1 leader: XL330-M077 on 1 to 6, at ``pose`` (ticks; LeRobot's middle by default), its handle in
    ``gripper_mode``."""
    return _koch([1190] * 6, calibration, pose, gripper_mode)


def lerobot_calibration(calibration: Mapping[str, tuple[int, int, int, int]]) -> dict[str, dict[str, int]]:
    """``calibration`` as LeRobot's calibration file holds it: one entry per motor, its ID and four numbers."""
    return {name: {"id": index + 1, "drive_mode": calibration[name][3], "homing_offset": calibration[name][0],
                   "range_min": calibration[name][1], "range_max": calibration[name][2]}
            for index, name in enumerate(KOCH_MOTORS)}


def write_lerobot_calibration(root: Path, folder: Sequence[str], robot_id: str, calibration: Any) -> Path:
    """Write a calibration file where LeRobot keeps it, ``<root>/<folder>/<robot_id>.json``; ``calibration`` is a
    table of four numbers by motor (as ``KOCH_FOLLOWER_CALIBRATION``), or anything else, written as it is."""
    path = root.joinpath(*folder, f"{robot_id}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = calibration
    if isinstance(calibration, Mapping) and calibration and all(isinstance(v, tuple) for v in calibration.values()):
        entries = lerobot_calibration(calibration)
    path.write_text(json.dumps(entries, indent=4), encoding="utf-8")
    return path


__all__ = [
    "COMM_PORT_BUSY", "fake_sdk_with_port_guard",
    "COMM_RX_TIMEOUT", "COMM_SUCCESS", "ERROR_DATA_LIMIT", "KOCH_FOLLOWER_CALIBRATION", "KOCH_LEADER_CALIBRATION",
    "KOCH_MOTORS", "LEROBOT_CURRENT_POSITION", "LEROBOT_EXTENDED", "LEROBOT_MIDDLE", "OMX_REST", "STILL_TICKS",
    "VX300S_SLEEP", "WX250S_SLEEP", "XSARM_ROWS",
    "XSARM_SLEEP", "FakeDynamixelBus", "FakeServo", "fake_sdk_for", "koch_follower_servos", "koch_leader_servos",
    "lerobot_calibration", "limp_since", "omx_f_servos", "omx_l_servos", "open_manipulator_x_servos",
    "rad", "set_up_as", "ticks", "vx300s_servos", "wx250s_servos", "write_lerobot_calibration", "xsarm_servos",
]
