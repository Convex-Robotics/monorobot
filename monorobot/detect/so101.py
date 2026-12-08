"""The SO-101 probe: which arm, if any, is on a serial port. It only reads: no torque, goal or setting changes."""

from __future__ import annotations

import logging
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from monorobot.detect import feetech, serial_open
from monorobot.detect.feetech import FeetechBus
from monorobot.detect.serial_open import PortGone
from monorobot.detect.types import ROBOT_TYPES

log = logging.getLogger("monorobot.detect.so101")

FAMILY = "hf_so101"
FOLLOWER_TYPE = "hf_so101_follower"
LEADER_TYPE = "hf_so101_leader"
# LeKiwi: an SO-101 follower arm (motors 1 to 6) and three wheel motors (7 to 9) on one bus.
LEKIWI_TYPE = "lerobot_lekiwi"
WHEEL_IDS: tuple[int, ...] = (7, 8, 9)


def _role_types_by_model() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for slug, rt in ROBOT_TYPES.items():
        if rt.family == FAMILY and rt.role in ("follower", "leader"):
            out.setdefault(rt.model, {})[rt.role] = slug
    return out


# The SO-100 answers exactly like an SO-101 (same board and motors): only the type asked about tells them apart.
ROLE_TYPES_BY_MODEL: dict[str, dict[str, str]] = _role_types_by_model()

BAUDRATE = 1_000_000
TIMEOUT_S = 0.02

MOTOR_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
ARM_IDS: tuple[int, ...] = (1, 2, 3, 4, 5)     # the gripper is motor 6
MODEL = feetech.STS3215_MODEL

FOLLOWER_MIN_VOLTS = 9.0
LEADER_MAX_VOLTS = 7.0
FOLLOWER_P = 16      # lerobot's SOFollower.configure() writes it to every motor; it stays in EEPROM
FACTORY_P = 32       # the STS3215's default; lerobot's SOLeader.configure() leaves it

# One READ covers Model_Number through Present_Temperature.
_FULL = (3, 61)
_SPLIT = ((3, 22), (40, 24))

ROLES = ("follower", "leader", "unsure")
RULES = ("volts", "p_coef", "torque")
REASONS = ("no_answer", "not_so101", "incomplete")

Opener = Callable[[str, int, float], Any]


@dataclass(frozen=True)
class Motor:
    """What one motor said: ``volts`` in volts, ``torque`` 0 or 1, ``pos`` in raw steps (0 to 4095)."""

    id: int
    model: int
    volts: float
    p_coef: int
    torque: int
    pos: int
    temp_c: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "model": self.model, "volts": self.volts, "p_coef": self.p_coef,
            "torque": self.torque, "pos": self.pos, "temp_c": self.temp_c,
        }


@dataclass(frozen=True)
class ProbeResult:
    port: str
    family: str
    ok: bool | None
    role: str | None = None
    type: str | None = None
    rule: str | None = None
    motors: tuple[Motor, ...] = ()
    missing: tuple[int, ...] = ()
    volts: float | None = None
    reason: str | None = None
    models: tuple[int, ...] = ()
    wheels: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "port": self.port,
            "family": self.family,
            "ok": self.ok,
            "role": self.role,
            "type": self.type,
            "rule": self.rule,
            "motors": [m.to_dict() for m in self.motors],
            "missing": list(self.missing),
            "volts": self.volts,
        }
        if self.ok is False:
            out["reason"] = self.reason
            if self.reason == "not_so101":
                out["models"] = list(self.models)
                if self.wheels:
                    out["wheels"] = list(self.wheels)
        return out


def has_probe(slug: str) -> bool:
    rt = ROBOT_TYPES.get(slug)
    return rt is not None and rt.family == FAMILY


def role_type(role: str | None, like: str | None = None) -> str | None:
    """The ``role`` type of the same model as type ``like``; the SO-101's when ``like`` names no model here."""
    rt = ROBOT_TYPES.get(like) if like is not None else None
    types = ROLE_TYPES_BY_MODEL.get(rt.model if rt is not None else "SO-101", ROLE_TYPES_BY_MODEL["SO-101"])
    return types.get(role or "")


def probe(port: str, *, type: str | None = None, open_serial: Opener | None = None) -> ProbeResult:
    """Ask the motors on ``port`` which robot they are, writing nothing.

    A ``type`` whose family has no probe answers ``ok: None`` without opening the port. Raises ``ValueError`` for an
    unknown type, the ``serial_open`` errors, and ``PortGone`` when the device vanishes during the probe.
    """
    if type is not None:
        rt = ROBOT_TYPES.get(type)
        if rt is None:
            raise ValueError(f"unknown robot type {type!r}")
        if rt.family != FAMILY:
            return ProbeResult(port=port, family=rt.family, ok=None, type=type)
    opener = open_serial if open_serial is not None else serial_open.open_quiet
    started = time.monotonic()
    ser = opener(port, BAUDRATE, TIMEOUT_S)
    try:
        bus = FeetechBus(ser)
        motors, missing = read_motors(bus)
        wheels = ping_wheels(bus) if _a_whole_arm(motors, missing) else []
    except OSError as exc:      # serial.SerialException too: pyserial's "returned no data" is an unplug
        raise PortGone(port, serial_open.gone_message(port)) from exc
    finally:
        try:
            ser.close()
        except Exception:  # noqa: BLE001 - the answer is already read
            log.debug("closing %s after the probe failed", port, exc_info=True)
    result = decide(port, motors, missing, wheels, lekiwi=type == LEKIWI_TYPE)
    if type is not None and result.type is not None:
        result = replace(result, type=role_type(result.role, type))
    log.debug(
        "probe %s: %s in %.0f ms", port,
        result.role if result.ok else result.reason, (time.monotonic() - started) * 1000,
    )
    return result


def read_motors(bus: FeetechBus) -> tuple[list[Motor], list[int]]:
    motors: list[Motor] = []
    missing: list[int] = []
    for motor_id in MOTOR_IDS:
        motor = read_motor(bus, motor_id)
        if motor is None:
            missing.append(motor_id)
        else:
            motors.append(motor)
    return motors, missing


def _a_whole_arm(motors: list[Motor], missing: list[int]) -> bool:
    return bool(motors) and not missing and all(m.model == MODEL for m in motors)


def ping_wheels(bus: FeetechBus) -> list[int]:
    """The wheel motors that answer a ping. A ping reads and writes no register."""
    return [motor_id for motor_id in WHEEL_IDS if bus.ping(motor_id)]


def read_motor(bus: FeetechBus, motor_id: int) -> Motor | None:
    table: dict[int, int] = {}
    data = bus.read(motor_id, *_FULL)
    if data is not None:
        table.update(enumerate(data, start=_FULL[0]))
    elif bus.ping(motor_id):
        # Some motors refuse the long read but answer it in two parts.
        for address, length in _SPLIT:
            part = bus.read(motor_id, address, length)
            if part is None:
                log.debug("motor %d answers a ping but not a read at %d", motor_id, address)
                return None
            table.update(enumerate(part, start=address))
    else:
        return None
    return _decode(motor_id, table)


def _decode(motor_id: int, table: dict[int, int]) -> Motor:
    def reg(register: tuple[int, int]) -> int:
        address, size = register
        return table[address] if size == 1 else table[address] | (table[address + 1] << 8)

    return Motor(
        id=motor_id,
        model=reg(feetech.MODEL_NUMBER),
        volts=reg(feetech.PRESENT_VOLTAGE) / 10,
        p_coef=reg(feetech.P_COEFFICIENT),
        torque=reg(feetech.TORQUE_ENABLE),
        pos=feetech.sign_magnitude(reg(feetech.PRESENT_POSITION), 15),
        temp_c=reg(feetech.PRESENT_TEMPERATURE),
    )


def decide(port: str, motors: list[Motor], missing: list[int], wheels: Sequence[int] = (), *,
           lekiwi: bool = False) -> ProbeResult:
    """With ``lekiwi``, the arm is a LeKiwi's follower and each wheel motor that did not answer is missing."""
    motors = sorted(motors, key=lambda m: m.id)
    volts = round(statistics.median(m.volts for m in motors), 1) if motors else None
    common = {"port": port, "family": FAMILY, "motors": tuple(motors), "missing": tuple(missing), "volts": volts}
    if not motors:
        return ProbeResult(ok=False, reason="no_answer", **common)
    others = sorted({m.model for m in motors if m.model != MODEL})
    if others:
        return ProbeResult(ok=False, reason="not_so101", models=tuple(others), **common)
    if missing:
        return ProbeResult(ok=False, reason="incomplete", **common)
    role, rule = role_of(motors, volts)
    if lekiwi:
        absent = tuple(motor_id for motor_id in WHEEL_IDS if motor_id not in wheels)
        if absent:
            return ProbeResult(ok=False, reason="incomplete", **{**common, "missing": absent})
        return ProbeResult(ok=True, role="follower", type=LEKIWI_TYPE, rule=rule if role == "follower" else None,
                           wheels=tuple(wheels), **common)
    if wheels:
        # Wheels beside the arm: not a lone SO-101 arm, so nothing is offered.
        return ProbeResult(ok=False, reason="not_so101", wheels=tuple(wheels), **common)
    slug = {"follower": FOLLOWER_TYPE, "leader": LEADER_TYPE}.get(role)
    return ProbeResult(ok=True, role=role, type=slug, rule=rule, **common)


def role_of(motors: list[Motor], volts: float) -> tuple[str, str | None]:
    """``(role, rule)`` for six SO-101 motors whose median supply reads ``volts``.

    A never-run follower on 5 V reads like a leader (P 32, torque off) until a run sets its P to 16. A leader holding
    with torque on is unsure, never follower: a leader driven as a follower would move.
    """
    arm = [m for m in motors if m.id in ARM_IDS]
    torque_on = any(m.torque for m in motors)
    leader_like = volts <= LEADER_MAX_VOLTS and bool(arm) and all(m.p_coef == FACTORY_P for m in arm)
    if volts >= FOLLOWER_MIN_VOLTS:
        return "follower", "volts"
    if arm and all(m.p_coef == FOLLOWER_P for m in arm):
        return "follower", "p_coef"
    if torque_on:
        if leader_like:
            return "unsure", None
        return "follower", "torque"
    if leader_like:
        return "leader", "volts"
    return "unsure", None


__all__ = [
    "ARM_IDS",
    "BAUDRATE",
    "FAMILY",
    "FOLLOWER_TYPE",
    "LEADER_TYPE",
    "LEKIWI_TYPE",
    "MOTOR_IDS",
    "REASONS",
    "ROLES",
    "ROLE_TYPES_BY_MODEL",
    "RULES",
    "TIMEOUT_S",
    "WHEEL_IDS",
    "Motor",
    "ProbeResult",
    "decide",
    "has_probe",
    "ping_wheels",
    "probe",
    "read_motor",
    "read_motors",
    "role_of",
    "role_type",
]
