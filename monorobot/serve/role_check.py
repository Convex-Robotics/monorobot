"""Port checks before a run, and the role re-check before a run or a calibrate.

A board with no USB serial number is known by its USB socket, so two such boards swapped between sockets
would take each other's robot. Its role is probed, read only.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from monorobot.detect import so101
from monorobot.detect.access import denied_errno
from monorobot.detect.ports import Port
from monorobot.detect.serial_open import PortBusy, PortDenied, PortError, held_by_another, open_quiet, port_error
from monorobot.detect.so101 import ProbeResult
from monorobot.detect.store import StoredRobot
from monorobot.detect.watcher import detection
from monorobot.serve.api import ApiError
from monorobot.serve.robots import RobotsService, arm_view, arm_word, port_denied

log = logging.getLogger("monorobot.serve")

LOCATION_PREFIX = "usb-loc-"
ROLE_TYPES = {"follower": so101.FOLLOWER_TYPE, "leader": so101.LEADER_TYPE}
PORT_BUSY_MESSAGE = "Another program is using this USB port."

Opener = Callable[[str, int, float], Any]


def port_busy_message(robot: StoredRobot) -> str:
    return f"Another program is using {robot.name}'s USB port. Quit it, then try again."


def holder_info(exc: BaseException) -> dict[str, Any]:
    holders = getattr(exc, "holders", ()) or ()
    return {"program": holders[0].program, "pid": holders[0].pid} if holders else {}


def needs_role_check(robot: StoredRobot) -> bool:
    return (
        robot.via == "usb" and bool(robot.port) and robot.id.startswith(LOCATION_PREFIX)
        and so101.has_probe(robot.type)
    )


def contradicts(robot_type: str, role: str | None) -> bool:
    """An SO-100 is held to SO-100 types."""
    wanted = so101.role_type(role, robot_type) if role in ROLE_TYPES else None
    return wanted is not None and wanted != robot_type


def role_refusal(robot: StoredRobot, role: str | None) -> ApiError:
    return ApiError(
        409, "robot_needs_setup", f"Tell us whether {robot.name} is the follower or the leader first.",
        f"{robot.id}: its motors answer as a {role}, but it is saved as {robot.type}",
        info={"robot_id": robot.id, "reason": "role"},
    )


def arm_role_refusal(robot: StoredRobot, setting: str, role: str | None) -> ApiError:
    return ApiError(
        409, "robot_needs_setup",
        f"{robot.name}'s {arm_word(setting)} arm answers as a {role}. Check which arm is plugged in.",
        f"{robot.id}: its {setting} answers as a {role}, but the set is {robot.type}",
        info={"robot_id": robot.id, "reason": "role", "setting": setting},
    )


class PortChecks:
    def __init__(self, robots: RobotsService, *, open_serial: Opener | None = None) -> None:
        self._robots = robots
        self._open = open_serial if open_serial is not None else open_quiet

    def port_free(self, device: str) -> bool:
        """Raises ``PortBusy`` when the holders are known, and ``PortDenied`` when this account may not open it."""
        with self._robots.port_lock(device):
            # A program that opened the port without a lock (plain lerobot, a serial terminal) is invisible to
            # ``flock``, so its holders are looked up first.
            held = held_by_another(device)
            if held is not None:
                log.info("%s is held by %s: not free for a run", device, held)
                raise held
            try:
                port = self._open(device, so101.BAUDRATE, so101.TIMEOUT_S)
            except PortDenied:
                raise
            except PortBusy as exc:
                if exc.holders:
                    raise
                log.info("%s can't be opened for a run: %s", device, exc)
                return False
            except (PortError, OSError) as exc:
                if isinstance(exc, OSError) and denied_errno(exc):
                    raise port_error(device, exc) from exc
                log.info("%s can't be opened for a run: %s", device, exc)
                return False
            try:
                port.close()
            except Exception:  # noqa: BLE001 - the port opened, which is all this asks
                log.debug("closing %s after the port check failed", device, exc_info=True)
        return True

    def probe_and_note_role(self, robot: StoredRobot) -> str | None:
        """The role the motors answer with, or None without a definite answer.

        A role that contradicts the stored type is first stored as detection role ``unsure``.
        Raises ``serial_open.PortError`` when the port can't be opened.
        """
        if not needs_role_check(robot):
            return None
        device = str(robot.port)
        with self._robots.port_lock(device):
            result = so101.probe(device, open_serial=self._open)
        if result.ok is not True or result.role not in ROLE_TYPES:
            log.info("robot %s: the role re-check found no definite role (%s)", robot.id,
                     result.role if result.ok else result.reason)
            return None
        if contradicts(robot.type, result.role):
            self._store_unsure_and_refresh(robot, result)
        return result.role

    def recheck_role(self, robot: StoredRobot) -> None:
        if not needs_role_check(robot):
            return
        try:
            role = self.probe_and_note_role(robot)
        except PortDenied as exc:
            raise port_denied(robot, f"{robot.id}: {exc}") from exc
        except PortError as exc:
            raise ApiError(409, "port_busy", PORT_BUSY_MESSAGE, f"{robot.id}: {exc}",
                           info={"robot_id": robot.id, **holder_info(exc)}) from exc
        if contradicts(robot.type, role):
            raise role_refusal(robot, role)

    def recheck_set_role(self, robot: StoredRobot, setting: str) -> None:
        """Nothing is stored: a set's type is the user's."""
        arm = arm_view(robot, setting)
        if not needs_role_check(arm):
            return
        info = {"robot_id": robot.id, "setting": setting}
        try:
            with self._robots.port_lock(str(arm.port)):
                result = so101.probe(str(arm.port), open_serial=self._open)
        except PortDenied as exc:
            denied = port_denied(robot, f"{robot.id}: {exc}", arm.port)
            raise ApiError(denied.status, denied.code, denied.message, denied.detail,
                           info={**(denied.info or {}), **info}) from exc
        except PortError as exc:
            raise ApiError(409, "port_busy", PORT_BUSY_MESSAGE, f"{robot.id}: {exc}",
                           info={**info, **holder_info(exc)}) from exc
        role = result.role if result.ok is True and result.role in ROLE_TYPES else None
        if contradicts(arm.type, role):
            raise arm_role_refusal(robot, setting, role)

    def _store_unsure_and_refresh(self, robot: StoredRobot, result: ProbeResult) -> None:
        usb = robot.usb or {}
        port = Port(
            device=str(robot.port), vid=usb.get("vid"), pid=usb.get("pid"),
            serial_number=usb.get("serial_number"), location=usb.get("location"),
        )
        found = {**detection(port, result), "role": "unsure", "rule": None}
        try:
            self._robots.store.update(robot.id, detection=found, role_source="probe")
        except KeyError:
            return
        except OSError as exc:
            log.warning("could not save robots.json after the role re-check of %s: %s", robot.id, exc)
        log.warning(
            "robot %s answers as a %s (%s), but it is saved as %s; asking which it is",
            robot.id, result.role, result.rule, robot.type,
        )
        self._robots.refresh(robot.id)


__all__ = [
    "LOCATION_PREFIX",
    "arm_role_refusal",
    "PORT_BUSY_MESSAGE",
    "ROLE_TYPES",
    "PortChecks",
    "contradicts",
    "holder_info",
    "needs_role_check",
    "port_busy_message",
    "role_refusal",
]
