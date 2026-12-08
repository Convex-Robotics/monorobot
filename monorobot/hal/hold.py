"""Robots that hold where they are after a Stop, the hold records, and the client of a holding driver.

An SO-101's servos keep their torque on by themselves once its driver ends; a motor that turns itself off when
commands stop needs its driver to stay alive, holding, after its app ends (``HOLD_NEEDS_THE_PROCESS``).
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

logger = logging.getLogger(__name__)

# The longest a driver's lower_to_rest() may take from any pose in range.
HOLD_LOWER_MOST_S = 90.0
# Must stay above HOLD_LOWER_MOST_S.
HELD_LOWER_TIMEOUT_S = 120.0
RELEASE_TIMEOUT_S = 5.0
PING_TIMEOUT_S = 1.0
STOP_TIMEOUT_S = 0.5

HOLD_SCHEMA = "monorobot-hold/1"
HOLDS_DIR = "holds"
HOLD_ENDS = ("lowered", "released")
ENDED_KEEP_S = 60.0

HOLD_WORDS: dict[str, str] = {
    "holding_label": (
        "A Stop holds the arm where it is while this computer and its driver keep running. If either stops, or "
        "the robot's cable is unplugged, the arm falls. Keep it over a clear area."
    ),
    "release_title": "Release {robot}?",
    "release_body": "The arm will drop. Support it first.",
    "release_button": "Release",
    "release_ask": "The arm will drop. Support it first. Release it now?",
    "driver": (
        "{slug}: holding where it stopped after the app ended. The hold lasts while this computer and this driver "
        "keep running; lower it or release it to end it."
    ),
    "app_end": (
        "{slug} holds where it stopped while this computer and its driver keep running. To lower it: monorobot "
        "robot lower {slug}. To release it (it drops): monorobot robot release {slug}."
    ),
    "run_end": "Holding where it stopped while this computer and its driver keep running.",
    "lost": "{robot}'s driver ended, so its motors turned off and the arm dropped.",
    "serve_end": (
        "{robot} keeps holding after Robot App Store closes, only while this computer stays awake and on. If it "
        "sleeps or shuts down, the arm drops."
    ),
    "signal_release": (
        "{slug}: asked to end while it held the arm, so its motors were turned off and the arm dropped."
    ),
    "cli_stopped": "Stopped: the arm holds where it stopped.",
    "cli_not_lowered": (
        "The arm could not be lowered, so it holds where it is. The driver's log says why: {log_path}."
    ),
    "quit_line": (
        "{robot} keeps holding after you quit only while this computer stays awake and on. If it sleeps or shuts "
        "down, the arm drops."
    ),
}

# The same pattern as serve's direct Stop; hal does not import serve.
_ENDPOINT_RE = re.compile(r"tcp://(?:127\.0\.0\.1|localhost):[0-9]{1,5}|ipc:///[^\s]{1,1000}")
_SLUG_RE = re.compile(r"[a-z0-9_]{1,64}")


class HoldsAtStop:
    """A robot that holds where it is after a Stop (``stop_effect = "holds"``). Attributes only.

    With ``HOLD_NEEDS_THE_PROCESS`` the class defines ``disconnect()`` (after a Stop it moves nothing and leaves the
    motors on), ``lower_to_rest() -> bool`` (runs while latched, ends within ``HOLD_LOWER_MOST_S``) and
    ``release()`` (motors off, never raises, safe to repeat). A class with ``LOWER`` ("release" or "hold") never sets
    both; its ``lower_to_rest()`` runs on a driver whose ``connect()`` moved nothing, plans its path
    (``hal.rest_path``), moves slowly to rest, then turns the motors off and reads them back (only with no Stop since
    the move began) or keeps them on. It always closes its connection, ends within ``LOWER_MOST_S``, and on False
    sets ``lower_words``, a sentence for a person, never an exception's text, and ``motors_unreachable = True`` or
    ``partly_released = True`` where they apply.
    No Stop, during a lower included, turns torque off, cuts power or releases a brake. A lower called after a Stop
    sends nothing; on an arm found limp it writes nothing before its path is planned. No app can call
    ``lower_to_rest`` or ``release``: the driver refuses them over the app's RPC.
    """

    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = False
    LOWER: ClassVar[str | None] = None
    LOWER_MOST_S: ClassVar[float] = 30.0
    # How far every checked frame stays above the root plane on the way to rest, in metres.
    LOWER_CLEARANCE_M: ClassVar[float] = 0.01


def hold_dir() -> Path:
    from monorobot.paths import ensure_private_dir, monorobot_home

    folder = ensure_private_dir(monorobot_home() / HOLDS_DIR)
    try:
        os.chmod(folder, 0o700)
    except OSError:
        pass
    return folder


def hold_record_path(pid: int) -> Path:
    return hold_dir() / f"{pid}.json"


def hold_log_path(pid: int) -> Path:
    """Where a holding driver's output goes once its app has ended."""
    return hold_dir() / f"{pid}.log"


def is_local_endpoint(endpoint: object) -> bool:
    """True for a driver endpoint on this computer: ``tcp://127.0.0.1:<port>``, ``tcp://localhost:<port>``, ipc."""
    return isinstance(endpoint, str) and _ENDPOINT_RE.fullmatch(endpoint) is not None


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


@dataclass(frozen=True)
class HoldRecord:
    """A driver holding an arm with no app: its process, its robot type and its command endpoint."""

    pid: int
    robot: str
    cmd: str
    tel: str | None
    run_id: str | None
    since_ms: int
    # Set once the driver lowered or released the arm itself, just before it exits; None while it holds.
    ended: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema": HOLD_SCHEMA, "pid": self.pid, "robot": self.robot, "cmd": self.cmd, "tel": self.tel,
            "run_id": self.run_id, "since_ms": self.since_ms,
        }
        if self.ended is not None:
            data["ended"] = self.ended
        return data

    @classmethod
    def from_dict(cls, data: Any) -> HoldRecord | None:
        """None for anything that is not a hold record of this schema."""
        if not isinstance(data, dict) or data.get("schema") != HOLD_SCHEMA:
            return None
        pid, robot, cmd = data.get("pid"), data.get("robot"), data.get("cmd")
        tel, run_id, since = data.get("tel"), data.get("run_id"), data.get("since_ms")
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            return None
        if not isinstance(robot, str) or _SLUG_RE.fullmatch(robot) is None:
            return None
        if not isinstance(cmd, str) or (tel is not None and not isinstance(tel, str)):
            return None
        if run_id is not None and not isinstance(run_id, str):
            return None
        if not isinstance(since, int) or isinstance(since, bool):
            return None
        ended = data.get("ended")
        if ended is not None and ended not in HOLD_ENDS:
            return None
        return cls(pid=pid, robot=robot, cmd=cmd, tel=tel, run_id=run_id, since_ms=since, ended=ended)


def write_hold_record(record: HoldRecord) -> Path:
    from monorobot.fileio import write_private_atomic

    path = hold_record_path(record.pid)
    write_private_atomic(path, json.dumps(record.to_dict(), indent=2) + "\n")
    return path


def mark_hold_ended(record: HoldRecord, how: str) -> None:
    """Mark the record ``"lowered"`` or ``"released"`` before the driver exits, so serve tells it from a death.

    The marked record stays for ``ENDED_KEEP_S`` and is no longer a live hold.
    """
    from dataclasses import replace

    try:
        write_hold_record(replace(record, ended=how))
    except OSError as exc:
        logger.warning("could not mark the hold record of process %d as ended: %s", record.pid, exc)
        remove_hold_record(record.pid)


def take_hold_end(pid: int) -> str | None:
    """How the driver of process ``pid`` ended its hold itself (``"lowered"`` or ``"released"``), once its process
    is gone; the marked record is removed. None when it did not mark one: it died holding."""
    try:
        record = HoldRecord.from_dict(json.loads(hold_record_path(pid).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None
    if record is None or record.pid != pid or record.ended is None:
        return None
    if not pid_alive(pid):
        remove_hold_record(pid)
    return record.ended


def remove_hold_record(pid: int) -> None:
    try:
        hold_record_path(pid).unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("could not remove the hold record of process %d: %s", pid, exc)


def read_hold_records() -> list[HoldRecord]:
    """The hold records of live processes that still hold, oldest first; a dead process's record is removed.

    A record whose command endpoint is not on this computer is skipped.
    """
    try:
        folder = hold_dir()
        paths = sorted(folder.glob("*.json"))
    except OSError as exc:
        logger.warning("could not read the hold records: %s", exc)
        return []
    found: list[HoldRecord] = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        record = HoldRecord.from_dict(data)
        if record is None or path.stem != str(record.pid):
            continue
        if not is_local_endpoint(record.cmd):
            logger.warning("hold record %s names a driver that is not on this computer; it is skipped", path.name)
            continue
        if record.ended is not None:
            if not pid_alive(record.pid) and _age_s(path) > ENDED_KEEP_S:
                remove_hold_record(record.pid)
            continue
        if not pid_alive(record.pid):
            remove_hold_record(record.pid)
            continue
        found.append(record)
    found.sort(key=lambda r: (r.since_ms, r.pid))
    return found


def _age_s(path: Path) -> float:
    try:
        return time.time() - path.stat().st_mtime
    except OSError:
        return 0.0


_ALIVE_CHECK_S = 0.5


class DriverNotAnswered(TimeoutError):
    """The holding driver did not answer in time."""


class HeldDriver:
    """A client of one holding driver. Each call uses a socket of its own, so ``stop()`` reaches the driver while
    ``lower()`` waits for its answer on another thread."""

    def __init__(self, record: HoldRecord) -> None:
        self.record = record
        self._ids = itertools.count(1)
        self._ctx: Any = None
        self._closed = False

    def _context(self) -> Any:
        import zmq

        if self._ctx is None:
            self._ctx = zmq.Context()
        return self._ctx

    def _call(self, method: str, timeout_s: float) -> Any:
        """``DriverNotAnswered`` when no answer comes in time or the process ends; ``RuntimeError`` on an error."""
        import zmq

        from monorobot.hal.rpc_protocol import Request, decode_response, encode_request

        if self._closed:
            raise RuntimeError("this hold client is closed")
        sock = self._context().socket(zmq.DEALER)
        sock.setsockopt(zmq.LINGER, 0)
        try:
            sock.connect(self.record.cmd)
            req_id = next(self._ids)
            sock.send(encode_request(Request(id=req_id, method=method, args=[], kwargs={})))
            deadline = time.monotonic() + timeout_s
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise DriverNotAnswered(f"the driver of {self.record.robot} did not answer {method}")
                if not sock.poll(max(1, int(min(remaining, _ALIVE_CHECK_S) * 1000))):
                    if not pid_alive(self.record.pid):
                        raise DriverNotAnswered(f"the driver of {self.record.robot} ended before it answered {method}")
                    continue
                response = decode_response(sock.recv())
                if response.id != req_id:
                    continue
                if not response.ok:
                    raise RuntimeError(str(response.error or "failed").splitlines()[0])
                return response.result
        finally:
            sock.close(linger=0)

    def ping(self, timeout_s: float = PING_TIMEOUT_S) -> dict[str, Any] | None:
        """The driver's ping answer, only when it says it holds, for this robot type and this process."""
        try:
            answer = self._call("_ping", timeout_s)
        except Exception:  # noqa: BLE001 - any failure is no answer
            return None
        if (not isinstance(answer, dict) or answer.get("holding") is not True
                or answer.get("robot") != self.record.robot or answer.get("pid") != self.record.pid):
            return None
        return answer

    def lower(self, timeout_s: float) -> bool:
        """Ask the driver to lower the arm to rest and turn its motors off. True once it has; False when it says it
        did not, so it holds. Raises ``DriverNotAnswered`` when no answer comes (the driver may have ended, and its
        arm with it), ``RuntimeError`` when it refuses (another lower is under way)."""
        from monorobot.hal.rpc_protocol import HOLD_LOWER_METHOD

        return self._call(HOLD_LOWER_METHOD, timeout_s) is True

    def release(self, timeout_s: float) -> None:
        """Ask the driver to turn the motors off now. Raises ``DriverNotAnswered`` when it does not answer."""
        from monorobot.hal.rpc_protocol import HOLD_RELEASE_METHOD

        self._call(HOLD_RELEASE_METHOD, timeout_s)

    def stop(self) -> None:
        """Send ``emergency_stop``: the arm holds where it is, and a lower in progress ends. Never raises."""
        try:
            self._call("emergency_stop", STOP_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001
            logger.warning("a stop did not reach the driver of %s: %s", self.record.robot, exc)

    def close(self) -> None:
        self._closed = True
        ctx, self._ctx = self._ctx, None
        if ctx is not None:
            try:
                ctx.term()
            except Exception:  # noqa: BLE001
                pass


_warned_slugs: set[str] = set()


def hold_needs_the_process(slug: str) -> bool:
    """Whether the hold of robot type ``slug`` needs its driver's process. False on any import error (logged once).

    For the terminal's messages only: serve decides by the live hold record, never by importing a driver.
    """
    from monorobot.hal.registry import get_adapter_class

    try:
        cls = get_adapter_class(slug)
    except Exception as exc:  # noqa: BLE001
        if slug not in _warned_slugs:
            _warned_slugs.add(slug)
            logger.warning("could not load the driver of %s to read how it holds: %s", slug, exc)
        return False
    return getattr(cls, "HOLD_NEEDS_THE_PROCESS", False) is True


__all__ = [
    "HELD_LOWER_TIMEOUT_S",
    "HOLDS_DIR",
    "ENDED_KEEP_S",
    "HOLD_ENDS",
    "HOLD_LOWER_MOST_S",
    "HOLD_SCHEMA",
    "HOLD_WORDS",
    "PING_TIMEOUT_S",
    "RELEASE_TIMEOUT_S",
    "DriverNotAnswered",
    "HeldDriver",
    "HoldRecord",
    "HoldsAtStop",
    "hold_dir",
    "hold_log_path",
    "hold_needs_the_process",
    "hold_record_path",
    "is_local_endpoint",
    "mark_hold_ended",
    "pid_alive",
    "read_hold_records",
    "remove_hold_record",
    "take_hold_end",
    "write_hold_record",
]
