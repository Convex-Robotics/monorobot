"""A simulated arm's state file, ``~/.monorobot/sim/<robot_id>.json``, for every simulated arm.

The adapter and serve both write it, each only its own fields, under ``fcntl.flock`` on ``<file>.lock``.
``monorobot.hal.adapters.sim_so101._state`` is this same module, under the name it had first.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from monorobot.fileio import write_private_atomic
from monorobot.paths import ensure_private_dir, monorobot_home

logger = logging.getLogger(__name__)

SCHEMA = "monorobot-sim/1"
SERVE_FIELDS: tuple[str, ...] = ("connected", "powered", "calibrated_at")
ADAPTER_FIELDS: tuple[str, ...] = ("type", "joints_deg", "gripper", "torque", "held")
_FIELD_ORDER = ("schema", *ADAPTER_FIELDS, *SERVE_FIELDS, "updated_at")

_ROBOT_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def default_state_dir() -> Path:
    return monorobot_home() / "sim"


def state_path(robot_id: str, state_dir: Path | str | None = None) -> Path:
    if not isinstance(robot_id, str) or not _ROBOT_ID_RE.fullmatch(robot_id):
        raise ValueError(f"robot_id must be 1 to 64 letters, digits, _ or -, got {robot_id!r}")
    folder = Path(state_dir).expanduser() if state_dir is not None else default_state_dir()
    return folder / f"{robot_id}.json"


def read_state(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logger.warning("sim: ignoring the unreadable state file %s: %s", path, exc)
        return None
    if not isinstance(data, dict):
        logger.warning("sim: ignoring the state file %s: not a JSON object", path)
        return None
    return data


def lock_path(path: Path) -> Path:
    return path.with_name(path.name + ".lock")


@contextlib.contextmanager
def locked(path: Path) -> Iterator[None]:
    ensure_private_dir(path.parent)
    fd = os.open(lock_path(path), os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)   # closing releases the lock


def update_state(path: Path, fields: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``fields`` into the state file under its lock, and return everything written."""
    with locked(path):
        merged: dict[str, Any] = dict(read_state(path) or {})
        merged.update(fields)
        merged["schema"] = SCHEMA
        merged.setdefault("connected", True)
        merged.setdefault("calibrated_at", None)
        merged["updated_at"] = time.time_ns() // 1_000_000
        ordered = {key: merged[key] for key in _FIELD_ORDER if key in merged}
        ordered.update((key, value) for key, value in merged.items() if key not in ordered)
        write_private_atomic(path, json.dumps(ordered) + "\n")
    return ordered


__all__ = [
    "ADAPTER_FIELDS",
    "SCHEMA",
    "SERVE_FIELDS",
    "default_state_dir",
    "lock_path",
    "locked",
    "read_state",
    "state_path",
    "update_state",
]
