"""Event topics of ``GET /v0/events`` and the ``?topics=`` filter.

Volatile topics carry ``seq: null``, are never kept for a reconnect, and are dropped for a slow client.
"""

from __future__ import annotations

import re
from fnmatch import fnmatchcase

SYSTEM = "system"
APPS = "apps"
CATALOG = "catalog"
ACCOUNT = "account"
JOBS = "jobs"
ROBOTS = "robots"
CAMERAS = "cameras"
RUNS = "runs"
DRIVERS = "drivers"
CLIPS = "clips"
VIDEO = "video"
RECORDINGS = "recordings"


def run_log(run_id: str) -> str:
    return f"run/{run_id}/log"


def run_telemetry(run_id: str) -> str:
    return f"run/{run_id}/telemetry"


def run_health(run_id: str) -> str:
    return f"run/{run_id}/health"


VOLATILE: tuple[str, ...] = ("run/*/log", "run/*/telemetry", "run/*/health")
DEFAULT_EXCLUDED: tuple[str, ...] = ("run/*",)

MAX_PATTERNS = 32
MAX_PATTERN_LENGTH = 64
_PATTERN_RE = re.compile(rf"[a-z0-9_/*-]{{1,{MAX_PATTERN_LENGTH}}}")


def is_volatile(topic: str) -> bool:
    return any(fnmatchcase(topic, pattern) for pattern in VOLATILE)


def parse_filter(text: str | None) -> tuple[str, ...] | None:
    if text is None or text == "":
        return None
    patterns = text.split(",")
    if len(patterns) > MAX_PATTERNS:
        raise ValueError(f"topics takes at most {MAX_PATTERNS} patterns, got {len(patterns)}")
    for pattern in patterns:
        if not _PATTERN_RE.fullmatch(pattern):
            raise ValueError(
                f"topics: each pattern is 1 to {MAX_PATTERN_LENGTH} characters of a-z 0-9 _ / * -,"
                f" got {pattern[:MAX_PATTERN_LENGTH + 1]!r}"
            )
    return tuple(dict.fromkeys(patterns))


def wanted(topic: str, patterns: tuple[str, ...] | None) -> bool:
    if topic == SYSTEM:
        return True
    if patterns is None:
        return not any(fnmatchcase(topic, pattern) for pattern in DEFAULT_EXCLUDED)
    return any(fnmatchcase(topic, pattern) for pattern in patterns)


__all__ = [
    "ACCOUNT",
    "APPS",
    "CAMERAS",
    "CATALOG",
    "CLIPS",
    "DEFAULT_EXCLUDED",
    "DRIVERS",
    "JOBS",
    "MAX_PATTERNS",
    "MAX_PATTERN_LENGTH",
    "RECORDINGS",
    "ROBOTS",
    "RUNS",
    "SYSTEM",
    "VIDEO",
    "VOLATILE",
    "is_volatile",
    "parse_filter",
    "run_health",
    "run_log",
    "run_telemetry",
    "wanted",
]
