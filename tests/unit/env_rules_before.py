"""The env builder's robot rules as they were before they were read from the declarations, copied as they stood.

Tests compare the rules of today against these, so that today's robots are proven to install exactly what they
installed before on macOS and Linux. Never change a value here to make a test pass.
"""

from __future__ import annotations

from collections.abc import Iterable

from monorobot.robot_types._schema import platform_key

# One rule for every robot extra: the free bytes before the first env of any robot driver.
DISK_NEEDED: dict[tuple[str, str], int] = {
    ("Darwin", "arm64"): 3 * 1024**3,
    ("Linux", "x86_64"): 3 * 1024**3,
}
DISK_UNMEASURED = 7 * 1024**3
# The same on every OS.
BUILD_EXCEPTIONS: dict[str, tuple[str, ...]] = {
    "hf_so101": ("feetech-servo-sdk",),
    "hf_so101_ik": ("feetech-servo-sdk",),
}
# serve/driver_python.py's map, typed by hand.
DRIVER_PACKAGES: dict[str, str] = {"hf_so101": "lerobot"}


def disk_needed(system: str, machine: str) -> int:
    return DISK_NEEDED.get(platform_key(system, machine), DISK_UNMEASURED)


def robot_extras(slugs: Iterable[str]) -> set[str]:
    """The extras an app's robot types gave its environment: every type's extra, on every OS."""
    from monorobot.detect.types import ROBOT_TYPES

    return {rt.extra for slug in slugs if (rt := ROBOT_TYPES.get(slug)) is not None and rt.extra}


def build_exceptions(extras: Iterable[str]) -> list[str]:
    return sorted({pkg for extra in extras for pkg in BUILD_EXCEPTIONS.get(extra, ())})
