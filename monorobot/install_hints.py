"""What to do when an extra is missing, worded for where this process runs.

From a source checkout the answer is pip. Under Robot App Store's engine an app folder's environment gets its extras
from robot.yaml and pyproject.toml, so the answer is a ``monorobot`` command in that folder.
"""

from __future__ import annotations

from typing import Literal

Where = Literal["checkout", "tool", "folder", "engine_gone"]

TOOL_MONOROBOT = "~/.local/bin/monorobot"
ROBOTS_PAGE = "https://convexrobotics.ai/docs/robots/"
# Extras whose SDK PyPI can't carry (a git pin): pyproject.toml's dependency group of the same name holds it, so
# they install from a copy of the source only.
SOURCE_ONLY_EXTRAS = ("i2rt_yam_pro", "i2rt_yam_pro_ik")
_MAKE = "`monorobot python` in the app folder makes it, or says why it can't"
_MAKE_AGAIN = "`monorobot python` in the app folder makes it again, or says why it can't"


def where() -> Where:
    """``checkout`` (any engine but Robot App Store's, or unknown), ``tool`` (the command line tool's own Python),
    ``folder`` (an app folder's environment) or ``engine_gone`` (a folder environment with an outdated engine)."""
    try:
        from monorobot.packaging import envs

        apps = envs.engine_is_the_apps()
        folder = envs.running_folder_env() is not None
    except Exception:  # noqa: BLE001  (a hint never fails the error it is part of)
        return "checkout"
    if folder:
        return "folder" if apps else "engine_gone"
    return "tool" if apps else "checkout"


def engine_is_the_apps() -> bool:
    """Unlike ``envs.engine_is_the_apps``, also True in a folder environment whose engine was since updated."""
    return where() != "checkout"


def _set_up_here(extra: str) -> bool:
    try:
        from monorobot import robot_types

        family = next((fam for fam in robot_types.families() if extra in fam.extras), None)
        return family is None or any(rt.works_on() for rt in family.robots)
    except Exception:  # noqa: BLE001
        return True


def _is_robot_driver(extra: str) -> bool:
    try:
        from monorobot.detect.types import ROBOT_TYPES

        return any(rt.extra == extra for rt in ROBOT_TYPES.values())
    except Exception:  # noqa: BLE001
        return False


def _start(at: Where) -> str:
    return f"`{TOOL_MONOROBOT} start .`" if at == "engine_gone" else "`monorobot start .`"


def _engine_gone(what: str) -> str:
    return (f"Robot App Store has updated its engine: `{TOOL_MONOROBOT} start .` in the app folder makes the app's "
            f"environment again, with {what}")


CANNOT_SET_UP_HERE = (f"Robot App Store can't set up this robot's driver on this computer: its page under "
                      f"{ROBOTS_PAGE} says where it runs")


def _robot_words(at: Where) -> str:
    if at == "engine_gone":
        return _engine_gone("the driver of the robot in robot.yaml")
    if at == "folder":
        return ("The app's environment has the drivers of the robots in its robot.yaml only. With this robot "
                f"there, {_MAKE_AGAIN}")
    return ("The command line tool's own Python runs this, without robot drivers (the app folder's environment "
            f"wasn't made, or `--here` kept this Python). {_MAKE}; `.venv/bin/monorobot` there runs `start` and "
            "`robot park` with the driver")


def _device_words(device: str, at: Where, *, connecting: bool) -> str:
    if not connecting:
        return (f"Add the {device} to robot.yaml with `monorobot device add {device} <name>`, then run the app with "
                f"{_start(at)}, which installs its packages")
    if at == "engine_gone":
        return _engine_gone(f"the {device}'s packages")
    if at == "folder":
        return f"The app's environment lacks the {device}'s packages: {_MAKE_AGAIN}"
    return (f"The command line tool's own Python runs this, without the {device}'s packages (the app's environment "
            f"wasn't made, or `--here` kept this Python): {_MAKE}")


def install_hint(
    extra: str, *, device: str | None = None, connecting: bool = False, lead: str = "Install with:",
    checkout: str | None = None,
) -> str:
    """What to do about the missing ``monorobot[extra]``, with no final full stop.

    ``checkout`` replaces the pip line from a source checkout. ``device`` names a camera, microphone or speaker;
    ``connecting`` means robot.yaml already names it, as at ``connect()``.
    """
    at = where()
    if at == "checkout":
        if checkout is not None:
            return checkout
        if extra in SOURCE_ONLY_EXTRAS:
            return f"In a copy of monorobot's source, install with:  uv sync --extra {extra} --group {extra}"
        return f"{lead}  pip install 'monorobot[{extra}]'"
    if device is not None:
        return _device_words(device, at, connecting=connecting)
    if not _set_up_here(extra):
        return CANNOT_SET_UP_HERE
    if _is_robot_driver(extra):
        return _robot_words(at)
    return (f'Add "monorobot[{extra}]" to the dependencies in the app\'s pyproject.toml, then run the app with '
            f"{_start(at)}, which installs it")


def missing(extra: str, *, why: str, checkout: str, end: str = "") -> str:
    """A driver's message for a missing ``monorobot[extra]``: ``checkout`` whole from a source checkout, else
    ``why``, the install hint and ``end``."""
    if where() == "checkout":
        return checkout
    return f"{why}. {install_hint(extra)}{end}"


def core_hint(package: str, *, checkout: str = "Reinstall monorobot:  pip install --force-reinstall monorobot") -> str:
    """What to do when ``package``, a core dependency of monorobot, is missing, with no final full stop."""
    if where() == "checkout":
        return checkout
    return (f"{package} comes with monorobot, so this Python's copy of monorobot is incomplete. Install Robot "
            "App Store again")


def scan_hint(extra: str) -> str:
    """A clause for ``monorobot device scan`` when a device kind needs ``monorobot[extra]``. Under Robot App Store
    the scan runs in the tool's own Python, which lacks device packages."""
    at = where()
    if at == "checkout":
        return f"Install it with `pip install 'monorobot[{extra}]'`"
    make = f"`{TOOL_MONOROBOT} start .`" if at == "engine_gone" else "`monorobot python`"
    return (
        "In an app folder whose robot.yaml has such a device (`monorobot device add` adds one), "
        f"{make} makes the app's environment with their packages, and `.venv/bin/monorobot device scan` there "
        "finds them"
    )


__all__ = ["CANNOT_SET_UP_HERE", "core_hint", "engine_is_the_apps", "install_hint", "missing", "scan_hint", "where"]
