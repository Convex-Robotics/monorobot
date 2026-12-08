"""The Python that can drive a real robot family, for serve's calibrate and park helpers.

Serve's own environment has no robot drivers: a helper runs with the family's driver environment, else the newest
ready app environment built with the family's extra, else serve's own Python when it can import the driver.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from monorobot import robot_types as _declared
from monorobot.detect.types import family_extra
from monorobot.packaging.envs import DRIVERS_FOLDER, driver_envs_dir
from monorobot.words import this_computer

if TYPE_CHECKING:
    from monorobot.packaging.envs import AppEnv

log = logging.getLogger("monorobot.serve")



def _driver_packages() -> dict[str, str]:
    """Family to the top-level package of its driver: that of the first module the env check imports for the
    family's extra, from its declaration file."""
    found: dict[str, str] = {}
    for fam in _declared.families():
        modules = fam.driver_modules.get(fam.extra, ()) if fam.extra else ()
        if modules:
            found[fam.family] = modules[0].split(".", 1)[0]
    return found


# What serve's own Python must import to drive a family, when no env has its driver.
DRIVER_MODULES: dict[str, str] = _driver_packages()

FindSpec = Callable[[str], Any]


class DriverMissing(RuntimeError):
    def __init__(self, family: str) -> None:
        super().__init__(f"no Python on {this_computer()} can import the {family} driver yet: get it ready first")
        self.family = family


def drivers_dir(family: str, *, envs_root: Path | None = None) -> Path:
    return driver_envs_dir(family, envs_root=envs_root)


def _usable(env: AppEnv) -> bool:
    return env.state == "ready" and env.python is not None and env.python.exists()


def _app_env(extra: str, *, apps_root: Path | None, envs_root: Path | None) -> AppEnv | None:
    from monorobot.packaging.envs import env_status, read_stamp
    from monorobot.packaging.install import installed_apps

    best: AppEnv | None = None
    for app in installed_apps(apps_root=apps_root):
        try:
            env = env_status(app.name, apps_root=apps_root, envs_root=envs_root)
        except Exception:  # noqa: BLE001 - one broken app must not hide the others' drivers
            log.debug("could not read the environment of %s", app.name, exc_info=True)
            continue
        if not _usable(env) or env.path is None:
            continue
        stamp = read_stamp(env.path) or {}
        extras = stamp.get("extras")
        if not isinstance(extras, list) or extra not in extras:
            continue
        if best is None or (env.built_at or 0) > (best.built_at or 0):
            best = env
    return best


def ready_env(family: str, *, apps_root: Path | None = None, envs_root: Path | None = None) -> AppEnv | None:
    from monorobot.packaging.envs import driver_status

    extra = family_extra(family)
    if not extra:
        return None
    try:
        env = driver_status(family, envs_root=envs_root)
    except Exception:  # noqa: BLE001 - a driver env that can't be read is not ready; an app's may still be
        log.debug("could not read the %s driver environment", family, exc_info=True)
    else:
        if _usable(env):
            return env
    return _app_env(extra, apps_root=apps_root, envs_root=envs_root)


def _own_python(module: str, find_spec: FindSpec) -> Path | None:
    try:
        found = find_spec(module)
    except (ImportError, ValueError):
        found = None
    return Path(sys.executable) if found is not None else None


def driver_python(
    family: str,
    *,
    apps_root: Path | None = None,
    envs_root: Path | None = None,
    find_spec: FindSpec = importlib.util.find_spec,
) -> Path | None:
    env = ready_env(family, apps_root=apps_root, envs_root=envs_root)
    if env is not None and env.python is not None:
        return env.python
    module = DRIVER_MODULES.get(family)
    if module is not None:
        return _own_python(module, find_spec)
    return None


__all__ = [
    "DRIVERS_FOLDER",
    "DRIVER_MODULES",
    "DriverMissing",
    "driver_python",
    "drivers_dir",
    "family_extra",
    "ready_env",
]
