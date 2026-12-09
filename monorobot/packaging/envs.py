"""One Python environment per installed app, and one per robot driver, built with uv.

An env is a venv under ``~/.monorobot/envs/<name>/<key>/``, where the key is a hash of its stamp. It is never
renamed: console scripts carry absolute paths. ``active.json`` names the env in use and the one before it.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import InvalidWheelFilename, canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version

from monorobot import __version__ as ENGINE_VERSION
from monorobot import proc, switches
from monorobot import robot_types as _declared
from monorobot.cancel import JobCancelled
from monorobot.detect.types import platform_key
from monorobot.fileio import write_private_atomic
from monorobot.packaging import constraints
from monorobot.packaging.install import (
    InstallError,
    InstallOrigin,
    _rmtree,
    installed_app,
    read_origin,
)
from monorobot.packaging.manifest import APP_NAME_PATTERN, MANIFEST_FILENAME, Manifest, ManifestError
from monorobot.paths import cache_root, ensure_private_dir
from monorobot.paths import envs_root as _default_envs_root
from monorobot.redact import redact
from monorobot.store.errors import DiskFullError
from monorobot.units import format_size
from monorobot.words import this_computer

log = logging.getLogger("monorobot.envs")

ENV_SCHEMA = "monorobot-env/1"
STAMP_FILE = ".monorobot-env.json"
ACTIVE_FILE = "active.json"
# Env folders kept per app: the active one and the previous one.
KEEP = 2
STATES = ("missing", "stale", "building", "ready", "failed")
DRIVERS_FOLDER = ".drivers"
FOLDERS_FOLDER = ".folders"
VENV_LINK = ".venv"

ENGINE_WHEEL_ENV = "MONOROBOT_ENGINE_WHEEL"
ENGINE_SOURCE_ENV = "MONOROBOT_ENGINE_SOURCE"
ENGINE_ID_ENV = "MONOROBOT_ENGINE_ID"
PYTHON_ENV = "MONOROBOT_PYTHON"

SOURCE_WHEEL = "wheel"
SOURCE_CHECKOUT = "checkout"
SOURCE_INDEX = "index"

DEVICE_EXTRAS = frozenset({"camera", "audio", "devices"})
_DEVICE_EXTRA = {"camera": "camera", "microphone": "audio", "speaker": "audio"}

# An env gets one OpenCV distribution: two would both own the cv2/ folder.
PROVIDED_OPENCV = "opencv-python-headless"
# OpenCV builds whose cv2 is the provided wheel's module: an app asking for one gets the provided wheel. A contrib
# build has modules the provided wheel lacks, so an app asking for one is refused.
SAME_CV2 = frozenset({"opencv-python", "opencv-python-rolling", "opencv-python-headless-rolling"})

REASONS = ("bad_requirement", "sdist_only", "resolve", "network", "verify", "other")

_APP_NAME_RE = re.compile(rf"^{APP_NAME_PATTERN}$")
_KEY_RE = re.compile(r"^[0-9a-f]{12}$")
_FAMILY_RE = re.compile(r"^[a-z0-9_]{1,64}$")
_FOLDER_ID_RE = re.compile(r"^[a-z0-9_-]{1,40}-[0-9a-f]{12}$")
_ENGINE_ID_MAX = 64
_PYTHON_VERSION_TIMEOUT_S = 15.0


class EnvBuildFailed(InstallError):
    """``reason`` is one of ``REASONS``; ``package`` names the package or the requirement line when known."""

    def __init__(self, message: str, *, reason: str = "other", package: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason if reason in REASONS else "other"
        self.package = package


class PythonMismatch(InstallError):
    pass


@dataclass(frozen=True)
class Requirements:
    """``engine_ref`` is the line that installs monorobot; ``engine_sha256`` hashes the wheel, or the checkout's
    ``pyproject.toml``."""

    lines: tuple[str, ...]
    extras: tuple[str, ...]
    engine_ref: str
    engine_source: str
    engine_path: Path | None = None
    engine_sha256: str | None = None
    constraints: tuple[Path, ...] = ()
    # Robot types whose drivers don't work on this OS; not part of the requirements file or the stamp.
    left_out: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # uv reads these lines: each must be one requirement, never an option (`--index-url`), a comment or a new line.
        for line in self.lines:
            if not line.strip() or not _plain(line) or line.lstrip().startswith(("-", "#")):
                raise _bad(line, "is not one plain requirement line")

    @property
    def robot_extras(self) -> tuple[str, ...]:
        return tuple(e for e in self.extras if e not in DEVICE_EXTRAS)

    def text(self) -> str:
        """The first line names the engine's hash, so another engine build changes the env's key at the same version."""
        out: list[str] = []
        if self.engine_source == SOURCE_WHEEL:
            out.append(f"# engine wheel sha256 {self.engine_sha256}")
            out.append(self.engine_ref)
        elif self.engine_source == SOURCE_CHECKOUT:
            out.append(f"# engine checkout {self.engine_path} pyproject sha256 {self.engine_sha256}")
            # A checkout is installed in a second step: here the constraint files stand for its dependencies.
            out.extend(f"-r {path}" for path in self.constraints)
        else:
            out.append(self.engine_ref)
        out.extend(self.lines)
        return "\n".join(out) + "\n"

    def overrides_text(self) -> str:
        """What no app dependency may change. A robot extra leaves out cmake, which nothing imports at run time."""
        out: list[str] = []
        if self.engine_source == SOURCE_CHECKOUT:
            out.append("monorobot ; sys_platform == 'never'")
        else:
            out.append(self.engine_ref)
        out.extend(constraints.override_lines())
        if self.robot_extras:
            out.append("cmake ; sys_platform == 'never'")
        return "\n".join(out) + "\n"

    def requirements_sha256(self) -> str:
        return hashlib.sha256(self.text().encode("utf-8")).hexdigest()

    def constraints_sha256(self) -> str:
        digest = hashlib.sha256()
        for path in self.constraints:
            digest.update(f"{path.name} {_file_sha256(path)}\n".encode())
        digest.update(self.overrides_text().encode("utf-8"))
        return digest.hexdigest()


def requirements_for(app_dir: Path, manifest: Manifest, *, robots: Iterable[str] | None = None) -> Requirements:
    """The app's own lines, plus the extras of its devices and of its robot types that work on this OS.

    ``robots`` limits the app's own robot types whose drivers it gets (its other robots always get theirs); None
    means all of them. A robot extra whose family has no type that works here is left out, even when the app asks
    for it, and ``left_out`` names those types, of all the app's robots. Raises ``EnvBuildFailed`` for a line that
    is not a plain package index requirement.
    """
    from monorobot.detect.types import ROBOT_TYPES

    own_extras, lines = _app_dependencies(Path(app_dir))
    extras = set(own_extras)
    if _same_cv2_lines(lines):
        # The app's own opencv-python is left out, so the camera extra's headless wheel must give it cv2.
        extras.add("camera")
    peers = [peer.type for peer in manifest.also_uses]
    slugs = [*manifest.compat.robots, *peers]
    driven = set(slugs) if robots is None else {*robots, *peers}
    left_out: list[str] = []
    for slug in slugs:
        rt = ROBOT_TYPES.get(slug)
        if rt is None or not rt.extra:
            continue
        if rt.works_on():
            if slug in driven:
                extras.add(rt.extra)
        elif slug not in left_out:
            left_out.append(slug)
    for extra in sorted(own_extras):
        family = _family_owning(extra)
        if family is None or any(rt.works_on() for rt in family.robots):
            continue
        extras.discard(extra)
        named = [s for s in slugs if s in {rt.slug for rt in family.robots}]
        for slug in named or [rt.slug for rt in family.robots]:
            if slug not in left_out:
                left_out.append(slug)
    for kind in [*manifest.devices.required, *manifest.devices.optional]:
        extra = _DEVICE_EXTRA.get(_device_kind(kind) or "")
        if extra:
            extras.add(extra)
    known = set(constraints.known_names())
    for extra in sorted(extras - known):
        log.warning("%s asks for monorobot[%s], which this engine doesn't have; leaving it out", manifest.name, extra)
    extras &= known
    extras.discard(constraints.BASE)
    if switches.env_no_robot_extras():
        extras &= DEVICE_EXTRAS
    ordered = tuple(sorted(extras))
    return Requirements(
        lines=tuple(lines),
        extras=ordered,
        constraints=tuple(constraints.constraint_files(ordered)),
        left_out=tuple(left_out),
        **_engine_reference(ordered),
    )


ROBOTS_FILE = "robots.json"


def picks_robots(manifest: Manifest) -> bool:
    """True when the app's robot types need more than one robot driver. Its environment then holds only the
    drivers of the robots it was installed or run on, at first the driver of the first of its robots whose driver
    works on this OS (main robot first); another robot's driver is added the first time the app runs on it."""
    from monorobot.detect.types import ROBOT_TYPES

    extras = {rt.extra for slug in manifest.compat.robots if (rt := ROBOT_TYPES.get(slug)) is not None and rt.extra}
    return len(extras) > 1


def _read_robots(name: str, *, envs_root: Path | None) -> list[str] | None:
    """The robot types listed in the app's ``robots.json``; None when there is no readable one."""
    try:
        data = json.loads((app_envs_dir(name, envs_root=envs_root) / ROBOTS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    listed = data.get("robots") if isinstance(data, dict) else None
    return [s for s in listed if isinstance(s, str)] if isinstance(listed, list) else None


def _robots_held(name: str, robots: Sequence[str], *, envs_root: Path | None) -> list[str]:
    """The types among ``robots`` (the app's) whose drivers its active environment holds, by its stamp: ``[]``
    when it has none. An environment set up by an engine from before ``robots.json`` holds every robot's driver."""
    from monorobot.detect.types import ROBOT_TYPES

    active = read_pointer(name, envs_root=envs_root).active
    stamp = read_stamp(app_envs_dir(name, envs_root=envs_root) / active) if active else None
    extras = stamp.get("extras") if stamp else None
    if not isinstance(extras, list):
        return []
    held: dict[str, str] = {}  # One robot per driver, the first the app lists.
    for slug in robots:
        rt = ROBOT_TYPES.get(slug)
        if rt is not None and rt.extra and rt.extra in extras:
            held.setdefault(rt.extra, slug)
    return list(held.values())


def _chosen_robots(name: str, manifest: Manifest, *, envs_root: Path | None) -> list[str]:
    """The robot types the app's environment was set up for: its ``robots.json``, else (an environment set up
    before that file) the robots whose drivers its active environment holds, so it isn't rebuilt needlessly."""
    return _chosen_of(name, manifest.compat.robots, envs_root=envs_root)


def _chosen_of(name: str, robots: Sequence[str], *, envs_root: Path | None) -> list[str]:
    listed = _read_robots(name, envs_root=envs_root)
    return listed if listed is not None else _robots_held(name, robots, envs_root=envs_root)


def kept_robots(name: str, robots: Sequence[str], *, envs_root: Path | None = None) -> tuple[str, ...]:
    """For the app ``name`` whose robots (``robots``, the app's own) need more than one driver: the types among
    ``robots``, in that order, whose drivers its environment holds and keeps across an update (its
    ``robots.json``, else what an older environment's stamp holds). ``()`` when it has none: a new install."""
    chosen = set(_chosen_of(name, robots, envs_root=envs_root))
    return tuple(slug for slug in robots if slug in chosen)


def _write_robots(name: str, slugs: Iterable[str], *, envs_root: Path | None) -> None:
    folder = ensure_private_dir(app_envs_dir(name, envs_root=envs_root))
    write_private_atomic(folder / ROBOTS_FILE, json.dumps({"robots": list(dict.fromkeys(slugs))}, indent=2) + "\n")


def default_robot(robots: Sequence[str]) -> str | None:
    """The robot type whose driver an app whose robots need different drivers gets when nothing picks one: the
    first of ``robots`` (the app's own order, its main robot first, when known) whose driver works on this OS,
    else the first. The install sheet and the environment both ask this, so they name the same driver."""
    from monorobot.detect.types import ROBOT_TYPES

    for slug in robots:
        rt = ROBOT_TYPES.get(slug)
        if rt is None or not rt.extra or rt.works_on():
            return slug
    return robots[0] if robots else None


def env_robots(name: str, manifest: Manifest, *, envs_root: Path | None = None) -> tuple[str, ...] | None:
    """The app's robot types whose drivers its environment holds: None for all of them, for an app whose robots
    need one driver at most; else the types it was set up for (``kept_robots``), or for a new one its default
    robot (``default_robot``): the first of its robots whose driver works on this OS (main robot first)."""
    if not picks_robots(manifest):
        return None
    kept = kept_robots(name, manifest.compat.robots, envs_root=envs_root)
    if kept:
        return kept
    first = default_robot(manifest.compat.robots)
    return (first,) if first is not None else ()


def app_type_of(robot_type: str, app_robots: Iterable[str]) -> str | None:
    """The app robot type a robot of ``robot_type`` runs as: the same type, or the real type a simulated one
    stands in for."""
    from monorobot.detect.types import stands_in_for

    return next((slug for slug in app_robots if slug in (robot_type, stands_in_for(robot_type))), None)


def robots_to_add(
    name: str, app_dir: Path, slugs: Iterable[str], *, envs_root: Path | None = None,
) -> list[str]:
    """The types among ``slugs`` whose driver the app's environment lacks and can get on this OS. ``[]`` when the
    app's manifest or pyproject.toml can't be read: the environment's own build says why."""
    try:
        manifest = Manifest.load(Path(app_dir) / MANIFEST_FILENAME)
        if not picks_robots(manifest):
            return []
        have = env_robots(name, manifest, envs_root=envs_root) or ()
        extras = set(requirements_for(app_dir, manifest, robots=have).extras)
        out: list[str] = []
        for slug in dict.fromkeys(slugs):
            if slug in have or slug not in manifest.compat.robots:
                continue
            more = set(requirements_for(app_dir, manifest, robots=(*have, *out, slug)).extras)
            if not more <= extras:
                out.append(slug)
                extras |= more
        return out
    except (ManifestError, EnvBuildFailed):
        return []


def robot_names(slugs: Iterable[str]) -> str:
    """``the SO-101 and the Go2``: the robot types' names, for a message."""
    from monorobot.detect.types import ROBOT_TYPES

    names = list(dict.fromkeys(ROBOT_TYPES[s].name if s in ROBOT_TYPES else s for s in slugs))
    return " and ".join(f"the {n}" for n in names)


def _family_owning(extra: str) -> _declared.Family | None:
    return next((fam for fam in _declared.families() if extra in fam.extras), None)


def left_out(app_dir: Path) -> list[str]:
    """``Requirements.left_out`` of the app in ``app_dir``; ``[]`` when its manifest or pyproject.toml can't be read."""
    try:
        manifest = Manifest.load(Path(app_dir) / MANIFEST_FILENAME)
        return list(requirements_for(Path(app_dir), manifest).left_out)
    except (ManifestError, EnvBuildFailed):
        return []


def left_out_line(app: str, left_out: Iterable[str]) -> str | None:
    from monorobot.detect.types import ROBOT_TYPES

    names = list(dict.fromkeys(ROBOT_TYPES[s].name if s in ROBOT_TYPES else s for s in left_out))
    if not names:
        return None
    one = len(names) == 1
    listed = " and ".join(f"the {n}" for n in names)
    return (f"{app} lists {listed}, which {'doesn' if one else 'don'}'t work on {this_computer()} yet; "
            f"setting up the app without {'its driver' if one else 'their drivers'}")


def _family_extra(family: str) -> str:
    from monorobot.detect.types import family_extra

    return family_extra(family)


def driver_requirements(family: str) -> Requirements:
    extra = _family_extra(family)
    if not extra:
        raise EnvBuildFailed(f"{family!r} is not a robot family with a driver to set up")
    extras: tuple[str, ...] = (extra,)
    if extra not in constraints.known_names():
        log.warning("the %s driver asks for monorobot[%s], which this engine doesn't have; leaving it out",
                    family, extra)
        extras = ()
    if switches.env_no_robot_extras():
        extras = ()
    return Requirements(
        lines=(),
        extras=extras,
        constraints=tuple(constraints.constraint_files(extras)),
        **_engine_reference(extras),
    )


def _device_kind(type_name: str) -> str | None:
    from monorobot.devices.registry import device_kind

    return device_kind(type_name)


def _bad(line: str, why: str, package: str | None = None) -> EnvBuildFailed:
    shown = line if len(line) <= 120 else line[:117] + "..."
    return EnvBuildFailed(
        f"the app asks for {shown!r}, which {why}. Only packages from the Python package index can be set up",
        reason="bad_requirement",
        package=package or shown,
    )


def _plain(text: str) -> bool:
    """``packaging`` reads escapes inside marker strings, so a requirement that parses can still print as several
    lines."""
    return not any(ch == "\\" or ord(ch) < 0x20 or 0x7F <= ord(ch) < 0xA0 for ch in text)


def _app_dependencies(app_dir: Path) -> tuple[set[str], list[str]]:
    pyproject = app_dir / "pyproject.toml"
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return set(), []
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise EnvBuildFailed(f"the app's pyproject.toml can't be read: {exc}") from exc
    project = data.get("project", {})
    deps = project.get("dependencies", []) if isinstance(project, dict) else []
    if not isinstance(deps, list) or not all(isinstance(d, str) for d in deps):
        raise EnvBuildFailed("the app's pyproject.toml lists its dependencies in a shape that can't be read")
    extras: set[str] = set()
    lines: list[str] = []
    for raw in deps:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("-"):
            raise _bad(line, "is an option line, not a package")
        if not _plain(line):
            raise _bad(line, "holds a line break, a control character or a backslash")
        try:
            req = Requirement(line)
        # Parsing a marker string can raise any of these.
        except (InvalidRequirement, SyntaxError, ValueError) as exc:
            raise _bad(line, "is not a requirement this engine can read") from exc
        if canonicalize_name(req.name) == "monorobot":
            extras.update(canonicalize_name(e).replace("-", "_") for e in req.extras)
            continue
        if req.url:
            raise _bad(line, "comes from a link, not from the package index", package=req.name)
        if canonicalize_name(req.name) in refused_opencv() and (req.marker is None or req.marker.evaluate()):
            raise EnvBuildFailed(
                f"this app asks for {req.name}, which Robot App Store doesn't provide on {this_computer()}; "
                f"use {PROVIDED_OPENCV}",
                reason="bad_requirement", package=req.name,
            )
        written = str(req)
        if not _plain(written) or not _reads_back(written, req):
            raise _bad(line, "does not stay one plain requirement once written out", package=req.name)
        lines.append(written)
    return extras, lines


def excluded_opencv() -> frozenset[str]:
    """The OpenCV distributions ``overrides.txt`` leaves out of every env. uv drops any requirement on a name its
    overrides list as ``<name> ; sys_platform == 'never'``."""
    out: set[str] = set()
    for line in constraints.override_lines():
        try:
            req = Requirement(line)
        except (InvalidRequirement, SyntaxError, ValueError):
            continue
        name = canonicalize_name(req.name)
        if name.startswith("opencv-") and name != PROVIDED_OPENCV and req.marker is not None \
                and str(req.marker).replace('"', "'") == "sys_platform == 'never'":
            out.add(name)
    return frozenset(out)


def refused_opencv() -> frozenset[str]:
    return excluded_opencv() - SAME_CV2


def _same_cv2_lines(lines: Iterable[str]) -> list[str]:
    """The canonical names of the left-out OpenCV builds the app asks for whose ``cv2`` the provided wheel gives."""
    found: list[str] = []
    for line in lines:
        try:
            req = Requirement(line)
        except (InvalidRequirement, SyntaxError, ValueError):
            continue
        name = canonicalize_name(req.name)
        if name in excluded_opencv() and name in SAME_CV2 and (req.marker is None or req.marker.evaluate()):
            found.append(name)
    return found


def _opencv_note(target: Path, req: Requirements) -> str | None:
    asked: dict[str, set[str]] = {}
    for name in _same_cv2_lines(req.lines):
        asked.setdefault(name, set()).add("the app")
    for package, name in _dropped_opencv(target):
        asked.setdefault(name, set()).add(package)
    if not asked:
        return None

    def told(names: list[str]) -> str:
        return ", ".join(f"{n} (asked for by {', '.join(sorted(asked[n]))})" for n in names)

    same = sorted(n for n in asked if n in SAME_CV2)
    other = sorted(n for n in asked if n not in SAME_CV2)
    has_provided = any(target.glob(f"lib/python*/site-packages/{PROVIDED_OPENCV.replace('-', '_')}-*.dist-info"))
    parts: list[str] = []
    if same:
        where = (f"cv2 comes from {PROVIDED_OPENCV} instead, the same module" if has_provided
                 else f"this env has no cv2: the app can ask for {PROVIDED_OPENCV}")
        parts.append(f"left out {told(same)}: {where}")
    if other:
        parts.append(f"left out {told(other)}, which Robot App Store doesn't provide on {this_computer()}: its "
                     "contrib modules won't import")
    return "; ".join(parts)


def _dropped_opencv(target: Path) -> list[tuple[str, str]]:
    """``(package, excluded OpenCV)`` for each installed package in ``target`` that asks for one uv left out."""
    excluded = excluded_opencv()
    if not excluded:
        return []
    found: list[tuple[str, str]] = []
    for metadata in sorted(target.glob("lib/python*/site-packages/*.dist-info/METADATA")):
        try:
            text = metadata.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        package = metadata.parent.name.removesuffix(".dist-info").rsplit("-", 1)[0]
        for line in text.splitlines():
            if not line:
                # METADATA headers end at the first empty line.
                break
            if not line.startswith("Requires-Dist:"):
                continue
            try:
                req = Requirement(line.removeprefix("Requires-Dist:").strip())
                applies = req.marker is None or req.marker.evaluate({"extra": ""})
            except Exception:  # noqa: BLE001 - a line this engine can't read decides nothing
                continue
            name = canonicalize_name(req.name)
            if name in excluded and applies:
                found.append((package, name))
    return found


def _reads_back(written: str, req: Requirement) -> bool:
    """``written`` parses again as ``req``: a quote in a marker string can't end the line's requirement early."""
    try:
        return Requirement(written) == req
    except (InvalidRequirement, SyntaxError, ValueError):
        return False


_hashes: dict[tuple[str, int, int, int], str] = {}
_hashes_lock = threading.Lock()


def _file_sha256(path: Path) -> str:
    st = os.stat(path)
    key = (str(path), st.st_size, st.st_mtime_ns, st.st_ino)
    with _hashes_lock:
        found = _hashes.get(key)
    if found is not None:
        return found
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    with _hashes_lock:
        _hashes[key] = value
    return value


def dev_checkout() -> Path | None:
    import monorobot

    root = Path(monorobot.__file__).resolve().parents[1]
    return root if _is_checkout(root) else None


def _is_checkout(root: Path) -> bool:
    try:
        with open(root / "pyproject.toml", "rb") as stream:
            data = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError):
        return False
    project = data.get("project")
    return isinstance(project, dict) and project.get("name") == "monorobot"


def _with_extras(extras: tuple[str, ...]) -> str:
    return f"[{','.join(extras)}]" if extras else ""


def _engine_reference(extras: tuple[str, ...]) -> dict[str, Any]:
    wheel = os.environ.get(ENGINE_WHEEL_ENV, "").strip()
    if wheel:
        path = Path(wheel).expanduser().resolve()
        if not path.is_file() or path.suffix != ".whl":
            raise EnvBuildFailed(f"the engine wheel {path} ({ENGINE_WHEEL_ENV}) is missing or not a wheel")
        return {
            "engine_ref": f"monorobot{_with_extras(extras)} @ {path.as_uri()}",
            "engine_source": SOURCE_WHEEL, "engine_path": path, "engine_sha256": _file_sha256(path),
        }
    source = os.environ.get(ENGINE_SOURCE_ENV, "").strip()
    checkout = Path(source).expanduser().resolve() if source else dev_checkout()
    if checkout is not None:
        if not _is_checkout(checkout):
            raise EnvBuildFailed(f"{checkout} ({ENGINE_SOURCE_ENV}) is not a monorobot checkout")
        return {
            "engine_ref": f"-e {checkout}{_with_extras(extras)}",
            "engine_source": SOURCE_CHECKOUT, "engine_path": checkout,
            "engine_sha256": _file_sha256(checkout / "pyproject.toml"),
        }
    return {"engine_ref": f"monorobot{_with_extras(extras)}=={ENGINE_VERSION}", "engine_source": SOURCE_INDEX}


def engine_id() -> str | None:
    value = os.environ.get(ENGINE_ID_ENV, "")
    if not value or len(value) > _ENGINE_ID_MAX or not value.isprintable():
        return None
    return value


@dataclass(frozen=True)
class PythonInfo:
    """The interpreter app envs are made from; ``version`` is None when it would not run."""

    path: str
    version: str | None


_python_versions: dict[tuple[str, int, int], str | None] = {}
_python_lock = threading.Lock()


def env_python() -> PythonInfo:
    path = os.environ.get(PYTHON_ENV, "").strip() or getattr(sys, "_base_executable", "") or sys.executable
    return PythonInfo(path=path, version=_python_version(path))


def _python_version(path: str) -> str | None:
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    key = (path, st.st_mtime_ns, st.st_size)
    with _python_lock:
        if key in _python_versions:
            return _python_versions[key]
    try:
        out = proc.run(
            [path, "-c", "import platform; print(platform.python_version())"],
            env=proc.child_env(), timeout=_PYTHON_VERSION_TIMEOUT_S,
        )
        text = out.stdout.strip() if out.returncode == 0 else ""
        version = str(Version(text)) if text else None
    except (OSError, ValueError, InvalidVersion, subprocess.SubprocessError) as exc:
        log.warning("could not ask %s for its version: %s", path, exc)
        version = None
    with _python_lock:
        _python_versions[key] = version
    return version


def check_python(manifest: Manifest, python: PythonInfo | None = None) -> None:
    python = python or env_python()
    if python.version is None:
        raise EnvBuildFailed(f"{python.path} does not run, so no Python environment can be made from it")
    spec = manifest.compat.python.strip()
    if not spec:
        return
    try:
        allowed = SpecifierSet(spec)
    except InvalidSpecifier as exc:
        raise PythonMismatch(f"{manifest.name} asks for Python {spec!r}, which this engine can't read") from exc
    if not allowed.contains(python.version, prereleases=True):
        raise PythonMismatch(f"{manifest.name} needs Python {spec}, and this engine has Python {python.version}")


def app_sha256(app_dir: Path, origin: InstallOrigin) -> str:
    if origin.sha256:
        return origin.sha256
    try:
        return hashlib.sha256((Path(app_dir) / MANIFEST_FILENAME).read_bytes()).hexdigest()
    except OSError:
        return ""


def stamp_for(
    name: str,
    app_dir: Path,
    manifest: Manifest,
    origin: InstallOrigin,
    python: PythonInfo,
    *,
    requirements: Requirements | None = None,
    envs_root: Path | None = None,
) -> dict[str, Any]:
    req = requirements or requirements_for(app_dir, manifest, robots=env_robots(name, manifest, envs_root=envs_root))
    return _stamp(req, python, app=name, app_version=manifest.version, app_sha=app_sha256(app_dir, origin))


def driver_stamp(family: str, python: PythonInfo, *, requirements: Requirements | None = None) -> dict[str, Any]:
    return _stamp(requirements or driver_requirements(family), python, app="", app_version="", app_sha="")


def _stamp(req: Requirements, python: PythonInfo, *, app: str, app_version: str, app_sha: str) -> dict[str, Any]:
    wheel = req.engine_source == SOURCE_WHEEL
    return {
        "schema": ENV_SCHEMA,
        "app": app,
        "app_version": app_version,
        "app_sha256": app_sha,
        "engine_version": ENGINE_VERSION,
        "engine_id": engine_id() if req.engine_source != SOURCE_CHECKOUT else None,
        "engine_sha256": req.engine_sha256 if wheel else None,
        "engine_source": req.engine_source,
        "python": {"path": python.path, "version": python.version},
        "requirements_sha256": req.requirements_sha256(),
        "constraints_sha256": req.constraints_sha256(),
        "extras": list(req.extras),
    }


def env_key(stamp: dict[str, Any]) -> str:
    body = {k: v for k, v in stamp.items() if k != "built_at"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def read_stamp(env_dir: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((env_dir / STAMP_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("schema") == ENV_SCHEMA else None


def _same_stamp(found: dict[str, Any] | None, wanted: dict[str, Any]) -> bool:
    return found is not None and {k: v for k, v in found.items() if k != "built_at"} == wanted


def _check_name(name: str) -> str:
    if not _APP_NAME_RE.fullmatch(name):
        raise InstallError(f"{name!r} is not an app name")
    return name


def app_envs_dir(name: str, *, envs_root: Path | None = None) -> Path:
    return (envs_root or _default_envs_root()) / _check_name(name)


def driver_envs_dir(family: str, *, envs_root: Path | None = None) -> Path:
    if not _FAMILY_RE.fullmatch(family):
        raise ValueError(f"{family!r} is not a robot family")
    return (envs_root or _default_envs_root()) / DRIVERS_FOLDER / family


def folder_id(project: Path) -> str:
    project = Path(project).resolve()
    slug = re.sub(r"[^a-z0-9_-]", "_", project.name.lower())[:40] or "app"
    return f"{slug}-{hashlib.sha256(str(project).encode('utf-8')).hexdigest()[:12]}"


def folder_envs_dir(project: Path, *, envs_root: Path | None = None) -> Path:
    return (envs_root or _default_envs_root()) / FOLDERS_FOLDER / folder_id(project)


@dataclass(frozen=True)
class Pointer:
    active: str | None = None
    previous: str | None = None


def read_pointer(name: str, *, envs_root: Path | None = None) -> Pointer:
    return _read_pointer_in(app_envs_dir(name, envs_root=envs_root))


def read_driver_pointer(family: str, *, envs_root: Path | None = None) -> Pointer:
    return _read_pointer_in(driver_envs_dir(family, envs_root=envs_root))


def _read_pointer_in(folder: Path) -> Pointer:
    try:
        data = json.loads((folder / ACTIVE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Pointer()
    if not isinstance(data, dict):
        return Pointer()

    def key(field: str) -> str | None:
        value = data.get(field)
        return value if isinstance(value, str) and _KEY_RE.fullmatch(value) else None

    active = key("active")
    previous = key("previous")
    return Pointer(active=active, previous=previous if previous != active else None)


def write_pointer(name: str, pointer: Pointer, *, envs_root: Path | None = None) -> None:
    _write_pointer_in(app_envs_dir(name, envs_root=envs_root), pointer)


def _write_pointer_in(folder: Path, pointer: Pointer) -> None:
    for value in (pointer.active, pointer.previous):
        if value is not None and not _KEY_RE.fullmatch(value):
            raise ValueError(f"{value!r} is not an env key")
    folder = ensure_private_dir(folder)
    payload = {"active": pointer.active, "previous": pointer.previous}
    write_private_atomic(folder / ACTIVE_FILE, json.dumps(payload, indent=2) + "\n")


def env_dir(name: str, key: str, *, envs_root: Path | None = None) -> Path:
    if not _KEY_RE.fullmatch(key):
        raise ValueError(f"{key!r} is not an env key")
    return app_envs_dir(name, envs_root=envs_root) / key


def env_folders(name: str, *, envs_root: Path | None = None) -> list[str]:
    return _folders_in(app_envs_dir(name, envs_root=envs_root))


def _folders_in(folder: Path) -> list[str]:
    try:
        entries = os.listdir(folder)
    except (FileNotFoundError, NotADirectoryError):
        return []
    return sorted(e for e in entries if _KEY_RE.fullmatch(e))


def prune(name: str, *, envs_root: Path | None = None) -> list[str]:
    return _prune_in(app_envs_dir(name, envs_root=envs_root), mark=name)


def _prune_in(folder: Path, *, mark: str) -> list[str]:
    pointer = _read_pointer_in(folder)
    keep = {pointer.active, pointer.previous, _building_key(mark)}
    removed: list[str] = []
    for key in _folders_in(folder):
        if key in keep:
            continue
        try:
            _rmtree(folder / key)
        except OSError as exc:
            log.warning("could not remove the old environment %s in %s: %s", key, folder, exc)
            continue
        removed.append(key)
    return removed


@dataclass(frozen=True)
class _Mark:
    state: Literal["building", "failed"]
    key: str | None
    error: BaseException | None = None


_marks: dict[str, _Mark] = {}
_marks_lock = threading.Lock()
_listeners: list[Callable[[str, AppEnv], None]] = []
_driver_listeners: list[Callable[[str, AppEnv], None]] = []


def _driver_mark(family: str) -> str:
    """A driver env's key in the marks: never an app name, which can't start with a dot."""
    return f"{DRIVERS_FOLDER}/{family}"


def add_listener(listener: Callable[[str, AppEnv], None]) -> None:
    with _marks_lock:
        _listeners.append(listener)


def remove_listener(listener: Callable[[str, AppEnv], None]) -> None:
    with _marks_lock:
        if listener in _listeners:
            _listeners.remove(listener)


def add_driver_listener(listener: Callable[[str, AppEnv], None]) -> None:
    with _marks_lock:
        _driver_listeners.append(listener)


def remove_driver_listener(listener: Callable[[str, AppEnv], None]) -> None:
    with _marks_lock:
        if listener in _driver_listeners:
            _driver_listeners.remove(listener)


def _building_key(name: str) -> str | None:
    with _marks_lock:
        mark = _marks.get(name)
    return mark.key if mark is not None and mark.state == "building" else None


def _set_mark(name: str, mark: _Mark | None) -> None:
    with _marks_lock:
        if mark is None:
            _marks.pop(name, None)
        else:
            _marks[name] = mark


def _notify(name: str, env: AppEnv) -> None:
    with _marks_lock:
        listeners = list(_listeners)
    _tell(listeners, name, env)


def _notify_driver(family: str, env: AppEnv) -> None:
    with _marks_lock:
        listeners = list(_driver_listeners)
    _tell(listeners, family, env)


def _tell(listeners: list[Callable[[str, AppEnv], None]], name: str, env: AppEnv) -> None:
    for listener in listeners:
        try:
            listener(name, env)
        except Exception:  # noqa: BLE001
            log.exception("an env listener failed")


def reset_marks() -> None:
    with _marks_lock:
        _marks.clear()


@dataclass(frozen=True)
class AppEnv:
    """An app's environment as ``GET /v0/apps`` shows it.

    ``state`` is one of ``STATES``; ``stale`` means built for another engine, Python or app build, and runs rebuild
    it. ``built_at`` is in Unix milliseconds. ``path`` is the active env's folder.
    """

    state: str
    key: str | None = None
    built_at: int | None = None
    error: BaseException | None = None
    path: Path | None = None

    @property
    def python(self) -> Path | None:
        return self.path / "bin" / "python" if self.path is not None else None

    def to_dict(self, error: Callable[[BaseException], dict[str, Any]] | None = None) -> dict[str, Any]:
        shown: dict[str, Any] | None = None
        if self.error is not None:
            shown = error(self.error) if error is not None else {"code": "env_failed", "message": str(self.error)}
        return {"state": self.state, "key": self.key, "built_at": self.built_at, "error": shown}


def env_status(name: str, *, apps_root: Path | None = None, envs_root: Path | None = None) -> AppEnv:
    if not _APP_NAME_RE.fullmatch(name):
        return AppEnv("missing")
    building = _building_key(name)
    if building is not None:
        return AppEnv("building", key=building)
    app = installed_app(name, apps_root=apps_root)
    if app is None or app.manifest is None:
        return AppEnv("missing")
    manifest = app.manifest
    return _status_in(
        app_envs_dir(name, envs_root=envs_root), mark_key=name,
        wanted=lambda: stamp_for(name, app.path, manifest, app.origin, env_python(), envs_root=envs_root),
    )


def driver_status(family: str, *, envs_root: Path | None = None) -> AppEnv:
    """The state of ``family``'s driver env; ``missing`` for a family whose driver installs nothing."""
    if not _FAMILY_RE.fullmatch(family):
        return AppEnv("missing")
    building = _building_key(_driver_mark(family))
    if building is not None:
        return AppEnv("building", key=building)
    if not _family_extra(family):
        return AppEnv("missing")
    return _status_in(
        driver_envs_dir(family, envs_root=envs_root), mark_key=_driver_mark(family),
        wanted=lambda: driver_stamp(family, env_python()),
    )


def engine_is_the_apps() -> bool:
    """Whether ``MONOROBOT_ENGINE_WHEEL`` names the desktop app's engine. Only then does an app folder get an env.

    Inside a folder env whose engine wheel still exists, this also sets that env's engine variables
    (``take_engine_of``), since its own ``.venv/bin/monorobot`` runs without them."""
    if os.environ.get(ENGINE_WHEEL_ENV, "").strip():
        return True
    env = running_folder_env()
    return env is not None and take_engine_of(env)


# The engine variables a folder env was made with, kept so its own ``monorobot`` rebuilds it with the same engine.
ENGINE_VARS_FILE = ".engine-vars.json"
ENGINE_VARS = (ENGINE_WHEEL_ENV, "MONOROBOT_UV", PYTHON_ENV, ENGINE_ID_ENV, "UV_CACHE_DIR")


def running_folder_env(*, envs_root: Path | None = None) -> Path | None:
    """The app folder env this process's Python runs in (``<envs>/.folders/<id>/<key>``, with a stamp), or None."""
    try:
        prefix = Path(sys.prefix).resolve()
        folders = ((envs_root or _default_envs_root()) / FOLDERS_FOLDER).resolve()
    except (OSError, RuntimeError):
        return None
    if prefix.parent.parent != folders or not _FOLDER_ID_RE.fullmatch(prefix.parent.name):
        return None
    return prefix if read_stamp(prefix) is not None else None


def _write_engine_vars(env: Path) -> None:
    values = {name: os.environ[name] for name in ENGINE_VARS if os.environ.get(name, "").strip()}
    if values.get(ENGINE_WHEEL_ENV):
        try:
            write_private_atomic(env / ENGINE_VARS_FILE, json.dumps(values, indent=2) + "\n")
        except OSError as exc:
            log.warning("could not keep the engine variables of %s: %s", env, exc)


def take_engine_of(env: Path) -> bool:
    """Set each engine variable ``env`` was made with that this process has not set. False, and nothing set, when
    it kept none or its engine wheel is gone."""
    try:
        data = json.loads((env / ENGINE_VARS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    wheel = data.get(ENGINE_WHEEL_ENV)
    if not isinstance(wheel, str) or not wheel.strip() or not Path(wheel).expanduser().is_file():
        return False
    for name in ENGINE_VARS:
        value = data.get(name)
        if isinstance(value, str) and value.strip() and not os.environ.get(name, "").strip():
            os.environ[name] = value
    return True


def folder_requirements(project: Path) -> tuple[Manifest, Requirements]:
    """Raises ``EnvBuildFailed`` when the folder's pyproject.toml or robot.yaml can't be read."""
    from monorobot.packaging.build import BuildError, folder_manifest

    try:
        manifest = folder_manifest(Path(project))
    except BuildError as exc:
        raise EnvBuildFailed(f"its Python environment can't be made: {exc}") from exc
    return manifest, requirements_for(Path(project), manifest)


def folder_stamp(project: Path, python: PythonInfo, *, requirements: Requirements | None = None) -> dict[str, Any]:
    """It holds no app version or build hash, so an edit of main.py never rebuilds the env."""
    req = requirements or folder_requirements(project)[1]
    return {**_stamp(req, python, app="", app_version="", app_sha=""), "folder": str(Path(project).resolve())}


def _folder_mark(project: Path) -> str:
    """A folder env's key in the marks: never an app name, which can't start with a dot."""
    return f"{FOLDERS_FOLDER}/{folder_id(project)}"


def folder_status(project: Path, *, envs_root: Path | None = None) -> AppEnv:
    project = Path(project).resolve()
    return _status_in(
        folder_envs_dir(project, envs_root=envs_root), mark_key=_folder_mark(project),
        wanted=lambda: folder_stamp(project, env_python()),
    )


def _status_in(folder: Path, *, mark_key: str, wanted: Callable[[], dict[str, Any]]) -> AppEnv:
    with _marks_lock:
        mark = _marks.get(mark_key)
    if mark is not None and mark.state == "building":
        return AppEnv("building", key=mark.key)
    pointer = _read_pointer_in(folder)
    active = folder / pointer.active if pointer.active else None
    found = read_stamp(active) if active is not None else None
    if found is not None and active is not None and not (active / "bin" / "python").exists():
        found = None
    built_at = found.get("built_at") if found is not None else None
    built_at = built_at if isinstance(built_at, int) and not isinstance(built_at, bool) else None
    try:
        stamp = wanted()
    except (InstallError, OSError, ValueError) as exc:
        return AppEnv("failed", key=mark.key if mark else None, error=exc, path=active if found else None)
    key = env_key(stamp)
    if found is not None and pointer.active == key and _same_stamp(found, stamp):
        return AppEnv("ready", key=key, built_at=built_at, path=active)
    if mark is not None and mark.state == "failed" and mark.key in (key, None):
        return AppEnv("failed", key=mark.key, error=mark.error, path=active if found else None)
    if found is not None:
        return AppEnv("stale", key=pointer.active, built_at=built_at, path=active)
    return AppEnv("missing")


UV_ENV = "MONOROBOT_UV"
# Free bytes before a family's first driver env: DISK_PER_DOWNLOADED_BYTE times its download size hint, at least
# DISK_FLOOR. The SO-101 driver env (torch, lerobot) took about four times its download, twice that when uv copies.
DISK_PER_DOWNLOADED_BYTE = 9
DISK_FLOOR = 3 * 1024**3
# Where no family was measured, such as Linux aarch64, the CPU torch pins don't hold and PyPI's torch brings its
# CUDA wheels: this is their measured size plus a margin.
DISK_UNMEASURED = 7 * 1024**3
# What that first env took on disk, uv's cache and the env together. uv clones the cache's files into the env on
# APFS and hard-links them on Linux. It copies them when the cache is on another file system: about twice as much.
DISK_MEASURED: dict[tuple[str, str], int] = {
    ("Darwin", "arm64"): 759_746_560,
    ("Linux", "x86_64"): 1_275_863_040,
}
DISK_MEASURED_CUDA = 5_263_724_544
REQUIREMENTS_FILE = ".requirements.txt"
OVERRIDES_FILE = ".overrides.txt"
LOCK_FILE = ".building.lock"
FAIL_LINES = 20
# uv output lines read to tell why it failed.
_SCAN_LINES = 200
_KILL_AFTER_S = 3.0
_WATCH_S = 0.1

# Pinned packages with no wheel on any OS, such as the Feetech servo SDK: built from hash-pinned source, the one
# exception to --no-build. The desktop build reads this with ast.literal_eval, so it stays a plain dict literal.
BUILD_EXCEPTIONS: dict[str, tuple[str, ...]] = {
    "hf_so101": ("feetech-servo-sdk",),
    "hf_so101_ik": ("feetech-servo-sdk",),
}
# The same for a package with no wheel on one OS only, keyed by platform.system(). The desktop build does not read
# this one, so a bundled engine carries no wheel of these and builds them.
BUILD_EXCEPTIONS_ON: dict[str, dict[str, tuple[str, ...]]] = {
    "Darwin": {},
    "Linux": {},
}
# What the verify step imports for a robot extra, which also writes the driver's bytecode.
DRIVER_MODULES: dict[str, tuple[str, ...]] = _declared.driver_modules()

# uv's progress lines off a terminal: "Resolved 12 packages in 3ms", "Installed 12 packages in 40ms".
_COUNT_RE = re.compile(r"^\s*(Resolved|Prepared|Installed|Audited)\s+(\d+)\s+package", re.IGNORECASE)
# How uv says a package has no wheel under --no-build. uv wraps its messages at 80 columns, so every space may be
# a line break.
_NEEDS_BUILD_RES = (
    re.compile(r"Wheels\s+are\s+required\s+for\s+`([^`]+)`", re.IGNORECASE),
    re.compile(r"Distribution\s+`([^`]+)`\s+can't\s+be\s+installed\s+because\s+it\s+is\s+marked\s+as\s+`--no-build`",
               re.IGNORECASE),
)
_NEEDS_BUILD_HINT_RE = re.compile(
    r"building\s+(?:from\s+source|source\s+distributions)\s+is\s+disabled|marked\s+as\s+`--no-build`", re.IGNORECASE,
)
_NETWORK_RE = re.compile(
    r"Failed\s+to\s+fetch|Could\s+not\s+connect|error\s+sending\s+request|dns\s+error|Connection\s+refused|"
    r"Network\s+is\s+unreachable|timed\s+out|tcp\s+connect\s+error|Failed\s+to\s+download",
    re.IGNORECASE,
)
_RESOLVE_RE = re.compile(r"No\s+solution\s+found\s+when\s+resolving|requirements\s+are\s+unsatisfiable", re.IGNORECASE)
_BECAUSE_RE = re.compile(
    r"Because\s+(?:you\s+require\s+|only\s+|there\s+(?:is|are)\s+no\s+versions?\s+of\s+)?([A-Za-z0-9][A-Za-z0-9._-]*)",
    re.IGNORECASE,
)
_NAME_END_RE = re.compile(r"[\s=<>!~@;\[(]")
# A constraint file: each entry starts on a line of its own, its hashes may follow on indented lines.
_ENTRY_RE = re.compile(r"\n(?=\S)")
_HASH_RE = re.compile(r"--hash[=\s]+sha256:([0-9a-fA-F]{64})\b")


class NoUv(InstallError):
    pass


class EnvBusy(InstallError):
    """``another_program`` is True when another program holds the build lock, not a job of this engine."""

    def __init__(self, message: str, *, another_program: bool = False) -> None:
        super().__init__(message)
        self.another_program = another_program


class EnvDiskFull(InstallError, DiskFullError):
    """An ``InstallError`` for the command line and a ``DiskFullError`` for serve's error table."""


def uv_path() -> str:
    """``MONOROBOT_UV`` (the desktop app's bundled uv), else the ``uv`` on the PATH. ``NoUv`` when neither."""
    found = os.environ.get(UV_ENV, "").strip() or shutil.which("uv")
    if not found:
        raise NoUv("uv is missing, so no Python environment can be set up")
    return found


def build_exceptions(system: str | None = None) -> dict[str, tuple[str, ...]]:
    """Extra to the packages built from source on ``system``, this OS by default."""
    system = platform_key(system)[0]
    found = {extra: tuple(packages) for extra, packages in BUILD_EXCEPTIONS.items()}
    for extra, packages in BUILD_EXCEPTIONS_ON.get(system, {}).items():
        found[extra] = (*found.get(extra, ()), *(pkg for pkg in packages if pkg not in found.get(extra, ())))
    return found


def uv_commands(
    env: Path, req: Requirements, *, uv: str | None = None, python: str | None = None,
) -> list[list[str]]:
    """Every uv command that builds ``env`` for ``req``, in order.

    The install takes wheels only, so no package code runs. A ``build_exceptions()`` package is built from its
    hash-pinned source unless the engine wheel's folder holds a listed wheel of it. The install is ``--offline``;
    ``build_env`` retries it online.
    """
    uv = uv or uv_path()
    python = python or env_python().path
    env_python_path = str(env / "bin" / "python")
    commands = [[uv, "venv", str(env), "--python", python, "--no-project"]]
    install = [uv, "pip", "install", "--python", env_python_path]
    links = req.engine_path.parent if req.engine_source == SOURCE_WHEEL and req.engine_path is not None else None
    allowed = build_exceptions()
    exceptions = sorted({pkg for extra in req.extras for pkg in allowed.get(extra, ())})
    builds = [pkg for pkg in exceptions if links is None or _prebuilt(links, pkg, req.constraints) is None]
    if builds:
        why = (f"{links} holds no prebuilt wheel that the constraint files list" if links is not None
               else "only a bundled engine carries prebuilt wheels")
        log.info("building %s from its hash-checked source package: %s", ", ".join(builds), why)
        install += ["--only-binary", ":all:"]
        for package in builds:
            install += ["--no-binary", package]
    else:
        install.append("--no-build")
    backend = constraints.torch_backend(req.constraints)
    if backend is not None:
        log.info("torch: the %s build, from %s", backend, constraints.TORCH_CPU_INDEX)
        install += ["--torch-backend", backend]
    install += ["-r", str(env / REQUIREMENTS_FILE)]
    for path in req.constraints:
        install += ["-c", str(path)]
    install += ["--override", str(env / OVERRIDES_FILE), "--offline"]
    if links is not None:
        install += ["--find-links", str(links)]
    commands.append(install)
    if req.engine_source == SOURCE_CHECKOUT and req.engine_path is not None:
        commands.append([uv, "pip", "install", "--python", env_python_path, "--offline", "--no-deps",
                         "-e", str(req.engine_path)])
    return commands


def _prebuilt(folder: Path, package: str, constraint_files: Iterable[Path]) -> Path | None:
    """Every constraint file that pins ``package`` must list the wheel's SHA-256, or uv's hash check fails."""
    pinned = [hashes for path in constraint_files if (hashes := _pinned_hashes(path, package)) is not None]
    if not pinned:
        return None
    wanted = canonicalize_name(package)
    for entry in sorted(_listed(folder)):
        try:
            name = parse_wheel_filename(entry)[0]
        except InvalidWheelFilename:
            continue
        path = folder / entry
        try:
            digest = _file_sha256(path) if name == wanted and path.is_file() else None
        except OSError:
            continue
        if digest is not None and all(digest in hashes for hashes in pinned):
            return path
    return None


def _pinned_hashes(path: Path, package: str) -> set[str] | None:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    wanted = canonicalize_name(package)
    found: set[str] | None = None
    for entry in _ENTRY_RE.split(text):
        name = _package_name(entry)
        if name and canonicalize_name(name) == wanted:
            found = (found or set()) | {digest.lower() for digest in _HASH_RE.findall(entry)}
    return found


def uv_list_command(env: Path, *, uv: str | None = None) -> list[str]:
    return [uv or uv_path(), "pip", "list", "--python", str(env / "bin" / "python"), "--format", "json", "--offline"]


def uv_environment() -> dict[str, str]:
    """What uv runs with: the allowlist of every child plus uv's own settings. No user or project ``uv.toml``
    counts, uv never downloads a Python, and ``VIRTUAL_ENV`` is never passed."""
    cache = os.environ.get("UV_CACHE_DIR", "").strip() or str(cache_root() / "uv")
    env = proc.child_env({"UV_NO_CONFIG": "1", "UV_PYTHON_DOWNLOADS": "never", "UV_CACHE_DIR": cache})
    env.pop("VIRTUAL_ENV", None)
    return env


Log = Callable[[str], None]
ItemsProgress = Callable[..., None]
OnCancel = Callable[[Callable[[], None]], Callable[[], None]]


class _Runner:
    def __init__(self, *, log: Log, progress: ItemsProgress | None, cancelled: threading.Event,
                 on_cancel: OnCancel | None) -> None:
        self.log = log
        self.progress = progress
        self.cancelled = cancelled
        self.on_cancel = on_cancel
        self.lines: deque[str] = deque(maxlen=_SCAN_LINES)
        self.total: int | None = None

    def run(self, argv: list[str], *, env: dict[str, str], cwd: Path | None = None,
            keep: list[str] | None = None) -> int:
        """Return ``argv``'s exit code; ``keep`` gets every line. Raises ``JobCancelled`` once cancelled."""
        self.check()
        child = proc.spawn_group(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        stopped = threading.Event()
        # Set when the child's output ended: nothing of its group is left to kill.
        drained = threading.Event()
        finished = threading.Event()

        def stop() -> None:
            if not stopped.is_set():
                stopped.set()
                _stop_group(child, drained)

        take_back = self.on_cancel(stop) if self.on_cancel is not None else self._watch(stop, finished)
        try:
            assert child.stdout is not None
            for raw in iter(child.stdout.readline, b""):
                line = redact(raw.decode("utf-8", "replace").rstrip())
                if not line.strip():
                    continue
                self.lines.append(line)
                if keep is not None:
                    keep.append(line)
                self.log(line)
                self._count(line)
            drained.set()
            code = child.wait()
        except BaseException:
            stop()
            child.wait()
            raise
        finally:
            finished.set()
            take_back()
            if child.stdout is not None:
                child.stdout.close()
        if stopped.is_set() or self.cancelled.is_set():
            raise JobCancelled("the environment build was cancelled")
        return code

    def check(self) -> None:
        if self.cancelled.is_set():
            raise JobCancelled("the environment build was cancelled")

    def _watch(self, stop: Callable[[], None], finished: threading.Event) -> Callable[[], None]:
        def watch() -> None:
            while not finished.wait(_WATCH_S):
                if self.cancelled.is_set():
                    stop()
                    return

        threading.Thread(target=watch, name="env-build-cancel", daemon=True).start()
        return lambda: None

    def _count(self, line: str) -> None:
        found = _COUNT_RE.match(line)
        if found is None or self.progress is None:
            return
        word, number = found.group(1).lower(), int(found.group(2))
        if word == "resolved":
            self.total = number
            self.progress(0, number, unit="items")
        elif self.total is not None:
            done = self.total if word in ("installed", "audited") else min(number, self.total)
            self.progress(done, self.total, unit="items")


def _stop_group(child: subprocess.Popen, drained: threading.Event) -> None:
    if child.poll() is not None:
        return
    if not proc.kill_group(child.pid, signal.SIGTERM):
        with contextlib.suppress(ProcessLookupError):
            child.send_signal(signal.SIGTERM)

    def kill() -> None:
        if drained.is_set():
            return
        if not proc.kill_group(child.pid, signal.SIGKILL):
            with contextlib.suppress(ProcessLookupError):
                child.kill()

    timer = threading.Timer(_KILL_AFTER_S, kill)
    timer.daemon = True
    timer.start()


def _package_name(text: str) -> str | None:
    """``feetech-servo-sdk`` out of ``feetech-servo-sdk==1.0.0 @ registry+https://...``."""
    name = _NAME_END_RE.split(text.strip(), maxsplit=1)[0]
    return name or None


def _failure(name: str, lines: Iterable[str], *, verify: str = "") -> EnvBuildFailed:
    seen = list(lines)
    tail = seen[-FAIL_LINES:]
    shown = ("\n" + "\n".join(tail)) if tail else ""
    if verify:
        return EnvBuildFailed(f"the Python environment of {name} doesn't work: {verify}{shown}", reason="verify")
    text = "\n".join(seen)
    package = next((_package_name(m.group(1)) for r in _NEEDS_BUILD_RES if (m := r.search(text))), None)
    if package or _NEEDS_BUILD_HINT_RE.search(text):
        computer = this_computer()
        what = f"{package} has no ready-made package for {computer}" if package else (
            f"a package it needs has no ready-made package for {computer}")
        return EnvBuildFailed(f"{what}, so {name} can't be set up{shown}", reason="sdist_only", package=package)
    if _NETWORK_RE.search(text):
        return EnvBuildFailed(f"setting up {name} needs the internet, and the download failed{shown}", reason="network")
    if _RESOLVE_RE.search(text):
        because = _BECAUSE_RE.search(text)
        return EnvBuildFailed(
            f"the packages {name} needs don't fit together{shown}", reason="resolve",
            package=_package_name(because.group(1)) if because else None,
        )
    return EnvBuildFailed(f"setting up the Python environment of {name} failed{shown}", reason="other")


def _measured_need(family: _declared.Family, key: tuple[str, str]) -> int | None:
    hint = next((found for rt in family.robots if (found := rt.size_hint(*key)) is not None), None)
    return max(DISK_FLOOR, DISK_PER_DOWNLOADED_BYTE * hint) if hint is not None else None


def family_disk_needed(family: str | None, system: str | None = None, machine: str | None = None) -> int:
    """Free bytes before ``family``'s first driver env. ``None``, or a family with no size hint for the platform,
    needs the most any measured family needs there."""
    key = platform_key(system, machine)
    found = next((fam for fam in _declared.families() if fam.family == family), None)
    own = _measured_need(found, key) if found is not None else None
    if own is not None:
        return own
    measured = [need for fam in _declared.families() if (need := _measured_need(fam, key)) is not None]
    return max(measured, default=DISK_UNMEASURED)


def disk_needed(
    system: str | None = None, machine: str | None = None, *, families: Iterable[str | None] = (None,),
) -> int:
    """The most any one of ``families`` needs: one env builds at a time."""
    return max(family_disk_needed(family, system, machine) for family in families)


def disk_needed_for(extras: Iterable[str], system: str | None = None, machine: str | None = None) -> int:
    """An extra no family owns counts as a family with no size hint."""
    owners = {extra: fam.family for fam in _declared.families() for extra in fam.extras}
    return disk_needed(system, machine, families={owners.get(extra) for extra in extras})


def _check_disk(req: Requirements, *, envs_root: Path | None) -> None:
    wanted = set(req.robot_extras)
    if not wanted:
        return
    root = envs_root or _default_envs_root()
    have: set[str] = set()
    for folder in [root / app for app in _listed(root) if _APP_NAME_RE.fullmatch(app)] + [
        root / DRIVERS_FOLDER / family for family in _listed(root / DRIVERS_FOLDER) if _FAMILY_RE.fullmatch(family)
    ] + [root / FOLDERS_FOLDER / each for each in _listed(root / FOLDERS_FOLDER) if _FOLDER_ID_RE.fullmatch(each)]:
        have.update(_active_extras(folder))
    if wanted <= have:
        return
    probe = root
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    needed = disk_needed_for(wanted - have)
    if free < needed:
        raise EnvDiskFull(
            f"setting up this app needs {format_size(needed)} free for its robot driver, and only "
            f"{format_size(free)} is free. Free some space and try again",
            needed_bytes=needed,
        )


def _listed(folder: Path) -> list[str]:
    try:
        return os.listdir(folder)
    except OSError:
        return []


def _active_extras(folder: Path) -> list[str]:
    active = _read_pointer_in(folder).active
    stamp = read_stamp(folder / active) if active else None
    extras = stamp.get("extras") if stamp is not None else None
    return [e for e in extras if isinstance(e, str)] if isinstance(extras, list) else []


def _usable(folder: Path, wanted: dict[str, Any]) -> dict[str, Any] | None:
    found = read_stamp(folder)
    if found is None or not _same_stamp(found, wanted) or not (folder / "bin" / "python").exists():
        return None
    return found


def _built_at(stamp: dict[str, Any]) -> int | None:
    value = stamp.get("built_at")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _remove(folder: Path) -> None:
    """Delete an env folder, or only the link when it is a symlink (its target is never touched)."""
    if folder.is_symlink():
        folder.unlink()
    elif os.path.lexists(folder):
        _rmtree(folder)


@dataclass(frozen=True)
class _Place:
    mark: str
    folder: Path
    who: str
    what: str
    busy: str
    notify: Callable[[AppEnv], None]
    status: Callable[[], AppEnv]


def _app_place(name: str, app_dir: Path, *, envs_root: Path | None) -> _Place:
    return _Place(
        mark=name, folder=app_envs_dir(name, envs_root=envs_root), who=name,
        what=f"the Python environment of {name}", busy=f"{name}'s Python environment",
        notify=lambda env: _notify(name, env),
        status=lambda: env_status(name, apps_root=app_dir.parent, envs_root=envs_root),
    )


def _driver_place(family: str, *, envs_root: Path | None) -> _Place:
    driver = f"the {family} driver"
    return _Place(
        mark=_driver_mark(family), folder=driver_envs_dir(family, envs_root=envs_root), who=driver,
        what=driver, busy=driver,
        notify=lambda env: _notify_driver(family, env),
        status=lambda: driver_status(family, envs_root=envs_root),
    )


def _folder_place(project: Path, *, envs_root: Path | None) -> _Place:
    shown = project.name
    return _Place(
        mark=_folder_mark(project), folder=folder_envs_dir(project, envs_root=envs_root), who=shown,
        what=f"the Python environment of {shown}", busy=f"the Python environment of {shown}",
        notify=lambda _env: None,
        status=lambda: folder_status(project, envs_root=envs_root),
    )


@contextlib.contextmanager
def _build_lock(place: _Place) -> Iterator[None]:
    """An exclusive ``flock`` on ``<folder>/.building.lock``: serve and a terminal never build one env at once."""
    folder = ensure_private_dir(place.folder)
    fd = os.open(folder / LOCK_FILE, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise EnvBusy(
                f"{place.busy} is being set up by another program right now. Try again when that finishes",
                another_program=True,
            ) from exc
        yield
    finally:
        os.close(fd)


_building_lock = threading.Lock()


def build_env(
    name: str,
    app_dir: Path,
    *,
    log: Log | None = None,
    progress: ItemsProgress | None = None,
    cancelled: threading.Event | None = None,
    on_cancel: OnCancel | None = None,
    on_step: Callable[[str], None] | None = None,
    envs_root: Path | None = None,
    clock_ms: Callable[[], int] | None = None,
    robots: Iterable[str] = (),
) -> AppEnv:
    """Make sure the app ``name`` installed in ``app_dir`` has a ready environment; return it.

    ``robots`` names app robot types whose drivers the environment must hold besides those it was set up for; it
    matters only to an app whose robots need more than one driver (``picks_robots``). When adding them fails, an
    environment that was ready before stays the app's, without them.

    ``on_step`` hears ``venv``, ``install``, ``download`` (the cache wasn't enough) and ``verify``. A cancel or a
    failure removes the half-built folder and keeps the old active env. Raises ``JobCancelled``, ``EnvBuildFailed``,
    ``PythonMismatch``, ``NoUv``, ``EnvDiskFull``, or ``EnvBusy`` when the env is being built already.
    """
    app_dir = Path(app_dir)
    _check_name(name)
    try:
        manifest = Manifest.load(app_dir / MANIFEST_FILENAME)
    except ManifestError as exc:
        raise EnvBuildFailed(f"{name} has no readable manifest, so it can't be set up: {exc}") from exc
    origin = read_origin(app_dir)
    python = env_python()
    picks = picks_robots(manifest)
    listed = _read_robots(name, envs_root=envs_root) if picks else None
    chosen = listed if listed is not None else (_chosen_robots(name, manifest, envs_root=envs_root) if picks else [])
    adding = [slug for slug in dict.fromkeys(robots) if slug in manifest.compat.robots and slug not in chosen]
    if not picks:
        adding = []
    # An env that was ready before stays the app's when adding a robot's driver fails.
    was_ready = bool(adding) and env_status(name, apps_root=app_dir.parent, envs_root=envs_root).state == "ready"
    if picks and listed is None and chosen:
        # Seed robots.json from the drivers an env set up by an older engine holds, so it is not rebuilt.
        _write_robots(name, chosen, envs_root=envs_root)
    if adding:
        if not chosen and read_pointer(name, envs_root=envs_root).active is not None:
            # The robot its env was set up for until now: the first of its robots whose driver works on this OS
            # (main robot first).
            chosen = list(env_robots(name, manifest, envs_root=envs_root) or ())
        _write_robots(name, [*chosen, *adding], envs_root=envs_root)
    try:
        req = requirements_for(app_dir, manifest, robots=env_robots(name, manifest, envs_root=envs_root))
        wanted = stamp_for(name, app_dir, manifest, origin, python, requirements=req)
        note = left_out_line(manifest.name, req.left_out)
        return _build_in(
            _app_place(name, app_dir, envs_root=envs_root), req, wanted, python=python,
            check=lambda: check_python(manifest, python), notes=[note] if note else [], log=log, progress=progress,
            cancelled=cancelled, on_cancel=on_cancel, on_step=on_step, envs_root=envs_root, clock_ms=clock_ms,
        )
    except EnvBusy:
        # Another build holds the env: it was not set up for these robots, ready before or not.
        if adding:
            _forget_robots(name, adding, app_dir, envs_root=envs_root)
        raise
    except BaseException:
        if was_ready:
            _forget_robots(name, adding, app_dir, envs_root=envs_root)
        raise


def _forget_robots(name: str, slugs: list[str], app_dir: Path, *, envs_root: Path | None) -> None:
    """Best effort: a file that can't be written leaves the env stale, and Set up tries again."""
    try:
        _write_robots(name, [s for s in _read_robots(name, envs_root=envs_root) or [] if s not in slugs],
                      envs_root=envs_root)
        _notify(name, env_status(name, apps_root=app_dir.parent, envs_root=envs_root))
    except OSError as exc:
        log.warning("could not forget the robots %s was being set up for: %s", name, exc)


def build_driver_env(
    family: str,
    *,
    log: Log | None = None,
    progress: ItemsProgress | None = None,
    cancelled: threading.Event | None = None,
    on_cancel: OnCancel | None = None,
    on_step: Callable[[str], None] | None = None,
    envs_root: Path | None = None,
    clock_ms: Callable[[], int] | None = None,
) -> AppEnv:
    req = driver_requirements(family)
    python = env_python()
    wanted = driver_stamp(family, python, requirements=req)

    def check() -> None:
        if python.version is None:
            raise EnvBuildFailed(f"{python.path} does not run, so no Python environment can be made from it")

    return _build_in(
        _driver_place(family, envs_root=envs_root), req, wanted, python=python, check=check, log=log,
        progress=progress, cancelled=cancelled, on_cancel=on_cancel, on_step=on_step, envs_root=envs_root,
        clock_ms=clock_ms,
    )


def build_folder_env(
    project: Path,
    *,
    log: Log | None = None,
    progress: ItemsProgress | None = None,
    cancelled: threading.Event | None = None,
    on_step: Callable[[str], None] | None = None,
    envs_root: Path | None = None,
    clock_ms: Callable[[], int] | None = None,
) -> AppEnv:
    project = Path(project).resolve()
    manifest, req = folder_requirements(project)
    python = env_python()
    wanted = folder_stamp(project, python, requirements=req)
    note = left_out_line(manifest.name, req.left_out)
    env = _build_in(
        _folder_place(project, envs_root=envs_root), req, wanted, python=python,
        check=lambda: check_python(manifest, python), notes=[note] if note else [], log=log, progress=progress,
        cancelled=cancelled, on_cancel=None, on_step=on_step, envs_root=envs_root, clock_ms=clock_ms,
    )
    if env.path is not None and not (env.path / ENGINE_VARS_FILE).exists():
        _write_engine_vars(env.path)
    return env


# The line an earlier ``monorobot init`` wrote in .gitignore: git applies it to folders only, never to a link.
_OLD_VENV_IGNORE = ".venv/"
_VENV_IGNORES = frozenset({".venv", "/.venv"})
_GIT_TIMEOUT_S = 10.0


def link_folder_venv(
    project: Path, env: Path, *, envs_root: Path | None = None, say: Callable[[str], None] | None = None,
) -> bool:
    """Make ``<project>/.venv`` a link to ``env``, so an editor finds its Python; True when it names ``env`` after.

    A ``.venv`` that is not a link into the app folder envs is never touched. No link is made where git would
    commit it, since it names a path in the home folder; ``say`` hears why."""
    say = say or (lambda _line: None)
    project = Path(project)
    link = project / VENV_LINK
    folders = ((envs_root or _default_envs_root()) / FOLDERS_FOLDER).resolve()
    moved = False
    if link.is_symlink():
        try:
            target = Path(os.readlink(link))
        except OSError:
            return False
        if target == env:
            return True
        if not target.is_absolute() or target.parent.parent.resolve() != folders:
            return False
        moved = target.parent.name != folder_id(project)
    elif os.path.lexists(link):
        return False
    if not _venv_left_out_of_git(project, say):
        return False
    if moved:
        say("Its .venv named the Python environment of another app folder (this one was moved or copied): it now "
            "names this folder's")
    temporary = link.with_name(f"{VENV_LINK}.{os.getpid()}.tmp")
    try:
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()
        temporary.symlink_to(env, target_is_directory=True)
        os.replace(temporary, link)
    except OSError as exc:
        log.warning("could not link %s to %s: %s", link, env, exc)
        with contextlib.suppress(OSError):
            temporary.unlink()
        return False
    return True


def _venv_left_out_of_git(project: Path, say: Callable[[str], None]) -> bool:
    """Whether a ``.venv`` link stays out of git, after rewriting an old ``.venv/`` line in .gitignore. True when
    git can't answer or there is no work tree."""
    gitignore = project / ".gitignore"
    try:
        text = gitignore.read_text(encoding="utf-8") if not gitignore.is_symlink() else None
    except (OSError, UnicodeDecodeError):
        text = None
    if text is not None:
        lines = text.splitlines(keepends=True)
        stripped = [line.strip() for line in lines]
        if _OLD_VENV_IGNORE in stripped and not _VENV_IGNORES & set(stripped):
            at = stripped.index(_OLD_VENV_IGNORE)
            lines[at] = lines[at].replace(_OLD_VENV_IGNORE, ".venv", 1)
            try:
                gitignore.write_text("".join(lines), encoding="utf-8")
                say("Changed .venv/ to .venv in its .gitignore, so git leaves out the .venv link too")
            except OSError as exc:
                log.warning("could not change %s: %s", gitignore, exc)
    if not any(os.path.lexists(folder / ".git") for folder in (project.resolve(), *project.resolve().parents)):
        return True
    try:
        done = proc.run(["git", "-C", str(project), "check-ignore", "-q", VENV_LINK], env=proc.child_env(),
                        timeout=_GIT_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        log.info("git could not say whether it ignores %s: %s", project / VENV_LINK, exc)
        return True
    if done.returncode != 1:
        return True
    say("Its Python environment is not linked as .venv: git would commit the link, which names a path in your "
        "home folder. Add a line `.venv` to .gitignore and it is linked at the next start")
    return False


def _build_in(
    place: _Place,
    req: Requirements,
    wanted: dict[str, Any],
    *,
    python: PythonInfo,
    check: Callable[[], None],
    notes: Iterable[str] = (),
    log: Log | None,
    progress: ItemsProgress | None,
    cancelled: threading.Event | None,
    on_cancel: OnCancel | None,
    on_step: Callable[[str], None] | None,
    envs_root: Path | None,
    clock_ms: Callable[[], int] | None,
) -> AppEnv:
    log = log or (lambda _line: None)
    step = on_step or (lambda _name: None)
    cancelled = cancelled or threading.Event()
    clock = clock_ms or (lambda: int(time.time() * 1000))
    key = env_key(wanted)
    target = place.folder / key
    if _read_pointer_in(place.folder).active == key and (found := _usable(target, wanted)) is not None:
        return AppEnv("ready", key=key, built_at=_built_at(found), path=target)

    with _building_lock:
        if _building_key(place.mark) is not None:
            raise EnvBusy(f"{place.busy} is being set up already")
        _set_mark(place.mark, _Mark("building", key))
    place.notify(AppEnv("building", key=key))
    try:
        with _build_lock(place):
            # Read under the lock: another program may have built it.
            pointer = _read_pointer_in(place.folder)
            found = _usable(target, wanted)
            if found is None:
                check()
                for line in notes:
                    # Said once per build, not at every status read. The ``log`` parameter shadows the module's logger.
                    logging.getLogger("monorobot.envs").warning("%s", line)
                    log(line)
                uv = uv_path()
                _check_disk(req, envs_root=envs_root)
                found = _build(place.who, target, req, wanted, uv=uv, python=python.path, log=log,
                               progress=progress, cancelled=cancelled, on_cancel=on_cancel, step=step, clock=clock)
            if pointer.active != key:
                _write_pointer_in(place.folder, Pointer(active=key, previous=pointer.active))
            _set_mark(place.mark, None)
            _prune_in(place.folder, mark=place.mark)
    except (EnvBusy, JobCancelled, KeyboardInterrupt):
        _set_mark(place.mark, None)
        place.notify(place.status())
        raise
    except Exception as exc:
        error = exc if isinstance(exc, InstallError) else EnvBuildFailed(f"setting up {place.what} failed: {exc}")
        _set_mark(place.mark, _Mark("failed", key, error))
        place.notify(AppEnv("failed", key=key, error=error))
        if error is exc:
            raise
        raise error from exc
    except BaseException:
        _set_mark(place.mark, None)
        raise
    ready = AppEnv("ready", key=key, built_at=_built_at(found), path=target)
    place.notify(ready)
    return ready


def _build(
    name: str, target: Path, req: Requirements, wanted: dict[str, Any], *, uv: str, python: str, log: Log,
    progress: ItemsProgress | None, cancelled: threading.Event, on_cancel: OnCancel | None,
    step: Callable[[str], None], clock: Callable[[], int],
) -> dict[str, Any]:
    """Build ``target`` from nothing; its stamp. Whatever goes wrong, nothing is left of ``target``."""
    runner = _Runner(log=log, progress=progress, cancelled=cancelled, on_cancel=on_cancel)
    env = uv_environment()
    _remove(target)
    try:
        venv, *installs = uv_commands(target, req, uv=uv, python=python)
        step("venv")
        if runner.run(venv, env=env, cwd=target.parent) != 0:
            raise _failure(name, runner.lines)
        (target / REQUIREMENTS_FILE).write_text(req.text(), encoding="utf-8")
        (target / OVERRIDES_FILE).write_text(req.overrides_text(), encoding="utf-8")
        step("install")
        for argv in installs:
            runner.lines.clear()
            if runner.run(argv, env=env, cwd=target.parent) == 0:
                continue
            step("download")
            log("Not everything it needs is in the download cache, so the rest is downloaded")
            runner.lines.clear()
            if runner.run([a for a in argv if a != "--offline"], env=env, cwd=target.parent) != 0:
                raise _failure(name, runner.lines)
        step("verify")
        _verify(name, target, req, runner, env=env, uv=uv)
        line = _opencv_note(target, req)
        if line:
            # The ``log`` parameter shadows the module's logger here.
            logging.getLogger("monorobot.envs").info("%s: %s", name, line)
            log(line)
        # The stamp is written last, so a half-built env has none.
        stamp = {**wanted, "built_at": clock()}
        write_private_atomic(target / STAMP_FILE, json.dumps(stamp, indent=2) + "\n")
        return stamp
    except BaseException:
        with contextlib.suppress(OSError):
            _remove(target)
        raise


def _verify(name: str, target: Path, req: Requirements, runner: _Runner, *, env: dict[str, str], uv: str) -> None:
    python = str(target / "bin" / "python")
    # No UV_* for the env's own Python, which runs in the env folder, not the caller's.
    child = proc.child_env()
    printed: list[str] = []
    runner.lines.clear()
    if runner.run([python, "-c", "import monorobot; print(monorobot.__version__)"],
                  env=child, cwd=target, keep=printed) != 0:
        raise _failure(name, runner.lines, verify="monorobot doesn't import")
    version = printed[-1].strip() if printed else ""
    if version != ENGINE_VERSION:
        raise _failure(name, runner.lines, verify=f"it has monorobot {version or '?'}, not {ENGINE_VERSION}")
    modules = sorted({m for extra in req.robot_extras for m in DRIVER_MODULES.get(extra, ())})
    if modules and not switches.env_no_robot_extras():
        runner.lines.clear()
        code = "; ".join(f"import {m}" for m in modules)
        if runner.run([python, "-c", code], env=child, cwd=target) != 0:
            raise _failure(name, runner.lines, verify="its robot driver doesn't import")
    listed: list[str] = []
    runner.lines.clear()
    if runner.run(uv_list_command(target, uv=uv), env=env, cwd=target.parent, keep=listed) != 0:
        raise _failure(name, runner.lines, verify="its packages can't be listed")
    names = _listed_names(listed)
    if names is None:
        raise _failure(name, runner.lines, verify="its packages can't be listed")
    opencv = sorted(n for n in names if canonicalize_name(n).startswith("opencv-"))
    if len(opencv) > 1:
        raise _failure(name, [], verify=f"it holds {len(opencv)} OpenCV packages ({', '.join(opencv)}), not one")


def _listed_names(lines: list[str]) -> list[str] | None:
    """The package names in ``uv pip list --format json`` output (a JSON list on one line), or None."""
    for line in reversed(lines):
        text = line.strip()
        if not text.startswith("["):
            continue
        try:
            listed = json.loads(text)
        except ValueError:
            continue
        if isinstance(listed, list):
            return [str(p["name"]) for p in listed if isinstance(p, dict) and "name" in p]
    return None


def switch_to_previous(
    name: str, app_dir: Path | None = None, *, apps_root: Path | None = None, envs_root: Path | None = None,
) -> bool:
    """Point the app back at its previous env when it fits the app as installed now. False when it must be rebuilt."""
    if app_dir is None:
        app = installed_app(name, apps_root=apps_root)
        if app is None:
            return False
        app_dir = app.path
    app_dir = Path(app_dir)
    try:
        manifest = Manifest.load(app_dir / MANIFEST_FILENAME)
        wanted = stamp_for(name, app_dir, manifest, read_origin(app_dir), env_python(), envs_root=envs_root)
    except (ManifestError, InstallError, OSError, ValueError):
        return False
    key = env_key(wanted)
    pointer = read_pointer(name, envs_root=envs_root)
    usable = _usable(env_dir(name, key, envs_root=envs_root), wanted) is not None
    if pointer.active == key:
        return usable
    if pointer.previous != key or not usable:
        return False
    write_pointer(name, Pointer(active=key, previous=pointer.active), envs_root=envs_root)
    _set_mark(name, None)
    _notify(name, env_status(name, apps_root=app_dir.parent, envs_root=envs_root))
    return True


ENGINE_MARK_FILE = ".engine"
CACHE_CLEAN_TIMEOUT_S = 60.0


def _other_engine(stamp: dict[str, Any] | None, engine: str, sha256: str) -> bool:
    return (stamp is not None and stamp.get("engine_source") == SOURCE_WHEEL
            and (stamp.get("engine_id") != engine or stamp.get("engine_sha256") != sha256))


def _forget_in(folder: Path, *, mark: str, engine: str, sha256: str) -> tuple[list[str], bool]:
    """Remove the envs in ``folder`` another bundled engine built and fix ``active.json``. Returns the keys removed,
    and False when the folder was being built or a removal failed."""
    if _building_key(mark) is not None:
        return [], False
    try:
        fd = os.open(folder / LOCK_FILE, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except OSError:
        return [], False
    removed: list[str] = []
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return [], False
        whole = True
        for key in _folders_in(folder):
            if not _other_engine(read_stamp(folder / key), engine, sha256):
                continue
            try:
                _remove(folder / key)
            except OSError as exc:
                log.warning("could not remove the environment %s in %s, built by another engine: %s", key, folder, exc)
                whole = False
                continue
            removed.append(key)
        if removed:
            pointer = _read_pointer_in(folder)
            kept = Pointer(active=None if pointer.active in removed else pointer.active,
                           previous=None if pointer.previous in removed else pointer.previous)
            if kept != pointer:
                _write_pointer_in(folder, kept)
        return removed, whole
    finally:
        os.close(fd)


def forget_other_engines(*, envs_root: Path | None = None, timeout: float = CACHE_CLEAN_TIMEOUT_S) -> list[str]:
    """Once per bundled engine id, remove every env another bundled engine built and monorobot from uv's cache.

    A folder being built is skipped. ``envs/.engine`` records the id once all of it went. Returns the envs
    removed, as ``<app>/<key>`` or ``.drivers/<family>/<key>``.
    """
    engine = engine_id()
    wheel = os.environ.get(ENGINE_WHEEL_ENV, "").strip()
    if engine is None or not wheel:
        return []
    root = envs_root or _default_envs_root()
    mark = root / ENGINE_MARK_FILE
    try:
        if mark.read_text(encoding="utf-8").strip() == engine:
            return []
    except OSError:
        pass
    try:
        sha256 = _file_sha256(Path(wheel).expanduser().resolve())
    except OSError as exc:
        log.warning("could not read the engine wheel %s, so no older engine's environment was removed: %s", wheel, exc)
        return []
    removed: list[str] = []
    whole = True
    places = [(root / name, name, name) for name in _listed(root) if _APP_NAME_RE.fullmatch(name)]
    drivers = root / DRIVERS_FOLDER
    places += [(drivers / family, _driver_mark(family), f"{DRIVERS_FOLDER}/{family}")
               for family in _listed(drivers) if _FAMILY_RE.fullmatch(family)]
    folders = root / FOLDERS_FOLDER
    places += [(folders / each, f"{FOLDERS_FOLDER}/{each}", f"{FOLDERS_FOLDER}/{each}")
               for each in _listed(folders) if _FOLDER_ID_RE.fullmatch(each)]
    for folder, mark_key, shown in places:
        if folder.is_symlink() or not folder.is_dir():
            continue
        keys, done = _forget_in(folder, mark=mark_key, engine=engine, sha256=sha256)
        removed += [f"{shown}/{key}" for key in keys]
        whole = whole and done
    if removed:
        log.info("removed %d environment(s) built by another engine: %s", len(removed), ", ".join(removed))
    whole = _clean_engine_cache(timeout) and whole
    if whole:
        try:
            write_private_atomic(ensure_private_dir(root) / ENGINE_MARK_FILE, engine + "\n")
        except OSError as exc:
            log.warning("could not write %s: %s", mark, exc)
    return removed


def _clean_engine_cache(timeout: float) -> bool:
    try:
        argv = [uv_path(), "cache", "clean", "monorobot"]
    except NoUv:
        return False
    try:
        out = proc.run(argv, env=uv_environment(), timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("could not clean monorobot out of uv's download cache: %s", exc)
        return False
    if out.returncode != 0:
        tail = " ".join((out.stderr or out.stdout or "").split()[-30:])
        log.warning("uv could not clean monorobot out of its download cache (exit code %d): %s", out.returncode,
                    redact(tail))
        return False
    log.info("cleaned monorobot out of uv's download cache")
    return True


def remove_envs(name: str, *, envs_root: Path | None = None) -> bool:
    folder = app_envs_dir(name, envs_root=envs_root)
    if _building_key(name) is not None:
        raise EnvBusy(f"{name}'s Python environment is being set up right now. Try again when that finishes")
    _set_mark(name, None)
    if not os.path.lexists(folder):
        return False
    _remove(folder)
    _notify(name, AppEnv("missing"))
    return True


__all__ = [
    "ACTIVE_FILE",
    "BUILD_EXCEPTIONS",
    "BUILD_EXCEPTIONS_ON",
    "DEVICE_EXTRAS",
    "DISK_FLOOR",
    "DISK_MEASURED",
    "DISK_MEASURED_CUDA",
    "DISK_PER_DOWNLOADED_BYTE",
    "DISK_UNMEASURED",
    "DRIVERS_FOLDER",
    "DRIVER_MODULES",
    "ENGINE_MARK_FILE",
    "ENV_SCHEMA",
    "ENGINE_VARS",
    "ENGINE_VARS_FILE",
    "FOLDERS_FOLDER",
    "VENV_LINK",
    "KEEP",
    "LOCK_FILE",
    "OVERRIDES_FILE",
    "REASONS",
    "REQUIREMENTS_FILE",
    "ROBOTS_FILE",
    "STAMP_FILE",
    "STATES",
    "UV_ENV",
    "AppEnv",
    "EnvBuildFailed",
    "EnvBusy",
    "EnvDiskFull",
    "NoUv",
    "Pointer",
    "PythonInfo",
    "PROVIDED_OPENCV",
    "SAME_CV2",
    "PythonMismatch",
    "Requirements",
    "add_driver_listener",
    "add_listener",
    "app_envs_dir",
    "app_type_of",
    "app_sha256",
    "build_driver_env",
    "build_env",
    "default_robot",
    "build_exceptions",
    "build_folder_env",
    "engine_is_the_apps",
    "folder_envs_dir",
    "folder_id",
    "folder_requirements",
    "folder_stamp",
    "folder_status",
    "link_folder_venv",
    "running_folder_env",
    "take_engine_of",
    "check_python",
    "dev_checkout",
    "disk_needed",
    "disk_needed_for",
    "driver_envs_dir",
    "driver_requirements",
    "driver_stamp",
    "driver_status",
    "engine_id",
    "env_dir",
    "env_folders",
    "env_key",
    "env_python",
    "env_robots",
    "env_status",
    "family_disk_needed",
    "excluded_opencv",
    "forget_other_engines",
    "refused_opencv",
    "kept_robots",
    "picks_robots",
    "prune",
    "read_driver_pointer",
    "read_pointer",
    "read_stamp",
    "remove_driver_listener",
    "remove_envs",
    "remove_listener",
    "requirements_for",
    "robot_names",
    "robots_to_add",
    "reset_marks",
    "stamp_for",
    "switch_to_previous",
    "uv_commands",
    "uv_environment",
    "uv_list_command",
    "uv_path",
    "write_pointer",
]
