"""This machine's robot settings (``monorobot robot bind``), laid over an app's robot.yaml when it starts.

Each key bound for a robot type replaces the same key under that robot's ``kwargs``; other keys keep
the app's value. Only ``monorobot start`` applies them: ``python main.py`` reads robot.yaml as it is.
Robot App Store passes a run settings file in the same format instead.
A bound ``port`` is a ``/dev/tty.usbmodem...`` name on macOS and a ``/dev/serial/by-id/`` name on Linux.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap
from ruamel.yaml.error import YAMLError

from monorobot.paths import ensure_private_dir, monorobot_home, tilde

if TYPE_CHECKING:
    from monorobot.sdk.app_config import AppConfig

BINDINGS_FILENAME = "bindings.yaml"
_HEADER = (
    "Robot settings for this machine, written by `monorobot robot bind`.\n"
    "When `monorobot start` runs an app for one of these robots here, each setting below\n"
    "replaces the same setting in the app's robot.yaml; settings not listed keep the app's value."
)


class BindingError(ValueError):
    """The bindings file can't be read or written."""


def bindings_path() -> Path:
    return monorobot_home() / BINDINGS_FILENAME


def _robots(data: Any, path: Path) -> Mapping[str, Any]:
    where = tilde(path)
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise BindingError(f"{where} must start with `robots:`")
    robots = data.get("robots")
    if robots is None:
        return {}
    if not isinstance(robots, Mapping):
        raise BindingError(f"`robots:` in {where} must be `robot: settings` pairs")
    for slug, entry in robots.items():
        if not isinstance(slug, str) or not isinstance(entry, Mapping):
            raise BindingError(f"{where}: `{slug}` must hold `kwargs:` with `key: value` pairs")
        kwargs = entry.get("kwargs")
        if kwargs is not None and (not isinstance(kwargs, Mapping) or not all(isinstance(k, str) for k in kwargs)):
            raise BindingError(f"{where}: `{slug}.kwargs` must be `key: value` pairs")
    return robots


def _load(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as exc:
        raise BindingError(f"cannot read {tilde(path)}: {exc}") from exc
    try:
        return YAML(typ="safe").load(text)
    except YAMLError as exc:
        raise BindingError(f"{tilde(path)} is not valid YAML: {exc}") from exc


def _kwargs_by_type(data: Any, path: Path) -> dict[str, dict[str, Any]]:
    return {slug: dict(entry.get("kwargs") or {}) for slug, entry in _robots(data, path).items()}


def load_bindings(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Robot type to settings, as plain values. Empty when nothing is bound yet."""
    path = path or bindings_path()
    return _kwargs_by_type(_load(path), path)


def binding_for(robot_type: str, path: Path | None = None) -> dict[str, Any]:
    """The settings bound for ``robot_type`` on this machine (empty when none)."""
    return load_bindings(path).get(robot_type, {})


class RunSettingsError(ValueError):
    """The run settings don't fit the app: a robot type it doesn't run on, or a required camera left out."""


@dataclass(frozen=True)
class RunSettings:
    """A run settings file, or this machine's bindings read the same way.

    ``peers`` maps an ``also_uses`` name to the type the run drives it as; ``left_out`` holds the
    names the run leaves out. ``devices`` is None when the file has no ``devices:`` section.
    """

    isolate: bool | None = None
    robot_type: str | None = None
    peers: Mapping[str, str] = field(default_factory=dict)
    robots: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    devices: Mapping[str, Mapping[str, Any]] | None = None
    left_out: frozenset[str] = frozenset()

    def changes(self, config: AppConfig) -> bool:
        """Whether laying these settings over ``config`` changes anything."""
        if (self.isolate is not None or self.robot_type is not None or self.peers or self.left_out
                or self.devices is not None):
            return True
        return any(t in self.robots for t in (config.robot.type, *(p.type for p in config.also_uses)))


def _slug(value: Any, where: str, what: str) -> str:
    from monorobot.packaging.manifest import ROBOT_TYPE_RE

    if not isinstance(value, str) or not ROBOT_TYPE_RE.fullmatch(value):
        raise BindingError(f"{where}: `{what}` must be a robot type (got {value!r})")
    return value


def _run_section(
    data: Mapping[str, Any], where: str,
) -> tuple[bool | None, str | None, dict[str, str], frozenset[str]]:
    run = data.get("run")
    if run is None:
        return None, None, {}, frozenset()
    if not isinstance(run, Mapping):
        raise BindingError(f"{where}: `run:` must hold `isolate`, `robot_type` and `peers`")
    isolate = run.get("isolate")
    if isolate is not None and not isinstance(isolate, bool):
        raise BindingError(f"{where}: `run.isolate` must be true or false (got {isolate!r})")
    robot_type = run.get("robot_type")
    if robot_type is not None:
        robot_type = _slug(robot_type, where, "run.robot_type")
    peers: dict[str, str] = {}
    left_out: set[str] = set()
    raw = run.get("peers") or {}
    if not isinstance(raw, Mapping):
        raise BindingError(f"{where}: `run.peers` must be `name: {{type: ...}}` pairs")
    for name, entry in raw.items():
        if isinstance(name, str) and entry is None:
            left_out.add(name)
            continue
        if not isinstance(name, str) or not isinstance(entry, Mapping) or "type" not in entry:
            raise BindingError(f"{where}: `run.peers.{name}` must hold `type:`, or be null")
        peers[name] = _slug(entry["type"], where, f"run.peers.{name}.type")
    return isolate, robot_type, peers, frozenset(left_out)


def _devices_section(data: Mapping[str, Any], where: str) -> dict[str, dict[str, Any]] | None:
    if "devices" not in data:
        return None
    raw = data["devices"] or {}
    if not isinstance(raw, Mapping):
        raise BindingError(f"{where}: `devices:` must be `name: {{kwargs: ...}}` pairs")
    devices: dict[str, dict[str, Any]] = {}
    for name, entry in raw.items():
        kwargs = entry.get("kwargs") if isinstance(entry, Mapping) else None
        if not isinstance(name, str) or not isinstance(entry, Mapping) or (
            kwargs is not None and (not isinstance(kwargs, Mapping) or not all(isinstance(k, str) for k in kwargs))
        ):
            raise BindingError(f"{where}: `devices.{name}` must hold `kwargs:` with `key: value` pairs")
        devices[name] = dict(kwargs or {})
    return devices


def load_run_settings(path: Path) -> RunSettings:
    """Read a run settings file (``start --binding``): ``run:``, ``robots:`` and ``devices:``.

    A file with only ``robots:`` (a bindings file) reads as robot settings alone. Raises
    ``BindingError`` for a file that can't be read or has the wrong shape.
    """
    data = _load(path)
    if data is None:
        if not path.is_file():
            raise BindingError(f"{tilde(path)} not found")
        return RunSettings()
    robots = _kwargs_by_type(data, path)
    where = tilde(path)
    isolate, robot_type, peers, left_out = _run_section(data, where)
    return RunSettings(
        isolate=isolate, robot_type=robot_type, peers=peers, robots=robots,
        devices=_devices_section(data, where), left_out=left_out,
    )


def machine_settings(path: Path | None = None) -> RunSettings:
    """This machine's bindings (``~/.monorobot/bindings.yaml``) as run settings: robot settings only."""
    return RunSettings(robots=load_bindings(path))


def _plays(robot_type: str, wanted: Collection[str]) -> bool:
    """Whether ``robot_type`` is one of ``wanted``, or a simulated type standing in for one."""
    from monorobot.detect.types import stands_in_for

    return robot_type in wanted or stands_in_for(robot_type) in wanted


def apply_run_settings(
    config: AppConfig,
    settings: RunSettings,
    *,
    app_robots: Collection[str] | None = None,
) -> AppConfig:
    """A copy of ``config`` with ``settings`` laid over it.

    A robot run as another type takes that type's settings instead of the app's; ``app_robots`` (the
    manifest's ``compat.robots``) limits which types it may become. A peer the run leaves out is dropped,
    and with a ``devices:`` section so is an optional camera it does not name. Raises
    ``RunSettingsError`` when a required robot or camera would be left out, or a type does not fit.
    """
    from monorobot.devices.registry import device_kind

    out = copy.deepcopy(config)
    if settings.isolate is not None:
        out.robot.isolate = settings.isolate
        for peer in out.also_uses:
            peer.isolate = settings.isolate

    wanted = settings.robot_type or out.robot.type
    if wanted != out.robot.type:
        if app_robots is not None and not _plays(wanted, app_robots):
            raise RunSettingsError(
                f"this app doesn't run on {wanted}: its robots are {', '.join(app_robots) or out.robot.type}"
            )
        out.robot.type = wanted
        out.robot.kwargs = dict(settings.robots.get(wanted, {}))
    else:
        out.robot.kwargs.update(settings.robots.get(wanted, {}))

    names = {peer.name for peer in out.also_uses}
    unknown = sorted((set(settings.peers) | settings.left_out) - names)
    if unknown:
        raise RunSettingsError(f"this app uses no robot named {unknown[0]} (run.peers)")
    peers = []
    for peer in out.also_uses:
        if peer.name in settings.left_out:
            if peer.required:
                raise RunSettingsError(f"the app needs its {peer.name}, so the run can't leave it out")
            continue
        wanted = settings.peers.get(peer.name, peer.type)
        if wanted != peer.type:
            if not _plays(wanted, (peer.type,)):
                raise RunSettingsError(f"the app's {peer.name} can't be a {wanted}: it is a {peer.type}")
            peer.type = wanted
            peer.kwargs = dict(settings.robots.get(wanted, {}))
        else:
            peer.kwargs.update(settings.robots.get(peer.type, {}))
        peers.append(peer)
    out.also_uses = peers

    if settings.devices is not None:
        kept = []
        for dev in out.devices:
            if dev.name in settings.devices:
                dev.kwargs.update(settings.devices[dev.name])
            elif device_kind(dev.type) == "camera":
                if dev.required:
                    raise RunSettingsError(f"no camera for the app's {dev.name}, which it needs")
                continue
            kept.append(dev)
        out.devices = kept
    return out


def _load_for_edit(path: Path) -> tuple[YAML, CommentedMap]:
    y = YAML()
    y.indent(mapping=2, sequence=4, offset=2)
    try:
        data = y.load(path) if path.is_file() else None
    except (OSError, UnicodeDecodeError) as exc:
        raise BindingError(f"cannot read {tilde(path)}: {exc}") from exc
    except YAMLError as exc:
        raise BindingError(f"{tilde(path)} is not valid YAML: {exc}") from exc
    _robots(data, path)
    if data is None:
        data = CommentedMap()
        data.yaml_set_start_comment(_HEADER)
    if data.get("robots") is None:
        data["robots"] = CommentedMap()
    return y, data


def _save(y: YAML, data: CommentedMap, path: Path) -> None:
    ensure_private_dir(path.parent)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            y.dump(data, stream)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def bind(robot_type: str, kwargs: Mapping[str, Any], path: Path | None = None) -> dict[str, Any]:
    """Set ``kwargs`` for ``robot_type``, keeping its other bound settings; return all of them."""
    path = path or bindings_path()
    y, data = _load_for_edit(path)
    robots = data["robots"]
    entry = robots.get(robot_type)
    if entry is None:
        entry = robots[robot_type] = CommentedMap()
    if entry.get("kwargs") is None:
        entry["kwargs"] = CommentedMap()
    for key, value in kwargs.items():
        entry["kwargs"][key] = value
    _save(y, data, path)
    return binding_for(robot_type, path)


def unbind(robot_type: str, keys: Iterable[str] = (), path: Path | None = None) -> list[str]:
    """Remove the named settings of ``robot_type`` (all of them when none are named); return those removed.

    Raises ``KeyError`` naming what isn't bound.
    """
    path = path or bindings_path()
    y, data = _load_for_edit(path)
    robots = data["robots"]
    if robot_type not in robots:
        raise KeyError(robot_type)
    settings = robots[robot_type].get("kwargs") or {}
    wanted = list(keys)
    missing = [k for k in wanted if k not in settings]
    if missing:
        raise KeyError(missing[0])
    if not wanted or set(wanted) == set(settings):
        removed = [str(k) for k in settings]
        del robots[robot_type]
    else:
        removed = wanted
        for key in wanted:
            del settings[key]
    _save(y, data, path)
    return removed


__all__ = [
    "BINDINGS_FILENAME",
    "BindingError",
    "RunSettings",
    "RunSettingsError",
    "apply_run_settings",
    "bind",
    "binding_for",
    "bindings_path",
    "load_bindings",
    "load_run_settings",
    "machine_settings",
    "unbind",
]
