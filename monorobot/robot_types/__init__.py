"""The robot types this engine knows, declared one TOML file per robot family in this folder.

To add a family, copy a neighbour's file, then run ``scripts/export_robot_types.py`` and sync the desktop and
website copies of the export. The maps in ``hal/registry.py``, ``detect/types.py`` and both ``DRIVER_MODULES`` are
built from these files at import time. The allowed words of each key are in ``_schema.py``; any other key is refused.

Top level
    ``family`` (required, the file name), ``position`` (required, 1..9999, unique, the listing order), ``extra``
    (required, the extra a row installs, ``""`` for none), ``extras`` (required, every extra the family owns),
    ``shared`` (robot keys every row gets), ``robot`` (one or more ``[[robot]]`` tables), ``env``.

``[[robot]]`` (``[shared]`` may not hold ``slug``, ``name``, ``adapter`` or ``hal_ports``)
    Required: ``slug`` (unique), ``name`` and ``model`` (shown to people, no ``_``), ``kind``, ``macos``,
    ``linux``, ``connect``, ``add_by_hand``, ``stop_effect``, ``capabilities`` (the kind, then only ``gripper``),
    ``joints``, ``adapter`` (``package.module:ClassName``), ``hal_ports`` (command port, then telemetry port).
    Optional: ``maker``, ``role``, ``simulated`` with ``stands_in_for`` (the slug it stands in for), ``usb_ids``
    (``vid:pid``, lower-case hex), ``auto_usb_ids`` (the ``usb_ids`` probed on their own), ``default_net_port``,
    ``size_hints`` (``{system, machine, bytes}`` tables), ``address_kwargs`` (with ``address`` in
    ``add_by_hand``: the host argument, or the host and TCP port arguments), ``address_clears`` (adapter arguments
    set to None in a run by address), ``preview`` (never run on a real robot; then ``tested_against`` and
    ``limits_source`` are required), ``machines`` (``x86_64`` or ``arm64``, when the driver has wheels for some
    machines only), ``machines_by_os`` (``macos`` and/or ``linux`` lists that replace ``machines`` on that OS),
    ``python_below`` (``"3.N"``, N at least 13), ``device_kwargs`` (usb or can only: one or two adapter arguments
    that each name a device), ``lower`` (with ``stop_effect = "holds"`` only).

``[env]``
    ``driver_modules`` (extra to the modules the env check imports after a build) and ``needs_a_build``
    (``macos`` and ``linux``, each extra to the packages with no wheel on that system).

This module imports only the standard library and ``_schema``.
"""

from __future__ import annotations

import functools
import json
import keyword
import re
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from monorobot.robot_types._schema import (
    _SUPPORT_COLUMNS,
    ADD_WAYS,
    CONNECTS,
    DEFAULT_DEVICE_KWARGS,
    KINDS,
    LOWER_KINDS,
    OS_SUPPORT,
    PREVIEW_LINE,
    STOP_EFFECTS,
    RobotType,
    platform_key,
)

DECLARATIONS_DIR: Path = Path(__file__).resolve().parent

ROLES = ("follower", "leader")
_SLUG = re.compile(r"[a-z][a-z0-9_]{1,63}")
_USB_ID = re.compile(r"[0-9a-f]{4}:[0-9a-f]{4}")
_ADAPTER = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+:[A-Za-z_]\w*")
_HAL_PORTS = range(1024, 65536)
_POSITIONS = range(1, 10000)
_OS_KEYS = {"macos": "Darwin", "linux": "Linux"}
_NEEDS_A_BUILD_SYSTEMS = _OS_KEYS


class DeclarationError(ValueError):
    """A declaration file breaks a rule. The message names the file and the key."""


@dataclass(frozen=True)
class Adapter:
    module: str
    class_name: str
    hal_ports: tuple[int, int]


@dataclass(frozen=True)
class Family:
    family: str
    position: int
    extra: str
    extras: tuple[str, ...]
    robots: tuple[RobotType, ...]
    adapters: Mapping[str, Adapter]
    driver_modules: Mapping[str, tuple[str, ...]]
    # System ("Darwin" or "Linux"), then extra, then packages.
    needs_a_build: Mapping[str, Mapping[str, frozenset[str]]]
    source: Path


class _Bad(Exception):
    pass


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise _Bad(f"must be a string, not {type(value).__name__}")
    return value


def _one_of(words: tuple[str, ...]) -> Callable[[Any], str]:
    def check(value: Any) -> str:
        if _text(value) not in words:
            raise _Bad(f"must be one of {', '.join(words)}, not {value!r}")
        return value
    return check


def _texts(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise _Bad(f"must be a list of strings, not {type(value).__name__}")
    for item in value:
        if not isinstance(item, str):
            raise _Bad(f"must be a list of strings, not one holding {type(item).__name__}")
    return tuple(value)


def _all_of(words: tuple[str, ...]) -> Callable[[Any], tuple[str, ...]]:
    def check(value: Any) -> tuple[str, ...]:
        items = _texts(value)
        for item in items:
            if item not in words:
                raise _Bad(f"each item must be one of {', '.join(words)}, not {item!r}")
        return items
    return check


def _slug(value: Any) -> str:
    if not _SLUG.fullmatch(_text(value)):
        raise _Bad(f"{value!r} is not a slug (a lower-case letter, then 1 to 63 of a-z, 0-9 and _)")
    return value


def _people_text(value: Any) -> str:
    if "_" in _text(value):
        raise _Bad(f"{value!r} is shown to people and must not hold _")
    return value


def _usb_ids(value: Any) -> tuple[str, ...]:
    items = _texts(value)
    for item in items:
        if not _USB_ID.fullmatch(item):
            raise _Bad(f"{item!r} is not a USB id (vid:pid, lower-case hex)")
    return items


def _integer(value: Any) -> int:
    if not _is_int(value):
        raise _Bad(f"must be an integer, not {type(value).__name__}")
    return value


def _flag(value: Any) -> bool:
    if not isinstance(value, bool):
        raise _Bad(f"must be true or false, not {type(value).__name__}")
    return value


def _address_kwargs(value: Any) -> tuple[str] | tuple[str, str]:
    items = _texts(value)
    if len(items) == 1:
        return (items[0],)
    if len(items) != 2:
        raise _Bad(f"must name the host argument, or the host and the TCP port, not {len(items)} arguments")
    if items[0] == items[1]:
        raise _Bad(f"names {items[0]!r} twice")
    return items[0], items[1]


def _unique_texts(value: Any) -> tuple[str, ...]:
    items = _texts(value)
    for item in items:
        if items.count(item) > 1:
            raise _Bad(f"names {item!r} twice")
    return items


def _device_kwargs(value: Any) -> tuple[str, ...]:
    items = _unique_texts(value)
    if not 1 <= len(items) <= 2:
        raise _Bad(f"must name one or two of the adapter's arguments, not {len(items)}")
    for item in items:
        if not item.isidentifier() or keyword.iskeyword(item):
            raise _Bad(f"{item!r} is not an argument name")
    return items


def _machines(value: Any) -> tuple[str, ...]:
    items = _texts(value)
    if not items:
        raise _Bad("must name one machine or more; leave it out for every machine")
    for item in items:
        if platform_key("Linux", item)[1] != item:
            raise _Bad(f"machine {item!r} must be written {platform_key('Linux', item)[1]!r}")
    if len(set(items)) != len(items):
        raise _Bad("names a machine twice")
    return items


_PYTHON_BELOW = re.compile(r"3\.(\d{2,3})")


def _machines_by_os(value: Any) -> tuple[tuple[str, tuple[str, ...]], ...]:
    if not isinstance(value, dict):
        raise _Bad(f"must be a table of macos and/or linux = [machines], not {type(value).__name__}")
    if not value:
        raise _Bad("must name macos or linux; leave it out to use machines on every OS")
    found = []
    for key, machines in value.items():
        if key not in _OS_KEYS:
            raise _Bad(f"{key!r} is not an OS: only macos and linux")
        try:
            found.append((_OS_KEYS[key], _machines(machines)))
        except _Bad as bad:
            raise _Bad(f"{key}: {bad}") from None
    return tuple(found)


def _python_below(value: Any) -> tuple[int, int]:
    match = _PYTHON_BELOW.fullmatch(_text(value))
    if match is None or int(match[1]) < 13:
        raise _Bad(f"{value!r} must be \"3.N\" with N at least 13 (the engine needs Python 3.12 or later)")
    return 3, int(match[1])


def _hal_ports(value: Any) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2 or not all(_is_int(port) for port in value):
        raise _Bad("must be a list of two integers, the command port and the telemetry port")
    for port in value:
        if port not in _HAL_PORTS:
            raise _Bad(f"{port} is outside 1024..65535")
    if value[0] == value[1]:
        raise _Bad(f"the two ports are the same, {value[0]}")
    return value[0], value[1]


def _adapter(value: Any) -> str:
    if not _ADAPTER.fullmatch(_text(value)):
        raise _Bad(f"{value!r} is not of the form package.module:ClassName")
    return value


_SIZE_HINT_KEYS = ("system", "machine", "bytes")


def _size_hints(value: Any) -> tuple[tuple[tuple[str, str], int], ...]:
    if not isinstance(value, list):
        raise _Bad(f"must be a list of {{system, machine, bytes}} tables, not {type(value).__name__}")
    hints = []
    for item in value:
        if not isinstance(item, dict):
            raise _Bad(f"each item must be a {{system, machine, bytes}} table, not {type(item).__name__}")
        unknown = sorted(set(item) - set(_SIZE_HINT_KEYS))
        if unknown:
            raise _Bad(f"unknown key {unknown[0]!r}")
        missing = [key for key in _SIZE_HINT_KEYS if key not in item]
        if missing:
            raise _Bad(f"missing {missing[0]!r}")
        system, machine, size = item["system"], item["machine"], item["bytes"]
        if not isinstance(system, str) or system not in _SUPPORT_COLUMNS:
            raise _Bad(f"system must be one of {', '.join(_SUPPORT_COLUMNS)}, not {system!r}")
        if not isinstance(machine, str) or platform_key(system, machine)[1] != machine:
            raise _Bad(f"machine {machine!r} must be written {platform_key(system, str(machine))[1]!r}")
        if not _is_int(size) or size <= 0:
            raise _Bad(f"bytes must be a positive integer, not {size!r}")
        hints.append(((system, machine), size))
    return tuple(hints)


# Each robot key: its check, then _REQUIRED or its value when absent.
_REQUIRED = object()
_ROBOT_KEYS: dict[str, tuple[Callable[[Any], Any], Any]] = {
    "slug": (_slug, _REQUIRED),
    "name": (_people_text, _REQUIRED),
    "model": (_people_text, _REQUIRED),
    "maker": (_text, None),
    "kind": (_one_of(KINDS), _REQUIRED),
    "role": (_one_of(ROLES), None),
    "macos": (_one_of(OS_SUPPORT), _REQUIRED),
    "linux": (_one_of(OS_SUPPORT), _REQUIRED),
    "connect": (_one_of(CONNECTS), _REQUIRED),
    "add_by_hand": (_all_of(ADD_WAYS), _REQUIRED),
    "simulated": (_flag, False),
    "stands_in_for": (_slug, None),
    "stop_effect": (_one_of(STOP_EFFECTS), _REQUIRED),
    "capabilities": (_texts, _REQUIRED),
    "joints": (_texts, _REQUIRED),
    "usb_ids": (_usb_ids, ()),
    "default_net_port": (_integer, None),
    "auto_usb_ids": (_usb_ids, ()),
    "size_hints": (_size_hints, ()),
    "address_kwargs": (_address_kwargs, None),
    "address_clears": (_unique_texts, ()),
    "preview": (_flag, False),
    "tested_against": (_text, None),
    "limits_source": (_text, None),
    "machines": (_machines, ()),
    "machines_by_os": (_machines_by_os, ()),
    "python_below": (_python_below, None),
    "device_kwargs": (_device_kwargs, ()),
    "lower": (_one_of(LOWER_KINDS), None),
    "adapter": (_adapter, _REQUIRED),
    "hal_ports": (_hal_ports, _REQUIRED),
}
# Keys every row sets itself; [shared] may not hold them.
_OWN_KEYS = ("slug", "name", "adapter", "hal_ports")
_TOP_KEYS = ("family", "position", "extra", "extras", "shared", "robot", "env")
_ENV_KEYS = ("driver_modules", "needs_a_build")


def _fail(path: Path, key: str, reason: str) -> DeclarationError:
    return DeclarationError(f"{path.name}: {key}: {reason}")


def _check(path: Path, key: str, check: Callable[[Any], Any], value: Any) -> Any:
    try:
        return check(value)
    except _Bad as bad:
        raise _fail(path, key, str(bad)) from None


def _unknown_keys(path: Path, where: str, table: dict[str, Any], known: tuple[str, ...] | dict[str, Any]) -> None:
    for key in table:
        if key not in known:
            raise _fail(path, f"{where}{key}", "unknown key")


def _extra_lists(path: Path, where: str, value: Any, extras: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    if not isinstance(value, dict):
        raise _fail(path, where, f"must be a table of extra = [names], not {type(value).__name__}")
    found = {}
    for extra, names in value.items():
        if extra not in extras:
            raise _fail(path, f"{where}.{extra}", f"{extra!r} is not one of this family's extras")
        found[extra] = _check(path, f"{where}.{extra}", _texts, names)
    return found


def _robot(path: Path, index: int, table: Any, shared: dict[str, Any], family: str, extra: str) -> tuple[
        RobotType, Adapter]:
    where = f"robot[{index}]"
    if not isinstance(table, dict):
        raise _fail(path, where, f"must be a table, not {type(table).__name__}")
    _unknown_keys(path, f"{where}.", table, _ROBOT_KEYS)
    merged = {**shared, **table}
    if "slug" in merged:
        where = f"robot {_check(path, f'{where}.slug', _slug, merged['slug'])}"
    values: dict[str, Any] = {}
    for key, (check, absent) in _ROBOT_KEYS.items():
        if key not in merged:
            if absent is _REQUIRED:
                raise _fail(path, f"{where}.{key}", "missing")
            values[key] = absent
            continue
        values[key] = _check(path, f"{where}.{key}", check, merged[key])
    capabilities = values["capabilities"]
    if not capabilities or capabilities[0] != values["kind"]:
        raise _fail(path, f"{where}.capabilities", f"must start with the kind, {values['kind']!r}")
    if any(item != "gripper" for item in capabilities[1:]):
        raise _fail(path, f"{where}.capabilities", "may hold only 'gripper' after the kind")
    if not set(values["auto_usb_ids"]) <= set(values["usb_ids"]):
        raise _fail(path, f"{where}.auto_usb_ids", "every id must also be in usb_ids")
    if values["simulated"] and values["stands_in_for"] is None:
        raise _fail(path, f"{where}.stands_in_for", "a simulated robot must name the type it stands in for")
    if not values["simulated"] and values["stands_in_for"] is not None:
        raise _fail(path, f"{where}.stands_in_for", "only a simulated robot stands in for another")
    if values["preview"] and values["simulated"]:
        raise _fail(path, f"{where}.preview", "a simulated robot is never a preview")
    if values["preview"]:
        for key in ("tested_against", "limits_source"):
            if not values[key]:
                raise _fail(path, f"{where}.{key}", "a preview must say it")
    for system, _ in values["machines_by_os"]:
        column = _SUPPORT_COLUMNS[system]
        if values[column] == "no":
            raise _fail(path, f"{where}.machines_by_os", f"lists {column}, whose column is no")
    if values["address_kwargs"] is not None and "address" not in values["add_by_hand"]:
        raise _fail(path, f"{where}.address_kwargs", "set while 'address' is not in add_by_hand")
    if values["address_clears"] and values["address_kwargs"] is None:
        raise _fail(path, f"{where}.address_clears", "set while address_kwargs is not")
    for name in values["address_clears"]:
        if values["address_kwargs"] is not None and name in values["address_kwargs"]:
            raise _fail(path, f"{where}.address_clears", f"names {name!r}, which address_kwargs sends")
    if values["device_kwargs"] and values["connect"] not in DEFAULT_DEVICE_KWARGS:
        raise _fail(path, f"{where}.device_kwargs", f"set while connect is {values['connect']!r}, not usb or can")
    if values["lower"] is not None and values["stop_effect"] != "holds":
        raise _fail(path, f"{where}.lower", f"set while stop_effect is {values['stop_effect']!r}, not holds: "
                                            "only an arm that holds has a Lower")
    host_only = values["address_kwargs"] is not None and len(values["address_kwargs"]) == 1
    if host_only and values["default_net_port"] is not None:
        raise _fail(path, f"{where}.default_net_port", "set while address_kwargs names the host alone")
    module, class_name = values.pop("adapter").split(":")
    adapter = Adapter(module=module, class_name=class_name, hal_ports=values.pop("hal_ports"))
    return RobotType(family=family, extra=extra, **values), adapter


def parse_family(path: Path) -> Family:
    """Read one declaration file and check what can be checked within it."""
    with open(path, "rb") as file:
        try:
            data = tomllib.load(file)
        except tomllib.TOMLDecodeError as error:
            raise DeclarationError(f"{path.name}: not valid TOML: {error}") from None
    _unknown_keys(path, "", data, _TOP_KEYS)
    for key in ("family", "position", "extra", "extras", "robot"):
        if key not in data:
            raise _fail(path, key, "missing")
    family = _check(path, "family", _text, data["family"])
    if family != path.stem:
        raise _fail(path, "family", f"{family!r} must equal the file name, {path.stem!r}")
    position = _check(path, "position", _integer, data["position"])
    if position not in _POSITIONS:
        raise _fail(path, "position", f"{position} is outside 1..9999")
    extra = _check(path, "extra", _text, data["extra"])
    extras = _check(path, "extras", _texts, data["extras"])
    if extra and extra not in extras:
        raise _fail(path, "extra", f"{extra!r} must be one of extras")

    shared = data.get("shared", {})
    if not isinstance(shared, dict):
        raise _fail(path, "shared", f"must be a table, not {type(shared).__name__}")
    for key in shared:
        if key in _OWN_KEYS:
            raise _fail(path, f"shared.{key}", "each robot sets its own")
    _unknown_keys(path, "shared.", shared, _ROBOT_KEYS)

    rows = data["robot"]
    if not isinstance(rows, list) or not rows:
        raise _fail(path, "robot", "must be one or more [[robot]] tables")
    robots: list[RobotType] = []
    adapters: dict[str, Adapter] = {}
    for index, table in enumerate(rows):
        rt, adapter = _robot(path, index, table, shared, family, extra)
        if rt.slug in adapters:
            raise _fail(path, f"robot {rt.slug}.slug", "appears twice")
        robots.append(rt)
        adapters[rt.slug] = adapter

    env = data.get("env", {})
    if not isinstance(env, dict):
        raise _fail(path, "env", f"must be a table, not {type(env).__name__}")
    _unknown_keys(path, "env.", env, _ENV_KEYS)
    driver_modules = _extra_lists(path, "env.driver_modules", env.get("driver_modules", {}), extras)
    needs = env.get("needs_a_build", {})
    if not isinstance(needs, dict):
        raise _fail(path, "env.needs_a_build", f"must be a table, not {type(needs).__name__}")
    _unknown_keys(path, "env.needs_a_build.", needs, tuple(_NEEDS_A_BUILD_SYSTEMS))
    needs_a_build = {
        system: MappingProxyType({
            extra_: frozenset(packages) for extra_, packages in
            _extra_lists(path, f"env.needs_a_build.{column}", needs.get(column, {}), extras).items()
        })
        for column, system in _NEEDS_A_BUILD_SYSTEMS.items()
    }
    return Family(
        family=family, position=position, extra=extra, extras=extras, robots=tuple(robots),
        adapters=MappingProxyType(adapters), driver_modules=MappingProxyType(driver_modules),
        needs_a_build=MappingProxyType(needs_a_build), source=path,
    )


def load(folder: Path = DECLARATIONS_DIR) -> tuple[Family, ...]:
    """Every ``*.toml`` of ``folder``, in table order, checked against each other."""
    found = sorted((parse_family(path) for path in sorted(folder.glob("*.toml"))),
                   key=lambda f: (f.position, f.family))
    positions: dict[int, str] = {}
    slugs: dict[str, str] = {}
    ports: dict[int, str] = {}
    usb: dict[str, tuple[str, bool]] = {}
    for fam in found:
        path = fam.source
        if fam.position in positions:
            raise _fail(path, "position", f"{fam.position} is also {positions[fam.position]}'s")
        positions[fam.position] = fam.family
        for rt in fam.robots:
            if rt.slug in slugs:
                raise _fail(path, f"robot {rt.slug}.slug", f"also declared in {slugs[rt.slug]}")
            slugs[rt.slug] = path.name
            for port in fam.adapters[rt.slug].hal_ports:
                if port in ports:
                    raise _fail(path, f"robot {rt.slug}.hal_ports", f"{port} is also {ports[port]}'s")
                ports[port] = rt.slug
            for usb_id in rt.usb_ids:
                rule = (fam.family, usb_id in rt.auto_usb_ids)
                if usb.setdefault(usb_id, rule) != rule:
                    raise _fail(path, f"robot {rt.slug}.usb_ids",
                                f"USB id {usb_id} points to two families or two probe rules")
    rows = {rt.slug: (fam.source, rt) for fam in found for rt in fam.robots}
    for path, rt in rows.values():
        for text in (rt.name, rt.model):
            inside = next((slug for slug in rows if slug in text), None)
            if inside is not None:
                raise _fail(path, f"robot {rt.slug}.name", f"{text!r} holds the slug {inside!r}")
        if rt.stands_in_for is not None and rt.stands_in_for not in rows:
            raise _fail(path, f"robot {rt.slug}.stands_in_for", f"{rt.stands_in_for!r} names no robot type")
    return tuple(found)


@functools.cache
def families() -> tuple[Family, ...]:
    return load()


def robot_types() -> dict[str, RobotType]:
    """Slug to row, families in table order, rows in file order."""
    return {rt.slug: rt for fam in families() for rt in fam.robots}


def adapters() -> dict[str, Adapter]:
    """Slug to adapter, in the order of ``robot_types()``."""
    return {slug: adapter for fam in families() for slug, adapter in fam.adapters.items()}


def driver_modules() -> dict[str, tuple[str, ...]]:
    """Extra to the modules the env check imports after a build, over every family."""
    return {extra: modules for fam in families() for extra, modules in fam.driver_modules.items()}


def needs_a_build(system: str) -> dict[str, set[str]]:
    """Extra to the packages with no wheel on ``system`` (``Darwin`` or ``Linux``), extras with packages only."""
    found: dict[str, set[str]] = {}
    for fam in families():
        for extra, packages in fam.needs_a_build.get(system, {}).items():
            if packages:
                found.setdefault(extra, set()).update(packages)
    return found


EXPORT_FORMAT = 1


def _entry(rt: RobotType) -> dict[str, Any]:
    # The wire row of GET /v0/robot-types without ``works_on_this_os``, then what only the export carries.
    return {
        "slug": rt.slug,
        "name": rt.name,
        "model": rt.model,
        "maker": rt.maker,
        "kind": rt.kind,
        "role": rt.role,
        "family": rt.family,
        "extra": rt.extra,
        "macos": rt.macos,
        "linux": rt.linux,
        "connect": rt.connect,
        "add_by_hand": list(rt.add_by_hand),
        "simulated": rt.simulated,
        "stands_in_for": rt.stands_in_for,
        "stop_effect": rt.stop_effect,
        "capabilities": list(rt.capabilities),
        "joints": list(rt.joints),
        "usb_ids": list(rt.usb_ids),
        "default_net_port": rt.default_net_port,
        "machines": list(rt.machines),
        "runs_on": list(rt.runs_on()),
        "preview": rt.preview,
        "device_kwargs": list(rt.device_kwargs),
        "lower": rt.lower,
        "tested_against": rt.tested_against,
        "limits_source": rt.limits_source,
        "auto_usb_ids": list(rt.auto_usb_ids),
        "address_kwargs": list(rt.address_kwargs) if rt.address_kwargs is not None else None,
        "machines_by_os": {_SUPPORT_COLUMNS[system]: list(machines) for system, machines in rt.machines_by_os},
        "python_below": f"{rt.python_below[0]}.{rt.python_below[1]}" if rt.python_below is not None else None,
    }


def export() -> dict[str, Any]:
    """The table as JSON values, for the copies the desktop app and the website keep.

    It holds no engine version and no date, so it changes only when the table does."""
    return {"format": EXPORT_FORMAT, "types": [_entry(rt) for rt in robot_types().values()]}


def export_text() -> str:
    """``export()`` as the text those copies hold: tab-indented, one array item per line."""
    return json.dumps(export(), indent="\t", ensure_ascii=False) + "\n"


__all__ = [
    "DECLARATIONS_DIR",
    "Adapter",
    "DeclarationError",
    "Family",
    "PREVIEW_LINE",
    "RobotType",
    "adapters",
    "driver_modules",
    "export",
    "export_text",
    "families",
    "load",
    "needs_a_build",
    "parse_family",
    "robot_types",
]
