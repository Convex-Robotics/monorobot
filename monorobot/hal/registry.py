"""Robot registry: maps robot slugs to adapter classes and HALServer port pairs.

Adapter modules are imported only when loaded, so a missing optional SDK never breaks ``import monorobot``.
User code registers its own robots with ``register_adapter`` (see ``examples/custom_robot/``).
"""

from __future__ import annotations

import importlib
import logging
import math
import sys
from typing import TYPE_CHECKING, Any

from monorobot import robot_types as _declared

if TYPE_CHECKING:
    from monorobot.hal.base import RobotBase

logger = logging.getLogger(__name__)

# The order these maps had when they were typed by hand. Messages and lookups iterate them, so it stays.
_MAP_ORDER = (
    "i2rt_yam_pro_follower", "i2rt_yam_pro_leader", "lynxmotion_al5d", "softbank_pepper", "unitree_go2",
    "irobot_create2", "hf_so101_follower", "hf_so101_leader", "sim_so101_follower", "sim_so101_leader",
)


def _in_map_order() -> list[tuple[str, _declared.Adapter]]:
    found = _declared.adapters()
    first = [slug for slug in _MAP_ORDER if slug in found]
    return [(slug, found[slug]) for slug in first] + [(s, a) for s, a in found.items() if s not in _MAP_ORDER]


# Slug to (module path, class name), from the declaration files in monorobot/robot_types/. Slugs are
# ``<vendor>_<model>``.
_ADAPTER_MAP: dict[str, tuple[str, str]] = {slug: (a.module, a.class_name) for slug, a in _in_map_order()}

# Also the only in-process route to a class registered from a directly-run script (an ``@file:`` entry).
_RESOLVED_CLASSES: dict[str, type[Any]] = {}

# Slug to (CMD port, TEL port) for HALServer. Isolated adapters ignore these and use ephemeral ports.
PORT_REGISTRY: dict[str, tuple[int, int]] = {slug: a.hal_ports for slug, a in _in_map_order()}

def _load_class(robot_name: str) -> type[Any]:
    if robot_name not in _ADAPTER_MAP:
        raise ValueError(
            f"Unknown robot: {robot_name!r}. Known: {list(_ADAPTER_MAP)}"
        )
    if robot_name in _RESOLVED_CLASSES:
        return _RESOLVED_CLASSES[robot_name]
    module_path, class_name = _ADAPTER_MAP[robot_name]
    if module_path.startswith("@file:"):
        raise ImportError(
            f"Adapter {robot_name!r} was registered from a script "
            f"({module_path[len('@file:'):]}) but has no cached class. "
            "Register with the class object, not a string, to load in-process."
        )
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    _RESOLVED_CLASSES[robot_name] = cls
    return cls

class SimOnlyError(RuntimeError):
    """``load_adapter`` was asked for a robot that is not simulated under ``MONOROBOT_SIM_ONLY=1``."""


# Taken at import, before any app registers its own: the sim-only check judges a registration against these.
_BUILTIN_PACKAGES: dict[str, str] = {slug: module for slug, (module, _) in _ADAPTER_MAP.items()}

_CONNECT_WORDS = {
    "usb": "opens a USB serial port",
    "can": "drives a CAN bus",
    "network": "connects over the network",
}


def _in_package(module_path: str, package: str) -> bool:
    return module_path == package or module_path.startswith(package + ".")


def _builtin_slugs_behind(robot_name: str, cls: Any = None) -> list[str]:
    """The built-in slugs whose adapter code ``robot_name`` would run, by its module or its class's bases."""
    slugs = [robot_name]
    modules = []
    if robot_name in _ADAPTER_MAP:
        modules.append(_ADAPTER_MAP[robot_name][0])
    if cls is None:
        cls = _RESOLVED_CLASSES.get(robot_name)
    if cls is not None:
        modules.extend(getattr(base, "__module__", "") or "" for base in getattr(cls, "__mro__", ()))
    for slug, package in _BUILTIN_PACKAGES.items():
        if any(_in_package(module, package) for module in modules):
            slugs.append(slug)
    return slugs


def _check_sim_only(robot_name: str, cls: Any = None) -> None:
    """Under ``MONOROBOT_SIM_ONLY=1``, refuse every built-in robot type that is not simulated.

    ``load_adapter`` calls it before the adapter's module is imported, and again with the class, which catches a
    class made from a built-in adapter and registered by its dotted path.
    """
    from monorobot import switches

    if not switches.sim_only():
        return
    from monorobot.detect.types import robot_type

    for slug in _builtin_slugs_behind(robot_name, cls):
        rt = robot_type(slug)
        if rt is None or rt.simulated:
            continue
        how = _CONNECT_WORDS.get(rt.connect, f"connects by {rt.connect}")
        through = "" if slug == robot_name else f" (it loads {slug}'s adapter)"
        raise SimOnlyError(
            f"{robot_name} is not a simulated robot{through}: it {how}, and "
            f"{switches.SIM_ONLY_ENV}=1 is set, so only simulated robots are loaded"
        )


def load_adapter(
    robot_name: str,
    *,
    isolate: bool = False,
    tel_hz: float | None = None,
    ready_timeout_s: float | None = None,
    disconnect_timeout_s: float | None = None,
    heartbeat_interval_s: float | None = None,
    **kwargs: Any,
) -> RobotBase:
    """Create the adapter for ``robot_name``; ``kwargs`` go to its constructor.

    ``isolate=False`` returns the adapter itself, in this process and not yet connected. ``isolate=True`` starts it
    in a subprocess and returns an already-connected ``AdapterProxy`` with the same methods; close it, or use it as
    a context manager, to stop the subprocess. If this process dies or stops answering for 3 heartbeat intervals,
    the subprocess runs ``emergency_stop()``, disconnects and exits. In both modes a motion command past the
    adapter's ``CAPABILITIES`` raises ``SafetyViolation`` and never reaches the robot.

    ``tel_hz``, ``ready_timeout_s``, ``disconnect_timeout_s`` and ``heartbeat_interval_s`` apply to ``isolate=True``
    only and default to the adapter's ``TELEMETRY_HZ`` (60), ``READY_TIMEOUT_S`` (30 s), ``DISCONNECT_TIMEOUT_S``
    (2 s) and ``MONOROBOT_HEARTBEAT_INTERVAL_S`` (2 s).

    Raises ``ValueError`` for an unknown name, ``ImportError`` for a missing SDK (``SubprocessStartFailure`` with
    ``isolate=True``), and ``SimOnlyError`` under ``MONOROBOT_SIM_ONLY=1`` for a robot that is not simulated.
    """
    _check_sim_only(robot_name)
    cls = _load_class(robot_name)
    _check_sim_only(robot_name, cls)
    from monorobot.detect.types import robot_type

    rt = robot_type(robot_name)
    if rt is not None and rt.preview:
        logger.warning("%s: %s", rt.name, _declared.PREVIEW_LINE)
    from monorobot.hal.base import note_robot_start

    note_robot_start()
    if not isolate:
        from monorobot.hal.safety import check_calls

        return check_calls(cls(**kwargs))

    # Imported here so the in-process path does not load pyzmq and msgspec.
    from monorobot.hal.proxy import APP_SILENCE_INTERVALS, DEFAULT_HEARTBEAT_INTERVAL_S, build_proxy
    from monorobot.hal.supervisor import (
        DEFAULT_READY_TIMEOUT_S,
        DEFAULT_TELEMETRY_HZ,
        AdapterSupervisor,
        driver_ready_floor_s,
        heartbeat_interval_from_env,
    )

    if tel_hz is None:
        tel_hz = float(getattr(cls, "TELEMETRY_HZ", DEFAULT_TELEMETRY_HZ))
    if not (math.isfinite(tel_hz) and tel_hz > 0):
        raise ValueError(f"tel_hz must be a positive number of readings a second, got {tel_hz!r}")
    if ready_timeout_s is None:
        ready_timeout_s = max(float(getattr(cls, "READY_TIMEOUT_S", DEFAULT_READY_TIMEOUT_S)), driver_ready_floor_s())
    if heartbeat_interval_s is None:
        heartbeat_interval_s = heartbeat_interval_from_env() or DEFAULT_HEARTBEAT_INTERVAL_S
    if not heartbeat_interval_s > 0:
        raise ValueError(f"heartbeat_interval_s must be positive, got {heartbeat_interval_s!r}")

    adapter_module, adapter_class = _ADAPTER_MAP[robot_name]

    supervisor = AdapterSupervisor(
        robot_name=robot_name,
        adapter_module=adapter_module,
        adapter_class=adapter_class,
        adapter_kwargs=kwargs,
        cmd_port=None,
        tel_port=None,
        tel_hz=tel_hz,
        ready_timeout_s=ready_timeout_s,
        heartbeat_timeout_s=APP_SILENCE_INTERVALS * heartbeat_interval_s,
    )
    endpoints = supervisor.start()
    return build_proxy(
        cls, supervisor=supervisor, endpoints=endpoints,
        disconnect_timeout_s=disconnect_timeout_s,
        heartbeat_interval_s=heartbeat_interval_s,
    )

def get_ports(robot_name: str) -> tuple[int, int]:
    """Return ``(cmd_port, tel_port)`` for a robot; raises ``ValueError`` if unknown."""
    if robot_name not in PORT_REGISTRY:
        raise ValueError(f"Unknown robot: {robot_name!r}. Known: {list(PORT_REGISTRY)}")
    return PORT_REGISTRY[robot_name]

def list_robots() -> list[str]:
    """Return every known robot slug, built-in and registered."""
    return list(_ADAPTER_MAP)

def get_adapter_class(robot_name: str) -> type[Any]:
    """Return a slug's adapter class without instantiating it. Raises ``ValueError`` (unknown) or ``ImportError``."""
    return _load_class(robot_name)

def required_settings(robot_name: str) -> list[str]:
    """The constructor settings ``robot_name``'s adapter has no default for, in order: ``["port"]`` for the AL5D.

    Raises as ``load_adapter`` does: ``SimOnlyError``, ``ValueError`` for an unknown slug, ``ImportError``.
    """
    import inspect

    _check_sim_only(robot_name)
    cls = _load_class(robot_name)
    _check_sim_only(robot_name, cls)
    try:
        params = inspect.signature(cls).parameters.values()
    except (TypeError, ValueError):
        return []
    needed = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD,
              inspect.Parameter.KEYWORD_ONLY)
    return [p.name for p in params if p.default is inspect.Parameter.empty and p.kind in needed]

def _module_path_for(cls: type) -> str:
    """Module path another interpreter can import ``cls`` from.

    A class defined in a directly-run script has ``__module__ == "__main__"``, which no other interpreter can
    import, so it maps to ``@file:<script>``. In an interactive session it stays ``"__main__"``.
    """
    module_path = cls.__module__
    if module_path == "__main__":
        main_file = getattr(sys.modules.get("__main__"), "__file__", None)
        if main_file:
            module_path = f"@file:{main_file}"
    return module_path

class RegistrationError(ValueError):
    """Raised when an adapter registration is invalid or conflicts."""

def register_adapter(
    name: str,
    cls_or_path: type | str,
    *,
    cmd_port: int,
    tel_port: int,
    override: bool = False,
) -> None:
    """Register a robot adapter so ``load_adapter``, ``list_robots`` and the CLI find it::
        register_adapter("my_desk_arm", MyDeskArm, cmd_port=6001, tel_port=6002)

    ``cls_or_path`` is a ``RobotBase`` subclass or a dotted path such as ``"mypkg.robots.MyDeskArm"``; the string
    form defers the import until the robot is loaded. The HALServer ports must not collide with another robot's.
    ``override`` replaces an existing registration of ``name``. Raises ``RegistrationError`` on a taken name, a
    port collision or a bad argument.
    """
    from monorobot.hal.base import RobotBase

    if not name or not isinstance(name, str):
        raise RegistrationError(
            f"register_adapter: name must be a non-empty string, got {name!r}"
        )
    if cmd_port == tel_port:
        raise RegistrationError(
            f"register_adapter({name!r}): cmd_port and tel_port must differ "
            f"(got {cmd_port} for both)"
        )
    for port in (cmd_port, tel_port):
        if not (1 <= port <= 65535):
            raise RegistrationError(
                f"register_adapter({name!r}): port {port} out of valid range [1, 65535]"
            )

    if isinstance(cls_or_path, type):
        if not issubclass(cls_or_path, RobotBase):
            raise RegistrationError(
                f"register_adapter({name!r}): {cls_or_path.__name__} does not "
                "inherit from RobotBase."
            )
        module_path = _module_path_for(cls_or_path)
        class_name = cls_or_path.__name__
    elif isinstance(cls_or_path, str):
        if "." not in cls_or_path:
            raise RegistrationError(
                f"register_adapter({name!r}): string form must be a dotted path "
                f"like 'pkg.module.ClassName', got {cls_or_path!r}"
            )
        module_path, _, class_name = cls_or_path.rpartition(".")
        if not module_path or not class_name:
            raise RegistrationError(
                f"register_adapter({name!r}): invalid dotted path {cls_or_path!r}"
            )
    else:
        raise RegistrationError(
            f"register_adapter({name!r}): cls_or_path must be a class or dotted path "
            f"string, got {type(cls_or_path).__name__}"
        )

    if name in _ADAPTER_MAP and not override:
        raise RegistrationError(
            f"register_adapter: {name!r} already registered "
            f"({_ADAPTER_MAP[name][1]}). Pass override=True to replace."
        )
    for existing_name, (ecmd, etel) in PORT_REGISTRY.items():
        if existing_name == name and override:
            continue
        if cmd_port in (ecmd, etel) or tel_port in (ecmd, etel):
            raise RegistrationError(
                f"register_adapter({name!r}): port collision — "
                f"{existing_name!r} already claims ({ecmd}, {etel})."
            )

    _ADAPTER_MAP[name] = (module_path, class_name)
    PORT_REGISTRY[name] = (cmd_port, tel_port)
    if isinstance(cls_or_path, type):
        _RESOLVED_CLASSES[name] = cls_or_path
    else:
        _RESOLVED_CLASSES.pop(name, None)

def unregister_adapter(name: str) -> None:
    """Remove a registered adapter and free its ports; raises ``KeyError`` if unknown."""
    if name not in _ADAPTER_MAP:
        raise KeyError(f"no adapter registered under name {name!r}")
    _ADAPTER_MAP.pop(name, None)
    PORT_REGISTRY.pop(name, None)
    _RESOLVED_CLASSES.pop(name, None)
