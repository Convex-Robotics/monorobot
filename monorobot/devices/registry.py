"""Device registry: maps driver slugs (``"usb_camera"``) to driver classes, imported lazily.

A device's ``type`` in ``robot.yaml`` is a short name (``camera``), a driver slug (``usb_camera``) or a
class path (``monorobot.devices.camera.usb.USBCamera``).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from monorobot.devices.base import Device

# Each slug maps to (kind package, class name). The kind package re-exports the driver.
_DEVICE_MAP: dict[str, tuple[str, str]] = {
    "usb_camera":     ("monorobot.devices.camera",     "USBCamera"),
    "usb_microphone": ("monorobot.devices.microphone", "USBMicrophone"),
    "usb_speaker":    ("monorobot.devices.speaker",    "USBSpeaker"),
}

SHORT_NAMES: dict[str, str] = {
    "camera":     "usb_camera",
    "microphone": "usb_microphone",
    "speaker":    "usb_speaker",
}
DEVICE_KINDS: tuple[str, ...] = tuple(SHORT_NAMES)
_CLASS_PATH_PREFIX = "monorobot.devices."


def device_kind(type_name: str) -> str | None:
    """The kind (``camera``, ``microphone``, ``speaker``) of a ``robot.yaml`` device type.

    None for anything but a short name, a driver slug or a class path under ``monorobot.devices.<kind>.``.
    """
    if not isinstance(type_name, str):
        return None
    if type_name in SHORT_NAMES:
        return type_name
    if type_name in _DEVICE_MAP:
        return _DEVICE_MAP[type_name][0].rpartition(".")[2]
    if type_name.startswith(_CLASS_PATH_PREFIX):
        kind = type_name[len(_CLASS_PATH_PREFIX):].partition(".")[0]
        rest = type_name[len(_CLASS_PATH_PREFIX) + len(kind):]
        if kind in SHORT_NAMES and rest.startswith(".") and len(rest) > 1:
            return kind
    return None


def device_class(type_name: str) -> type[Any]:
    """The driver class a ``robot.yaml`` device type names: short name, driver slug, or class path.

    Raises:
        ValueError: not a short name or slug, and not a dotted class path.
        ImportError, AttributeError: the class path or the driver's SDK cannot be imported.
    """
    slug = SHORT_NAMES.get(type_name, type_name)
    if slug in _DEVICE_MAP:
        return _load_class(slug)
    module_path, _, class_name = type_name.rpartition(".")
    if not module_path or not class_name:
        raise ValueError(
            f"Unknown device type: {type_name!r}. Use {', '.join(DEVICE_KINDS)}, a driver "
            f"({', '.join(list_device_types())}) or a class path such as 'monorobot.devices.camera.usb.USBCamera'"
        )
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def list_device_types() -> list[str]:
    """Return the registered driver slugs, sorted."""
    return sorted(_DEVICE_MAP)

def _load_class(kind: str) -> type[Any]:
    if kind not in _DEVICE_MAP:
        raise ValueError(
            f"Unknown device kind: {kind!r}. Known: {list_device_types()}"
        )
    module_path, class_name = _DEVICE_MAP[kind]
    module = importlib.import_module(module_path)
    return getattr(module, class_name)

def load_device(kind: str, **kwargs: Any) -> Device:
    """Construct an unconnected device by driver slug; ``kwargs`` go to the driver's ``__init__``.

    Raises ``ValueError`` for an unknown slug and ``ImportError`` when the driver's SDK is not installed.
    """
    cls = _load_class(kind)
    return cls(**kwargs)

def discover_devices(kind: str) -> list[Device]:
    """Return unconnected instances for every device of driver slug ``kind`` on the host."""
    cls = _load_class(kind)
    return cls.discover()
