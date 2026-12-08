"""A JSON snapshot of the ten robot types and seven families that existed when it was written.

Run it as a script in a fresh ``python -I`` process: other tests change the registry's maps and monkeypatch
``ROBOT_TYPES`` in the pytest process. It prints the snapshot as JSON on stdout.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

TODAY_SLUGS = (
    "hf_so101_follower", "hf_so101_leader", "sim_so101_follower", "sim_so101_leader", "lynxmotion_al5d",
    "irobot_create2", "i2rt_yam_pro_follower", "i2rt_yam_pro_leader", "unitree_go2", "softbank_pepper",
)
TODAY_FAMILIES = (
    "hf_so101", "sim_so101", "lynxmotion_al5d", "irobot_create2", "i2rt_yam_pro", "unitree_go2", "softbank_pepper",
)
TODAY_EXTRAS = (
    "hf_so101", "hf_so101_ik", "lynxmotion_al5d", "irobot_create2", "i2rt_yam_pro", "i2rt_yam_pro_ik",
    "unitree_go2", "softbank_pepper",
)
# Fields added after the snapshot was written; they are checked by their own tests.
NEW_FIELDS = frozenset({"preview", "tested_against", "limits_source", "machines", "machines_by_os", "python_below",
                        "address_clears", "runs_on", "device_kwargs", "lower"})
# Extras whose driver modules were declared after the snapshot was written (none had any then). Their modules are
# checked by test_envs_robot_rules.py.
DRIVER_MODULES_ADDED_LATER = frozenset({"i2rt_yam_pro", "i2rt_yam_pro_ik", "unitree_go2", "softbank_pepper"})
PLATFORMS = (("Darwin", "arm64"), ("Linux", "x86_64"), ("Linux", "aarch64"))
SYSTEMS = ("Darwin", "Linux", "Windows")
OTHER_SLUG = "my_custom_arm"
OTHER_USB_ID = "0403:6014"


def shape(value: Any) -> Any:
    """The type name of ``value``, and of every item inside it, so a list where a tuple was shows."""
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [shape(item) for item in value]]
    if isinstance(value, dict):
        return [type(value).__name__, {str(key): shape(item) for key, item in value.items()}]
    return type(value).__name__


def _plain(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return value


def _row(rt: Any) -> dict[str, Any]:
    fields = {}
    for field in dataclasses.fields(rt):
        if field.name in NEW_FIELDS:
            continue
        value = getattr(rt, field.name)
        fields[field.name] = {"value": _plain(value), "type": shape(value)}
    hash(rt)
    return {"fields": fields, "field_order": [f.name for f in dataclasses.fields(rt) if f.name not in NEW_FIELDS],
            "hashable": True}


def _wire(rt: Any, system: str) -> dict[str, Any]:
    from monorobot.detect.types import to_dict

    d = to_dict(rt, system=system)
    return {"keys": [key for key in d if key not in NEW_FIELDS],
            "value": {key: value for key, value in d.items() if key not in NEW_FIELDS},
            "type": {key: shape(value) for key, value in d.items() if key not in NEW_FIELDS}}


def _had_driver_modules(extra: str) -> bool:
    return extra in TODAY_EXTRAS and extra not in DRIVER_MODULES_ADDED_LATER


def snapshot() -> dict[str, Any]:
    from monorobot.detect import types
    from monorobot.hal import registry
    from monorobot.packaging import envs

    rows = types.ROBOT_TYPES
    usb_ids = sorted({usb_id for slug in TODAY_SLUGS for usb_id in rows[slug].usb_ids}) + [OTHER_USB_ID]
    slugs = (*TODAY_SLUGS, OTHER_SLUG)
    return {
        "rows": {slug: _row(rows[slug]) for slug in TODAY_SLUGS},
        "row_order": [slug for slug in rows if slug in TODAY_SLUGS],
        "wire": {slug: {system: _wire(rows[slug], system) for system in SYSTEMS} for slug in TODAY_SLUGS},
        "adapter_map_order": [slug for slug in registry._ADAPTER_MAP if slug in TODAY_SLUGS],
        "adapter_map": {slug: {"value": _plain(entry), "type": shape(entry)}
                        for slug, entry in registry._ADAPTER_MAP.items() if slug in TODAY_SLUGS},
        "port_registry_order": [slug for slug in registry.PORT_REGISTRY if slug in TODAY_SLUGS],
        "port_registry": {slug: {"value": _plain(entry), "type": shape(entry)}
                          for slug, entry in registry.PORT_REGISTRY.items() if slug in TODAY_SLUGS},
        "driver_families": [family for family in types.driver_families() if family in TODAY_FAMILIES],
        "families": {
            family: {
                "family_extra": types.family_extra(family),
                "family_model": types.family_model(family),
                "driver_size_hint": {f"{system} {machine}": types.driver_size_hint(family, system, machine)
                                     for system, machine in PLATFORMS},
            }
            for family in TODAY_FAMILIES
        },
        "match_usb": {usb_id: _plain(types.match_usb(*usb_id.split(":"))) for usb_id in usb_ids},
        "lookups": {
            slug: {
                "needs_port": types.needs_port(slug),
                "default_name": types.default_name(slug),
                "stands_in_for": types.stands_in_for(slug),
                "effective_type": types.effective_type(slug),
            }
            for slug in slugs
        },
        "driver_modules_order": [extra for extra in envs.DRIVER_MODULES if _had_driver_modules(extra)],
        "driver_modules": {extra: {"value": _plain(value), "type": shape(value)}
                           for extra, value in envs.DRIVER_MODULES.items() if _had_driver_modules(extra)},
        "build_exceptions_order": [extra for extra in envs.BUILD_EXCEPTIONS if extra in TODAY_EXTRAS],
        "build_exceptions": {extra: {"value": _plain(value), "type": shape(value)}
                             for extra, value in envs.BUILD_EXCEPTIONS.items() if extra in TODAY_EXTRAS},
    }


def text() -> str:
    return json.dumps(snapshot(), indent=1, sort_keys=False, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    print(text(), end="")
