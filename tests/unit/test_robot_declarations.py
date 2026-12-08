"""The robot declaration files (``monorobot/robot_types/*.toml``) and the loader that checks them."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from monorobot import robot_types
from monorobot.robot_types import DeclarationError, load, parse_family

REPO_ROOT = Path(__file__).resolve().parents[2]
TODAY_SLUGS = (
    "hf_so101_follower", "hf_so101_leader", "sim_so101_follower", "sim_so101_leader", "lynxmotion_al5d",
    "irobot_create2", "i2rt_yam_pro_follower", "i2rt_yam_pro_leader", "unitree_go2", "softbank_pepper",
)
NOT_ROBOT_EXTRAS = {"camera", "audio", "devices", "dev"}


def _toml(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, str)):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{key} = {_toml(item)}" for key, item in value.items()) + " }"
    raise TypeError(value)


def _robot(**changes: Any) -> dict[str, Any]:
    row = {
        "slug": "test_arm", "name": "Test arm", "model": "T1", "kind": "arm", "macos": "by_hand",
        "linux": "by_hand", "connect": "usb", "add_by_hand": ["usb"], "stop_effect": "stops",
        "capabilities": ["arm"], "joints": ["base", "elbow"], "adapter": "tests.fake_driver:TestArmAdapter",
        "hal_ports": [6001, 6002],
    }
    row.update(changes)
    return {key: value for key, value in row.items() if value is not None}


def _write(folder: Path, family: str = "test_arm", *, robots: list[dict[str, Any]] | None = None,
           shared: dict[str, Any] | None = None, env: dict[str, Any] | None = None, **top: Any) -> Path:
    data: dict[str, Any] = {"family": family, "position": 500, "extra": "", "extras": []}
    data.update(top)
    lines = [f"{key} = {_toml(value)}" for key, value in data.items() if value is not None]
    if env is not None:
        lines.append(f"env = {_toml(env)}")
    if shared:
        lines += ["", "[shared]", *(f"{key} = {_toml(value)}" for key, value in shared.items())]
    for row in [_robot()] if robots is None else robots:
        lines += ["", "[[robot]]", *(f"{key} = {_toml(value)}" for key, value in row.items())]
    path = folder / f"{family}.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _refused(folder: Path, message: str) -> None:
    with pytest.raises(DeclarationError, match=f"^{re.escape(message)}"):
        load(folder)


def test_a_small_good_file_loads(tmp_path: Path) -> None:
    (family,) = load(_write(tmp_path).parent)
    assert family.family == "test_arm" and family.position == 500 and family.source.name == "test_arm.toml"
    (rt,) = family.robots
    assert (rt.slug, rt.family, rt.extra, rt.maker, rt.role, rt.usb_ids, rt.simulated) == (
        "test_arm", "test_arm", "", None, None, (), False)
    adapter = family.adapters["test_arm"]
    assert (adapter.module, adapter.class_name, adapter.hal_ports) == ("tests.fake_driver", "TestArmAdapter",
                                                                        (6001, 6002))


def test_a_head_row_loads_and_reaches_the_export_and_the_wire_as_a_head(tmp_path: Path) -> None:
    from monorobot.detect.types import to_dict

    head = _robot(slug="test_head", name="Test head", kind="head", capabilities=["head"], connect="network",
                  add_by_hand=["address"], address_kwargs=["host", "net_port"], default_net_port=8000,
                  joints=["head_yaw", "body_yaw"])
    (family,) = load(_write(tmp_path, "test_head", robots=[head]).parent)
    (rt,) = family.robots
    assert (rt.kind, rt.capabilities) == ("head", ("head",))
    assert robot_types._entry(rt)["kind"] == "head" and robot_types._entry(rt)["capabilities"] == ["head"]
    assert to_dict(rt)["kind"] == "head"
    _write(tmp_path, "test_head", robots=[{**head, "capabilities": ["head", "gripper", "arm"]}])
    _refused(tmp_path, "test_head.toml: robot test_head.capabilities: may hold only 'gripper' after the kind")


def test_the_reachy_mini_is_the_only_head_and_no_robot_of_today_is_one() -> None:
    from monorobot.detect.types import ROBOT_TYPES

    assert [slug for slug, rt in ROBOT_TYPES.items() if rt.kind == "head"] == ["pollen_reachy_mini"]
    assert not {slug for slug in TODAY_SLUGS if ROBOT_TYPES[slug].kind == "head"}


def test_the_engine_s_files_load_into_today_s_table() -> None:
    from monorobot.detect.types import ROBOT_TYPES

    assert robot_types.robot_types() == ROBOT_TYPES
    assert [slug for slug in ROBOT_TYPES if slug in TODAY_SLUGS] == list(TODAY_SLUGS)
    assert robot_types.families() is robot_types.families()
    assert [f.family for f in robot_types.families()] == [f.family for f in load()]


@pytest.mark.parametrize(("where", "message"), [
    ({"colour": "red"}, "test_arm.toml: colour: unknown key"),
    ({"shared": {"colour": "red"}}, "test_arm.toml: shared.colour: unknown key"),
    ({"robots": [_robot(colour="red")]}, "test_arm.toml: robot[0].colour: unknown key"),
    ({"env": {"drivers": {}}}, "test_arm.toml: env.drivers: unknown key"),
    ({"env": {"needs_a_build": {"windows": {}}}}, "test_arm.toml: env.needs_a_build.windows: unknown key"),
    ({"robots": [_robot(size_hints=[{"system": "Linux", "machine": "x86_64", "bytes": 9, "when": "now"}])]},
     "test_arm.toml: robot test_arm.size_hints: unknown key 'when'"),
])
def test_an_unknown_key_is_refused(where: dict[str, Any], message: str, tmp_path: Path) -> None:
    shared = where.pop("shared", None)
    _write(tmp_path, shared=shared, **where)
    _refused(tmp_path, message)


def test_a_missing_top_key_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, position=None)
    _refused(tmp_path, "test_arm.toml: position: missing")


@pytest.mark.parametrize("key", ["slug", "name", "model", "kind", "macos", "linux", "connect", "add_by_hand",
                                 "stop_effect", "capabilities", "joints", "adapter", "hal_ports"])
def test_a_missing_robot_key_is_refused(key: str, tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(**{key: None})])
    where = "robot[0]" if key == "slug" else "robot test_arm"
    _refused(tmp_path, f"test_arm.toml: {where}.{key}: missing")


def test_a_file_with_no_robot_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, robots=[])
    _refused(tmp_path, "test_arm.toml: robot: missing")


@pytest.mark.parametrize(("change", "message"), [
    ({"kind": "boat"}, "robot test_arm.kind: must be one of arm, base, dog, humanoid, head, not 'boat'"),
    ({"role": "boss"}, "robot test_arm.role: must be one of follower, leader, not 'boss'"),
    ({"macos": "maybe"}, "robot test_arm.macos: must be one of auto, by_hand, no, not 'maybe'"),
    ({"connect": "radio"}, "robot test_arm.connect: must be one of usb, sim, can, network, not 'radio'"),
    ({"add_by_hand": ["usb", "can"]}, "robot test_arm.add_by_hand: each item must be one of usb, sim, address"),
    ({"stop_effect": "falls"}, "robot test_arm.stop_effect: must be one of holds, released, settles, stops"),
    ({"joints": "base"}, "robot test_arm.joints: must be a list of strings, not str"),
    ({"joints": ["base", 2]}, "robot test_arm.joints: must be a list of strings, not one holding int"),
    ({"maker": 7}, "robot test_arm.maker: must be a string, not int"),
    ({"simulated": "yes"}, "robot test_arm.simulated: must be true or false, not str"),
    ({"default_net_port": True}, "robot test_arm.default_net_port: must be an integer, not bool"),
    ({"default_net_port": "80"}, "robot test_arm.default_net_port: must be an integer, not str"),
    ({"hal_ports": [True, 6002]}, "robot test_arm.hal_ports: must be a list of two integers"),
    ({"hal_ports": [6001]}, "robot test_arm.hal_ports: must be a list of two integers"),
    ({"usb_ids": ["1A86:55D3"]}, "robot test_arm.usb_ids: '1A86:55D3' is not a USB id"),
    ({"address_kwargs": ["host", "net_port", "path"], "add_by_hand": ["address"]},
     "robot test_arm.address_kwargs: must name the host argument, or the host and the TCP port, not 3 arguments"),
    ({"address_kwargs": [], "add_by_hand": ["address"]},
     "robot test_arm.address_kwargs: must name the host argument, or the host and the TCP port, not 0 arguments"),
    ({"address_kwargs": ["host", "host"], "add_by_hand": ["address"]},
     "robot test_arm.address_kwargs: names 'host' twice"),
    ({"slug": "Test-Arm"}, "robot[0].slug: 'Test-Arm' is not a slug"),
    ({"slug": "t"}, "robot[0].slug: 't' is not a slug"),
    ({"name": "Test_arm"}, "robot test_arm.name: 'Test_arm' is shown to people and must not hold _"),
    ({"model": "T_1"}, "robot test_arm.model: 'T_1' is shown to people and must not hold _"),
])
def test_a_wrong_robot_value_is_refused(change: dict[str, Any], message: str, tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(**change)])
    _refused(tmp_path, f"test_arm.toml: {message}")


@pytest.mark.parametrize(("hint", "message"), [
    ({"system": "Linux", "machine": "aarch64", "bytes": 9}, "machine 'aarch64' must be written 'arm64'"),
    ({"system": "Linux", "machine": "AMD64", "bytes": 9}, "machine 'AMD64' must be written 'x86_64'"),
    ({"system": "Windows", "machine": "x86_64", "bytes": 9}, "system must be one of Darwin, Linux, not 'Windows'"),
    ({"system": "Linux", "machine": "x86_64", "bytes": 0}, "bytes must be a positive integer, not 0"),
    ({"system": "Linux", "machine": "x86_64", "bytes": -5}, "bytes must be a positive integer, not -5"),
    ({"system": "Linux", "machine": "x86_64", "bytes": True}, "bytes must be a positive integer, not True"),
    ({"system": "Linux", "machine": "x86_64"}, "missing 'bytes'"),
])
def test_a_wrong_size_hint_is_refused(hint: dict[str, Any], message: str, tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(size_hints=[hint])])
    _refused(tmp_path, f"test_arm.toml: robot test_arm.size_hints: {message}")


def test_size_hints_are_read_in_file_order(tmp_path: Path) -> None:
    hints = [{"system": "Linux", "machine": "x86_64", "bytes": 2}, {"system": "Darwin", "machine": "arm64",
                                                                     "bytes": 1}]
    _write(tmp_path, robots=[_robot(size_hints=hints)])
    (rt,) = load(tmp_path)[0].robots
    assert rt.size_hints == ((("Linux", "x86_64"), 2), (("Darwin", "arm64"), 1))
    assert rt.size_hint("Linux", "AMD64") == 2


@pytest.mark.parametrize(("top", "message"), [
    ({"position": True}, "position: must be an integer, not bool"),
    ({"position": 0}, "position: 0 is outside 1..9999"),
    ({"position": 10000}, "position: 10000 is outside 1..9999"),
    ({"extra": 5}, "extra: must be a string, not int"),
    ({"extras": "test_arm"}, "extras: must be a list of strings, not str"),
])
def test_a_wrong_top_value_is_refused(top: dict[str, Any], message: str, tmp_path: Path) -> None:
    _write(tmp_path, **top)
    _refused(tmp_path, f"test_arm.toml: {message}")


def test_a_file_that_is_not_toml_is_refused(tmp_path: Path) -> None:
    (tmp_path / "test_arm.toml").write_text("family = \n", encoding="utf-8")
    _refused(tmp_path, "test_arm.toml: not valid TOML")


def test_a_family_that_is_not_the_file_name_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path)
    path.rename(tmp_path / "other_arm.toml")
    _refused(tmp_path, "other_arm.toml: family: 'test_arm' must equal the file name, 'other_arm'")


def test_a_position_used_twice_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "arm_one", robots=[_robot(slug="arm_one", hal_ports=[6001, 6002])])
    _write(tmp_path, "arm_two", robots=[_robot(slug="arm_two", hal_ports=[6003, 6004])])
    _refused(tmp_path, "arm_two.toml: position: 500 is also arm_one's")


def test_a_slug_in_two_files_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "arm_one", robots=[_robot(hal_ports=[6001, 6002])])
    _write(tmp_path, "arm_two", position=501, robots=[_robot(hal_ports=[6003, 6004])])
    _refused(tmp_path, "arm_two.toml: robot test_arm.slug: also declared in arm_one.toml")


def test_a_slug_twice_in_one_file_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(hal_ports=[6001, 6002]), _robot(hal_ports=[6003, 6004])])
    _refused(tmp_path, "test_arm.toml: robot test_arm.slug: appears twice")


def test_a_hal_port_used_twice_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "arm_one", robots=[_robot(slug="arm_one", hal_ports=[6001, 6002])])
    _write(tmp_path, "arm_two", position=501, robots=[_robot(slug="arm_two", hal_ports=[6002, 6003])])
    _refused(tmp_path, "arm_two.toml: robot arm_two.hal_ports: 6002 is also arm_one's")


def test_a_hal_port_of_today_cannot_be_taken(tmp_path: Path) -> None:
    for path in sorted(robot_types.DECLARATIONS_DIR.glob("*.toml")):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    _write(tmp_path, robots=[_robot(hal_ports=[5571, 6002])])
    _refused(tmp_path, "test_arm.toml: robot test_arm.hal_ports: 5571 is also hf_so101_follower's")


@pytest.mark.parametrize(("ports", "message"), [
    ([1023, 6002], "1023 is outside 1024..65535"),
    ([6001, 65536], "65536 is outside 1024..65535"),
    ([6001, 6001], "the two ports are the same, 6001"),
])
def test_a_bad_hal_port_pair_is_refused(ports: list[int], message: str, tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(hal_ports=ports)])
    _refused(tmp_path, f"test_arm.toml: robot test_arm.hal_ports: {message}")


@pytest.mark.parametrize(("capabilities", "message"), [
    (["base"], "must start with the kind, 'arm'"),
    ([], "must start with the kind, 'arm'"),
    (["arm", "wheels"], "may hold only 'gripper' after the kind"),
])
def test_capabilities_follow_the_kind(capabilities: list[str], message: str, tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(capabilities=capabilities)])
    _refused(tmp_path, f"test_arm.toml: robot test_arm.capabilities: {message}")


def test_an_auto_usb_id_must_be_a_usb_id(tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(usb_ids=["0403:6014"], auto_usb_ids=["0403:6015"])])
    _refused(tmp_path, "test_arm.toml: robot test_arm.auto_usb_ids: every id must also be in usb_ids")


def test_a_usb_id_in_two_families_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, "arm_one", robots=[_robot(slug="arm_one", usb_ids=["0403:6014"])])
    _write(tmp_path, "arm_two", position=501,
           robots=[_robot(slug="arm_two", usb_ids=["0403:6014"], hal_ports=[6003, 6004])])
    _refused(tmp_path, "arm_two.toml: robot arm_two.usb_ids: USB id 0403:6014 points to two families or two probe "
                       "rules")


def test_a_usb_id_with_two_probe_rules_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, robots=[
        _robot(slug="arm_one", usb_ids=["0403:6014"], auto_usb_ids=["0403:6014"]),
        _robot(slug="arm_two", usb_ids=["0403:6014"], hal_ports=[6003, 6004]),
    ])
    _refused(tmp_path, "test_arm.toml: robot arm_two.usb_ids: USB id 0403:6014 points to two families or two probe "
                       "rules")


def test_two_rows_of_one_family_may_share_a_usb_id(tmp_path: Path) -> None:
    _write(tmp_path, robots=[
        _robot(slug="arm_one", usb_ids=["0403:6014"]),
        _robot(slug="arm_two", usb_ids=["0403:6014"], hal_ports=[6003, 6004]),
    ])
    assert [rt.slug for rt in load(tmp_path)[0].robots] == ["arm_one", "arm_two"]


def test_a_simulated_row_must_name_what_it_stands_in_for(tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(simulated=True, connect="sim", add_by_hand=["sim"])])
    _refused(tmp_path, "test_arm.toml: robot test_arm.stands_in_for: a simulated robot must name the type it stands "
                       "in for")


def test_stands_in_for_must_name_a_row(tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(simulated=True, stands_in_for="no_such_arm")])
    _refused(tmp_path, "test_arm.toml: robot test_arm.stands_in_for: 'no_such_arm' names no robot type")


def test_only_a_simulated_row_stands_in_for_another(tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(slug="arm_one"), _robot(slug="arm_two", stands_in_for="arm_one",
                                                            hal_ports=[6003, 6004])])
    _refused(tmp_path, "test_arm.toml: robot arm_two.stands_in_for: only a simulated robot stands in for another")


PREVIEW = {"preview": True, "tested_against": "a stand-in for the arm's messages",
           "limits_source": "arm.urdf, commit 0123abc, read 2026-11-11"}


def test_a_preview_loads_with_its_two_sentences(tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(**PREVIEW)])
    (rt,) = load(tmp_path)[0].robots
    assert (rt.preview, rt.tested_against, rt.limits_source) == tuple(PREVIEW.values())


def test_a_row_is_not_a_preview_unless_it_says_so(tmp_path: Path) -> None:
    _write(tmp_path)
    (rt,) = load(tmp_path)[0].robots
    assert (rt.preview, rt.tested_against, rt.limits_source) == (False, None, None)


def test_a_simulated_preview_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(slug="arm_one"), _robot(
        slug="arm_two", simulated=True, stands_in_for="arm_one", connect="sim", add_by_hand=["sim"],
        hal_ports=[6003, 6004], **PREVIEW)])
    _refused(tmp_path, "test_arm.toml: robot arm_two.preview: a simulated robot is never a preview")


@pytest.mark.parametrize("key", ["tested_against", "limits_source"])
@pytest.mark.parametrize("value", [None, ""])
def test_a_preview_must_say_what_it_was_tested_against_and_where_its_limits_come_from(
    key: str, value: str | None, tmp_path: Path,
) -> None:
    _write(tmp_path, robots=[_robot(**{**PREVIEW, key: value})])
    _refused(tmp_path, f"test_arm.toml: robot test_arm.{key}: a preview must say it")


def test_preview_must_be_true_or_false(tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(preview="yes")])
    _refused(tmp_path, "test_arm.toml: robot test_arm.preview: must be true or false, not str")


@pytest.mark.parametrize(("machines", "message"), [
    (["aarch64"], "machine 'aarch64' must be written 'arm64'"),
    (["AMD64"], "machine 'AMD64' must be written 'x86_64'"),
    ([], "must name one machine or more; leave it out for every machine"),
    (["x86_64", "x86_64"], "names a machine twice"),
    ("x86_64", "must be a list of strings, not str"),
])
def test_a_wrong_machines_list_is_refused(machines: Any, message: str, tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(machines=machines)])
    _refused(tmp_path, f"test_arm.toml: robot test_arm.machines: {message}")


def test_machines_narrow_every_os_column_to_those_machines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import platform

    _write(tmp_path, robots=[_robot(machines=["x86_64"])])
    (rt,) = load(tmp_path)[0].robots
    assert rt.machines == ("x86_64",)
    assert rt.support("Linux", "x86_64") == "by_hand" and rt.support("Linux", "AMD64") == "by_hand"
    assert rt.support("Darwin", "x86_64") == "by_hand"
    assert rt.support("Linux", "aarch64") == "no" and rt.support("Darwin", "arm64") == "no"
    assert rt.support("Linux") == "by_hand"
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert rt.works_on() is False
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert rt.works_on() is True
    plain = tmp_path / "plain"
    plain.mkdir()
    (other,) = load(_write(plain).parent)[0].robots
    assert other.machines == () and other.works_on() is True


@pytest.mark.parametrize(("value", "message"), [
    ({"windows": ["x86_64"]}, "'windows' is not an OS: only macos and linux"),
    ({"linux": ["aarch64"]}, "linux: machine 'aarch64' must be written 'arm64'"),
    ({"linux": []}, "linux: must name one machine or more; leave it out for every machine"),
    ({"linux": ["x86_64", "x86_64"]}, "linux: names a machine twice"),
    ({"macos": "arm64"}, "macos: must be a list of strings, not str"),
    ({}, "must name macos or linux; leave it out to use machines on every OS"),
    (["x86_64"], "must be a table of macos and/or linux = [machines], not list"),
])
def test_a_wrong_machines_by_os_is_refused(value: Any, message: str, tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(machines_by_os=value)])
    _refused(tmp_path, f"test_arm.toml: robot test_arm.machines_by_os: {message}")


def test_machines_by_os_may_not_list_an_os_the_type_does_not_run_on(tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(macos="no", machines_by_os={"macos": ["arm64"]})])
    _refused(tmp_path, "test_arm.toml: robot test_arm.machines_by_os: lists macos, whose column is no")


def test_machines_by_os_replaces_machines_on_its_os_only(tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(machines=["arm64"], machines_by_os={"linux": ["x86_64"]})])
    (rt,) = load(tmp_path)[0].robots
    assert rt.machines_by_os == (("Linux", ("x86_64",)),)
    assert rt.support("Linux", "x86_64") == "by_hand" and rt.support("Linux", "aarch64") == "no"
    assert rt.support("Darwin", "arm64") == "by_hand" and rt.support("Darwin", "x86_64") == "no"
    assert rt.support("Linux") == "by_hand"


@pytest.mark.parametrize("value", ["3.12", "3.9", "4.0", "3.14.1", "3", 314, ""])
def test_a_wrong_python_below_is_refused(value: Any, tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(python_below=value)])
    with pytest.raises(DeclarationError, match=r"^test_arm\.toml: robot test_arm\.python_below: "):
        load(tmp_path)


def test_python_below_says_no_from_that_python_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.robot_types import _schema

    _write(tmp_path, robots=[_robot(python_below="3.14")])
    (rt,) = load(tmp_path)[0].robots
    assert rt.python_below == (3, 14)
    assert rt.support("Darwin", "arm64", python=(3, 13)) == "by_hand"
    assert rt.support("Darwin", "arm64", python=(3, 14)) == "no"
    assert rt.support("Linux", "x86_64", python=(3, 15)) == "no"
    assert rt.support("Darwin", "arm64") == "by_hand"
    monkeypatch.setattr(_schema, "environment_python", lambda: (3, 14))
    assert rt.works_on("Darwin", "arm64") is False
    monkeypatch.setattr(_schema, "environment_python", lambda: None)
    assert rt.works_on("Darwin", "arm64") is True
    assert rt.works_on("Darwin", "arm64", python=(3, 14)) is False


def test_the_environment_python_is_read_from_the_env_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.packaging import envs
    from monorobot.robot_types import _schema

    for version, expected in (("3.13.7", (3, 13)), ("3.14.0", (3, 14)), (None, None)):
        monkeypatch.setattr(envs, "env_python", lambda v=version: envs.PythonInfo(path="python", version=v))
        _schema.environment_python.cache_clear()
        assert _schema.environment_python() == expected
    _schema.environment_python.cache_clear()


def test_address_kwargs_need_the_address_way(tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(address_kwargs=["host", "port"])])
    _refused(tmp_path, "test_arm.toml: robot test_arm.address_kwargs: set while 'address' is not in add_by_hand")


def test_address_kwargs_may_name_the_host_alone(tmp_path: Path) -> None:
    row = _robot(connect="network", add_by_hand=["address"], address_kwargs=["host"])
    (family,) = load(_write(tmp_path, robots=[row]).parent)
    (rt,) = family.robots
    assert rt.address_kwargs == ("host",) and rt.default_net_port is None
    assert robot_types._entry(rt)["address_kwargs"] == ["host"]
    _write(tmp_path, robots=[_robot(connect="network", add_by_hand=["address"], address_kwargs=["host", "port"])])
    (family,) = load(tmp_path)
    assert family.robots[0].address_kwargs == ("host", "port")


def test_a_host_alone_takes_no_default_port(tmp_path: Path) -> None:
    row = _robot(connect="network", add_by_hand=["address"], address_kwargs=["host"], default_net_port=8000)
    _write(tmp_path, robots=[row])
    _refused(tmp_path, "test_arm.toml: robot test_arm.default_net_port: set while address_kwargs names the host alone")


def test_address_clears_needs_address_kwargs_and_never_names_what_they_send(tmp_path: Path) -> None:
    row = _robot(connect="network", add_by_hand=["address"], address_kwargs=["host"], address_clears=["interface"])
    (family,) = load(_write(tmp_path, robots=[row]).parent)
    (rt,) = family.robots
    assert rt.address_clears == ("interface",)
    assert "address_clears" not in robot_types._entry(rt)
    _write(tmp_path, robots=[_robot(connect="network", add_by_hand=["address"], address_clears=["interface"])])
    _refused(tmp_path, "test_arm.toml: robot test_arm.address_clears: set while address_kwargs is not")
    row = _robot(connect="network", add_by_hand=["address"], address_kwargs=["host"], address_clears=["host"])
    _write(tmp_path, robots=[row])
    _refused(tmp_path, "test_arm.toml: robot test_arm.address_clears: names 'host', which address_kwargs sends")
    row = _robot(connect="network", add_by_hand=["address"], address_kwargs=["host"], address_clears=["a", "a"])
    _write(tmp_path, robots=[row])
    _refused(tmp_path, "test_arm.toml: robot test_arm.address_clears: names 'a' twice")


def test_device_kwargs_default_to_the_one_device_of_a_usb_or_can_type(tmp_path: Path) -> None:
    rows = [
        _robot(slug="arm_usb", hal_ports=[6001, 6002]),
        _robot(slug="arm_can", connect="can", add_by_hand=[], hal_ports=[6003, 6004]),
        _robot(slug="arm_net", connect="network", add_by_hand=["address"], hal_ports=[6005, 6006]),
        _robot(slug="arm_sim", connect="sim", add_by_hand=["sim"], hal_ports=[6007, 6008]),
    ]
    (family,) = load(_write(tmp_path, robots=rows).parent)
    assert {rt.slug: rt.device_kwargs for rt in family.robots} == {
        "arm_usb": ("port",), "arm_can": ("channel",), "arm_net": (), "arm_sim": ()}


def test_device_kwargs_name_the_two_devices_of_a_two_arm_set(tmp_path: Path) -> None:
    from monorobot.detect.types import to_dict

    rows = [
        _robot(slug="pair_usb", device_kwargs=["left_port", "right_port"], hal_ports=[6001, 6002]),
        _robot(slug="pair_can", connect="can", add_by_hand=[], device_kwargs=["right_channel", "left_channel"],
               hal_ports=[6003, 6004]),
        _robot(slug="one_usb", device_kwargs=["serial"], hal_ports=[6005, 6006]),
    ]
    (family,) = load(_write(tmp_path, robots=rows).parent)
    assert {rt.slug: rt.device_kwargs for rt in family.robots} == {
        "pair_usb": ("left_port", "right_port"), "pair_can": ("right_channel", "left_channel"),
        "one_usb": ("serial",)}
    for rt in family.robots:
        assert to_dict(rt)["device_kwargs"] == robot_types._entry(rt)["device_kwargs"] == list(rt.device_kwargs)


def test_shared_device_kwargs_fill_each_row(tmp_path: Path) -> None:
    rows = [_robot(slug="pair_a", hal_ports=[6001, 6002]), _robot(slug="pair_b", hal_ports=[6003, 6004])]
    (family,) = load(_write(tmp_path, robots=rows, shared={"device_kwargs": ["left_port", "right_port"]}).parent)
    assert {rt.device_kwargs for rt in family.robots} == {("left_port", "right_port")}


@pytest.mark.parametrize(("change", "message"), [
    ({"device_kwargs": []}, "must name one or two of the adapter's arguments, not 0"),
    ({"device_kwargs": ["a", "b", "c"]}, "must name one or two of the adapter's arguments, not 3"),
    ({"device_kwargs": ["left_port", "left_port"]}, "names 'left_port' twice"),
    ({"device_kwargs": ["left-port"]}, "'left-port' is not an argument name"),
    ({"device_kwargs": ["port", "2nd"]}, "'2nd' is not an argument name"),
    ({"device_kwargs": ["lambda"]}, "'lambda' is not an argument name"),
    ({"device_kwargs": ["port", 2]}, "must be a list of strings, not one holding int"),
    ({"device_kwargs": "port"}, "must be a list of strings, not str"),
    ({"device_kwargs": ["port"], "connect": "network", "add_by_hand": ["address"]},
     "set while connect is 'network', not usb or can"),
    ({"device_kwargs": ["port"], "connect": "sim", "add_by_hand": ["sim"]},
     "set while connect is 'sim', not usb or can"),
])
def test_a_wrong_device_kwargs_is_refused(change: dict[str, Any], message: str, tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(**change)])
    _refused(tmp_path, f"test_arm.toml: robot test_arm.device_kwargs: {message}")


def test_lower_is_read_on_a_row_that_holds(tmp_path: Path) -> None:
    from monorobot.detect.types import to_dict

    rows = [
        _robot(slug="arm_release", stop_effect="holds", lower="release", hal_ports=[6001, 6002]),
        _robot(slug="arm_hold", stop_effect="holds", lower="hold", hal_ports=[6003, 6004]),
        _robot(slug="arm_none", stop_effect="holds", hal_ports=[6005, 6006]),
    ]
    (family,) = load(_write(tmp_path, robots=rows).parent)
    assert {rt.slug: rt.lower for rt in family.robots} == {
        "arm_release": "release", "arm_hold": "hold", "arm_none": None}
    for rt in family.robots:
        assert to_dict(rt)["lower"] == robot_types._entry(rt)["lower"] == rt.lower


@pytest.mark.parametrize(("change", "message"), [
    ({"lower": "fold", "stop_effect": "holds"}, "must be one of release, hold, not 'fold'"),
    ({"lower": "", "stop_effect": "holds"}, "must be one of release, hold, not ''"),
    ({"lower": True, "stop_effect": "holds"}, "must be a string, not bool"),
    ({"lower": "release"}, "set while stop_effect is 'stops', not holds"),
    ({"lower": "hold", "stop_effect": "released"}, "set while stop_effect is 'released', not holds"),
    ({"lower": "release", "stop_effect": "settles"}, "set while stop_effect is 'settles', not holds"),
])
def test_a_wrong_lower_is_refused(change: dict[str, Any], message: str, tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(**change)])
    _refused(tmp_path, f"test_arm.toml: robot test_arm.lower: {message}")


def test_a_shared_lower_on_a_row_that_does_not_hold_is_refused(tmp_path: Path) -> None:
    rows = [_robot(slug="arm_a", stop_effect="holds", hal_ports=[6001, 6002]),
            _robot(slug="arm_b", stop_effect="released", hal_ports=[6003, 6004])]
    _write(tmp_path, robots=rows, shared={"lower": "release"})
    _refused(tmp_path, "test_arm.toml: robot arm_b.lower: set while stop_effect is 'released', not holds")


def test_every_robot_of_the_engine_names_its_devices() -> None:
    from monorobot.detect.types import ROBOT_TYPES, device_kwargs

    for slug, rt in ROBOT_TYPES.items():
        if rt.connect in ("usb", "can"):
            assert 1 <= len(rt.device_kwargs) <= 2, slug
        else:
            assert rt.device_kwargs == (), slug
        assert device_kwargs(slug) == rt.device_kwargs
    for slug in TODAY_SLUGS:
        rt = ROBOT_TYPES[slug]
        assert rt.device_kwargs == {"usb": ("port",), "can": ("channel",)}.get(rt.connect, ()), slug
    assert device_kwargs("my_own_robot") == ()


def test_the_robots_added_by_their_host_alone() -> None:
    from monorobot.detect.types import ROBOT_TYPES

    host_only = {slug for slug, rt in ROBOT_TYPES.items() if rt.address_kwargs == ("host",)}
    assert host_only == {"franka_fr3", "franka_panda", "unitree_go2", "unitree_go2w", "unitree_g1_29dof",
                         "unitree_g1_23dof", "unitree_r1", "kinova_gen3_7dof", "kinova_gen3_6dof",
                         "trossen_wxai", "trossen_wxai_leader", "rainbow_rby1_a", "rainbow_rby1_m"}
    for slug in host_only:
        rt = ROBOT_TYPES[slug]
        assert (rt.connect, rt.add_by_hand, rt.default_net_port) == ("network", ("address",), None), slug
        assert rt.address_clears == (("interface",) if slug.startswith("unitree_") else ()), slug


@pytest.mark.parametrize(("top", "message"), [
    ({"extra": "test_arm"}, "extra: 'test_arm' must be one of extras"),
    ({"extras": ["test_arm"], "env": {"driver_modules": {"other": ["x"]}}},
     "env.driver_modules.other: 'other' is not one of this family's extras"),
    ({"extras": ["test_arm"], "env": {"needs_a_build": {"linux": {"other": ["x"]}}}},
     "env.needs_a_build.linux.other: 'other' is not one of this family's extras"),
    ({"extras": ["test_arm"], "env": {"driver_modules": {"test_arm": "x"}}},
     "env.driver_modules.test_arm: must be a list of strings, not str"),
])
def test_extras_must_be_the_family_s(top: dict[str, Any], message: str, tmp_path: Path) -> None:
    _write(tmp_path, **top)
    _refused(tmp_path, f"test_arm.toml: {message}")


def test_an_extra_with_no_packages_still_belongs_to_its_family(tmp_path: Path) -> None:
    _write(tmp_path, extras=["test_arm"])
    (family,) = load(tmp_path)
    assert (family.extra, family.extras, family.robots[0].extra) == ("", ("test_arm",), "")


def test_env_lists_are_read_per_system(tmp_path: Path) -> None:
    env = {"driver_modules": {"test_arm": ["test_sdk.arm"]},
           "needs_a_build": {"macos": {"test_arm": ["b", "a"]}, "linux": {"test_arm_ik": []}}}
    _write(tmp_path, extra="test_arm", extras=["test_arm", "test_arm_ik"], env=env)
    (family,) = load(tmp_path)
    assert dict(family.driver_modules) == {"test_arm": ("test_sdk.arm",)}
    assert dict(family.needs_a_build["Darwin"]) == {"test_arm": frozenset({"a", "b"})}
    assert dict(family.needs_a_build["Linux"]) == {"test_arm_ik": frozenset()}


@pytest.mark.parametrize("adapter", ["TestArmAdapter", "driver:TestArmAdapter", "tests.fake_driver.TestArmAdapter",
                                     "tests.fake driver:TestArmAdapter", "tests.fake_driver:"])
def test_the_adapter_names_a_module_and_a_class(adapter: str, tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(adapter=adapter)])
    _refused(tmp_path, f"test_arm.toml: robot test_arm.adapter: {adapter!r} is not of the form "
                       "package.module:ClassName")


def test_a_name_holding_a_slug_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, robots=[_robot(slug="t1"), _robot(slug="arm_two", name="Twin of t1", hal_ports=[6003, 6004])])
    _refused(tmp_path, "test_arm.toml: robot arm_two.name: 'Twin of t1' holds the slug 't1'")


def test_shared_values_fill_each_robot(tmp_path: Path) -> None:
    shared = {"model": "T2", "maker": "Maker", "joints": ["a", "b", "c"], "usb_ids": ["0403:6014"]}
    rows = [_robot(slug="arm_one", model=None, joints=None),
            _robot(slug="arm_two", model=None, joints=None, hal_ports=[6003, 6004])]
    _write(tmp_path, shared=shared, robots=rows)
    for rt in load(tmp_path)[0].robots:
        assert (rt.model, rt.maker, rt.joints, rt.usb_ids) == ("T2", "Maker", ("a", "b", "c"), ("0403:6014",))


def test_a_robot_key_beats_shared(tmp_path: Path) -> None:
    rows = [_robot(slug="arm_one", stop_effect=None), _robot(slug="arm_two", stop_effect="holds",
                                                             hal_ports=[6003, 6004])]
    _write(tmp_path, shared={"stop_effect": "released"}, robots=rows)
    assert [rt.stop_effect for rt in load(tmp_path)[0].robots] == ["released", "holds"]


@pytest.mark.parametrize("key", ["slug", "name", "adapter", "hal_ports"])
def test_shared_may_not_hold_what_each_robot_sets(key: str, tmp_path: Path) -> None:
    _write(tmp_path, shared={key: _robot()[key]})
    _refused(tmp_path, f"test_arm.toml: shared.{key}: each robot sets its own")


def test_files_load_in_position_order(tmp_path: Path) -> None:
    _write(tmp_path, "arm_a", position=30, robots=[_robot(slug="arm_a", hal_ports=[6001, 6002])])
    _write(tmp_path, "arm_b", position=10, robots=[_robot(slug="arm_b", hal_ports=[6003, 6004])])
    _write(tmp_path, "arm_c", position=20, robots=[_robot(slug="arm_c", hal_ports=[6005, 6006])])
    assert [family.family for family in load(tmp_path)] == ["arm_b", "arm_c", "arm_a"]
    positions = [family.position for family in robot_types.families()]
    assert positions == sorted(positions)


def test_a_file_with_accents_loads_under_a_c_locale(tmp_path: Path) -> None:
    path = _write(tmp_path)
    path.write_text("# Gelenkarm, réglé à la main: ±90°\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LC_", "LANG", "PYTHONUTF8"))}
    env.update(LANG="C", LC_ALL="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
    code = ("import sys; from pathlib import Path; from monorobot.robot_types import load; "
            "print([rt.slug for family in load(Path(sys.argv[1])) for rt in family.robots])")
    out = subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path)], capture_output=True, text=True,
                         check=True, env=env, timeout=60)
    assert out.stdout.strip() == "['test_arm']"


def _lists_inside(value: Any) -> bool:
    if isinstance(value, (list, dict, set)):
        return True
    return isinstance(value, tuple) and any(_lists_inside(item) for item in value)


def test_every_row_is_hashable_and_made_of_tuples() -> None:
    import dataclasses

    for rt in robot_types.robot_types().values():
        hash(rt)
        for field in dataclasses.fields(rt):
            assert not _lists_inside(getattr(rt, field.name)), (rt.slug, field.name)
    for adapter in robot_types.adapters().values():
        assert type(adapter.hal_ports) is tuple and len(adapter.hal_ports) == 2


def test_parse_family_reads_one_file(tmp_path: Path) -> None:
    family = parse_family(_write(tmp_path))
    assert [rt.slug for rt in family.robots] == ["test_arm"]


def test_the_simulated_so101_joints_are_the_real_ones() -> None:
    table = robot_types.robot_types()
    for slug in ("sim_so101_follower", "sim_so101_leader"):
        assert table[slug].joints == table[table[slug].stands_in_for].joints


def _pyproject_extras() -> dict[str, list[Any]]:
    """Each extra's packages, with the dependency group of its name: the YAM Pro's git-pinned SDK, which PyPI's
    metadata can't carry (scripts/export_constraints.py joins the two)."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    groups = pyproject.get("dependency-groups", {})
    return {extra: [*packages, *groups.get(extra, [])]
            for extra, packages in pyproject["project"]["optional-dependencies"].items()}


def test_every_robot_extra_belongs_to_one_family() -> None:
    robot_extras = set(_pyproject_extras()) - NOT_ROBOT_EXTRAS
    assert {"lynxmotion_al5d", "irobot_create2"} <= robot_extras
    owners: dict[str, list[str]] = {}
    for family in robot_types.families():
        for extra in family.extras:
            owners.setdefault(extra, []).append(family.family)
    assert set(owners) == robot_extras
    assert {extra: families for extra, families in owners.items() if len(families) != 1} == {}


def test_every_build_exception_is_a_family_extra() -> None:
    from monorobot.packaging import envs

    extras = {extra for family in robot_types.families() for extra in family.extras}
    assert set(envs.BUILD_EXCEPTIONS) <= extras


def test_new_robots_ship_as_preview() -> None:
    new = [rt for rt in robot_types.robot_types().values() if rt.slug not in TODAY_SLUGS and not rt.simulated]
    assert [rt.slug for rt in new if not rt.preview] == []


def test_no_robot_of_today_is_a_preview() -> None:
    # The Go2 runs on a transport that has never been run on a real robot.
    table = robot_types.robot_types()
    assert [slug for slug in TODAY_SLUGS if table[slug].preview] == ["unitree_go2"]


def test_every_extra_with_packages_lists_its_driver_modules() -> None:
    with_packages = {extra for extra, packages in _pyproject_extras().items()
                     if packages and extra not in NOT_ROBOT_EXTRAS}
    listed = {extra for extra, modules in robot_types.driver_modules().items() if modules}
    assert with_packages - listed == set()
    assert set(robot_types.driver_modules()) <= with_packages


def test_the_package_docstring_names_every_key() -> None:
    # Contributors learn the file format from this docstring.
    doc = robot_types.__doc__ or ""
    keys = (*robot_types._TOP_KEYS, *robot_types._ROBOT_KEYS, *robot_types._ENV_KEYS,
            *robot_types._NEEDS_A_BUILD_SYSTEMS, *robot_types._OWN_KEYS)
    missing = [key for key in keys if f"``{key}``" not in doc]
    assert missing == []
    assert "scripts/export_robot_types.py" in doc
