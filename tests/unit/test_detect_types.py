"""Unit tests for ``monorobot.detect.types``: the robot types table behind ``GET /v0/robot-types``."""

from __future__ import annotations

import dataclasses
import platform
import tomllib
from pathlib import Path

import pytest

from monorobot.detect import types
from monorobot.detect.types import ROBOT_TYPES, match_usb, to_dict
from monorobot.hal import registry
from monorobot.hal.capabilities import normalize_capabilities

REPO_ROOT = Path(__file__).resolve().parents[2]
SIMULATED = {"sim_so101_follower", "sim_so101_leader"}
TODAY_FAMILIES = {
    "hf_so101", "sim_so101", "lynxmotion_al5d", "irobot_create2", "i2rt_yam_pro", "unitree_go2", "softbank_pepper",
}

# slug: (name, model, maker, kind, macos, linux, add_by_hand, stop_effect).
ROBOT_TABLE = {
    "hf_so101_follower": ("SO-101 follower", "SO-101", "Hugging Face", "arm", "auto", "auto", ["usb"], "holds"),
    "hf_so101_leader": ("SO-101 leader", "SO-101", "Hugging Face", "arm", "auto", "auto", ["usb"], "released"),
    "sim_so101_follower": ("Simulated SO-101 follower", "SO-101", None, "arm", "by_hand", "by_hand", ["sim"], "holds"),
    "sim_so101_leader": ("Simulated SO-101 leader", "SO-101", None, "arm", "by_hand", "by_hand", ["sim"], "released"),
    "lynxmotion_al5d": ("AL5D arm", "AL5D", "Lynxmotion", "arm", "by_hand", "by_hand", ["usb"], "stops"),
    "irobot_create2": ("Create 2", "Create 2", "iRobot", "base", "by_hand", "by_hand", ["usb"], "stops"),
    "i2rt_yam_pro_follower": ("YAM Pro", "YAM Pro", "I2RT", "arm", "no", "no", [], "holds"),
    "i2rt_yam_pro_leader": ("YAM Pro leader", "YAM Pro", "I2RT", "arm", "no", "no", [], "released"),
    "unitree_go2": ("Go2 EDU", "Go2", "Unitree", "dog", "by_hand", "by_hand", ["address"], "stops"),
    "softbank_pepper": (
        "Pepper", "Pepper", "SoftBank Robotics", "humanoid", "by_hand", "by_hand", ["address"], "stops",
    ),
}

TYPE_FIELDS = [
    "slug", "name", "model", "maker", "kind", "role", "family", "extra", "macos", "linux", "works_on_this_os",
    "connect", "add_by_hand", "simulated", "stands_in_for", "stop_effect", "capabilities", "joints",
    "usb_ids", "default_net_port", "machines", "runs_on", "preview", "device_kwargs", "lower",
]


def _builtin_slugs() -> set[str]:
    return {
        slug for slug, (module, _) in registry._ADAPTER_MAP.items()
        if module.startswith("monorobot.hal.adapters.")
    }


def test_every_registry_robot_has_a_type() -> None:
    assert _builtin_slugs() <= set(ROBOT_TYPES)
    assert set(registry.list_robots()) >= _builtin_slugs()


def test_every_type_has_an_adapter() -> None:
    assert set(ROBOT_TYPES) == _builtin_slugs()


def test_the_table_has_the_documented_rows() -> None:
    # Today's rows keep their order; a row added later may come between them.
    assert [slug for slug in ROBOT_TYPES if slug in ROBOT_TABLE] == list(ROBOT_TABLE)
    for slug, (name, model, maker, kind, macos, linux, add_by_hand, stop_effect) in ROBOT_TABLE.items():
        d = to_dict(ROBOT_TYPES[slug])
        assert (d["name"], d["model"], d["maker"], d["kind"], d["macos"], d["linux"], d["add_by_hand"],
                d["stop_effect"]) == (name, model, maker, kind, macos, linux, add_by_hand, stop_effect), slug


def test_to_dict_has_exactly_the_documented_fields() -> None:
    for rt in types.all_types():
        d = to_dict(rt)
        assert list(d) == TYPE_FIELDS, rt.slug
        assert all(isinstance(d[key], list) for key in ("add_by_hand", "capabilities", "joints", "usb_ids"))


def test_the_documented_example_row() -> None:
    assert to_dict(ROBOT_TYPES["hf_so101_follower"], system="Darwin") == {
        "slug": "hf_so101_follower", "name": "SO-101 follower", "model": "SO-101", "maker": "Hugging Face",
        "kind": "arm", "role": "follower", "family": "hf_so101", "extra": "hf_so101",
        "macos": "auto", "linux": "auto", "works_on_this_os": True, "connect": "usb", "add_by_hand": ["usb"],
        "simulated": False, "stands_in_for": None, "stop_effect": "holds",
        "capabilities": ["arm", "gripper"],
        "joints": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
        "usb_ids": ["1a86:55d3", "1a86:7523"], "default_net_port": None, "machines": [],
        "runs_on": ["macOS", "Linux"], "preview": False, "device_kwargs": ["port"], "lower": "release",
    }


def test_every_extra_is_a_pyproject_extra() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]
    for rt in types.all_types():
        if rt.extra:
            assert rt.extra in extras, rt.slug
    # The Elephant Robotics rows are not in ROBOT_TABLE; like the AL5D, their family installs no packages.
    elephant = {"elephant_mycobot_280", "elephant_mycobot_320", "elephant_mecharm_270"}
    checked = set(ROBOT_TABLE) | elephant
    assert {rt.slug for rt in types.all_types() if not rt.extra and rt.slug in checked} == {
        "lynxmotion_al5d", "irobot_create2", *elephant, *SIMULATED,
    }


MEASURED = (("Darwin", "arm64"), ("Linux", "x86_64"))


def test_the_so101_driver_size_hint_is_the_measured_download_on_each_os() -> None:
    follower, leader = ROBOT_TYPES["hf_so101_follower"], ROBOT_TYPES["hf_so101_leader"]
    for system, machine in MEASURED:
        hint = types.driver_size_hint("hf_so101", system, machine)
        assert hint is not None and hint == follower.size_hint(system, machine) == leader.size_hint(system, machine)
    mac, linux = (types.driver_size_hint("hf_so101", system, machine) for system, machine in MEASURED)
    assert 100 * 2**20 < mac < 400 * 2**20   # torch alone is about 77 MiB
    assert 200 * 2**20 < linux < 450 * 10**6  # torch's CPU build; PyPI's CUDA build is 2.9 GB
    assert types.driver_size_hint("hf_so101") == types.driver_size_hint(
        "hf_so101", platform.system(), platform.machine())
    assert types.driver_size_hint("hf_so101", "Windows", "AMD64") is None
    assert types.driver_size_hint("sim_so101") is None
    assert types.driver_size_hint("no_such_family") is None
    for rt in types.all_types():
        if not rt.extra:
            assert rt.size_hints == () and rt.size_hint("Darwin", "arm64") is None, rt.slug


@pytest.mark.parametrize(("system", "machine"), [
    ("Linux", "aarch64"), ("Linux", "armv7l"), ("Darwin", "x86_64"), ("Windows", "AMD64"),
])
def test_the_so101_driver_size_hint_is_null_on_a_machine_nobody_measured(
    system: str, machine: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Linux aarch64 (a Jetson, a Raspberry Pi 5) PyPI's torch installs with its CUDA wheels, a download nobody
    measured."""
    assert types.driver_size_hint("hf_so101", system, machine) is None
    assert ROBOT_TYPES["hf_so101_follower"].size_hint(system, machine) is None
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    assert types.driver_size_hint("hf_so101") is None


def test_the_machine_names_of_one_platform_are_one_key() -> None:
    """``platform.machine()`` says ``AMD64`` on Windows and ``aarch64`` on Linux for what others call ``x86_64`` and
    ``arm64``."""
    assert types.platform_key("Linux", "AMD64") == types.platform_key("Linux", "x86_64") == ("Linux", "x86_64")
    assert types.platform_key("Linux", "aarch64") == types.platform_key("Linux", "ARM64") == ("Linux", "arm64")
    assert types.platform_key("Darwin", "arm64") == ("Darwin", "arm64")


def test_families_roles_and_simulated_types() -> None:
    families = {rt.family for rt in types.all_types()}
    assert families >= TODAY_FAMILIES
    for family in families:
        assert (REPO_ROOT / "monorobot" / "robot_types" / f"{family}.toml").is_file(), family
    assert {rt.slug for rt in types.all_types() if rt.simulated} >= SIMULATED
    for rt in types.all_types():
        assert rt.stop_effect in types.STOP_EFFECTS
        assert rt.macos in types.OS_SUPPORT and rt.linux in types.OS_SUPPORT
        assert rt.role in ("follower", "leader", None)
        if rt.simulated:
            assert rt.extra == "" and rt.usb_ids == () and rt.maker is None
            real = ROBOT_TYPES[rt.stands_in_for]
            assert (rt.role, rt.joints, rt.capabilities) == (real.role, real.joints, real.capabilities)
            # A twin's stop effect is what the twin itself does: the real one's, or a freeze where it is.
            assert rt.stop_effect in ("stops", real.stop_effect), rt.slug
        else:
            assert rt.stands_in_for is None


def test_stands_in_for_and_effective_type() -> None:
    assert types.stands_in_for("sim_so101_follower") == "hf_so101_follower"
    assert types.stands_in_for("sim_so101_leader") == "hf_so101_leader"
    assert types.stands_in_for("hf_so101_follower") is None
    assert types.stands_in_for("my_custom_arm") is None
    assert types.effective_type("sim_so101_leader") == "hf_so101_leader"
    assert types.effective_type("hf_so101_follower") == "hf_so101_follower"
    assert types.effective_type("my_custom_arm") == "my_custom_arm"


@pytest.mark.parametrize(("vid", "pid", "expected"), [
    ("1a86", "55d3", ("hf_so101", True)),
    (0x1A86, 0x55D3, ("hf_so101", True)),          # pyserial gives ints
    ("0x1A86", "0x55D3", ("hf_so101", True)),
    ("1a86", "7523", ("hf_so101", False)),          # a generic CH340: by hand only
    ("0403", "6015", ("lynxmotion_al5d", False)),
    (0x0403, 0x6001, ("irobot_create2", False)),
    ("8086", "0b3a", None),                          # a RealSense camera, not a robot
    ("0403", "6014", None),
    (None, 0x6001, None),
    (0x0403, None, None),
])
def test_match_usb(vid, pid, expected) -> None:
    assert match_usb(vid, pid) == expected


def test_every_usb_id_matches_its_family() -> None:
    for rt in types.all_types():
        assert set(rt.auto_usb_ids) <= set(rt.usb_ids), rt.slug
        for usb_id in rt.usb_ids:
            vid, pid = usb_id.split(":")
            assert match_usb(vid, pid) == (rt.family, usb_id in rt.auto_usb_ids), usb_id


def test_names_are_for_people() -> None:
    for rt in types.all_types():
        for text in (rt.name, rt.model, rt.maker or "", types.default_name(rt.slug)):
            assert "_" not in text and "—" not in text, text
            assert not any(slug in text for slug in ROBOT_TYPES), text
        assert types.default_name(rt.slug) == rt.name
    assert types.default_name("my_custom_arm") == "Robot"


NOT_YET = {"i2rt_yam_pro_follower": False, "i2rt_yam_pro_leader": False}


@pytest.mark.parametrize(("system", "works"), [
    ("Darwin", NOT_YET),
    ("Linux", NOT_YET),     # their drivers need source builds that --no-build refuses
])
def test_works_on_this_os(system: str, works: dict[str, bool]) -> None:
    for rt in types.all_types():
        # Today's rows are pinned; any other row works where its column says so.
        expected = works.get(rt.slug, True) if rt.slug in ROBOT_TABLE else rt.support(system) != "no"
        assert to_dict(rt, system=system)["works_on_this_os"] is expected, rt.slug
        assert rt.works_on(system) is expected, rt.slug
    assert isinstance(to_dict(ROBOT_TYPES["hf_so101_follower"])["works_on_this_os"], bool)


@pytest.mark.parametrize("slug", ["unitree_go2", "unitree_go2w"])
def test_a_unitree_row_runs_on_macos_and_linux_x86_64_below_python_3_14(slug: str) -> None:
    rt = ROBOT_TYPES[slug]
    assert rt.support("Linux", "aarch64") == "no"
    assert rt.support("Linux", "x86_64") == "by_hand"
    assert rt.support("Darwin", "arm64") == "by_hand" and rt.support("Darwin", "x86_64") == "by_hand"
    assert rt.support("Darwin", "arm64", python=(3, 14)) == "no"
    assert rt.support("Darwin", "arm64", python=(3, 13)) == "by_hand"
    assert rt.support("Linux", "x86_64", python=(3, 12)) == "by_hand"


def test_the_unitree_extra_asks_for_no_cyclonedds_where_it_has_no_wheel() -> None:
    from packaging.requirements import Requirement

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    lines = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["optional-dependencies"]["unitree_go2"]
    (dds,) = [Requirement(line) for line in lines if Requirement(line).name == "cyclonedds"]
    assert str(dds.specifier) == "==11.0.1"

    def wanted(python: str, system: str, machine: str) -> bool:
        return dds.marker is None or dds.marker.evaluate({
            "python_version": python, "python_full_version": f"{python}.0", "sys_platform": system,
            "platform_machine": machine, "extra": "unitree_go2",
        })

    assert wanted("3.12", "darwin", "arm64") and wanted("3.13", "darwin", "x86_64")
    assert wanted("3.12", "linux", "x86_64") and wanted("3.13", "linux", "x86_64")
    assert not wanted("3.14", "darwin", "arm64") and not wanted("3.14", "linux", "x86_64")
    assert not wanted("3.12", "linux", "aarch64") and not wanted("3.13", "linux", "aarch64")


@pytest.mark.parametrize("system", ["Windows", "FreeBSD", ""])
def test_no_type_works_on_an_os_with_no_column(system: str) -> None:
    assert not any(to_dict(rt, system=system)["works_on_this_os"] for rt in types.all_types())


def test_each_os_column_is_read_on_its_own_os() -> None:
    rt = dataclasses.replace(ROBOT_TYPES["lynxmotion_al5d"], macos="no", linux="by_hand")
    assert (rt.works_on("Darwin"), rt.works_on("Linux")) == (False, True)
    assert (rt.support("Darwin"), rt.support("Linux"), rt.support("Windows")) == ("no", "by_hand", "no")
    rt = dataclasses.replace(rt, macos="auto", linux="no")
    assert (rt.works_on("Darwin"), rt.works_on("Linux")) == (True, False)


def test_default_net_ports() -> None:
    ports = {rt.slug: rt.default_net_port for rt in types.all_types()
             if rt.default_net_port is not None and rt.slug in ROBOT_TABLE}
    assert ports == {"softbank_pepper": 9559}


def test_joint_names_follow_the_adapters() -> None:
    from monorobot.hal.adapters.hf_so101.follower import ARM_MOTOR_NAMES
    from monorobot.hal.adapters.i2rt_yam_pro.common import ARM_DOFS as YAM_DOFS
    from monorobot.hal.adapters.lynxmotion_al5d.adapter import ARM_DOFS as AL5D_DOFS
    from monorobot.hal.adapters.softbank_pepper.adapter import TELEMETRY_JOINTS
    from monorobot.hal.adapters.unitree_go2.adapter import NUM_JOINTS

    for slug in ("hf_so101_follower", "hf_so101_leader", *SIMULATED):
        assert ROBOT_TYPES[slug].joints == ARM_MOTOR_NAMES
    assert list(ROBOT_TYPES["softbank_pepper"].joints) == TELEMETRY_JOINTS
    assert len(ROBOT_TYPES["lynxmotion_al5d"].joints) == AL5D_DOFS
    assert len(ROBOT_TYPES["i2rt_yam_pro_follower"].joints) == YAM_DOFS
    assert len(ROBOT_TYPES["i2rt_yam_pro_leader"].joints) == YAM_DOFS
    assert len(ROBOT_TYPES["unitree_go2"].joints) == NUM_JOINTS
    assert ROBOT_TYPES["irobot_create2"].joints == ()


def test_capabilities_agree_with_what_the_adapters_declare() -> None:
    for rt in types.all_types():
        assert rt.capabilities[0] == rt.kind, rt.slug
        assert set(rt.capabilities[1:]) <= {"gripper"}, rt.slug
        declared = normalize_capabilities(getattr(registry.get_adapter_class(rt.slug), "CAPABILITIES", None))
        if "has_gripper" in declared:
            assert ("gripper" in rt.capabilities) is bool(declared["has_gripper"]), rt.slug
        if declared.get("kind") in ("arm", "leader_arm"):
            assert rt.kind == "arm", rt.slug


def test_each_rows_device_kwargs_are_settings_its_driver_takes() -> None:
    """A row's ``device_kwargs`` (the settings the CLI checks name a device each) are parameters of its driver's
    constructor, by name: a setting only a ``**kwargs`` would catch does not count."""
    import inspect

    checked = 0
    for rt in types.all_types():
        if not rt.device_kwargs:
            continue
        cls = registry.get_adapter_class(rt.slug)
        takes = {name for name, p in inspect.signature(cls).parameters.items()
                 if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
        assert set(rt.device_kwargs) <= takes, f"{rt.slug}: {cls.__name__} takes {sorted(takes)}"
        checked += 1
    assert checked == len([rt for rt in types.all_types() if rt.connect in ("usb", "can")])
    # The OpenArm pairs name their channels in their constructors' order, the leader pair as the follower pair.
    for slug in ("enactic_openarm_bimanual", "enactic_openarm_bimanual_leader", "enactic_openarm_v1_bimanual"):
        assert ROBOT_TYPES[slug].device_kwargs == ("right_channel", "left_channel"), slug


def test_the_table_imports_no_adapter() -> None:
    import subprocess
    import sys

    code = (
        "import sys; import monorobot.detect.types as t; t.to_dict(t.ROBOT_TYPES['hf_so101_follower']); "
        "print(sorted(m for m in sys.modules if m.startswith('monorobot.hal') or m in ('lerobot', 'serial'))); "
        "print('monorobot.robot_types' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=REPO_ROOT)
    assert out.stdout.split() == ["[]", "True"]
