"""The robot table's export: the JSON the desktop app and the website copy, and the script that writes it."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

import pytest

from monorobot import robot_types
from monorobot.detect.types import ROBOT_TYPES, to_dict

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "export_robot_types.py"
ENTRY_KEYS = [
    "slug", "name", "model", "maker", "kind", "role", "family", "extra", "macos", "linux", "connect",
    "add_by_hand", "simulated", "stands_in_for", "stop_effect", "capabilities", "joints", "usb_ids",
    "default_net_port", "machines", "runs_on", "preview", "device_kwargs", "lower", "tested_against",
    "limits_source", "auto_usb_ids",
    "address_kwargs", "machines_by_os", "python_below",
]


def test_export_shape() -> None:
    data = robot_types.export()
    assert list(data) == ["format", "types"] and data["format"] == 1
    assert [entry["slug"] for entry in data["types"]] == list(ROBOT_TYPES)
    for entry in data["types"]:
        assert list(entry) == ENTRY_KEYS, entry["slug"]
        assert isinstance(entry["auto_usb_ids"], list)
        assert entry["address_kwargs"] is None or (isinstance(entry["address_kwargs"], list)
                                                   and len(entry["address_kwargs"]) in (1, 2))
    by_slug = {entry["slug"]: entry for entry in data["types"]}
    assert {s for s, e in by_slug.items() if e["auto_usb_ids"]} >= {"hf_so101_follower", "hf_so101_leader"}
    assert by_slug["hf_so101_follower"]["auto_usb_ids"] == ["1a86:55d3"]
    assert by_slug["softbank_pepper"]["address_kwargs"] == ["ip", "port"]
    assert by_slug["unitree_go2"]["address_kwargs"] == ["host"]
    assert by_slug["franka_fr3"]["address_kwargs"] == ["host"] and by_slug["franka_fr3"]["add_by_hand"] == ["address"]


def test_export_is_to_dict_without_this_os() -> None:
    for entry in robot_types.export()["types"]:
        rt = ROBOT_TYPES[entry["slug"]]
        wire = {key: value for key, value in to_dict(rt).items() if key != "works_on_this_os"}
        assert {key: entry[key] for key in wire} == wire
        assert list(entry)[:len(wire)] == list(wire)
        assert (entry["tested_against"], entry["limits_source"]) == (rt.tested_against, rt.limits_source)


def test_the_text_is_tab_indented_json_with_one_item_a_line() -> None:
    text = robot_types.export_text()
    assert text.endswith("}\n") and json.loads(text) == robot_types.export()
    assert '\n\t"types": [\n\t\t{\n\t\t\t"slug": "hf_so101_follower",' in text
    assert '\t\t\t"add_by_hand": [\n\t\t\t\t"usb"\n\t\t\t],' in text
    assert '"usb_ids": [],' in text


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-I", str(SCRIPT), *args], capture_output=True, text=True,
                          encoding="utf-8", cwd=REPO_ROOT, timeout=60)


def test_the_script_writes_and_checks(tmp_path: Path) -> None:
    out = tmp_path / "robot-types.json"
    assert _run("--out", str(out)).returncode == 0
    assert out.read_bytes() == robot_types.export_text().encode("utf-8")
    printed = _run("--stdout")
    assert printed.returncode == 0 and printed.stdout == robot_types.export_text()
    assert _run("--check", str(out)).returncode == 0

    data = out.read_bytes()
    out.write_bytes(data.replace(b'"SO-101 follower"', b'"SO-101 fOllower"', 1))
    checked = _run("--check", str(out))
    assert checked.returncode == 1
    assert '-\t\t\t"name": "SO-101 fOllower",' in checked.stderr
    assert '+\t\t\t"name": "SO-101 follower",' in checked.stderr

    out.write_bytes(data + b"\n")
    assert _run("--check", str(out)).returncode == 1
    assert _run("--check", str(tmp_path / "missing.json")).returncode == 1


def test_the_script_reads_only_the_table() -> None:
    code = (
        "import runpy, sys\n"
        "sys.argv = ['export_robot_types.py', '--stdout']\n"
        "try:\n"
        "    runpy.run_path(SCRIPT, run_name='__main__')\n"
        "except SystemExit as done:\n"
        "    assert done.code == 0, done.code\n"
        "sys.stdout.flush()\n"
        "print('modules', sorted(m for m in sys.modules if m.startswith(('monorobot.hal', 'monorobot.detect'))))\n"
    ).replace("SCRIPT", repr(str(SCRIPT)))
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True,
                         cwd=REPO_ROOT, timeout=60)
    assert out.stdout.splitlines()[-1] == "modules []"


def test_the_export_says_which_machines_a_type_runs_on() -> None:
    by_slug = {entry["slug"]: entry for entry in robot_types.export()["types"]}
    assert by_slug["franka_fr3"]["machines"] == ["x86_64"]
    assert by_slug["hf_so101_follower"]["machines"] == []
    for slug, entry in by_slug.items():
        assert entry["machines"] == list(ROBOT_TYPES[slug].machines), slug
        assert list(entry).index("machines") == list(entry).index("preview") - 2


def test_the_export_says_machines_by_os_and_python_below_last() -> None:
    by_slug = {entry["slug"]: entry for entry in robot_types.export()["types"]}
    for slug in ("unitree_go2", "unitree_go2w"):
        assert by_slug[slug]["machines_by_os"] == {"linux": ["x86_64"]}
        assert by_slug[slug]["python_below"] == "3.14"
    assert by_slug["hf_so101_follower"]["machines_by_os"] == {}
    assert by_slug["hf_so101_follower"]["python_below"] is None
    for entry in by_slug.values():
        assert list(entry)[-2:] == ["machines_by_os", "python_below"]
    assert "machines_by_os" not in to_dict(ROBOT_TYPES["unitree_go2"])
    assert "python_below" not in to_dict(ROBOT_TYPES["unitree_go2"])


@pytest.mark.parametrize(("machine", "works"), [("aarch64", False), ("arm64", False), ("x86_64", True)])
def test_on_a_machine_it_leaves_out_only_works_on_this_os_changes(monkeypatch: pytest.MonkeyPatch, machine: str,
                                                                  works: bool) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: machine)
    row = to_dict(ROBOT_TYPES["franka_fr3"])
    assert (row["macos"], row["linux"], row["works_on_this_os"]) == ("no", "by_hand", works)


def test_runs_on_names_each_os_and_its_machines_before_preview() -> None:
    by_slug = {entry["slug"]: entry for entry in robot_types.export()["types"]}
    assert by_slug["franka_fr3"]["runs_on"] == ["Linux x86_64"]
    assert by_slug["franka_panda"]["runs_on"] == ["Linux x86_64"]
    assert by_slug["unitree_go2"]["runs_on"] == ["macOS", "Linux x86_64"]
    assert by_slug["hf_so101_follower"]["runs_on"] == ["macOS", "Linux"]
    # The YAM Pro driver needs a source build the app cannot do, so no OS column allows it.
    assert (ROBOT_TYPES["i2rt_yam_pro_follower"].macos, ROBOT_TYPES["i2rt_yam_pro_follower"].linux) == ("no", "no")
    assert by_slug["i2rt_yam_pro_follower"]["runs_on"] == []
    assert by_slug["i2rt_yam_pro_leader"]["runs_on"] == []
    for slug, entry in by_slug.items():
        rt = ROBOT_TYPES[slug]
        assert entry["runs_on"] == list(rt.runs_on()) == to_dict(rt)["runs_on"], slug
        assert list(entry).index("runs_on") == list(entry).index("preview") - 1
        assert ("macOS" in " ".join(entry["runs_on"])) == (rt.macos != "no"), slug
        assert ("Linux" in " ".join(entry["runs_on"])) == (rt.linux != "no"), slug


def test_device_kwargs_and_lower_come_right_after_preview() -> None:
    by_slug = {entry["slug"]: entry for entry in robot_types.export()["types"]}
    for slug, entry in by_slug.items():
        keys = list(entry)
        assert keys[keys.index("preview") + 1:keys.index("preview") + 4] == [
            "device_kwargs", "lower", "tested_against"], slug
        rt = ROBOT_TYPES[slug]
        assert entry["device_kwargs"] == list(rt.device_kwargs) and entry["lower"] == rt.lower, slug
        assert entry["lower"] is None or rt.stop_effect == "holds", slug


def test_device_kwargs_name_each_types_own_devices() -> None:
    by_slug = {entry["slug"]: entry for entry in robot_types.export()["types"]}
    assert by_slug["hf_so101_follower"]["device_kwargs"] == ["port"]
    assert by_slug["lynxmotion_al5d"]["device_kwargs"] == ["port"]
    assert by_slug["hf_so101_bimanual"]["device_kwargs"] == ["left_port", "right_port"]
    assert by_slug["softbank_pepper"]["device_kwargs"] == []
    assert by_slug["franka_fr3"]["device_kwargs"] == []
    assert by_slug["sim_so101_follower"]["device_kwargs"] == []
    assert by_slug["agilex_piper"]["device_kwargs"] == ["channel"]


def test_the_lower_of_todays_arms() -> None:
    by_slug = {entry["slug"]: entry for entry in robot_types.export()["types"]}
    for slug in ("hf_so101_follower", "hf_so100_follower", "sim_so101_follower"):
        assert by_slug[slug]["lower"] == "release", slug
    for slug in ("hf_so101_leader", "softbank_pepper", "lynxmotion_al5d"):
        assert by_slug[slug]["lower"] is None, slug


def test_runs_on_reads_machines_by_os_before_machines() -> None:
    import dataclasses

    rt = ROBOT_TYPES["hf_so101_follower"]
    assert dataclasses.replace(rt, machines=("x86_64",)).runs_on() == ("macOS x86_64", "Linux x86_64")
    assert dataclasses.replace(rt, machines_by_os=(("Linux", ("x86_64", "arm64")),)).runs_on() == (
        "macOS", "Linux x86_64", "Linux arm64")
    assert dataclasses.replace(rt, macos="no", python_below=(3, 14)).runs_on() == ("Linux",)
