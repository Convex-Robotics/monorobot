"""Unit tests for the robot.yaml schema loader (AppConfig)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from monorobot.sdk.app_config import AppConfig, PeerRobotConfig


def test_minimal_config_only_robot():
    d = {"robot": {"type": "unitree_go2"}}
    c = AppConfig.from_dict(d)
    assert c.robot.type == "unitree_go2"
    assert c.robot.isolate is True
    assert c.robot.kwargs == {}
    assert c.devices == []
    assert c.rate_hz is None

def test_full_config_with_devices_and_rate():
    d = {
        "rate_hz": 30,
        "robot": {
            "type": "hf_so101_follower",
            "isolate": True,
            "kwargs": {"port": "/dev/tty.usbmodem123"},
        },
        "devices": [
            {
                "name": "wrist_cam",
                "type": "monorobot.devices.camera.usb.USBCamera",
                "kwargs": {"device_index": 1, "resolution": [640, 480]},
            },
        ],
    }
    c = AppConfig.from_dict(d)
    assert c.robot.type == "hf_so101_follower"
    assert c.robot.kwargs["port"] == "/dev/tty.usbmodem123"
    assert c.rate_hz == 30.0
    assert len(c.devices) == 1
    dev = c.devices[0]
    assert dev.name == "wrist_cam"
    assert dev.kwargs["device_index"] == 1
    assert dev.required is True

def test_a_device_can_be_optional():
    c = AppConfig.from_dict({"robot": {"type": "hf_so101_follower"}, "devices": [
        {"name": "wrist", "type": "monorobot.devices.camera.usb.USBCamera", "required": False},
    ]})
    assert c.devices[0].required is False

def test_a_device_required_that_is_not_a_bool_raises():
    with pytest.raises(ValueError, match=r"devices\[0\].required must be true or false"):
        AppConfig.from_dict({"robot": {"type": "hf_so101_follower"}, "devices": [
            {"name": "wrist", "type": "monorobot.devices.camera.usb.USBCamera", "required": "no"},
        ]})

@pytest.mark.parametrize("device_type", [
    "camera", "microphone", "speaker",                       # short names
    "usb_camera", "usb_microphone", "usb_speaker",           # registry slugs
    "monorobot.devices.camera.usb.USBCamera",                # class paths, ours or the app's own
    "modules.my_camera.MyCamera",
])
def test_device_types_the_loader_resolves(device_type: str):
    c = AppConfig.from_dict({"robot": {"type": "hf_so101_follower"}, "devices": [
        {"name": "wrist", "type": device_type, "required": False},
    ]})
    assert c.devices[0].type == device_type

@pytest.mark.parametrize(("device_type", "message"), [
    ("audio", "is not a device type"),       # the extra both audio kinds need, not a device
    ("webcam", "is not a device type"),
    (".camera.", "is not a device type"),
    ("", "must be a device type"),
    (3, "must be a device type"),
    (None, "must be a device type"),
])
def test_device_types_it_cannot_resolve_raise(device_type, message: str):
    with pytest.raises(ValueError, match=rf"devices\[0\]\.type.*{message}"):
        AppConfig.from_dict({"robot": {"type": "hf_so101_follower"}, "devices": [
            {"name": "wrist", "type": device_type},
        ]})

def test_missing_robot_section_raises():
    with pytest.raises(ValueError, match="missing required section 'robot:'"):
        AppConfig.from_dict({})

def test_robot_missing_type_raises():
    with pytest.raises(ValueError, match="'type' field"):
        AppConfig.from_dict({"robot": {}})

def test_device_missing_name_raises():
    with pytest.raises(ValueError, match="devices\\[0\\].*'name'"):
        AppConfig.from_dict({
            "robot": {"type": "unitree_go2"},
            "devices": [{"type": "some.Camera"}],
        })

def test_device_missing_type_raises():
    with pytest.raises(ValueError, match="devices\\[0\\].*'type'"):
        AppConfig.from_dict({
            "robot": {"type": "unitree_go2"},
            "devices": [{"name": "cam"}],
        })

def test_devices_must_be_list():
    with pytest.raises(ValueError, match="devices' must be a list"):
        AppConfig.from_dict({
            "robot": {"type": "unitree_go2"},
            "devices": {"wrist_cam": "..."},
        })

def test_top_level_must_be_mapping():
    with pytest.raises(ValueError, match="mapping"):
        AppConfig.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]

def test_load_from_disk(tmp_path: Path):
    yaml_path = tmp_path / "robot.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "rate_hz": 60,
        "robot": {"type": "unitree_go2", "isolate": False},
    }))
    c = AppConfig.load(yaml_path)
    assert c.rate_hz == 60.0
    assert c.robot.isolate is False

def test_load_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        AppConfig.load(tmp_path / "nonexistent.yaml")

def test_load_handles_empty_yaml(tmp_path: Path):
    p = tmp_path / "robot.yaml"
    p.write_text("")
    with pytest.raises(ValueError, match="missing required section"):
        AppConfig.load(p)


def _teleop(also_uses) -> dict:
    return {"robot": {"type": "hf_so101_follower"}, "also_uses": also_uses}

def test_also_uses_parses_a_full_entry():
    c = AppConfig.from_dict(_teleop([{
        "name": "leader", "type": "hf_so101_leader", "required": False, "isolate": False,
        "kwargs": {"use_default_calibration": True},
    }]))
    assert c.also_uses == [PeerRobotConfig(
        name="leader", type="hf_so101_leader", required=False, isolate=False,
        kwargs={"use_default_calibration": True},
    )]

def test_also_uses_defaults():
    c = AppConfig.from_dict(_teleop([{"name": "leader", "type": "hf_so101_leader"}]))
    peer = c.also_uses[0]
    assert (peer.required, peer.isolate, peer.kwargs) == (True, True, {})
    assert AppConfig.from_dict({"robot": {"type": "unitree_go2"}}).also_uses == []
    assert AppConfig.from_dict(_teleop(None)).also_uses == []

@pytest.mark.parametrize(
    ("also_uses", "message"),
    [
        ({"leader": "hf_so101_leader"}, "'also_uses' must be a list"),
        (["leader"], r"also_uses\[0\] must be a mapping"),
        ([{"type": "hf_so101_leader"}], r"also_uses\[0\] missing required field 'name'"),
        ([{"name": "leader"}], r"also_uses\[0\] missing required field 'type'"),
        ([{"name": "Leader", "type": "hf_so101_leader"}], r"also_uses\[0\].name must match"),
        ([{"name": "leader", "type": "HF-leader"}], "must be a robot type"),
        ([{"name": "leader", "type": "hf_so101_leader", "required": "no"}], "required must be true or false"),
        ([{"name": "leader", "type": "hf_so101_leader", "isolate": 0}], "isolate must be true or false"),
        ([{"name": "leader", "type": "hf_so101_leader", "kwargs": [1]}], "kwargs must be a mapping"),
        ([{"name": "leader", "type": "hf_so101_follower"}], "main robot's type"),
        ([{"name": "a", "type": "hf_so101_leader"}, {"name": "b", "type": "lynxmotion_al5d"}],
         "At most 1 is allowed"),
    ],
)
def test_bad_also_uses_raise_value_error(also_uses, message: str):
    with pytest.raises(ValueError, match=message):
        AppConfig.from_dict(_teleop(also_uses))

def test_also_uses_loads_from_disk(tmp_path: Path):
    p = tmp_path / "robot.yaml"
    p.write_text(
        "robot:\n  type: hf_so101_follower\n"
        "also_uses:\n  - name: leader\n    type: hf_so101_leader\n    kwargs: {use_default_calibration: true}\n"
    )
    peer = AppConfig.load(p).also_uses[0]
    assert (peer.name, peer.type, peer.kwargs) == ("leader", "hf_so101_leader", {"use_default_calibration": True})
