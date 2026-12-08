"""Unit tests for ``monorobot device add / list / remove``."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from monorobot.cli.init import init_project
from monorobot.cli.main import app as cli_app

runner = CliRunner()

@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    p = init_project("myapp", parent=tmp_path)
    monkeypatch.chdir(p)
    # Replace the template's commented yaml with a minimal one so assertions are deterministic.
    yaml_path = p / "robot.yaml"
    yaml_path.write_text(
        "rate_hz: 30\n"
        "robot:\n"
        "  type: hf_so101_follower\n"
        "  isolate: true\n"
        "  kwargs: {}\n"
        "devices: []\n"
    )
    return p

def _read(p: Path) -> str:
    return (p / "robot.yaml").read_text()

def test_add_camera_writes_flow_style_resolution(project: Path) -> None:
    result = runner.invoke(cli_app, [
        "device", "add", "camera", "wrist_cam",
        "--device-index", "1", "--resolution", "640x480", "--fps", "30",
    ])
    assert result.exit_code == 0, result.output
    body = _read(project)
    assert "name: wrist_cam" in body
    assert "type: monorobot.devices.camera.usb.USBCamera" in body
    assert "resolution: [640, 480]" in body
    assert "fps: 30" in body

def test_add_mic_and_speaker_roundtrip(project: Path) -> None:
    assert runner.invoke(cli_app, [
        "device", "add", "microphone", "room_mic", "--sample-rate", "16000",
    ]).exit_code == 0
    assert runner.invoke(cli_app, [
        "device", "add", "speaker", "spk",
    ]).exit_code == 0
    body = _read(project)
    assert "sample_rate: 16000" in body
    assert "monorobot.devices.microphone.usb.USBMicrophone" in body
    assert "monorobot.devices.speaker.usb.USBSpeaker" in body

def test_add_rejects_duplicate_name(project: Path) -> None:
    runner.invoke(cli_app, ["device", "add", "camera", "wrist_cam"])
    result = runner.invoke(cli_app, ["device", "add", "camera", "wrist_cam"])
    assert result.exit_code != 0
    assert "already has a device named" in result.output

def test_add_rejects_invalid_name(project: Path) -> None:
    result = runner.invoke(cli_app, ["device", "add", "camera", "Wrist Cam"])
    assert result.exit_code != 0
    assert "snake_case" in result.output or "Invalid value" in result.output

def test_add_refuses_when_devices_is_a_mapping(project: Path) -> None:
    """Writing a list over a `devices: {...}` mapping would lose the user's data without a word."""
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n  type: hf_so101_follower\n  isolate: true\n  kwargs: {}\n"
        "devices:\n  legacy:\n    type: some.Cam\n"
    )
    result = runner.invoke(cli_app, ["device", "add", "camera", "new_cam"])
    assert result.exit_code != 0
    assert "must be a list" in result.output
    assert "legacy:" in _read(project)

def test_list_shows_added_devices(project: Path) -> None:
    runner.invoke(cli_app, ["device", "add", "camera", "wrist_cam"])
    runner.invoke(cli_app, ["device", "add", "microphone", "room_mic"])
    result = runner.invoke(cli_app, ["device", "list"])
    assert result.exit_code == 0
    assert "wrist_cam" in result.output
    assert "room_mic" in result.output
    assert "camera" in result.output
    assert "microphone" in result.output

def test_list_empty_message(project: Path) -> None:
    result = runner.invoke(cli_app, ["device", "list"])
    assert result.exit_code == 0
    assert "No devices yet" in result.output

def test_remove_by_name(project: Path) -> None:
    runner.invoke(cli_app, ["device", "add", "camera", "wrist_cam"])
    runner.invoke(cli_app, ["device", "add", "microphone", "room_mic"])
    assert runner.invoke(cli_app, ["device", "remove", "wrist_cam"]).exit_code == 0
    body = _read(project)
    assert "wrist_cam" not in body
    assert "room_mic" in body

def test_remove_unknown_fails(project: Path) -> None:
    result = runner.invoke(cli_app, ["device", "remove", "not_here"])
    assert result.exit_code != 0
    assert "no device named" in result.output

def test_list_refuses_devices_mapping(project: Path) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n  type: hf_so101_follower\n  isolate: true\n  kwargs: {}\n"
        "devices:\n  legacy:\n    type: some.Cam\n"
    )
    result = runner.invoke(cli_app, ["device", "list"])
    assert result.exit_code != 0
    assert "must be a list" in result.output

def test_devices_missing_key_treated_as_empty(project: Path) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n  type: hf_so101_follower\n  isolate: true\n  kwargs: {}\n"
    )
    assert runner.invoke(cli_app, ["device", "list"]).exit_code == 0
    result = runner.invoke(cli_app, ["device", "add", "camera", "cam"])
    assert result.exit_code == 0, result.output
    assert "name: cam" in _read(project)

def test_devices_null_treated_as_empty(project: Path) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n  type: hf_so101_follower\n  isolate: true\n  kwargs: {}\n"
        "devices:\n"
    )
    result = runner.invoke(cli_app, ["device", "add", "camera", "cam"])
    assert result.exit_code == 0, result.output

def test_add_then_remove_last_device_leaves_valid_yaml(project: Path) -> None:
    from monorobot.sdk.app_config import AppConfig

    assert runner.invoke(cli_app, ["device", "add", "camera", "cam"]).exit_code == 0
    assert runner.invoke(cli_app, ["device", "remove", "cam"]).exit_code == 0
    assert AppConfig.load(project / "robot.yaml").devices == []
    result = runner.invoke(cli_app, ["device", "add", "camera", "cam2"])
    assert result.exit_code == 0, result.output
    assert "name: cam2" in _read(project)

def test_broken_yaml_gives_one_line_error(project: Path) -> None:
    # Unclosed flow mapping: unparseable, not just semantically odd.
    (project / "robot.yaml").write_text("rate_hz: 30\nrobot: {type: foo\ndevices: []\n")
    result = runner.invoke(cli_app, ["device", "list"])
    assert result.exit_code != 0
    assert "could not read robot.yaml" in result.output
    assert "Traceback" not in result.output

def test_find_project_root_walks_up_from_subdirectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("myapp", parent=tmp_path)
    monkeypatch.setattr("pathlib.Path.home", staticmethod(lambda: tmp_path))
    sub = project / "modules" / "nested"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    result = runner.invoke(cli_app, ["device", "list"])
    assert result.exit_code == 0, result.output

def test_duplicate_name_detected_across_mapping_shapes(
    project: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ruamel always returns CommentedMap, so a patched loader splices a plain dict in."""
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n  type: hf_so101_follower\n  isolate: true\n  kwargs: {}\n"
        "devices:\n  - {name: cam, type: monorobot.devices.camera.usb.USBCamera, kwargs: {}}\n"
    )
    from monorobot.cli import _project as project_mod

    real_load = project_mod.safe_load_yaml

    def _load_with_plain_dict(y, path):
        data = real_load(y, path)
        entry = data["devices"][0]
        data["devices"][0] = {"name": entry["name"], "type": entry["type"], "kwargs": {}}
        return data

    monkeypatch.setattr("monorobot.cli.device.safe_load_yaml", _load_with_plain_dict)
    result = runner.invoke(cli_app, ["device", "add", "camera", "cam"])
    assert result.exit_code != 0
    assert "already has a device named" in result.output

@pytest.mark.parametrize("bad_fps", ["-1", "0"])
def test_camera_rejects_non_positive_fps(project: Path, bad_fps: str) -> None:
    result = runner.invoke(cli_app, [
        "device", "add", "camera", "cam", "--fps", bad_fps,
    ])
    assert result.exit_code != 0
    assert "fps must be positive" in result.output

def test_microphone_rejects_bad_sample_rate(project: Path) -> None:
    result = runner.invoke(cli_app, [
        "device", "add", "microphone", "mic", "--sample-rate", "0",
    ])
    assert result.exit_code != 0
    assert "sample_rate must be positive" in result.output

@pytest.mark.parametrize("channels", ["0", "3", "-1"])
def test_microphone_rejects_bad_channels(project: Path, channels: str) -> None:
    result = runner.invoke(cli_app, [
        "device", "add", "microphone", "mic", "--channels", channels,
    ])
    assert result.exit_code != 0
    assert "mono" in result.output or "stereo" in result.output

def test_speaker_rejects_bad_sample_rate(project: Path) -> None:
    result = runner.invoke(cli_app, [
        "device", "add", "speaker", "spk", "--sample-rate", "0",
    ])
    assert result.exit_code != 0


@pytest.mark.parametrize("kind", ["microphone", "speaker"])
def test_audio_devices_use_the_system_default_unless_an_index_is_given(project: Path, kind: str) -> None:
    from monorobot.sdk.app_config import AppConfig

    assert runner.invoke(cli_app, ["device", "add", kind, "a"]).exit_code == 0
    assert runner.invoke(cli_app, ["device", "add", kind, "b", "--device-index", "3"]).exit_code == 0
    devices = {d.name: d.kwargs for d in AppConfig.load(project / "robot.yaml").devices}
    assert "device_index" not in devices["a"]
    assert devices["b"]["device_index"] == 3
