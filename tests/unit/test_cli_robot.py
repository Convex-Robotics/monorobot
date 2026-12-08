"""``monorobot robot list / info / set``."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from monorobot.cli.init import init_project
from monorobot.cli.main import app as cli_app
from monorobot.cli.robot import _capability_items, _parse_kwargs

runner = CliRunner()

@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    p = init_project("myapp", parent=tmp_path)
    monkeypatch.chdir(p)
    return p

def test_list_shows_every_registered_slug() -> None:
    result = runner.invoke(cli_app, ["robot", "list"])
    assert result.exit_code == 0
    for slug in (
        "hf_so101_follower", "hf_so101_leader",
        "i2rt_yam_pro_follower", "i2rt_yam_pro_leader",
        "lynxmotion_al5d", "unitree_go2", "irobot_create2", "softbank_pepper",
    ):
        assert slug in result.output, f"{slug} missing from `robot list` output"

def test_info_unknown_slug_exits_nonzero() -> None:
    result = runner.invoke(cli_app, ["robot", "info", "never_registered"])
    assert result.exit_code != 0
    assert "unknown robot" in result.output.lower()

def test_info_prints_class_and_kwargs() -> None:
    result = runner.invoke(cli_app, ["robot", "info", "unitree_go2"])
    assert result.exit_code == 0
    # The module path, not the class name, so renaming the class doesn't break this.
    assert "monorobot.hal.adapters.unitree_go2" in result.output
    assert "Settings (pass with --kwarg" in result.output

def test_info_shows_only_settings_the_yam_leader_uses() -> None:
    """The leader starts in initial_torque_mode, so it takes no zero_gravity_mode that would do nothing."""
    import re

    from monorobot.cli.robot import _settings
    from monorobot.hal.adapters.i2rt_yam_pro.common import YAMCommon
    from monorobot.hal.adapters.i2rt_yam_pro.leader import YAMProLeaderAdapter

    result = runner.invoke(cli_app, ["robot", "info", "i2rt_yam_pro_leader"])
    assert result.exit_code == 0, result.output
    assert "zero_gravity_mode" not in result.output
    assert re.search(r"initial_torque_mode\s+'gravity_comp'", result.output)
    # The leader lists the shared settings itself, so their defaults must stay the follower's.
    leader = dict(_settings(YAMProLeaderAdapter))
    shared = {k: v for k, v in _settings(YAMCommon) if k not in ("channel", "gripper_type", "zero_gravity_mode")}
    assert {k: leader[k] for k in shared} == shared

def _preloaded_yaml() -> str:
    return (
        "rate_hz: 30\n"
        "robot:\n"
        "  type: hf_so101_follower  # <-- keep this comment!\n"
        "  isolate: true            # <-- and this one\n"
        "  kwargs:\n"
        "    port: /dev/tty.usbmodemOLD\n"
        "devices: []\n"
    )

def test_set_preserves_inline_comments_in_robot_block(project: Path) -> None:
    (project / "robot.yaml").write_text(_preloaded_yaml())
    result = runner.invoke(cli_app, [
        "robot", "set", "unitree_go2",
        "--kwarg", "interface=eth0", "--kwarg", "connect_retries=5",
    ])
    assert result.exit_code == 0, result.output

    body = (project / "robot.yaml").read_text()
    assert "type: unitree_go2" in body
    assert "<-- keep this comment!" in body
    assert "<-- and this one" in body
    # A different robot's settings would make the new driver fail, so they are dropped.
    assert "interface: eth0" in body
    assert "connect_retries: 5" in body
    assert "usbmodemOLD" not in body
    assert "Removed the previous robot's settings: port" in result.output

def test_set_writes_fresh_block_when_missing(project: Path) -> None:
    (project / "robot.yaml").write_text("rate_hz: 30\ndevices: []\n")
    assert runner.invoke(cli_app, [
        "robot", "set", "hf_so101_follower", "--kwarg", "port=/dev/tty.foo",
    ]).exit_code == 0
    body = (project / "robot.yaml").read_text()
    assert "type: hf_so101_follower" in body
    assert "isolate: true" in body
    assert "port: /dev/tty.foo" in body

def test_set_rejects_unknown_slug(project: Path) -> None:
    result = runner.invoke(cli_app, ["robot", "set", "never_registered"])
    assert result.exit_code != 0
    assert "unknown robot" in result.output.lower()

def test_set_rejects_empty_kwarg_value(project: Path) -> None:
    result = runner.invoke(cli_app, ["robot", "set", "unitree_go2", "--kwarg", "port="])
    assert result.exit_code != 0
    assert "empty value" in result.output.lower()

def test_set_rejects_python_keyword_kwarg(project: Path) -> None:
    result = runner.invoke(cli_app, ["robot", "set", "unitree_go2", "--kwarg", "class=Foo"])
    assert result.exit_code != 0
    assert "not a valid python identifier" in result.output

def test_parse_kwargs_coerces_types_via_yaml() -> None:
    out = _parse_kwargs([
        "port=/dev/tty.abc",
        "device_index=1",
        "use_default_calibration=true",
        "resolution=[640, 480]",
    ])
    assert out == {
        "port": "/dev/tty.abc",
        "device_index": 1,
        "use_default_calibration": True,
        "resolution": [640, 480],
    }

def test_capability_items_handles_dict_and_none() -> None:
    assert _capability_items({"a": 1, "b": 2}) == [("a", 1), ("b", 2)]
    assert _capability_items(None) == []
    assert _capability_items(42) == []
    assert _capability_items(frozenset({1, 2})) == []

def test_set_merges_kwargs_and_preserves_untouched(project: Path) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n"
        "  type: hf_so101_follower\n"
        "  isolate: true\n"
        "  kwargs:\n"
        "    port: /dev/tty.usbmodemOLD\n"
        "    use_default_calibration: true  # <-- keep me\n"
        "devices: []\n"
    )
    result = runner.invoke(cli_app, [
        "robot", "set", "hf_so101_follower", "--kwarg", "port=/dev/tty.NEW",
    ])
    assert result.exit_code == 0, result.output
    body = (project / "robot.yaml").read_text()
    assert "port: /dev/tty.NEW" in body
    assert "use_default_calibration: true" in body
    assert "usbmodemOLD" not in body
    assert "<-- keep me" in body

def test_set_preserves_unrelated_robot_fields(project: Path) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n"
        "  type: hf_so101_follower\n"
        "  isolate: true\n"
        "  kwargs: {}\n"
        "  calibration_path: /etc/cal\n"
        "  custom_field: 42\n"
        "devices: []\n"
    )
    assert runner.invoke(cli_app, [
        "robot", "set", "unitree_go2", "--kwarg", "interface=eth0",
    ]).exit_code == 0
    body = (project / "robot.yaml").read_text()
    assert "type: unitree_go2" in body
    assert "calibration_path: /etc/cal" in body
    assert "custom_field: 42" in body

def test_set_refuses_non_mapping_robot_block(project: Path) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot: not-a-mapping\n"
        "devices: []\n"
    )
    result = runner.invoke(cli_app, ["robot", "set", "unitree_go2"])
    assert result.exit_code != 0
    assert "must be `key: value` pairs" in result.output

def test_set_no_kwarg_leaves_kwargs_untouched(project: Path) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n"
        "  type: hf_so101_follower\n"
        "  isolate: true\n"
        "  kwargs:\n"
        "    port: /dev/tty.KEEP\n"
        "    use_default_calibration: true\n"
        "devices: []\n"
    )
    assert runner.invoke(cli_app, ["robot", "set", "hf_so101_follower"]).exit_code == 0
    body = (project / "robot.yaml").read_text()
    assert "/dev/tty.KEEP" in body
    assert "use_default_calibration: true" in body

def test_no_isolate_writes_false(project: Path) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n  type: hf_so101_follower\n  isolate: true\n  kwargs: {}\n"
        "devices: []\n"
    )
    assert runner.invoke(cli_app, [
        "robot", "set", "hf_so101_follower", "--no-isolate",
    ]).exit_code == 0
    assert "isolate: false" in (project / "robot.yaml").read_text()

def test_parse_kwargs_covers_null_float_and_negative() -> None:
    out = _parse_kwargs([
        "mass=-0.5",
        "timeout=1.5",
        "port=null",
        "count=0",
    ])
    assert out == {
        "mass": -0.5,
        "timeout": 1.5,
        "port": None,
        "count": 0,
    }

def test_info_reports_import_error_for_missing_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.hal import registry

    def _raise(_slug):
        raise ImportError("No module named 'lerobot'")

    monkeypatch.setattr(registry, "get_adapter_class", _raise)
    result = runner.invoke(cli_app, ["robot", "info", "hf_so101_follower"])
    assert result.exit_code == 2
    assert "could not load the driver" in result.output

def test_broken_yaml_gives_one_line_error(project: Path) -> None:
    # Unclosed flow mapping: unparseable, not just semantically odd.
    (project / "robot.yaml").write_text("rate_hz: 30\nrobot: {type: foo\ndevices: []\n")
    result = runner.invoke(cli_app, ["robot", "set", "unitree_go2"])
    assert result.exit_code != 0
    assert "could not read robot.yaml" in result.output
    assert "Traceback" not in result.output

def test_blank_lines_between_top_level_keys_survive_merge(project: Path) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "\n"
        "robot:\n"
        "  type: hf_so101_follower\n"
        "  isolate: true\n"
        "  kwargs:\n"
        "    port: /dev/tty.OLD\n"
        "\n"
        "devices: []\n"
    )
    assert runner.invoke(cli_app, [
        "robot", "set", "hf_so101_follower", "--kwarg", "port=/dev/tty.NEW",
    ]).exit_code == 0
    text = (project / "robot.yaml").read_text()
    assert "\n\nrobot:\n" in text
    assert "\n\ndevices:" in text

def test_new_robot_block_inserted_near_top(project: Path) -> None:
    (project / "robot.yaml").write_text("rate_hz: 30\ndevices: []\n")
    assert runner.invoke(cli_app, [
        "robot", "set", "hf_so101_follower", "--kwarg", "port=/tmp/x",
    ]).exit_code == 0
    text = (project / "robot.yaml").read_text()
    idx_robot = text.index("robot:")
    idx_devices = text.index("devices:")
    assert idx_robot < idx_devices, (
        f"new robot: block should come before devices:, got:\n{text}"
    )

def test_set_without_isolate_flag_leaves_existing_value(project: Path) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n"
        "  type: hf_so101_follower\n"
        "  isolate: false\n"
        "  kwargs: {}\n"
        "devices: []\n"
    )
    assert runner.invoke(cli_app, [
        "robot", "set", "hf_so101_follower", "--kwarg", "port=/dev/x",
    ]).exit_code == 0
    body = (project / "robot.yaml").read_text()
    assert "isolate: false" in body
    assert "isolate: true" not in body

def test_set_when_robot_key_is_null(project: Path) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n"
        "devices: []\n"
    )
    result = runner.invoke(cli_app, [
        "robot", "set", "hf_so101_follower", "--kwarg", "port=/tmp/x",
    ])
    assert result.exit_code == 0, result.output
    body = (project / "robot.yaml").read_text()
    assert body.count("\nrobot:") == 1
    assert "type: hf_so101_follower" in body

@pytest.mark.parametrize(
    "value, expected_snippet",
    [
        ("extras=[1, 2, 3]",   "extras: [1, 2, 3]"),
        ("meta={'a': 1}",      "meta: {a: 1}"),
        ("nested=[[1, 2], [3, 4]]", "nested: [[1, 2], [3, 4]]"),
    ],
)
def test_list_and_dict_kwargs_render_inline(project: Path, value: str, expected_snippet: str) -> None:
    """List and dict --kwarg values render flow-style, so they don't spill past nearby yaml comments."""
    (project / "robot.yaml").write_text(
        "rate_hz: 30\nrobot:\n  type: hf_so101_follower\n  isolate: true\n  kwargs: {}\ndevices: []\n"
    )
    result = runner.invoke(cli_app, ["robot", "set", "hf_so101_follower", "--kwarg", value])
    assert result.exit_code == 0, result.output
    text = (project / "robot.yaml").read_text()
    assert expected_snippet in text, text


def test_settings_follow_kwargs_into_parent_classes() -> None:
    from monorobot.cli.robot import _settings

    class Base:
        def __init__(self, *, port: str, safe: bool = False) -> None: ...

    class Child(Base):
        def __init__(self, port: str = "/dev/x", **kwargs) -> None:
            super().__init__(port=port, **kwargs)

    class Closed(Base):
        def __init__(self, port: str = "/dev/y") -> None:
            super().__init__(port=port)

    assert _settings(Child) == [("port", "/dev/x"), ("safe", False)]
    assert _settings(Closed) == [("port", "/dev/y")]


def _set(*args: str):
    result = runner.invoke(cli_app, ["robot", "set", *args])
    assert result.exit_code == 0, result.output
    return result


def test_switching_robots_without_kwargs_leaves_a_valid_file(project: Path) -> None:
    from monorobot.sdk.app_config import AppConfig

    result = _set("unitree_go2")
    assert "Removed the previous robot's settings: port, use_default_calibration" in result.output
    body = (project / "robot.yaml").read_text()
    assert "kwargs: {}" in body and "# settings for the robot driver" in body
    config = AppConfig.load(project / "robot.yaml")
    assert config.robot.type == "unitree_go2" and config.robot.kwargs == {}
    _set("unitree_go2", "--kwarg", "interface=eth0")
    assert AppConfig.load(project / "robot.yaml").robot.kwargs == {"interface": "eth0"}


def test_switching_robots_keeps_the_comment_above_the_next_key(project: Path) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n"
        "  type: hf_so101_follower\n"
        "  kwargs:\n"
        "    port: /dev/x\n"
        "    use_default_calibration: true  # template default\n"
        "\n"
        "# Cameras: the wrist cam is index 1\n"
        "devices: []\n"
    )
    _set("unitree_go2", "--kwarg", "interface=eth0")
    body = (project / "robot.yaml").read_text()
    assert "# Cameras: the wrist cam is index 1\ndevices: []" in body
    assert "template default" not in body and "port" not in body
    _set("lynxmotion_al5d")
    body = (project / "robot.yaml").read_text()
    assert "kwargs: {}" in body and "# Cameras: the wrist cam is index 1\ndevices: []" in body


def test_settings_without_a_previous_robot_type_are_kept(project: Path) -> None:
    (project / "robot.yaml").write_text(
        "rate_hz: 30\n"
        "robot:\n"
        "  kwargs:\n"
        "    port: /dev/tty.usbmodem123  # found with ls /dev/tty.*\n"
        "devices: []\n"
    )
    result = _set("hf_so101_follower")
    assert "Removed" not in result.output
    assert "port: /dev/tty.usbmodem123  # found with ls /dev/tty.*" in (project / "robot.yaml").read_text()


@pytest.mark.parametrize("kwargs_block", [
    "  kwargs:\n    1: one\n    port: /dev/x\n",
    "  kwargs:\n    <<: *so101\n    extra: 1\n",
])
def test_switching_robots_handles_unusual_settings(project: Path, kwargs_block: str) -> None:
    from monorobot.sdk.app_config import AppConfig

    (project / "robot.yaml").write_text(
        "x-so101: &so101 {port: /dev/x, use_default_calibration: true}\n"
        "rate_hz: 30\n"
        "robot:\n"
        "  type: hf_so101_follower\n"
        + kwargs_block +
        "devices: []\n"
    )
    _set("unitree_go2", "--kwarg", "interface=eth0")
    assert AppConfig.load(project / "robot.yaml").robot.kwargs == {"interface": "eth0"}


def test_the_park_printer_says_a_lowered_arm_is_held_by_its_controller(capsys: pytest.CaptureFixture[str]) -> None:
    from monorobot.cli.robot import _park_printer

    emit = _park_printer("toy_lower_hold", "toy-1")
    emit({"event": "lowered"})
    out = capsys.readouterr()
    assert "Lowered. Its controller holds it while it has power." in out.out
    assert out.err == ""


def test_the_park_printer_tells_what_to_do_when_servos_may_still_hold(capsys: pytest.CaptureFixture[str]) -> None:
    from monorobot.cli.robot import _park_printer

    emit = _park_printer("toy_lower_release", "toy-1")
    emit({"event": "error", "code": "partly_released", "message": "some of its motors stayed on"})
    err = capsys.readouterr().err
    assert "some of its motors stayed on" in err
    assert "Some of its servos may still hold. Support the arm, then switch its power off." in err
    emit({"event": "error", "code": "holding", "message": "it rests outside its limits"})
    assert "Some of its servos" not in capsys.readouterr().err


def test_park_help_names_both_paths() -> None:
    result = CliRunner().invoke(cli_app, ["robot", "park", "--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0
    text = " ".join(result.output.split())
    assert "any arm whose type has a Lower" in text
    assert "its own driver" in text
    assert "hf_so101_follower or sim_so101_follower" not in text
