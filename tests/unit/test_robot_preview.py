"""The preview flag: a robot type nobody has run on a real robot yet says so on the wire, in the CLI and in the log."""

from __future__ import annotations

import dataclasses
import logging

import pytest
from typer.testing import CliRunner

from monorobot.cli.main import app as cli_app
from monorobot.detect import types
from monorobot.hal import registry
from monorobot.hal.base import RobotBase

pytestmark = pytest.mark.unit

runner = CliRunner()
SLUG = "test_preview_arm"
WORDS = "Preview: not yet run on a real robot"
TESTED = "a stand-in for the arm's messages"
LIMITS = "arm.urdf, commit 0123abc, read 2026-11-11"


class _PreviewArm(RobotBase):
    def __init__(self) -> None:
        super().__init__()
        self._connected = False

    def _do_connect(self) -> bool:
        self._connected = True
        return True

    def _do_disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def emergency_stop(self) -> None:
        pass

    def get_joint_positions(self) -> list[float]:
        return []

    def get_telemetry(self) -> object:
        return None


def _row(slug: str = SLUG, **changes: object) -> types.RobotType:
    base = dataclasses.replace(
        types.ROBOT_TYPES["lynxmotion_al5d"], slug=slug, name="Preview arm", model="P1", family=slug,
        preview=True, tested_against=TESTED, limits_source=LIMITS,
    )
    return dataclasses.replace(base, **changes)


@pytest.fixture
def table(monkeypatch: pytest.MonkeyPatch, switch_env) -> dict[str, types.RobotType]:
    switch_env(MONOROBOT_SIM_ONLY=None)
    monkeypatch.setattr(registry, "_ADAPTER_MAP", dict(registry._ADAPTER_MAP))
    monkeypatch.setattr(registry, "PORT_REGISTRY", dict(registry.PORT_REGISTRY))
    monkeypatch.setattr(registry, "_RESOLVED_CLASSES", dict(registry._RESOLVED_CLASSES))
    rows = dict(types.ROBOT_TYPES)
    rows[SLUG] = _row()
    monkeypatch.setattr(types, "ROBOT_TYPES", rows)
    registry.register_adapter(SLUG, _PreviewArm, cmd_port=6901, tel_port=6902)
    return rows


def test_to_dict_says_preview_then_device_kwargs_then_lower_last() -> None:
    d = types.to_dict(_row())
    assert d["preview"] is True and list(d)[-3:] == ["preview", "device_kwargs", "lower"]
    assert "tested_against" not in d and "limits_source" not in d
    assert types.to_dict(types.ROBOT_TYPES["hf_so101_follower"])["preview"] is False


def test_robot_list_prints_the_words_beside_a_preview_only(table) -> None:
    result = runner.invoke(cli_app, ["robot", "list"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert f"  {SLUG}  ({WORDS})" in lines
    assert "  hf_so101_follower" in lines
    previews = {slug for slug, rt in table.items() if rt.preview}
    assert {line.split()[0] for line in lines if WORDS in line} == previews


def test_robot_info_prints_status_tested_against_and_limits(table) -> None:
    result = runner.invoke(cli_app, ["robot", "info", SLUG])
    assert result.exit_code == 0, result.output
    out = result.output
    assert WORDS in out and TESTED in out and LIMITS in out
    assert out.index("class") < out.index("status") < out.index("tested against") < out.index("limits from")


def test_robot_info_of_a_type_of_today_has_no_status(switch_env) -> None:
    switch_env(MONOROBOT_SIM_ONLY=None)
    result = runner.invoke(cli_app, ["robot", "info", "lynxmotion_al5d"])
    assert result.exit_code == 0, result.output
    assert "status" not in result.output and WORDS not in result.output


def test_load_adapter_warns_once_for_a_preview(table, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="monorobot.hal.registry"):
        registry.load_adapter(SLUG)
    warned = [r for r in caplog.records if r.name == "monorobot.hal.registry" and WORDS in r.getMessage()]
    assert [r.getMessage() for r in warned] == [f"Preview arm: {WORDS}"]
    assert warned[0].levelno == logging.WARNING


def test_load_adapter_says_nothing_for_a_row_that_is_not_a_preview(
    table, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    table[SLUG] = _row(preview=False, tested_against=None, limits_source=None)
    with caplog.at_level(logging.DEBUG, logger="monorobot.hal.registry"):
        registry.load_adapter(SLUG)
    assert not [r for r in caplog.records if "Preview" in r.getMessage()]
