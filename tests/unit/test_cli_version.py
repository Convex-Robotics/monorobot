"""``monorobot --version``: one line, with the bundled engine's id when the desktop app set one."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from monorobot import __version__
from monorobot.cli.main import app, version_line
from monorobot.serve import api

runner = CliRunner()
ENGINE_ID = "0.2.0-3f2a9c1b7e44"


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_without_an_engine_id_it_prints_the_version_alone(monkeypatch: pytest.MonkeyPatch, flag: str) -> None:
    monkeypatch.delenv("MONOROBOT_ENGINE_ID", raising=False)
    result = runner.invoke(app, [flag])
    assert result.exit_code == 0
    assert result.output == f"monorobot {__version__}\n"


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_with_an_engine_id_it_names_the_engine(monkeypatch: pytest.MonkeyPatch, flag: str) -> None:
    monkeypatch.setenv("MONOROBOT_ENGINE_ID", ENGINE_ID)
    result = runner.invoke(app, [flag])
    assert result.exit_code == 0
    assert result.output == f"monorobot {__version__} (engine {ENGINE_ID})\n"


def test_an_empty_engine_id_counts_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MONOROBOT_ENGINE_ID", "")
    assert version_line() == f"monorobot {__version__}"


@pytest.mark.parametrize("value", ["x" * 65, "0.2.0-abc\n(engine forged)", "0.2.0\x1b[31m"])
def test_an_engine_id_health_would_not_report_is_left_out(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("MONOROBOT_ENGINE_ID", value)
    assert api.engine_id() is None
    assert version_line() == f"monorobot {__version__}"


@pytest.mark.parametrize("value", [None, ENGINE_ID, "x" * 64])
def test_the_line_matches_what_health_reports(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("MONOROBOT_ENGINE_ID", raising=False)
    else:
        monkeypatch.setenv("MONOROBOT_ENGINE_ID", value)
    monkeypatch.setattr(api, "uv_info", lambda: None)    # health asks uv for its version; not needed here
    health = api.health(boot="b")
    expected = f"monorobot {health['version']}"
    if health["engine_id"] is not None:
        expected += f" (engine {health['engine_id']})"
    assert version_line() == expected
