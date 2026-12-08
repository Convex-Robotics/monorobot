"""``python -m monorobot`` runs the same command line as ``monorobot`` (the bundled engine starts this way)."""

from __future__ import annotations

import os
import subprocess
import sys

from monorobot import __version__


def _run(*args: str, engine_id: str | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, NO_COLOR="1", COLUMNS="100")
    env.pop("MONOROBOT_ENGINE_ID", None)
    if engine_id is not None:
        env["MONOROBOT_ENGINE_ID"] = engine_id
    return subprocess.run(
        [sys.executable, "-m", "monorobot", *args], capture_output=True, text=True, env=env, timeout=120,
        stdin=subprocess.DEVNULL,
    )


def test_python_dash_m_monorobot_shows_the_cli_help() -> None:
    result = _run("--help")
    assert result.returncode == 0, result.stderr
    assert "Usage: monorobot" in result.stdout
    assert "serve" in result.stdout


def test_python_dash_m_monorobot_shows_the_version() -> None:
    result = _run("--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"monorobot {__version__}"


def test_python_dash_m_monorobot_names_the_bundled_engine() -> None:
    result = _run("--version", engine_id="0.2.0-3f2a9c1b7e44")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"monorobot {__version__} (engine 0.2.0-3f2a9c1b7e44)\n"


def test_importing_the_main_module_runs_nothing() -> None:
    import monorobot.__main__ as main_module

    assert callable(main_module.app)
