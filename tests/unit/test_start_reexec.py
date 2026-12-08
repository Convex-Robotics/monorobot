"""``monorobot start <app>`` runs an installed app in the app's own environment when it is ready."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from monorobot import __version__
from monorobot.cli import main as cli_main
from monorobot.cli.init import init_project
from monorobot.cli.main import app
from monorobot.packaging import envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.envs import Pointer, env_key, stamp_for, write_pointer
from monorobot.packaging.install import install_mrbot, installed_app
from monorobot.paths import envs_root
from tests.sandbox import sandboxed_env

runner = CliRunner()


class _Execd(Exception):
    """Raised by the patched ``os.execv``: the process would have become the env's Python here."""


class _RanHere(Exception):
    """Raised by the patched app loading: ``start`` went on to run the app with this Python."""


@pytest.fixture(autouse=True)
def _engine_env(monkeypatch: pytest.MonkeyPatch):
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV,
                cli_main.IN_APP_ENV):
        monkeypatch.delenv(var, raising=False)
    envs.reset_marks()
    yield
    envs.reset_marks()
    os.environ.pop(cli_main.IN_APP_ENV, None)      # set by a re-run that the patched exec stopped


@pytest.fixture
def execs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str], str | None]]:
    """Every ``os.execv`` call (path, argv, ``MONOROBOT_IN_APP_ENV`` then); the app never runs here."""
    calls: list[tuple[str, list[str], str | None]] = []

    def execv(path: str, argv: list[str]) -> None:
        calls.append((path, list(argv), os.environ.get(cli_main.IN_APP_ENV)))
        raise _Execd

    def load(_path: Path) -> None:
        raise _RanHere

    monkeypatch.setattr(os, "execv", execv)
    monkeypatch.setattr("monorobot.sdk.app_config.AppConfig.load", load)
    return calls


@pytest.fixture
def pick(tmp_path: Path) -> str:
    project = init_project("pick", parent=tmp_path / "src")
    robot_yaml = project / "robot.yaml"
    config = yaml.safe_load(robot_yaml.read_text())
    config["robot"] = {"type": "sim_so101_follower", "isolate": True, "kwargs": {}}
    robot_yaml.write_text(yaml.safe_dump(config))
    install_mrbot(build_mrbot(project, author_handle="acme"))
    return "pick"


def _ready_env(name: str, **changes) -> Path:
    app_info = installed_app(name)
    assert app_info is not None and app_info.manifest is not None
    stamp = stamp_for(name, app_info.path, app_info.manifest, app_info.origin, envs.env_python())
    stamp.update(changes)
    key = env_key(stamp)
    folder = envs_root() / name / key
    (folder / "bin").mkdir(parents=True)
    (folder / "bin" / "python").symlink_to(sys.executable)
    (folder / envs.STAMP_FILE).write_text(json.dumps({**stamp, "built_at": 1791800000000}))
    write_pointer(name, Pointer(active=key))
    return folder


def test_a_ready_env_runs_start_again_with_its_python(pick: str, execs: list, tmp_path: Path) -> None:
    env = _ready_env(pick)
    binding = tmp_path / "binding.yaml"
    binding.write_text("robots: {}\n")

    result = runner.invoke(app, ["start", pick, "--binding", str(binding)])
    assert isinstance(result.exception, _Execd), result.output
    python = str(env / "bin" / "python")
    assert execs == [(python, [python, "-P", "-m", "monorobot", "start", pick, "--binding", str(binding.resolve())],
                      "1")]
    assert "Using the app's own environment" in result.output


def test_the_rerun_runs_the_envs_engine_wherever_start_was_typed(
    pick: str, execs: list, tmp_path: Path, child_home: Path,
) -> None:
    """``-P``: a ``monorobot/`` folder where start was typed (an engine checkout) never runs in the env's place."""
    _ready_env(pick)
    result = runner.invoke(app, ["start", pick])
    assert isinstance(result.exception, _Execd), result.output
    argv = execs[0][1]
    options = argv[1:argv.index("monorobot") + 1]
    assert options == ["-P", "-m", "monorobot"]
    typed_here = tmp_path / "typed-here"
    (typed_here / "monorobot").mkdir(parents=True)
    (typed_here / "monorobot" / "__init__.py").write_text("raise SystemExit('the monorobot folder of the cwd ran')\n")

    def version(*interpreter_options: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, *interpreter_options, "--version"], cwd=typed_here, env=sandboxed_env(child_home),
            capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, check=False,
        )

    rerun = version(*options)
    assert rerun.returncode == 0, rerun.stderr
    assert rerun.stdout.strip() == f"monorobot {__version__}"
    shadowed = version("-m", "monorobot")           # without -P the folder's own package runs instead
    assert shadowed.returncode != 0
    assert "the monorobot folder of the cwd ran" in shadowed.stderr


def test_here_keeps_this_python(pick: str, execs: list) -> None:
    _ready_env(pick)
    result = runner.invoke(app, ["start", pick, "--here"])
    assert isinstance(result.exception, _RanHere), result.output
    assert execs == []
    assert "environment" not in result.output


@pytest.mark.parametrize(("state", "line"), [("missing", "isn't set up"), ("stale", "is out of date")])
def test_no_ready_env_runs_here_and_says_how_to_set_it_up(pick: str, execs: list, state: str, line: str) -> None:
    if state == "stale":
        _ready_env(pick, engine_version="0.0.1")
    result = runner.invoke(app, ["start", pick])
    assert isinstance(result.exception, _RanHere), result.output
    assert execs == []
    hint = f"Its Python environment {line}. Run `monorobot env {pick}` or open it in Robot App Store."
    assert hint in result.output


def test_serves_own_run_in_the_env_never_runs_again(pick: str, execs: list, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _ready_env(pick)
    monkeypatch.setattr(sys, "prefix", str(env))           # serve starts runs as <env>/bin/python -m monorobot
    result = runner.invoke(app, ["start", pick])
    assert isinstance(result.exception, _RanHere), result.output
    assert execs == []
    assert "environment" not in result.output


def test_the_rerun_itself_never_runs_again(pick: str, execs: list, monkeypatch: pytest.MonkeyPatch) -> None:
    _ready_env(pick)
    monkeypatch.setenv(cli_main.IN_APP_ENV, "1")
    result = runner.invoke(app, ["start", pick])
    assert isinstance(result.exception, _RanHere), result.output
    assert execs == []


def test_an_app_folder_runs_here(execs: list, tmp_path: Path) -> None:
    project = init_project("folder_app", parent=tmp_path / "src")
    result = runner.invoke(app, ["start", str(project)])
    assert isinstance(result.exception, _RanHere), result.output
    assert execs == []
    assert "environment" not in result.output


def test_an_env_that_cant_be_run_falls_back_to_this_python(
    pick: str, monkeypatch: pytest.MonkeyPatch, execs: list,
) -> None:
    _ready_env(pick)

    def execv(_path: str, _argv: list[str]) -> None:
        raise OSError("exec format error")

    monkeypatch.setattr(os, "execv", execv)
    result = runner.invoke(app, ["start", pick])
    assert isinstance(result.exception, _RanHere), result.output
    assert "could not use the app's own environment (exec format error)" in result.output
    assert cli_main.IN_APP_ENV not in os.environ


@pytest.fixture
def watched(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    monkeypatch.setattr("monorobot.sdk.app.watch_stdin", lambda fd=0: calls.append(fd))
    return calls


def test_the_rerun_keeps_watching_stdin(pick: str, execs: list, watched: list, tmp_path: Path) -> None:
    env = _ready_env(pick)
    binding = tmp_path / "run.binding.yaml"
    binding.write_text("run: {isolate: true}\nrobots: {}\ndevices: {}\n")

    result = runner.invoke(app, ["start", pick, "--binding", str(binding), "--watch-stdin"])
    assert isinstance(result.exception, _Execd), result.output
    python = str(env / "bin" / "python")
    assert execs == [(python, [python, "-P", "-m", "monorobot", "start", pick, "--binding", str(binding.resolve()),
                               "--watch-stdin"], "1")]
    assert watched == []


def test_watching_stdin_starts_before_the_app_loads(pick: str, execs: list, watched: list) -> None:
    result = runner.invoke(app, ["start", pick, "--here", "--watch-stdin"])
    assert isinstance(result.exception, _RanHere), result.output
    assert watched == [0]


SHELL_SETUP_LINE = (
    "A ROS 2 or conda setup is active in this shell. If the app fails to import, run it from a new terminal "
    "without it."
)


@pytest.fixture
def on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")


@pytest.mark.parametrize("variable", ["PYTHONPATH", "LD_LIBRARY_PATH"])
def test_start_says_once_when_a_ros_or_conda_setup_is_active(
    pick: str, execs: list, variable: str, monkeypatch: pytest.MonkeyPatch, on_linux: None,
) -> None:
    monkeypatch.setenv(variable, "/opt/ros/humble/lib/python3.10/site-packages")
    _ready_env(pick)
    result = runner.invoke(app, ["start", pick])
    assert isinstance(result.exception, _Execd), result.output
    assert cli_main.SHELL_SETUP_LINE == SHELL_SETUP_LINE
    assert result.output.count(SHELL_SETUP_LINE) == 1
    # The re-run in the app's own environment keeps the variables but says nothing more.
    monkeypatch.setenv(cli_main.IN_APP_ENV, "1")
    result = runner.invoke(app, ["start", pick])
    assert isinstance(result.exception, _RanHere), result.output
    assert SHELL_SETUP_LINE not in result.output


def test_start_says_nothing_of_a_shell_setup_without_one(
    pick: str, execs: list, monkeypatch: pytest.MonkeyPatch, on_linux: None,
) -> None:
    for variable in ("PYTHONPATH", "LD_LIBRARY_PATH"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("PYTHONPATH", "")                 # set, but empty: nothing is on the path
    result = runner.invoke(app, ["start", pick, "--here"])
    assert isinstance(result.exception, _RanHere), result.output
    assert "ROS 2" not in result.output


def test_a_run_from_serve_never_says_it(
    pick: str, execs: list, monkeypatch: pytest.MonkeyPatch, on_linux: None,
) -> None:
    """Serve's runs get neither variable (``proc.child_env``); a run report path alone never shows the line."""
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/ros/humble/lib")
    monkeypatch.setenv("MONOROBOT_SERVE_REPORT", "runs/r_000000000001.report.json")
    result = runner.invoke(app, ["start", pick, "--here"])
    assert isinstance(result.exception, _RanHere), result.output
    assert SHELL_SETUP_LINE not in result.output


def test_a_path_inside_this_python_is_no_shell_setup(
    pick: str, execs: list, monkeypatch: pytest.MonkeyPatch, on_linux: None,
) -> None:
    """OpenCV's loader puts its own folder, inside this Python's environment, on ``LD_LIBRARY_PATH`` on Linux."""
    own = os.path.join(sys.prefix, "lib", "python3.12", "site-packages", "cv2", "..", "..", "lib64")
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{own}{os.pathsep}")
    monkeypatch.setenv("PYTHONPATH", os.path.join(sys.base_prefix, "lib"))
    result = runner.invoke(app, ["start", pick, "--here"])
    assert isinstance(result.exception, _RanHere), result.output
    assert SHELL_SETUP_LINE not in result.output
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{own}{os.pathsep}/opt/ros/humble/lib")      # and one that is
    assert SHELL_SETUP_LINE in runner.invoke(app, ["start", pick, "--here"]).output


def test_macos_says_nothing_of_these_variables(pick: str, execs: list, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("PYTHONPATH", "/Users/you/lib/python")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/ros/humble/lib")
    result = runner.invoke(app, ["start", pick, "--here"])
    assert isinstance(result.exception, _RanHere), result.output
    assert SHELL_SETUP_LINE not in result.output


@pytest.fixture
def wave(tmp_path: Path) -> str:
    """An app whose robots need different drivers: an SO-101 (its main robot), a Go2 and an SO-100."""
    project = init_project("wave", parent=tmp_path / "src-wave")
    robot_yaml = project / "robot.yaml"
    config = yaml.safe_load(robot_yaml.read_text())
    config["robot"] = {"type": "hf_so101_follower", "isolate": True, "kwargs": {}}
    robot_yaml.write_text(yaml.safe_dump(config))
    with (project / "pyproject.toml").open("a", encoding="utf-8") as stream:
        stream.write('\n[tool.monorobot]\nrobots = ["unitree_go2", "hf_so100_follower"]\n')
    install_mrbot(build_mrbot(project, author_handle="acme"))
    return "wave"


@pytest.fixture
def set_ups(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[str, ...]]]:
    calls: list[tuple[str, tuple[str, ...]]] = []
    monkeypatch.setattr("monorobot.cli.store.set_up_env",
                        lambda name, _dest, *, robots=(): calls.append((name, robots)))
    return calls


def _run_on(tmp_path: Path, robot_type: str) -> Path:
    binding = tmp_path / f"on-{robot_type}.yaml"
    binding.write_text(f"run:\n  robot_type: {robot_type}\nrobots: {{}}\n")
    return binding


def test_a_first_start_on_another_robot_gets_its_driver_ready_first(
    wave: str, execs: list, set_ups: list, tmp_path: Path,
) -> None:
    _ready_env(wave)
    result = runner.invoke(app, ["start", wave, "--binding", str(_run_on(tmp_path, "unitree_go2"))])
    assert isinstance(result.exception, _Execd), result.output
    assert set_ups == [(wave, ("unitree_go2",))]
    assert "First start on the Go2 EDU: getting its driver ready" in result.output


@pytest.mark.parametrize("robot_type", [None, "hf_so100_follower"])
def test_a_start_on_a_robot_whose_driver_is_there_sets_nothing_up(
    wave: str, execs: list, set_ups: list, tmp_path: Path, robot_type: str | None,
) -> None:
    _ready_env(wave)
    argv = ["start", wave] + (["--binding", str(_run_on(tmp_path, robot_type))] if robot_type else [])
    result = runner.invoke(app, argv)
    assert isinstance(result.exception, _Execd), result.output
    assert set_ups == []


def test_an_app_with_no_env_yet_is_left_as_it_is(wave: str, execs: list, set_ups: list, tmp_path: Path) -> None:
    result = runner.invoke(app, ["start", wave, "--binding", str(_run_on(tmp_path, "unitree_go2"))])
    assert isinstance(result.exception, _RanHere), result.output
    assert set_ups == [] and "isn't set up" in result.output


def test_a_driver_that_can_t_be_set_up_stops_the_start(
    wave: str, execs: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import typer

    def fails(name: str, _dest: Path, *, robots: tuple[str, ...] = ()) -> None:
        raise typer.Exit(1)

    monkeypatch.setattr("monorobot.cli.store.set_up_env", fails)
    _ready_env(wave)
    result = runner.invoke(app, ["start", wave, "--binding", str(_run_on(tmp_path, "unitree_go2"))])
    assert result.exit_code == 1 and execs == []
