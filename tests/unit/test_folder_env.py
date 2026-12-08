"""An app folder that is not installed gets an environment of its own under Robot App Store's engine: ``start``
runs in it, ``init`` and ``python`` link it as ``.venv``, ``python`` prints its Python."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from monorobot import __version__
from monorobot.cli import main as cli_main
from monorobot.cli.folder_env import ENGINE_GONE_LINE, MADE_LINE
from monorobot.cli.init import init_project
from monorobot.cli.main import app
from monorobot.packaging import envs
from monorobot.paths import envs_root

from .fake_uv import FakeUv, write_fake_uv

runner = CliRunner()


class _Execd(Exception):
    """Raised by the patched ``os.execv``: the process would have become the env's Python here."""


class _RanHere(Exception):
    """Raised by the patched app loading: ``start`` went on to run the app with this Python."""


@pytest.fixture(autouse=True)
def _engine_env(monkeypatch: pytest.MonkeyPatch):
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV,
                cli_main.IN_APP_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    envs.reset_marks()
    yield
    envs.reset_marks()
    os.environ.pop(cli_main.IN_APP_ENV, None)      # set by a re-run that the patched exec stopped


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeUv:
    fake = write_fake_uv(tmp_path / "fake-uv")
    monkeypatch.setenv(envs.UV_ENV, str(fake.path))
    return fake


@pytest.fixture
def wheel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An engine wheel named by ``MONOROBOT_ENGINE_WHEEL``: only hashed, never read by the fake uv."""
    path = tmp_path / "engine" / "wheels" / f"monorobot-{__version__}-py3-none-any.whl"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"the engine wheel")
    monkeypatch.setenv(envs.ENGINE_WHEEL_ENV, str(path))
    return path.resolve()


@pytest.fixture
def execs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[str], str | None]]:
    calls: list[tuple[str, list[str], str | None]] = []

    def execv(path: str, argv: list[str]) -> None:
        calls.append((path, list(argv), os.environ.get(cli_main.IN_APP_ENV)))
        os.environ.pop(cli_main.IN_APP_ENV, None)
        raise _Execd

    def load(_path: Path) -> None:
        raise _RanHere

    monkeypatch.setattr(os, "execv", execv)
    monkeypatch.setattr("monorobot.sdk.app_config.AppConfig.load", load)
    return calls


def _folder(tmp_path: Path, *, name: str = "pick", robot: str = "sim_so101_follower",
            deps: list[str] | None = None) -> Path:
    project = init_project(name, parent=tmp_path / "src")
    robot_yaml = project / "robot.yaml"
    config = yaml.safe_load(robot_yaml.read_text())
    config["robot"] = {"type": robot, "isolate": True, "kwargs": {}}
    robot_yaml.write_text(yaml.safe_dump(config))
    if deps is not None:
        _set_deps(project, deps)
    return project


def _set_deps(project: Path, deps: list[str]) -> None:
    py = project / "pyproject.toml"
    text = py.read_text(encoding="utf-8")
    start = text.index("dependencies = [")
    end = text.index("\n]\n", start) + 2
    py.write_text(text[:start] + "dependencies = " + json.dumps(deps) + text[end:], encoding="utf-8")


def _start(project: Path, *args: str):
    return runner.invoke(app, ["start", str(project), *args])


def test_a_folder_start_under_the_apps_engine_makes_its_env_and_runs_in_it(
    wheel: Path, fake_uv: FakeUv, execs: list, tmp_path: Path,
) -> None:
    project = _folder(tmp_path)
    binding = tmp_path / "binding.yaml"
    binding.write_text("robots: {}\n")

    result = _start(project, "--binding", str(binding), "--watch-stdin")
    assert isinstance(result.exception, _Execd), result.output
    env = envs.folder_status(project)
    assert env.state == "ready" and env.path is not None
    assert env.path.parent == envs_root() / envs.FOLDERS_FOLDER / envs.folder_id(project)
    python = str(env.path / "bin" / "python")
    assert execs == [(python, [python, "-P", "-m", "monorobot", "start", str(project), "--binding",
                               str(binding.resolve()), "--watch-stdin"], "1")]
    assert result.output.count(" ".join(MADE_LINE.split())) == 1
    assert (project / ".venv").is_symlink() and Path(os.readlink(project / ".venv")) == env.path

    installs = [a for a in fake_uv.argvs() if a[:2] == ["pip", "install"]]
    assert installs and "--offline" in installs[0]
    assert installs[0][installs[0].index("--find-links") + 1] == str(wheel.parent)
    assert (env.path / envs.REQUIREMENTS_FILE).read_text().splitlines()[1] == f"monorobot @ {wheel.as_uri()}"


def test_the_next_start_reuses_it_and_says_nothing(wheel: Path, fake_uv: FakeUv, execs: list, tmp_path: Path) -> None:
    project = _folder(tmp_path)
    assert isinstance(_start(project).exception, _Execd)
    fake_uv.forget()
    (project / "main.py").write_text((project / "main.py").read_text() + "\n# an edit\n")

    result = _start(project)
    assert isinstance(result.exception, _Execd), result.output
    assert fake_uv.calls() == []
    assert execs[0][0] == execs[1][0]
    assert "environment" not in result.output


def test_new_dependencies_or_another_engine_make_it_again(
    wheel: Path, fake_uv: FakeUv, execs: list, tmp_path: Path,
) -> None:
    project = _folder(tmp_path)
    assert isinstance(_start(project).exception, _Execd)
    first = envs.folder_status(project).key

    _set_deps(project, ["monorobot", "numpy"])
    result = _start(project)
    assert isinstance(result.exception, _Execd), result.output
    second = envs.folder_status(project)
    assert second.key != first and "numpy" in (second.path / envs.REQUIREMENTS_FILE).read_text()
    assert " ".join(MADE_LINE.split()) in result.output
    assert Path(os.readlink(project / ".venv")) == second.path

    wheel.write_bytes(b"another build of the engine")
    assert envs.folder_status(project).state == "stale"
    assert isinstance(_start(project).exception, _Execd)
    assert envs.folder_status(project).key not in (first, second.key)
    assert len(envs._folders_in(envs.folder_envs_dir(project))) == envs.KEEP


def test_the_robots_driver_goes_into_the_env(wheel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _folder(tmp_path, robot="hf_so101_follower")
    (project / "pyproject.toml").write_text(
        (project / "pyproject.toml").read_text().replace("# [tool.monorobot]", "[tool.monorobot]", 1)
        .replace('# robots = ["lynxmotion_al5d"]', 'robots = ["lynxmotion_al5d"]', 1)
    )
    manifest, req = envs.folder_requirements(project)
    assert manifest.compat.robots == ["hf_so101_follower", "lynxmotion_al5d"]
    assert "hf_so101" in req.extras and req.engine_source == envs.SOURCE_WHEEL
    assert req.engine_ref == f"monorobot[{','.join(req.extras)}] @ {wheel.as_uri()}"


def test_a_checkout_engine_runs_a_folder_here_as_before(fake_uv: FakeUv, execs: list, tmp_path: Path) -> None:
    """A checkout's engine runs the folder in its own Python: no env is made and nothing is linked."""
    project = _folder(tmp_path, robot="hf_so101_follower", deps=["monorobot", "numpy"])
    result = _start(project)
    assert isinstance(result.exception, _RanHere), result.output
    assert execs == [] and fake_uv.calls() == []
    assert not os.path.lexists(project / ".venv")
    assert "environment" not in result.output


def test_here_keeps_this_python_for_a_folder(wheel: Path, fake_uv: FakeUv, execs: list, tmp_path: Path) -> None:
    result = _start(_folder(tmp_path), "--here")
    assert isinstance(result.exception, _RanHere), result.output
    assert execs == [] and fake_uv.calls() == []


def test_the_rerun_in_the_env_never_runs_again(
    wheel: Path, fake_uv: FakeUv, execs: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _folder(tmp_path)
    monkeypatch.setenv(cli_main.IN_APP_ENV, "1")
    result = _start(project)
    assert isinstance(result.exception, _RanHere), result.output
    assert execs == [] and fake_uv.calls() == []


def test_the_envs_own_python_runs_the_app_itself(
    wheel: Path, fake_uv: FakeUv, execs: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _folder(tmp_path)
    assert isinstance(_start(project).exception, _Execd)
    monkeypatch.setattr(sys, "prefix", str(envs.folder_status(project).path))
    result = _start(project)
    assert isinstance(result.exception, _RanHere), result.output
    assert len(execs) == 1


def test_an_env_that_cant_be_made_says_why_and_runs_here(
    wheel: Path, fake_uv: FakeUv, execs: list, tmp_path: Path,
) -> None:
    fake_uv.configure(install_exit=1, install_lines=["error: Failed to fetch: `https://pypi.org/simple/numpy/`"])
    project = _folder(tmp_path, deps=["monorobot", "numpy"])
    result = _start(project)
    assert isinstance(result.exception, _RanHere), result.output
    assert execs == []
    assert "warning: setting up pick needs the internet, and the download failed. The app runs with this Python" \
        in " ".join(result.output.split())
    assert "Failed to fetch" in result.output
    assert not os.path.lexists(project / ".venv")


def test_a_failed_rebuild_runs_in_the_env_from_before(
    wheel: Path, fake_uv: FakeUv, execs: list, tmp_path: Path,
) -> None:
    """The app stays in its last env, which has the robot drivers the engine's Python lacks."""
    project = _folder(tmp_path)
    assert isinstance(_start(project).exception, _Execd)
    first = envs.folder_status(project)
    fake_uv.configure(install_exit=1, install_lines=["error: Failed to fetch: `https://pypi.org/simple/nunpy/`"])
    _set_deps(project, ["monorobot", "nunpy"])

    result = _start(project)
    assert isinstance(result.exception, _Execd), result.output
    assert execs[-1][0] == str(first.python)
    said = " ".join(result.output.split())
    assert "The app runs in its environment from before its dependencies or the engine changed" in said
    assert "Failed to fetch" in result.output
    assert Path(os.readlink(project / ".venv")) == first.path
    assert envs.folder_status(project).path == first.path


def _in_the_env(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Act as ``.venv/bin/monorobot`` in an editor's terminal: the env's Python, without the CLI's variables."""
    monkeypatch.setattr(sys, "prefix", str(env))
    for var in (envs.ENGINE_WHEEL_ENV, envs.UV_ENV):
        monkeypatch.delenv(var, raising=False)


def test_the_envs_own_monorobot_makes_it_again_after_a_dependency_change(
    wheel: Path, fake_uv: FakeUv, execs: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _folder(tmp_path)
    assert isinstance(_start(project).exception, _Execd)
    first = envs.folder_status(project)
    assert first.path is not None
    _in_the_env(first.path, monkeypatch)

    _set_deps(project, ["monorobot", "numpy"])
    result = _start(project)
    assert isinstance(result.exception, _Execd), result.output
    assert " ".join(MADE_LINE.split()) in " ".join(result.output.split())
    second = envs.folder_status(project)
    assert second.state == "ready" and second.key != first.key
    assert execs[-1][0] == str(second.python)
    assert Path(os.readlink(project / ".venv")) == second.path
    installs = [a for a in fake_uv.argvs() if a[:2] == ["pip", "install"]]
    assert installs[-1][installs[-1].index("--find-links") + 1] == str(wheel.parent)


def test_the_envs_own_monorobot_runs_a_ready_env_itself(
    wheel: Path, fake_uv: FakeUv, execs: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _folder(tmp_path)
    assert isinstance(_start(project).exception, _Execd)
    _in_the_env(envs.folder_status(project).path, monkeypatch)
    fake_uv.forget()
    result = _start(project)
    assert isinstance(result.exception, _RanHere), result.output
    assert fake_uv.calls() == [] and len(execs) == 1
    assert "environment" not in result.output


def test_the_envs_own_monorobot_says_when_its_engine_is_gone(
    wheel: Path, fake_uv: FakeUv, execs: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _folder(tmp_path)
    assert isinstance(_start(project).exception, _Execd)
    _in_the_env(envs.folder_status(project).path, monkeypatch)
    wheel.unlink()                                  # Robot App Store updated its engine and removed the old one
    _set_deps(project, ["monorobot", "numpy"])
    result = _start(project)
    assert isinstance(result.exception, _RanHere), result.output
    assert " ".join(ENGINE_GONE_LINE.split()) in " ".join(result.output.split())
    assert len(execs) == 1


def test_an_installed_app_is_not_a_folder_run(wheel: Path, fake_uv: FakeUv, execs: list, tmp_path: Path) -> None:
    from monorobot.packaging.build import build_mrbot
    from monorobot.packaging.install import install_mrbot

    install_mrbot(build_mrbot(_folder(tmp_path), author_handle="acme"))
    result = runner.invoke(app, ["start", "pick"])
    assert isinstance(result.exception, _RanHere), result.output
    assert "Its Python environment isn't set up" in result.output
    assert fake_uv.calls() == []
    assert not (envs_root() / envs.FOLDERS_FOLDER).exists()


def test_the_link_never_replaces_a_venv_of_your_own(wheel: Path, fake_uv: FakeUv, tmp_path: Path) -> None:
    project = _folder(tmp_path)
    env = envs.build_folder_env(project)
    assert env.path is not None
    (project / ".venv").mkdir()
    assert not envs.link_folder_venv(project, env.path)
    assert (project / ".venv").is_dir() and not (project / ".venv").is_symlink()

    (project / ".venv").rmdir()
    elsewhere = tmp_path / "my-venv"
    elsewhere.mkdir()
    (project / ".venv").symlink_to(elsewhere)
    assert not envs.link_folder_venv(project, env.path)
    assert Path(os.readlink(project / ".venv")) == elsewhere

    (project / ".venv").unlink()
    (project / ".venv").symlink_to(env.path.parent / ("0" * 12))       # an older env of this folder, pruned
    assert envs.link_folder_venv(project, env.path)
    assert Path(os.readlink(project / ".venv")) == env.path
    assert [p.name for p in project.iterdir() if p.name.startswith(".venv")] == [".venv"]


def test_a_moved_or_copied_folder_links_its_own_env(
    wheel: Path, fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _folder(tmp_path)
    monkeypatch.chdir(project)
    assert runner.invoke(app, ["python"]).exit_code == 0
    old = Path(os.readlink(project / ".venv"))

    moved = project.with_name("pick2")
    project.rename(moved)
    monkeypatch.chdir(moved)
    result = runner.invoke(app, ["python"])
    assert result.exit_code == 0, result.output
    env = envs.folder_status(moved)
    assert env.path is not None and env.path != old
    assert Path(os.readlink(moved / ".venv")) == env.path
    assert "Its .venv named the Python environment of another app folder" in " ".join(result.stderr.split())

    copy = moved.with_name("pick3")
    shutil.copytree(moved, copy, symlinks=True)
    monkeypatch.chdir(copy)
    assert runner.invoke(app, ["python"]).exit_code == 0
    assert Path(os.readlink(copy / ".venv")) == envs.folder_status(copy).path != env.path
    assert Path(os.readlink(moved / ".venv")) == env.path


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    environ = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    environ.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    return subprocess.run(["git", *args], env=environ, timeout=30, check=False, capture_output=True, text=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_an_earlier_templates_gitignore_is_fixed_before_the_link(
    wheel: Path, fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An app folder made by an earlier ``monorobot init`` has ``.venv/``, which git applies to folders only."""
    project = _folder(tmp_path)
    gitignore = project / ".gitignore"
    gitignore.write_text(gitignore.read_text().replace(".venv\n", ".venv/\n"))
    assert _git("init", "-q", str(project)).returncode == 0
    monkeypatch.chdir(project)
    result = runner.invoke(app, ["python"])
    assert result.exit_code == 0, result.output
    assert (project / ".venv").is_symlink()
    assert ".venv\n" in gitignore.read_text() and ".venv/" not in gitignore.read_text()
    assert "Changed .venv/ to .venv in its .gitignore" in " ".join(result.stderr.split())
    assert _git("-C", str(project), "check-ignore", "-q", ".venv").returncode == 0
    assert ".venv" not in _git("-C", str(project), "status", "--porcelain").stdout


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_no_link_where_git_would_commit_it(
    wheel: Path, fake_uv: FakeUv, execs: list, tmp_path: Path,
) -> None:
    project = _folder(tmp_path)
    (project / ".gitignore").write_text("dist/\n")
    assert _git("init", "-q", str(project)).returncode == 0
    result = _start(project)
    assert isinstance(result.exception, _Execd), result.output
    assert not os.path.lexists(project / ".venv")
    assert "git would commit the link" in " ".join(result.output.split())


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_the_templates_gitignore_ignores_the_venv_link(tmp_path: Path) -> None:
    project = _folder(tmp_path)
    (project / ".venv").symlink_to(tmp_path)
    environ = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    environ.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    subprocess.run(["git", "init", "-q", str(project)], check=True, env=environ, timeout=30)
    ignored = subprocess.run(["git", "-C", str(project), "check-ignore", "-q", ".venv"], env=environ, timeout=30,
                             check=False)
    assert ignored.returncode == 0


def test_a_folder_with_a_venv_link_still_builds(wheel: Path, fake_uv: FakeUv, tmp_path: Path) -> None:
    import tarfile

    from monorobot.packaging.build import build_mrbot

    project = _folder(tmp_path)
    envs.link_folder_venv(project, envs.build_folder_env(project).path)
    with tarfile.open(build_mrbot(project, author_handle="acme")) as tar:
        assert not [n for n in tar.getnames() if n.startswith(".venv")]


def test_init_under_the_apps_engine_says_the_first_start_links_it(
    wheel: Path, fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init", "pick"])
    assert result.exit_code == 0, result.output
    assert "Its first `monorobot start .` makes its Python environment and links it as .venv" in result.output
    assert fake_uv.calls() == []
    assert not os.path.lexists(tmp_path / "pick" / ".venv")


def test_init_links_a_ready_env_of_that_folder(
    wheel: Path, fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["init", "pick"]).exit_code == 0
    project = (tmp_path / "pick").resolve()
    env = envs.build_folder_env(project)
    result = runner.invoke(app, ["init", "pick", "--force"])
    assert result.exit_code == 0, result.output
    assert "Its Python environment is linked as .venv" in result.output
    assert Path(os.readlink(project / ".venv")) == env.path


def test_init_with_a_checkout_engine_says_nothing_of_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init", "pick"])
    assert result.exit_code == 0, result.output
    assert ".venv" not in result.output and "monorobot python" not in result.output


def test_the_templates_readme_asks_for_no_pip_install(tmp_path: Path) -> None:
    readme = (_folder(tmp_path) / "README.md").read_text()
    assert "pip install" not in readme
    assert "monorobot python" in readme and "`.venv`" in readme


def test_python_with_a_checkout_engine_prints_this_python(
    fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(_folder(tmp_path))
    result = runner.invoke(app, ["python"])
    assert result.exit_code == 0, result.output
    assert result.stdout == sys.executable + "\n"
    assert fake_uv.calls() == []


def test_python_under_the_apps_engine_makes_the_env_and_prints_only_its_python(
    wheel: Path, fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _folder(tmp_path)
    monkeypatch.chdir(project)
    result = runner.invoke(app, ["python"])
    assert result.exit_code == 0, result.output
    env = envs.folder_status(project)
    assert env.state == "ready"
    # The link's Python follows the env when it is made again; the env's own path is pruned.
    assert result.stdout == f"{project / '.venv' / 'bin' / 'python'}\n"
    assert " ".join(MADE_LINE.split()) in " ".join(result.stderr.split())
    assert Path(os.readlink(project / ".venv")) == env.path

    fake_uv.forget()
    again = runner.invoke(app, ["python"])
    assert again.exit_code == 0 and again.stdout == result.stdout and again.stderr == ""
    assert fake_uv.calls() == []


def test_python_outside_an_app_folder_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["python"])
    assert result.exit_code == 1
    assert "is not an app folder" in result.output and result.stdout == ""


def test_python_fails_when_the_env_cant_be_made(
    wheel: Path, fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_uv.configure(install_exit=1, install_lines=["error: Failed to fetch: `https://pypi.org/simple/numpy/`"])
    monkeypatch.chdir(_folder(tmp_path))
    result = runner.invoke(app, ["python"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "error: setting up pick needs the internet" in result.stderr


def test_another_engines_folder_envs_are_removed(
    wheel: Path, fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(envs.ENGINE_ID_ENV, "engine-1")
    project = _folder(tmp_path)
    old = envs.build_folder_env(project)
    monkeypatch.setattr(envs, "_clean_engine_cache", lambda _timeout: True)
    monkeypatch.setenv(envs.ENGINE_ID_ENV, "engine-2")
    removed = envs.forget_other_engines()
    assert removed == [f"{envs.FOLDERS_FOLDER}/{envs.folder_id(project)}/{old.key}"]
    assert envs.folder_status(project).state == "missing"


def _uv_cache_dir(uv: str) -> str | None:
    done = subprocess.run([uv, "cache", "dir"], capture_output=True, text=True, timeout=30, check=False,
                          stdin=subprocess.DEVNULL)
    return (done.stdout.strip() or None) if done.returncode == 0 else None


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
@pytest.mark.source_tree
@pytest.mark.timeout(900)
def test_a_wheel_engine_makes_the_folders_env_and_start_runs_the_app_in_it(tmp_path: Path, child_home: Path) -> None:
    uv = shutil.which("uv") or "uv"
    cache = _uv_cache_dir(uv)
    if cache is None:
        pytest.skip("uv has no cache folder")
    repo = Path(__file__).resolve().parents[2]
    build_env = {k: v for k, v in os.environ.items() if not k.startswith("UV_") and k != "VIRTUAL_ENV"}
    build_env.update(HOME=str(child_home), UV_CACHE_DIR=cache, UV_NO_CONFIG="1", UV_PYTHON_DOWNLOADS="never",
                     UV_OFFLINE="1")
    out = tmp_path / "dist"
    built = subprocess.run(
        [uv, "build", "--wheel", "--offline", "--python", sys.executable, "--out-dir", str(out), str(repo)],
        capture_output=True, text=True, env=build_env, timeout=300, check=False, stdin=subprocess.DEVNULL,
    )
    if built.returncode != 0:
        pytest.skip(f"uv build can't run offline here: {built.stderr.strip()[-300:]}")
    (wheel,) = sorted(out.glob("monorobot-*-py3-none-any.whl"))

    project = _folder(tmp_path)
    marker = tmp_path / "ran-with.txt"
    (project / "main.py").write_text(
        f"import sys\nopen({str(marker)!r}, 'w').write(sys.executable)\nraise SystemExit(3)\n"
    )
    from tests.sandbox import sandboxed_env

    environ = sandboxed_env(child_home, MONOROBOT_ENGINE_WHEEL=str(wheel), MONOROBOT_UV=uv, UV_CACHE_DIR=cache)
    for var in ("VIRTUAL_ENV", "PYTHONPATH", envs.ENGINE_SOURCE_ENV, envs.PYTHON_ENV, cli_main.IN_APP_ENV):
        environ.pop(var, None)

    def monorobot(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-P", "-m", "monorobot", *args], cwd=project, env=environ,
                              capture_output=True, text=True, timeout=600, check=False, stdin=subprocess.DEVNULL)

    made = monorobot("python")
    assert made.returncode == 0, made.stderr
    assert Path(made.stdout.strip()) == project / ".venv" / "bin" / "python"
    python = Path(os.readlink(project / ".venv")) / "bin" / "python"
    home_envs = child_home / ".monorobot" / "envs" / envs.FOLDERS_FOLDER / envs.folder_id(project)
    assert python.parent.parent.parent == home_envs
    assert " ".join(MADE_LINE.split()) in " ".join(made.stderr.split())

    imported = subprocess.run(
        [str(project / ".venv" / "bin" / "python"), "-P", "-c",
         "import monorobot, monorobot.sdk.app; print(monorobot.__version__); print(monorobot.__file__)"],
        cwd=tmp_path, env=environ, capture_output=True, text=True, timeout=120, check=False,
        stdin=subprocess.DEVNULL,
    )
    assert imported.returncode == 0, imported.stderr
    version, where = imported.stdout.split()
    assert version == __version__
    assert Path(where).resolve().is_relative_to(python.parent.parent.resolve())

    again = monorobot("python")
    assert again.returncode == 0 and again.stdout == made.stdout
    assert "Making" not in again.stderr

    started = monorobot("start", ".")
    assert started.returncode == 3, started.stdout + started.stderr
    assert Path(marker.read_text()).parent.parent == python.parent.parent
    assert "Making" not in started.stdout + started.stderr

    # An editor's terminal: .venv/bin first on the PATH, none of the CLI's variables. pyyaml installs offline.
    editor = {k: v for k, v in environ.items() if k not in (envs.ENGINE_WHEEL_ENV, envs.UV_ENV, "UV_CACHE_DIR")}
    editor["PATH"] = f"{project / '.venv' / 'bin'}{os.pathsep}{environ.get('PATH', '')}"
    _set_deps(project, ["monorobot", "pyyaml"])
    edited = subprocess.run([str(project / ".venv" / "bin" / "monorobot"), "start", "."], cwd=project, env=editor,
                            capture_output=True, text=True, timeout=600, check=False, stdin=subprocess.DEVNULL)
    assert edited.returncode == 3, edited.stdout + edited.stderr
    assert "Making" in edited.stdout + edited.stderr
    again_env = Path(os.readlink(project / ".venv"))
    assert again_env != python.parent.parent and again_env.parent == home_envs
    assert Path(marker.read_text()).parent.parent == again_env
