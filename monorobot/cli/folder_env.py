"""The Python environment of an app folder that is not installed, linked as the folder's ``.venv``.

Only Robot App Store's engine makes one; an engine run from a source checkout runs app folders with its own Python.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import typer

from monorobot.cli import ui

MADE_LINE = (
    "Making this folder's Python environment, with the app's packages and robot drivers, linked as .venv for your "
    "editor. It is made again only when the app's dependencies or the engine change"
)
ENGINE_GONE_LINE = (
    "This is the Python environment of this app folder, and the engine it was made from is gone (Robot App Store "
    "has updated it), so it is not checked or made again here. Run `monorobot start .` with Robot App Store's "
    "command line tool, ~/.local/bin/monorobot, to make it again"
)


@dataclass(frozen=True)
class FolderEnv:
    """The env an app folder runs in: its Python, and whether ``<folder>/.venv`` names that env."""

    python: Path
    linked: bool


def folder_env(project: Path, *, err: bool = False, required: bool = False) -> FolderEnv | None:
    """The folder's own env, made when missing or out of date and linked as ``<project>/.venv``.

    None when this engine runs app folders with its own Python. When it can't be made, ``required`` exits 1;
    otherwise it warns and returns the previous env still on disk, else None. ``err`` sends lines to stderr.
    """
    from monorobot.packaging import envs
    from monorobot.packaging.install import InstallError

    def say(line: str) -> None:
        ui.say(line, err=err)

    if not envs.engine_is_the_apps():
        if envs.running_folder_env() is not None:
            ui.warn(ENGINE_GONE_LINE)
        return None
    project = project.resolve()
    before = None
    try:
        env = before = envs.folder_status(project)
        if env.state != "ready":
            if err:
                ui.say(MADE_LINE, err=True)
            else:
                ui.step(MADE_LINE)
            env = envs.build_folder_env(project)
    except KeyboardInterrupt:
        raise ui.fail("interrupted, so this folder's Python environment was not made", code=130) from None
    except InstallError as exc:
        usable = before is not None and before.python is not None and before.python.exists()
        last = before if usable and not required else None
        _say_failure(exc, required=required, last=last.path if last is not None else None)
        if required:
            raise typer.Exit(1) from exc
        if last is None:
            return None
        env = last
    if env.path is None or env.python is None:
        return None
    return FolderEnv(python=env.python, linked=envs.link_folder_venv(project, env.path, say=say))


def folder_env_python(project: Path, *, err: bool = False, required: bool = False) -> Path | None:
    env = folder_env(project, err=err, required=required)
    return env.python if env is not None else None


def register(app: typer.Typer) -> None:
    @app.command("python", short_help="Print the Python an editor should use for this app.")
    def python_cmd() -> None:
        """Print the Python an editor should use for the app folder you are in.

        Under Robot App Store's engine (its command line tool) it is the
        folder's own environment, with monorobot, the app's packages and its
        robot drivers: it is made first when it is missing or out of date,
        and linked as the folder's .venv, whose Python is the one printed
        (it follows the environment when it is made again). Under any other
        engine, such as a source checkout, it is the Python that runs
        monorobot. Only the path goes to stdout.

        Example:

        \b
            cd my_app
            monorobot python
        """
        import sys

        from monorobot.packaging.envs import VENV_LINK

        project = Path.cwd().resolve()
        if not (project / "robot.yaml").is_file() or not (project / "main.py").is_file():
            raise ui.fail(
                f"{ui.path(project)} is not an app folder (it needs main.py and robot.yaml). Run this in the "
                "folder `monorobot init` made"
            )
        env = folder_env(project, err=True, required=True)
        if env is None:
            typer.echo(sys.executable)
        elif env.linked:
            typer.echo(str(project / VENV_LINK / "bin" / "python"))
        else:
            typer.echo(str(env.python))


def _say_failure(exc: BaseException, *, required: bool, last: Path | None = None) -> None:
    # uv's lines can quote the app's own requirement text: printed without control characters.
    first, *rest = [ui.clean(line) for line in str(exc).splitlines() if line.strip()] or [type(exc).__name__]
    if required:
        ui.error(first)
    elif last is not None:
        ui.warn(f"{first.rstrip('.')}. The app runs in its environment from before its dependencies or the engine "
                f"changed, {ui.path(last)}, until it can be made again")
    else:
        ui.warn(f"{first.rstrip('.')}. The app runs with this Python instead, without its own packages and "
                "robot drivers")
    for line in rest:
        ui.say("  " + line, err=True)
