"""``monorobot init <name>``: create a new robot app from ``templates/app_template/``."""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import typer

from monorobot.cli import ui
from monorobot.packaging.manifest import APP_NAME_PATTERN

_PLACEHOLDER = "{{PROJECT_NAME}}"
_PORT_PLACEHOLDER = "{{SERIAL_PORT}}"
# No device has either name, so a new app never opens a real arm's port: macOS ends a usbmodem name in a digit,
# and udev starts every /dev/serial/by-id name with its bus ("usb-"). /dev/ttyACM0 is the first arm plugged in.
PLACEHOLDER_PORTS = {"darwin": "/dev/tty.usbmodemXXXX", "linux": "/dev/serial/by-id/SET-YOUR-ROBOTS-PORT"}


def placeholder_port(platform: str | None = None) -> str:
    platform = sys.platform if platform is None else platform
    return PLACEHOLDER_PORTS["darwin" if platform == "darwin" else "linux"]


_TEMPLATE_DIR = Path(__file__).parent / "templates" / "app_template"


def init_project(
    name: str,
    *,
    parent: Path | None = None,
    force: bool = False,
) -> Path:
    """Create an app at ``<parent>/<name>`` (parent defaults to cwd) and return its absolute path.

    ``force`` writes into a non-empty directory: template files overwrite, other files are kept.
    """
    if not re.fullmatch(APP_NAME_PATTERN, name):
        raise ValueError(
            f"app names use lowercase letters, digits, '-' and '_', and start with a letter (got {name!r})"
        )

    parent = (parent or Path.cwd()).resolve()
    project_dir = parent / name

    if project_dir.exists() and not project_dir.is_dir():
        raise FileExistsError(
            f"{project_dir} exists but is not a directory. Pick a fresh name."
        )
    if project_dir.exists() and any(project_dir.iterdir()) and not force:
        raise FileExistsError(
            f"{project_dir} already exists and is non-empty. "
            "Pick a fresh name or pass --force to overwrite."
        )

    project_dir.mkdir(parents=True, exist_ok=True)

    for src in _TEMPLATE_DIR.rglob("*"):
        if src.is_dir():
            continue
        rel = src.relative_to(_TEMPLATE_DIR)
        dst = project_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        _copy_with_substitution(src, dst, {_PLACEHOLDER: name, _PORT_PLACEHOLDER: placeholder_port()})

    return project_dir

def _engine_is_the_apps() -> bool:
    from monorobot.packaging.envs import engine_is_the_apps

    return engine_is_the_apps()


def link_existing_env(project: Path) -> bool:
    """Link the folder's ready env as ``.venv`` under Robot App Store's engine; True when linked."""
    from monorobot.packaging import envs

    if not envs.engine_is_the_apps():
        return False
    env = envs.folder_status(project)
    if env.state != "ready" or env.path is None:
        return False
    return envs.link_folder_venv(project, env.path, say=ui.say)


def _copy_with_substitution(src: Path, dst: Path, substitutions: dict[str, str]) -> None:
    try:
        text = src.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        shutil.copyfile(src, dst)
        return

    for placeholder, value in substitutions.items():
        text = text.replace(placeholder, value)
    dst.write_text(text, encoding="utf-8")

def register(app: typer.Typer) -> None:
    @app.command("init")
    def init_cmd(
        name: str = typer.Argument(
            ..., help="App name: lowercase letters, digits, - and _ (also the folder it creates)",
        ),
        force: bool = typer.Option(
            False, "--force", "-f",
            help="Overwrite an existing non-empty directory",
        ),
    ) -> None:
        """Create a new robot app.

        Creates ./<name>/ with main.py (your code), robot.yaml (your robot and
        devices), pyproject.toml and a README.

        Example:

        \b
            monorobot init my_pick_app
            cd my_pick_app
            monorobot robot set hf_so101_follower --kwarg port=/dev/tty.usbmodem1101
            monorobot start .

        On Linux the port is the arm's /dev/serial/by-id/ name (`ls -l /dev/serial/by-id/`), never
        /dev/ttyACM0: that is whichever arm was plugged in first.
        """
        try:
            path = init_project(name, force=force)
        except FileExistsError as exc:
            raise ui.fail(str(exc)) from exc
        except ValueError as exc:
            raise ui.fail(str(exc), code=2) from exc

        linked = link_existing_env(path)
        ui.banner()
        ui.success(f"Created {path.name}")
        ui.commands("Next steps", [
            (f"cd {path.name}", ""),
            ("monorobot robot set <robot> --kwarg <setting>=<value>", "choose your robot"),
            ("monorobot start .", "run the app"),
        ])
        ui.blank()
        if linked:
            ui.say("Its Python environment is linked as .venv: your editor finds monorobot there.")
        elif _engine_is_the_apps():
            ui.say("Its first `monorobot start .` makes its Python environment and links it as .venv, where your "
                   "editor finds monorobot. `monorobot python` does it now.")
        ui.say("Write your control loop in main.py.")
        ui.say("`monorobot robot list` shows every robot, and `monorobot robot info <robot>` its settings.")
