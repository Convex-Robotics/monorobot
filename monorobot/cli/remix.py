"""``monorobot remix``: copy an installed app into a folder of your own, to change it and publish it as yours."""

from __future__ import annotations

import shlex
from pathlib import Path

import typer

from monorobot.cli import ui
from monorobot.cli.install import not_installed
from monorobot.packaging.install import NotInstalledError
from monorobot.packaging.remix import REMIX_VERSION, RemixError, remix_app


def register(app: typer.Typer) -> None:
    @app.command("remix")
    def remix_cmd(
        name: str = typer.Argument(..., help="The installed app to copy, as you start it"),
        new_name: str = typer.Argument(
            ..., help="Your version's name: lowercase letters, digits, - and _ (also its folder's name)",
        ),
        into: Path = typer.Option(
            Path("."), "--into", help="The folder to put your version in (default: the current folder)",
        ),
    ) -> None:
        """Make your own version of an installed app.

        Copies the app from ~/.monorobot/apps/<app>/ into <folder>/<new-name>/,
        ready to change. Its pyproject.toml gets the new name and version
        0.1.0, credits the original with `remix_of`, and loses the original's
        `author` and `publisher`, so you publish it as yours. Weights the app
        references on Hugging Face stay referenced, not copied. A license that
        may not allow changed copies gives a warning.

        Example:

        \b
            monorobot remix teleop teleop-mine --into ~/robots
            cd ~/robots/teleop-mine
            monorobot push --private
        """
        try:
            result = remix_app(name, into.expanduser(), new_name)
        except NotInstalledError as exc:
            raise not_installed(name) from exc
        except RemixError as exc:
            raise ui.fail(str(exc)) from exc

        ui.success(f"Made {new_name}, your own version of {name}")
        ui.blank()
        ui.fields([
            ("location", ui.path(result.path)),
            ("remix of", result.remix_of),
            ("version", REMIX_VERSION),
        ])
        if result.license_note:
            ui.blank()
            ui.warn(result.license_note)
        ui.commands("Next steps", [
            (f"cd {_cd_target(result.path)}", ""),
            ("monorobot start .", "run your version"),
            ("monorobot push --private", "publish it when it is ready"),
        ])


def _cd_target(path: Path) -> str:
    """The folder as ``cd`` takes it: shown with ``~`` when that needs no quoting, else quoted in full."""
    shown = ui.path(path)
    if shlex.quote(shown.replace("~", "", 1)) != shown.replace("~", "", 1):
        return shlex.quote(str(path))
    return shown
