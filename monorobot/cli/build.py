"""``monorobot build``: package the current app into a ``.mrbot`` file."""

from __future__ import annotations

from pathlib import Path

import typer

from monorobot.cli import ui
from monorobot.cli._project import find_project_root
from monorobot.packaging.build import BuildError, build_mrbot
from monorobot.packaging.signing import SigningError, sign_file
from monorobot.units import format_size


def register(app: typer.Typer) -> None:
    @app.command("build")
    def build_cmd(
        project_path: Path = typer.Argument(
            Path("."), help="Path to the app directory (default: cwd)",
        ),
        out_dir: Path | None = typer.Option(
            None, "--out-dir", "-o",
            help="Where to write the .mrbot file (default: <project>/dist/)",
        ),
        author: str = typer.Option(
            "", "--author", "-a",
            help="Author handle to embed in the manifest (overrides pyproject "
                 "[tool.monorobot].author). `monorobot push` fills this in automatically.",
        ),
        sign: bool = typer.Option(
            False, "--sign",
            help="Also write <name>.mrbot.sig using your SSH key (verified against github.com/<author>.keys)",
        ),
        key: Path | None = typer.Option(
            None, "--key",
            help="Private key for --sign (default: $MONOROBOT_SIGNING_KEY, else ~/.ssh/id_ed25519)",
        ),
    ) -> None:
        """Package the app as a .mrbot file.

        Takes the name and version from pyproject.toml and the robot from
        robot.yaml, hashes every file under weights/, and writes
        dist/<name>-<version>.mrbot. Files under modules/ and weights/ that
        look like secrets (.env files, .netrc, private keys, files that hold
        a GitHub, store or Hugging Face token or an OpenRouter key) are left out, each with a
        warning. A key or a token in main.py or another root file stops the
        build.

        Example:

        \b
            cd my_app
            monorobot build
        """
        project = (
            find_project_root(project_path.resolve()) if project_path == Path(".")
            else project_path.resolve()
        )
        try:
            out_path = build_mrbot(project, out_dir=out_dir, author_handle=author, log=ui.step)
        except BuildError as exc:
            raise ui.fail(str(exc)) from exc

        sig_path: Path | None = None
        if sign:
            try:
                sig_path = sign_file(out_path, key)
            except SigningError as exc:
                raise ui.fail(str(exc)) from exc

        rel = out_path.relative_to(Path.cwd()) if out_path.is_relative_to(Path.cwd()) else out_path
        ui.success(f"Built {ui.path(rel)} ({format_size(out_path.stat().st_size)})")
        if sig_path is not None:
            ui.fields([("signature", sig_path.name)])
        ui.commands("Install it on this machine with", [f"monorobot install {ui.path(rel)}"])
