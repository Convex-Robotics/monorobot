"""``monorobot serve``: the local engine service the Robot App Store app talks to."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import typer

from monorobot.cli import ui


def register(app: typer.Typer) -> None:
    @app.command("serve", short_help="Run the engine service for the desktop app.")
    def serve_cmd(
        port: int = typer.Option(0, "--port", min=0, max=65535, help="Port on 127.0.0.1 (default: a free one)"),
        allow_origin: list[str] | None = typer.Option(
            None, "--allow-origin", metavar="ORIGIN",
            help="Also accept browser requests from this origin, such as a UI dev server "
                 "(http://localhost:1420). Repeat for more.",
        ),
        verbose: bool = typer.Option(False, "--verbose", "-v", help="Log every request"),
        shell_key_stdin: bool = typer.Option(
            False, "--shell-key-stdin",
            help="Read the desktop shell's key from the first line of stdin. The shell-only routes then "
                 "also need it as X-Shell-Key. The desktop app always starts serve this way.",
        ),
        clips_dir: str | None = typer.Option(
            None, "--clips-dir", metavar="PATH",
            help="Save clips (the last seconds of a run's camera) in this folder, made when missing. "
                 "Default: ~/.monorobot/clips",
        ),
    ) -> None:
        """Run the engine service the Robot App Store app talks to.

        Listens on 127.0.0.1 only, on a free port, and prints one line:
        MONOROBOT_SERVE_READY <port> <token>. Every request needs that token
        (Authorization: Bearer <token>); it is also saved in ~/.monorobot/serve.json,
        readable by you only. When stdin is a pipe, serve exits as soon as the
        pipe closes. In a terminal, stop it with Ctrl+C.

        Example:

        \b
            monorobot serve
            curl -H "Authorization: Bearer <token>" http://127.0.0.1:<port>/v0/catalog
        """
        from monorobot.serve.runtime import ShellKeyError, run
        from monorobot.serve.server import DEFAULT_ORIGINS, is_local_origin, normalize_origin

        origins = list(DEFAULT_ORIGINS)
        for origin in allow_origin or []:
            try:
                normalized = normalize_origin(origin)
            except ValueError as exc:
                raise ui.fail(str(exc)) from None
            if not is_local_origin(normalized):
                raise ui.fail(
                    f"{origin!r} is not on this computer. --allow-origin takes http://localhost:<port>, "
                    "http://127.0.0.1:<port> or tauri://localhost."
                )
            origins.append(normalized)

        # stdout carries only the ready line; logs go to stderr.
        logging.basicConfig(
            level=logging.DEBUG if verbose else logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            stream=sys.stderr,
        )
        try:
            in_terminal = os.isatty(0)
        except OSError:
            in_terminal = False
        if in_terminal:
            typer.echo("Stop with Ctrl+C.", err=True)
        clips: Path | None = None
        if clips_dir is not None:
            if not clips_dir.strip():
                raise ui.fail("--clips-dir needs a folder")
            clips = Path(clips_dir).expanduser().absolute()
            if clips.exists() and not clips.is_dir():
                raise ui.fail(f"--clips-dir: {clips} is not a folder")
        try:
            code = run(port=port, origins=origins, shell_key_stdin=shell_key_stdin, clips_dir=clips)
        except ShellKeyError as exc:
            raise ui.fail(f"--shell-key-stdin: {exc}") from None
        except OSError as exc:
            raise ui.fail(f"could not start the service on 127.0.0.1:{port or 'a free port'}: {exc}") from None
        if code:
            raise typer.Exit(code)
