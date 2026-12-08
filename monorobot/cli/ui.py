"""Terminal output for every command: banner, steps, results, prompts, errors and progress.

Colors and the banner appear only on a terminal. Piped output and ``NO_COLOR`` get plain text.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import time
from collections.abc import Iterable, Sequence
from typing import TextIO

import typer
from typer.core import TyperGroup

from monorobot.paths import tilde
from monorobot.units import format_size

_BANNER_WIDE = """\
███╗   ███╗ ██████╗ ███╗   ██╗ ██████╗ ██████╗  ██████╗ ██████╗  ██████╗ ████████╗
████╗ ████║██╔═══██╗████╗  ██║██╔═══██╗██╔══██╗██╔═══██╗██╔══██╗██╔═══██╗╚══██╔══╝
██╔████╔██║██║   ██║██╔██╗ ██║██║   ██║██████╔╝██║   ██║██████╔╝██║   ██║   ██║
██║╚██╔╝██║██║   ██║██║╚██╗██║██║   ██║██╔══██╗██║   ██║██╔══██╗██║   ██║   ██║
██║ ╚═╝ ██║╚██████╔╝██║ ╚████║╚██████╔╝██║  ██║╚██████╔╝██████╔╝╚██████╔╝   ██║
╚═╝     ╚═╝ ╚═════╝ ╚═╝  ╚═══╝ ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ╚═════╝  ╚═════╝    ╚═╝"""

_BANNER_NARROW = """\
┏┳┓┏━┓┏┓╻┏━┓┏━┓┏━┓┏┓ ┏━┓╺┳╸
┃┃┃┃ ┃┃┗┫┃ ┃┣┳┛┃ ┃┣┻┓┃ ┃ ┃
╹ ╹┗━┛╹ ╹┗━┛╹┗╸┗━┛┗━┛┗━┛ ╹"""

TAGLINE = "Write a robot app once, run it on any robot."

_CODE = re.compile(r"`([^`\n]+)`")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


def _stream(err: bool) -> TextIO:
    return sys.stderr if err else sys.stdout


def _styled(err: bool = False) -> bool:
    return not os.environ.get("NO_COLOR") and _stream(err).isatty()


def _can_print(text: str, err: bool = False) -> bool:
    try:
        text.encode(_stream(err).encoding or "ascii")
    except (UnicodeEncodeError, LookupError):
        return False
    return True


def _glyph(fancy: str, plain: str, err: bool = False) -> str:
    return fancy if _can_print(fancy, err) else plain


def _paint(text: str, err: bool = False, **style: object) -> str:
    return typer.style(text, **style) if _styled(err) else text


def _code(text: str, err: bool = False) -> str:
    """Show `inline commands` in cyan on a terminal; keep the backticks everywhere else."""
    if not _styled(err):
        return text
    return _CODE.sub(lambda m: typer.style(m.group(1), fg="cyan"), text)


def clean(text: str) -> str:
    """Strip control characters from untrusted text (catalog entries, manifests) before printing it."""
    return _CONTROL_CHARS.sub("", text)


path = tilde


def interactive() -> bool:
    return sys.stdin.isatty()


def say(text: str = "", *, err: bool = False) -> None:
    typer.echo(_code(text, err), err=err)


def blank() -> None:
    typer.echo("")


def banner() -> None:
    if not sys.stdout.isatty():
        return
    art = _BANNER_WIDE if shutil.get_terminal_size().columns >= 86 else _BANNER_NARROW
    if not _can_print(art):
        return
    typer.echo("")
    for line in art.splitlines():
        typer.echo("  " + _paint(line, fg="cyan", bold=True))
    typer.echo("")
    typer.echo("  " + _paint(TAGLINE, dim=True))
    typer.echo("")


def heading(text: str) -> None:
    typer.echo(_paint(text, bold=True))


def step(text: str) -> None:
    """A progress line. A leading indent marks a sub-step, and a ``warning: `` prefix turns the line into a warning."""
    indent = " " * (len(text) - len(text.lstrip()))
    text = text.strip()
    if text.startswith("warning: "):
        warn(text.removeprefix("warning: "))
        return
    typer.echo(indent + _paint(f"{_glyph('·', '-')} {text}", dim=True))


def success(text: str) -> None:
    mark = _paint(_glyph("✓", "OK"), fg="green", bold=True)
    typer.echo(f"{mark} {_code(text)}")


def warn(text: str) -> None:
    label = _paint("warning:", err=True, fg="yellow", bold=True)
    typer.echo(f"{label} {_code(text, err=True)}", err=True)


def error(text: str) -> None:
    label = _paint("error:", err=True, fg="red", bold=True)
    typer.echo(f"{label} {_code(text, err=True)}", err=True)


def fail(text: str, code: int = 1) -> typer.Exit:
    """Print an error and return the Exit to raise: ``raise ui.fail("...")``."""
    error(text)
    return typer.Exit(code)


def cancelled(what: str = "Nothing changed.") -> typer.Exit:
    say(f"Cancelled. {what}")
    return typer.Exit(1)


def confirm(question: str, *, default: bool, assume_yes: bool = False) -> bool:
    """Ask a yes/no question. ``--yes`` answers it; without a terminal the command stops."""
    if assume_yes:
        return True
    if not interactive():
        raise fail("no terminal to confirm this, re-run with --yes")
    return typer.confirm(question, default=default)


def fields(rows: Iterable[tuple[str, str]], *, indent: int = 2) -> None:
    """Aligned ``label  value`` lines. Rows with an empty value are skipped."""
    rows = [(label, value) for label, value in rows if value]
    if not rows:
        return
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        typer.echo(" " * indent + _paint(label.ljust(width), dim=True) + "  " + _code(value))


def table(headers: Sequence[str], rows: Iterable[Sequence[str]], *, indent: int = 0) -> None:
    body = [[str(cell) for cell in row] for row in rows]
    widths = [max([len(h)] + [len(row[i]) for row in body]) for i, h in enumerate(headers)]
    pad = " " * indent
    typer.echo(pad + _paint("  ".join(h.ljust(w) for h, w in zip(headers, widths)).rstrip(), dim=True))
    for row in body:
        typer.echo(pad + "  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip())


def commands(title: str, rows: Iterable[str | tuple[str, str]]) -> None:
    """A titled block of commands to run next, each with an optional short note."""
    pairs = [(row, "") if isinstance(row, str) else row for row in rows]
    width = max(len(cmd) for cmd, _ in pairs)
    typer.echo("")
    heading(title)
    for cmd, note in pairs:
        line = "  " + _paint(cmd, fg="cyan")
        if note:
            line += " " * (width - len(cmd) + 3) + _paint(note, dim=True)
        typer.echo(line)


def listed_in_order(*names: str) -> type[TyperGroup]:
    """A command group class whose --help lists ``names`` in this order (Typer otherwise lists groups last)."""
    rank = {name: i for i, name in enumerate(names)}

    class _InOrder(TyperGroup):
        def list_commands(self, ctx: typer.Context) -> list[str]:  # type: ignore[override]
            return sorted(super().list_commands(ctx), key=lambda name: rank.get(name, len(rank)))

    return _InOrder


class Progress:
    """A self-updating download bar on stderr, drawn only when stderr is a terminal.

    Pass the instance as a ``progress`` callback and ``log`` as the matching ``log`` callback, so step
    lines never land in the middle of the bar. Call ``end()`` when the download stops.
    """

    WIDTH = 28

    def __init__(self) -> None:
        self._shown = 0
        self._drawn_at = 0.0
        self._start: tuple[float, int] | None = None
        self._last_done = 0

    def __call__(self, done: int, total: int | None) -> None:
        if not sys.stderr.isatty():
            return
        now = time.monotonic()
        if self._start is None or done < self._last_done:
            self._start = (now, done)
        self._last_done = done
        finished = bool(total) and done >= total
        if now - self._drawn_at < 0.1 and not finished:
            return
        self._drawn_at = now
        # Stay inside one terminal row: a wrapped line can't be redrawn in place with \r.
        room = shutil.get_terminal_size((80, 24)).columns - 3
        if room < 8:
            return
        text = "  " + self._render(done, total, now, room)
        visible = len(_ANSI.sub("", text))
        sys.stderr.write("\r" + text + " " * max(0, self._shown - visible))
        sys.stderr.flush()
        self._shown = visible

    def _render(self, done: int, total: int | None, now: float, room: int) -> str:
        assert self._start is not None
        started, start_done = self._start
        elapsed = now - started
        rate = (done - start_done) / elapsed if elapsed > 0.5 else 0
        speed = f"  {format_size(rate)}/s" if rate > 0 else ""
        if not total:
            text = f"{format_size(done)}{speed}"
            return text if len(text) <= room else format_size(done)[:max(room, 0)]
        percent = f"{min(100, done * 100 // total):3d}%"
        sizes = f"  {format_size(done)} / {format_size(total)}"
        for tail in (sizes + speed, sizes, ""):
            width = min(self.WIDTH, room - len(percent) - 1 - len(tail))
            if width >= 8:
                return self._bar(done, total, width) + " " + percent + tail
        return (percent + sizes)[:max(room, 0)]

    @staticmethod
    def _bar(done: int, total: int, width: int) -> str:
        filled = min(width, done * width // total)
        full, empty = _glyph("━", "#", err=True), _glyph("─", "-", err=True)
        return _paint(full * filled, err=True, fg="cyan") + _paint(empty * (width - filled), err=True, dim=True)

    def end(self) -> None:
        if self._shown:
            sys.stderr.write("\n")
            sys.stderr.flush()
            self._shown = 0

    def log(self, text: str) -> None:
        self.end()
        step(text)
