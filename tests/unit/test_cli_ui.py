"""Terminal output helpers: plain text off a terminal, colors and the banner on one."""

from __future__ import annotations

import contextlib
import io
import re
from collections.abc import Iterator

import pytest
import typer
from typer.testing import CliRunner

from monorobot.cli import ui
from monorobot.cli.main import app

runner = CliRunner()
ANSI = re.compile(r"\x1b\[[0-9;]*m")


class _Terminal(io.StringIO):
    def __init__(self, encoding: str = "utf-8") -> None:
        super().__init__()
        self._encoding = encoding

    @property
    def encoding(self) -> str:  # type: ignore[override]
        return self._encoding

    def isatty(self) -> bool:
        return True


@contextlib.contextmanager
def _terminal(encoding: str = "utf-8") -> Iterator[_Terminal]:
    # Redirected inside the test body: pytest re-installs its own capture after fixtures run.
    out = _Terminal(encoding)
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        yield out


@contextlib.contextmanager
def _streams(*, stdout_tty: bool, stderr_tty: bool) -> Iterator[tuple[io.StringIO, io.StringIO]]:
    out = _Terminal() if stdout_tty else io.StringIO()
    err = _Terminal() if stderr_tty else io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        yield out, err


@pytest.fixture(autouse=True)
def _colors_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)


def test_piped_output_is_plain(capsys: pytest.CaptureFixture[str]) -> None:
    ui.success("Built `dist/app.mrbot`")
    ui.banner()
    out = capsys.readouterr().out
    assert out == "✓ Built `dist/app.mrbot`\n"


def test_terminal_output_is_colored_and_drops_backticks() -> None:
    with _terminal() as terminal:
        ui.success("Run `monorobot push`")
    text = terminal.getvalue()
    assert "\x1b[" in text
    assert ANSI.sub("", text) == "✓ Run monorobot push\n"


def test_no_color_keeps_a_terminal_plain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    with _terminal() as terminal:
        ui.success("Run `monorobot push`")
    assert terminal.getvalue() == "✓ Run `monorobot push`\n"


def test_banner_fits_the_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.setattr("shutil.get_terminal_size", lambda: os.terminal_size((120, 40)))
    with _terminal() as terminal:
        ui.banner()
    wide = ANSI.sub("", terminal.getvalue())
    assert "███╗   ███╗" in wide and ui.TAGLINE in wide

    monkeypatch.setattr("shutil.get_terminal_size", lambda: os.terminal_size((60, 40)))
    with _terminal() as terminal:
        ui.banner()
    narrow = ANSI.sub("", terminal.getvalue())
    assert "┏┳┓" in narrow and max(len(line) for line in narrow.splitlines()) <= 60


def test_ascii_terminals_get_ascii_marks_and_no_banner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    with _terminal(encoding="ascii") as out:
        ui.banner()
        ui.success("done")
        ui.step("working")
    assert out.getvalue() == "OK done\n- working\n"


def test_step_routes_warnings_and_keeps_sub_step_indent(capsys: pytest.CaptureFixture[str]) -> None:
    ui.step("Building app")
    ui.step("  checking weights/model.bin")
    ui.step("warning: weights/big.bin is large")
    captured = capsys.readouterr()
    assert captured.out == "· Building app\n  · checking weights/model.bin\n"
    assert captured.err == "warning: weights/big.bin is large\n"


def test_fields_align_and_skip_empty_values(capsys: pytest.CaptureFixture[str]) -> None:
    ui.fields([("repo", "github.com/acme/app"), ("signer", ""), ("sha256", "ab12")])
    assert capsys.readouterr().out == "  repo    github.com/acme/app\n  sha256  ab12\n"


def test_commands_and_table(capsys: pytest.CaptureFixture[str]) -> None:
    ui.commands("Next steps", [("cd app", ""), ("monorobot start .", "run it")])
    ui.table(("NAME", "KIND"), [("wrist_cam", "camera")])
    assert capsys.readouterr().out == (
        "\nNext steps\n  cd app\n  monorobot start .   run it\n"
        "NAME       KIND\nwrist_cam  camera\n"
    )
    ui.table(("SLOT", "PICTURE"), [("0", "gray")], indent=2)
    assert capsys.readouterr().out == "  SLOT  PICTURE\n  0     gray\n"


def test_fail_prints_one_error_line(capsys: pytest.CaptureFixture[str]) -> None:
    exit_ = ui.fail("no robot.yaml here", code=2)
    assert isinstance(exit_, typer.Exit) and exit_.exit_code == 2
    assert capsys.readouterr().err == "error: no robot.yaml here\n"


def test_confirm_needs_a_terminal_unless_told_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ui, "interactive", lambda: False)
    assert ui.confirm("Continue?", default=False, assume_yes=True) is True
    with pytest.raises(typer.Exit):
        ui.confirm("Continue?", default=False)


def test_clean_strips_control_characters() -> None:
    assert ui.clean("evil\x1b[31m\nname\x07") == "evil[31mname"


def test_progress_draws_on_stderr_even_when_stdout_is_piped() -> None:
    with _streams(stdout_tty=False, stderr_tty=True) as (out, err):
        bar = ui.Progress()
        bar(500, 1000)
        bar(1000, 1000)
        bar.log("downloaded")
    assert "100%  1 KB / 1 KB" in ANSI.sub("", err.getvalue())
    assert err.getvalue().endswith("\n")
    assert "%" not in out.getvalue() and "\x1b[" not in out.getvalue()
    assert out.getvalue().endswith("downloaded\n")


def test_colors_are_decided_per_stream() -> None:
    with _streams(stdout_tty=False, stderr_tty=True) as (out, err):
        ui.success("done")
        ui.warn("careful")
    assert "\x1b[" not in out.getvalue()
    assert "\x1b[" in err.getvalue() and "careful" in err.getvalue()


def test_progress_fits_a_narrow_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    clock = iter(float(i) for i in range(100))
    monkeypatch.setattr(ui.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=None: os.terminal_size((40, 24)))
    with _streams(stdout_tty=False, stderr_tty=True) as (_out, err):
        bar = ui.Progress()
        for done in (0, 25_000_000, 50_000_000, 100_000_000):
            bar(done, 100_000_000)
        bar.end()
    lines = [ANSI.sub("", chunk).rstrip() for chunk in err.getvalue().replace("\n", "\r").split("\r") if chunk]
    assert lines and all(len(line) < 40 for line in lines), lines
    assert any("100%" in line for line in lines)


def test_progress_is_silent_off_a_terminal(capsys: pytest.CaptureFixture[str]) -> None:
    bar = ui.Progress()
    bar(10, 100)
    bar.end()
    assert capsys.readouterr().err == ""


def test_version_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot import __version__

    monkeypatch.delenv("MONOROBOT_ENGINE_ID", raising=False)
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output == f"monorobot {__version__}\n"


def test_bare_command_shows_help_in_workflow_order_without_legacy_commands() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code == 0
    assert ui.TAGLINE in result.output
    listed = [line.split()[0] for line in result.output.split("Commands:")[1].splitlines() if line.strip()]
    assert listed == [
        "init", "start", "python", "robot", "device", "module", "build", "install", "uninstall", "rollback", "env",
        "remix", "login", "logout", "whoami", "push", "pull", "store", "org", "serve",
    ]
