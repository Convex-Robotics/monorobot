"""Unit tests for ``monorobot module create``."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from monorobot.cli.init import init_project
from monorobot.cli.main import app as cli_app
from monorobot.cli.module import _to_class_name, _validate_name

runner = CliRunner()

@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    p = init_project("myapp", parent=tmp_path)
    monkeypatch.chdir(p)
    return p

@pytest.mark.parametrize(
    "bad",
    ["MotionDetector", "motion-detector", "with space", "", "1_leading_digit"],
)
def test_module_name_must_be_snake_case(project: Path, bad: str) -> None:
    result = runner.invoke(cli_app, ["module", "create", bad])
    assert result.exit_code != 0
    assert "snake_case" in result.output or "Invalid value" in result.output

def test_reserved_names_rejected(project: Path) -> None:
    for name in ("module", "modules"):
        result = runner.invoke(cli_app, ["module", "create", name])
        assert result.exit_code != 0, f"{name!r} should be rejected"
        assert "reserved" in result.output.lower()

@pytest.mark.parametrize(
    "snake, expected",
    [
        ("motion_detector", "MotionDetectorModule"),
        ("foo", "FooModule"),
        ("scene_analyzer", "SceneAnalyzerModule"),
        ("foo_module", "FooModuleModule"),
    ],
)
def test_class_name_derived_from_snake(snake: str, expected: str) -> None:
    assert _to_class_name(snake) == expected

def test_sync_module_scaffold(project: Path) -> None:
    result = runner.invoke(cli_app, ["module", "create", "motion_detector"])
    assert result.exit_code == 0, result.output

    generated = project / "modules" / "motion_detector.py"
    assert generated.is_file()
    body = generated.read_text()
    assert "class MotionDetectorModule(Module):" in body
    assert "from monorobot.sdk.module import Module" in body
    assert "{{" not in body
    assert "StreamingModule" not in body
    assert (project / "modules" / "__init__.py").is_file()

def test_streaming_module_scaffold(project: Path) -> None:
    result = runner.invoke(cli_app, ["module", "create", "sam_seg", "--streaming"])
    assert result.exit_code == 0, result.output

    body = (project / "modules" / "sam_seg.py").read_text()
    assert "class SamSegModule(StreamingModule):" in body
    assert "from monorobot.sdk.module import StreamingModule" in body

def test_refuses_overwrite_without_force(project: Path) -> None:
    (project / "modules").mkdir(exist_ok=True)
    (project / "modules" / "existing.py").write_text("# user code\n")

    result = runner.invoke(cli_app, ["module", "create", "existing"])
    assert result.exit_code != 0
    assert (project / "modules" / "existing.py").read_text() == "# user code\n"

def test_force_overwrites(project: Path) -> None:
    (project / "modules").mkdir(exist_ok=True)
    (project / "modules" / "existing.py").write_text("# user code\n")

    result = runner.invoke(cli_app, ["module", "create", "existing", "--force"])
    assert result.exit_code == 0, result.output
    body = (project / "modules" / "existing.py").read_text()
    assert "class ExistingModule(Module):" in body

def test_fails_outside_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    # HOME = cwd, so the walk-up stops before reaching any real project.
    monkeypatch.setattr("pathlib.Path.home", staticmethod(lambda: tmp_path))
    result = runner.invoke(cli_app, ["module", "create", "foo"])
    assert result.exit_code != 0
    assert "no monorobot app in" in result.output.lower()

def test_validate_name_snake_case_only() -> None:
    assert _validate_name("motion_detector") == "motion_detector"
    with pytest.raises(Exception):
        _validate_name("Motion")

def _parse_or_fail(path: Path) -> None:
    import ast

    ast.parse(path.read_text(encoding="utf-8"))

def test_sync_module_generates_valid_python(project: Path) -> None:
    runner.invoke(cli_app, ["module", "create", "brightness"])
    _parse_or_fail(project / "modules" / "brightness.py")

def test_streaming_module_generates_valid_python(project: Path) -> None:
    runner.invoke(cli_app, ["module", "create", "sam_seg", "--streaming"])
    _parse_or_fail(project / "modules" / "sam_seg.py")
