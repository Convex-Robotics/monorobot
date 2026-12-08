"""Unit tests for CLI internals: robot.yaml read/write helpers, ``monorobot start`` error hints and
App selection, ``_capability_items``, and ``find_project_root``."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap
from typer.testing import CliRunner

from monorobot.cli._project import atomic_dump_yaml, find_project_root
from monorobot.cli.init import init_project
from monorobot.cli.main import _extract_start_hint
from monorobot.cli.main import app as cli_app
from monorobot.cli.robot import _capability_items
from tests.unit.mrbot_helpers import a_set_port  # noqa: F401

runner = CliRunner()


def test_atomic_dump_leaves_no_tmp_and_no_side_effects_on_dump_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "robot.yaml"
    target.write_text("existing: content\n")
    y = YAML()

    def _fail_dump(data, stream):
        raise RuntimeError("dump exploded")

    monkeypatch.setattr(y, "dump", _fail_dump)
    with pytest.raises(RuntimeError, match="dump exploded"):
        atomic_dump_yaml(y, {"new": "value"}, target)

    assert target.read_text() == "existing: content\n"
    stragglers = list(tmp_path.glob("robot.yaml.*.tmp"))
    assert stragglers == [], stragglers

def test_atomic_dump_writes_through_symlink(tmp_path: Path) -> None:
    real = tmp_path / "real.yaml"
    real.write_text("k: 1\n")
    link = tmp_path / "robot.yaml"
    link.symlink_to(real)

    y = YAML()
    atomic_dump_yaml(y, CommentedMap({"k": 2}), link)

    assert link.is_symlink(), "atomic write clobbered the symlink"
    assert real.read_text().strip() == "k: 2"

def test_atomic_dump_preserves_file_mode(tmp_path: Path) -> None:
    import os

    target = tmp_path / "robot.yaml"
    target.write_text("k: 1\n")
    os.chmod(target, 0o600)

    y = YAML()
    atomic_dump_yaml(y, CommentedMap({"k": 2}), target)

    mode = os.stat(target).st_mode & 0o777
    assert mode == 0o600, f"expected 0o600, got {oct(mode)}"

def test_safe_load_refuses_non_mapping_root(tmp_path: Path) -> None:
    from monorobot.cli._project import safe_load_yaml

    scalar = tmp_path / "s.yaml"
    scalar.write_text("42\n")
    with pytest.raises(Exception):  # typer.Exit
        safe_load_yaml(YAML(), scalar)

    seq = tmp_path / "l.yaml"
    seq.write_text("- foo\n- bar\n")
    with pytest.raises(Exception):
        safe_load_yaml(YAML(), seq)

def test_extract_start_hint_returns_last_meaningful_line() -> None:
    msg = (
        "SubprocessStartFailure: adapter died\n"
        "Traceback (most recent call last):\n"
        "  File \"/x/y.py\", line 42, in <module>\n"
        "    from lerobot import so101\n"
        "ModuleNotFoundError: No module named 'lerobot'"
    )
    assert _extract_start_hint(msg) == "ModuleNotFoundError: No module named 'lerobot'"

def test_extract_start_hint_survives_rich_frame() -> None:
    """Rich draws tracebacks inside │…│ frames."""
    msg = (
        "╭──────────────────────── Traceback ────────────────────────╮\n"
        "│ File \"main.py\", line 1, in <module>                       │\n"
        "│     from lerobot import so101                             │\n"
        "│ ModuleNotFoundError: No module named 'lerobot'            │\n"
        "╰──────────────────────────────────────────────────────────╯\n"
    )
    hint = _extract_start_hint(msg)
    assert hint is not None
    assert "ModuleNotFoundError" in hint
    assert "lerobot" in hint

def test_extract_start_hint_none_for_empty_or_frame_only() -> None:
    assert _extract_start_hint("") is None
    assert _extract_start_hint("╭────╮\n│    │\n╰────╯") is None

def test_capability_items_dataclass_instance() -> None:
    @dataclasses.dataclass
    class Caps:
        dof: int = 6
        has_gripper: bool = True

    result = _capability_items(Caps())
    assert dict(result) == {"dof": 6, "has_gripper": True}

def test_capability_items_dataclass_class_object_returns_empty() -> None:
    @dataclasses.dataclass
    class Caps:
        dof: int = 6

    assert _capability_items(Caps) == []

def test_find_project_root_stops_at_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("outer", parent=tmp_path)
    fake_home = project / "sub"
    fake_home.mkdir()
    invocation = fake_home / "deeper"
    invocation.mkdir()
    monkeypatch.setattr("pathlib.Path.home", staticmethod(lambda: fake_home))
    monkeypatch.chdir(invocation)

    with pytest.raises(Exception):  # typer.Exit
        find_project_root()

def test_start_selects_app_defined_in_main_over_imported_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The imported App subclass sorts first by name."""
    project = init_project("selection", parent=tmp_path)
    (project / "main.py").write_text(
        "from monorobot.sdk.app import App\n"
        "# Simulate importing a helper: put it in a different module.\n"
        "import sys, types\n"
        "helper_mod = types.ModuleType('helper_mod')\n"
        "class AlphaHelper(App):\n"
        "    default_rate_hz = 30\n"
        "    def loop(self): pass\n"
        "AlphaHelper.__module__ = 'helper_mod'\n"
        "\n"
        "class ZebraApp(App):\n"
        "    default_rate_hz = 30\n"
        "    def loop(self):\n"
        "        raise SystemExit(0)\n"
    )
    monkeypatch.chdir(project)
    result = runner.invoke(cli_app, ["start"])
    # .run() fails without real hardware, so only the start banner (which class was picked) is checked.
    assert "ZebraApp" in result.output, result.output
    assert "AlphaHelper" not in result.output

def test_start_errors_on_multiple_defined_apps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = init_project("multi", parent=tmp_path)
    (project / "main.py").write_text(
        "from monorobot.sdk.app import App\n"
        "class OneApp(App):\n"
        "    default_rate_hz = 30\n"
        "    def loop(self): pass\n"
        "class TwoApp(App):\n"
        "    default_rate_hz = 30\n"
        "    def loop(self): pass\n"
    )
    monkeypatch.chdir(project)
    result = runner.invoke(cli_app, ["start"])
    assert result.exit_code == 2
    assert "multiple App subclasses" in result.output


def test_start_runs_the_app_from_its_own_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Like `python main.py` in the app folder: `from modules.x import ...` and relative paths resolve there."""
    import sys
    from types import SimpleNamespace

    project = init_project("folder_app", parent=tmp_path)
    (project / "modules").mkdir()
    (project / "modules" / "__init__.py").write_text("")
    (project / "modules" / "helper.py").write_text("VALUE = 'from-modules'\n")
    (project / "weights").mkdir()
    (project / "weights" / "policy.txt").write_text("relative-ok")
    seen = tmp_path / "seen.txt"
    (project / "main.py").write_text(
        "from pathlib import Path\n"
        "from modules.helper import VALUE\n"
        "from monorobot.sdk.app import App\n"
        f"Path({str(seen)!r}).write_text(VALUE + ' ' + Path('weights/policy.txt').read_text())\n"
        "class FolderApp(App):\n"
        "    def loop(self): pass\n"
    )
    monkeypatch.setattr(
        "monorobot.sdk.app.App.from_config", classmethod(lambda cls, path: SimpleNamespace(run=lambda: None)),
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    try:
        result = runner.invoke(cli_app, ["start", str(project)])
    finally:
        sys.modules.pop("modules.helper", None)
        sys.modules.pop("modules", None)
    assert result.exit_code == 0, result.output
    assert seen.read_text() == "from-modules relative-ok"
    assert Path.cwd().resolve() == elsewhere.resolve()
    assert str(project) not in sys.path


def _start_without_a_robot(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        "monorobot.sdk.app.App.from_config", classmethod(lambda cls, path: SimpleNamespace(run=lambda: None)),
    )


def test_start_names_the_app_module_after_its_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    project = init_project("pick-and-place", parent=tmp_path)
    seen = tmp_path / "seen.txt"
    (project / "main.py").write_text(
        "import logging\n"
        "from pathlib import Path\n"
        "from monorobot.sdk.app import App\n"
        f"Path({str(seen)!r}).write_text(logging.getLogger(__name__).name)\n"
        "class NamedApp(App):\n"
        "    def loop(self): pass\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit('the __main__ block ran')\n"
    )
    _start_without_a_robot(monkeypatch)
    result = runner.invoke(cli_app, ["start", str(project)])
    assert result.exit_code == 0, result.output
    assert seen.read_text() == "_monorobot_app.pick-and-place"
    assert "_monorobot_app.pick-and-place" not in sys.modules


def test_start_imports_a_main_py_with_a_dataclass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With `from __future__ import annotations`, dataclasses look the class's module up in sys.modules."""
    project = init_project("gains", parent=tmp_path)
    (project / "main.py").write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from monorobot.sdk.app import App\n"
        "@dataclass\n"
        "class Gains:\n"
        "    kp: float = 1.0\n"
        "class GainsApp(App):\n"
        "    def loop(self): pass\n"
    )
    _start_without_a_robot(monkeypatch)
    result = runner.invoke(cli_app, ["start", str(project)])
    assert result.exit_code == 0, result.output
    assert "Starting GainsApp" in result.output


def test_start_lets_main_py_pickle_its_own_classes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """pickle imports a class's module by its dotted name, so the `_monorobot_app` parent is listed too."""
    import sys

    project = init_project("saver", parent=tmp_path)
    seen = tmp_path / "seen.txt"
    (project / "main.py").write_text(
        "import pickle\n"
        "from dataclasses import dataclass\n"
        "from pathlib import Path\n"
        "from monorobot.sdk.app import App\n"
        "@dataclass\n"
        "class State:\n"
        "    ticks: int = 0\n"
        f"Path({str(seen)!r}).write_text(repr(pickle.loads(pickle.dumps(State(3)))))\n"
        "class SaverApp(App):\n"
        "    def loop(self): pass\n"
    )
    _start_without_a_robot(monkeypatch)
    result = runner.invoke(cli_app, ["start", str(project)])
    assert result.exit_code == 0, result.output
    assert seen.read_text() == "State(ticks=3)"
    assert "_monorobot_app.saver" not in sys.modules
    assert "_monorobot_app" not in sys.modules


def test_app_module_name_cannot_nest_or_be_empty(tmp_path: Path) -> None:
    from monorobot.cli.main import _app_module_name

    assert _app_module_name(tmp_path / "my_app") == "_monorobot_app.my_app"
    assert _app_module_name(tmp_path / "v1.2 demo") == "_monorobot_app.v1_2_demo"
    assert _app_module_name(Path("/")) == "_monorobot_app.app"


def test_start_unlists_a_main_py_that_fails_and_imports_it_again_next_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    project = init_project("flaky", parent=tmp_path)
    (project / "main.py").write_text("raise RuntimeError('broken on purpose')\n")
    _start_without_a_robot(monkeypatch)
    result = runner.invoke(cli_app, ["start", str(project)])
    assert isinstance(result.exception, RuntimeError)
    assert not [name for name in sys.modules if name.startswith("_monorobot_app")]

    (project / "main.py").write_text(
        "from monorobot.sdk.app import App\n"
        "class FixedApp(App):\n"
        "    def loop(self): pass\n"
    )
    result = runner.invoke(cli_app, ["start", str(project)])
    assert result.exit_code == 0, result.output
    assert "Starting FixedApp" in result.output
    assert not [name for name in sys.modules if name.startswith("_monorobot_app")]


def test_legacy_run_loads_main_like_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from monorobot.cli.main import _load_app_entry

    project = tmp_path / "legacy"
    project.mkdir()
    (project / "main.py").write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Gains:\n"
        "    kp: float = 1.0\n"
        "def run(robot):\n"
        "    return robot\n"
    )
    monkeypatch.chdir(project)
    for app_path in (project, Path("."), Path("main.py")):
        with _load_app_entry(app_path) as run_fn:
            assert run_fn.__module__ == "_monorobot_app.legacy"
            assert sys.modules["_monorobot_app.legacy"].Gains().kp == 1.0
        assert "_monorobot_app.legacy" not in sys.modules
        assert "_monorobot_app" not in sys.modules


def test_legacy_run_refuses_a_file_python_cannot_import(tmp_path: Path) -> None:
    import typer

    from monorobot.cli.main import _load_app_entry

    notes = tmp_path / "notes.txt"
    notes.write_text("def run(robot): pass\n")
    with pytest.raises(typer.Exit), _load_app_entry(notes):
        pass


def test_extract_start_hint_prefers_the_subprocess_error_line() -> None:
    msg = (
        "Adapter subprocess for 'hf_so101_follower' exited (code=5) before signalling ready.\n"
        "stderr:\n"
        "2026-10-08 07:27:22,069 INFO __main__: subprocess_entry: connecting adapter hf_so101_follower...\n"
        "2026-10-08 07:27:22,069 ERROR monorobot.hal.adapters.hf_so101.follower: lerobot is not installed. "
        "Install with:  pip install 'monorobot[hf_so101]'\n"
        "subprocess_entry: adapter.connect() returned False for 'hf_so101_follower'\n"
        "2026-10-08 07:27:22,069 INFO __main__: subprocess_entry: disconnecting adapter hf_so101_follower\n"
    )
    assert _extract_start_hint(msg) == "lerobot is not installed. Install with:  pip install 'monorobot[hf_so101]'"


def test_start_reports_a_driver_that_did_not_start_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.hal.supervisor import SubprocessStartFailure

    def fail(cls, path):
        raise SubprocessStartFailure(
            "Adapter subprocess for 'hf_so101_follower' exited (code=5) before signalling ready.\nstderr:\n"
            "2026-10-08 07:27:22,069 ERROR x.follower: lerobot is not installed\n"
        )

    project = init_project("no_sdk", parent=tmp_path)
    monkeypatch.setattr("monorobot.sdk.app.App.from_config", classmethod(fail))
    result = runner.invoke(cli_app, ["start", str(project)])
    assert result.exit_code == 1
    assert "error: Adapter subprocess for 'hf_so101_follower' exited" in result.output
    assert "Likely cause: lerobot is not installed" in result.output
    assert isinstance(result.exception, SystemExit)


def test_start_reports_a_malformed_robot_yaml_in_one_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = init_project("bad_yaml", parent=tmp_path)
    (project / "robot.yaml").write_text("rate_hz: 30\nrobot: [broken\n")
    monkeypatch.chdir(project)
    result = runner.invoke(cli_app, ["start", "."])
    assert result.exit_code == 1
    assert "robot.yaml is not valid" in result.output
    assert isinstance(result.exception, SystemExit)


def test_a_device_that_fails_to_start_does_not_leave_the_robot_running(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.sdk.app import App
    from monorobot.sdk.app_config import AppConfig

    closed: list[str] = []

    class Robot:
        def close(self) -> None:
            closed.append("robot")

    monkeypatch.setattr("monorobot.hal.registry.load_adapter", lambda *a, **kw: Robot())

    def broken_device(self, robot, devices):
        raise RuntimeError("camera driver missing")

    monkeypatch.setattr(App, "_attach_devices_from_config", broken_device)
    config = AppConfig.from_dict({
        "robot": {"type": "hf_so101_follower"},
        "devices": [{"name": "cam", "type": "monorobot.devices.camera.usb.USBCamera"}],
    })
    with pytest.raises(RuntimeError, match="camera driver missing"):
        App(config).build_robot()
    assert closed == ["robot"]
