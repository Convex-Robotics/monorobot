"""Hints for a missing robot driver or device package, by where the process runs (``monorobot/install_hints.py``)."""

from __future__ import annotations

import ast
import logging
import re
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from monorobot import install_hints
from monorobot.packaging import envs

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
START = "then run the app with `monorobot start .`"
MAKE = "`monorobot python` in the app folder makes it"
TOOL_START = "`~/.local/bin/monorobot start .`"


@pytest.fixture
def checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(envs.ENGINE_WHEEL_ENV, raising=False)
    monkeypatch.setattr(envs, "running_folder_env", lambda **_kw: None)


@pytest.fixture
def apps_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The command line tool's own Python."""
    wheel = tmp_path / "monorobot-0.0.0-py3-none-any.whl"
    wheel.write_bytes(b"")
    monkeypatch.setenv(envs.ENGINE_WHEEL_ENV, str(wheel))
    monkeypatch.setattr(envs, "running_folder_env", lambda **_kw: None)


@pytest.fixture
def folder_env(apps_engine: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(envs, "running_folder_env", lambda **_kw: tmp_path / "env")


@pytest.fixture
def engine_gone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An app folder's environment whose engine Robot App Store has since updated: no .engine-vars.json."""
    monkeypatch.delenv(envs.ENGINE_WHEEL_ENV, raising=False)
    monkeypatch.setattr(envs, "running_folder_env", lambda **_kw: tmp_path)


def test_a_source_checkout_keeps_the_pip_words(checkout: None) -> None:
    assert install_hints.where() == "checkout" and not install_hints.engine_is_the_apps()
    assert install_hints.install_hint("hf_so101") == "Install with:  pip install 'monorobot[hf_so101]'"
    assert install_hints.install_hint("audio", device="microphone", connecting=True, lead="Run:") == (
        "Run:  pip install 'monorobot[audio]'"
    )
    # PyPI can't carry the YAM Pro's git-pinned SDK: its dependency group installs it from a copy of the source.
    assert install_hints.install_hint("i2rt_yam_pro") == (
        "In a copy of monorobot's source, install with:  uv sync --extra i2rt_yam_pro --group i2rt_yam_pro"
    )
    assert install_hints.scan_hint("audio") == "Install it with `pip install 'monorobot[audio]'`"
    assert install_hints.core_hint("pyserial") == "Reinstall monorobot:  pip install --force-reinstall monorobot"
    assert install_hints.missing("franka", why="x is not installed", checkout="today's words") == "today's words"


@pytest.mark.parametrize("fixture", ["apps_engine", "folder_env", "engine_gone"])
def test_where_the_process_runs(request: pytest.FixtureRequest, fixture: str) -> None:
    request.getfixturevalue(fixture)
    assert install_hints.where() == {"apps_engine": "tool", "folder_env": "folder", "engine_gone": "engine_gone"}[
        fixture]
    assert install_hints.engine_is_the_apps()


@pytest.mark.parametrize("extra", ["hf_so101", "softbank_pepper"])
def test_in_the_tools_own_python_a_robot_driver_needs_the_app_folders_environment(
    apps_engine: None, extra: str,
) -> None:
    hint = install_hints.install_hint(extra)
    assert "pip install" not in hint and "`monorobot start .`" not in hint
    assert hint.startswith("The command line tool's own Python runs this, without robot drivers (the app folder's "
                           "environment wasn't made, or `--here` kept this Python)")
    assert MAKE + ", or says why it can't" in hint
    assert "`.venv/bin/monorobot` there runs `start` and `robot park` with the driver" in hint


def test_in_a_folder_env_a_missing_driver_is_a_robot_robot_yaml_does_not_name(folder_env: None) -> None:
    hint = install_hints.install_hint("hf_so101")
    assert "`monorobot start .`" not in hint
    assert hint == ("The app's environment has the drivers of the robots in its robot.yaml only. With this robot "
                    "there, `monorobot python` in the app folder makes it again, or says why it can't")


@pytest.mark.parametrize("fixture", ["apps_engine", "folder_env", "engine_gone"])
@pytest.mark.parametrize("extra", ["i2rt_yam_pro", "i2rt_yam_pro_ik"])
def test_a_robot_no_type_of_which_works_here_cannot_be_set_up(
    request: pytest.FixtureRequest, fixture: str, extra: str,
) -> None:
    """The YAM Pro works on no computer under the app's engine: requirements_for drops its extras."""
    request.getfixturevalue(fixture)
    assert install_hints.install_hint(extra) == install_hints.CANNOT_SET_UP_HERE
    assert "can't set up this robot's driver on this computer" in install_hints.CANNOT_SET_UP_HERE


def test_a_robot_that_does_not_work_on_this_computer_cannot_be_set_up(
    apps_engine: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot import robot_types

    row = type(next(iter(robot_types.robot_types().values())))
    monkeypatch.setattr(row, "works_on", lambda self, *_a, **_k: self.family != "hf_so101")
    assert install_hints.install_hint("hf_so101") == install_hints.CANNOT_SET_UP_HERE
    assert install_hints.install_hint("softbank_pepper") != install_hints.CANNOT_SET_UP_HERE


def test_discover_says_to_add_the_device_to_robot_yaml(apps_engine: None) -> None:
    hint = install_hints.install_hint("audio", device="microphone")
    assert "pip install" not in hint
    assert hint == ("Add the microphone to robot.yaml with `monorobot device add microphone <name>`, then run the app "
                    "with `monorobot start .`, which installs its packages")


def test_connect_of_a_device_robot_yaml_names_says_the_environment_lacks_it(apps_engine: None) -> None:
    hint = install_hints.install_hint("audio", device="microphone", connecting=True, lead="Run:")
    assert "pip install" not in hint and "device add" not in hint
    assert hint == ("The command line tool's own Python runs this, without the microphone's packages (the app's "
                    "environment wasn't made, or `--here` kept this Python): `monorobot python` in the app folder "
                    "makes it, or says why it can't")


def test_connect_in_a_folder_env_says_to_make_it_again(folder_env: None) -> None:
    hint = install_hints.install_hint("camera", device="camera", connecting=True)
    assert hint == ("The app's environment lacks the camera's packages: `monorobot python` in the app folder makes "
                    "it again, or says why it can't")


def test_under_the_apps_engine_a_kinematics_extra_goes_in_pyproject(apps_engine: None) -> None:
    hint = install_hints.install_hint("hf_so101_ik")
    assert "pip install" not in hint
    assert hint.startswith('Add "monorobot[hf_so101_ik]" to the dependencies in the app\'s pyproject.toml')
    assert START in hint


def test_a_folder_env_whose_engine_was_updated_names_the_tools_monorobot(engine_gone: None) -> None:
    """Its own .venv/bin/monorobot does not make it again (cli/folder_env.py ENGINE_GONE_LINE)."""
    assert not envs.engine_is_the_apps()
    for hint in (install_hints.install_hint("hf_so101"),
                 install_hints.install_hint("camera", device="camera", connecting=True),
                 install_hints.install_hint("camera", device="camera"),
                 install_hints.install_hint("hf_so101_ik"),
                 install_hints.scan_hint("audio")):
        assert "pip install" not in hint
        assert TOOL_START in hint, hint
        assert "`monorobot start .`" not in hint and "`monorobot python`" not in hint
    assert install_hints.install_hint("hf_so101") == (
        "Robot App Store has updated its engine: `~/.local/bin/monorobot start .` in the app folder makes the app's "
        "environment again, with the driver of the robot in robot.yaml")


def test_the_scan_hint_under_the_apps_engine(apps_engine: None) -> None:
    hint = install_hints.scan_hint("audio")
    assert "pip install" not in hint and "start ." not in hint
    assert "`monorobot python` makes the app's environment with their packages" in hint
    assert "`.venv/bin/monorobot device scan`" in hint


def test_a_missing_core_package_under_the_apps_engine(apps_engine: None) -> None:
    hint = install_hints.core_hint("pyserial")
    assert "pip install" not in hint
    assert hint == ("pyserial comes with monorobot, so this Python's copy of monorobot is incomplete. Install "
                    "Robot App Store again")


def test_a_check_that_fails_gives_the_pip_words(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> bool:
        raise RuntimeError("no envs root")

    monkeypatch.setattr(envs, "engine_is_the_apps", broken)
    assert install_hints.install_hint("hf_so101") == "Install with:  pip install 'monorobot[hf_so101]'"


@pytest.mark.parametrize("hint", [
    lambda: "lerobot is not installed. " + install_hints.install_hint("hf_so101"),
    lambda: "OpenCV is not installed. " + install_hints.install_hint("camera", device="camera", connecting=True),
    lambda: "OpenCV is not installed. " + install_hints.install_hint("camera", device="camera"),
    lambda: ("SO-101 kinematics (FK/IK) requires `lerobot[kinematics]`. " + install_hints.install_hint("hf_so101_ik")),
], ids=["robot", "device connect", "device discover", "kinematics"])
def test_start_shows_a_hint_whole(apps_engine: None, hint) -> None:  # noqa: ANN001
    from monorobot.cli.main import _HINT_LIMIT, _extract_start_hint

    text = hint()
    assert len(text) <= _HINT_LIMIT
    msg = ("Device subprocess for 'camera' exited (code=5) before signalling ready.\nstderr:\n"
           f"2026-11-16 07:27:22,069 ERROR monorobot.devices.camera.usb: {text}\n")
    assert _extract_start_hint(msg) == text


def test_start_cuts_a_very_long_line_at_a_word() -> None:
    from monorobot.cli.main import _HINT_LIMIT, _extract_start_hint

    said = _extract_start_hint("boom\n" + "word " * 200)
    assert said is not None and said.endswith("word...") and len(said) <= _HINT_LIMIT + 3


def _errors(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING)


@pytest.mark.parametrize("engine", ["checkout", "apps_engine"])
def test_the_so101_follower_and_leader_without_lerobot(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, engine: str,
) -> None:
    from monorobot.hal.adapters.hf_so101.follower import SO101FollowerAdapter
    from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter

    request.getfixturevalue(engine)
    monkeypatch.setitem(sys.modules, "lerobot.robots.so_follower", None)
    monkeypatch.setitem(sys.modules, "lerobot.teleoperators.so_leader", None)
    caplog.set_level(logging.ERROR)
    assert SO101FollowerAdapter(port="/dev/null", calibrate_on_connect=False)._do_connect() is False
    assert SO101LeaderAdapter(port="/dev/null")._do_connect() is False
    said = _errors(caplog)
    assert said.count("lerobot is not installed. ") == 2
    if engine == "checkout":
        assert said.count("Install with:  pip install 'monorobot[hf_so101]'") == 2
    else:
        assert "pip install" not in said and "`monorobot start .`" not in said
        assert said.count("`.venv/bin/monorobot` there runs `start` and `robot park` with the driver") == 2


@pytest.mark.parametrize("engine", ["checkout", "apps_engine"])
def test_pepper_without_qi(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, engine: str,
) -> None:
    from monorobot.hal.adapters.softbank_pepper.adapter import PepperAdapter

    request.getfixturevalue(engine)
    monkeypatch.setitem(sys.modules, "qi", None)
    caplog.set_level(logging.ERROR)
    assert PepperAdapter(ip="192.0.2.1")._do_connect() is False
    said = _errors(caplog)
    if engine == "checkout":
        assert "qi (LibQi) is not installed.  Install with:  pip install 'monorobot[softbank_pepper]'" in said
    else:
        assert "pip install" not in said and "qi (LibQi) is not installed.  The command line tool's own Python" in said


@pytest.mark.parametrize("engine", ["checkout", "apps_engine"])
def test_the_usb_devices_without_their_packages(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, engine: str,
) -> None:
    from monorobot.devices.camera import usb as camera_usb
    from monorobot.devices.microphone import usb as microphone_usb
    from monorobot.devices.speaker import usb as speaker_usb

    request.getfixturevalue(engine)
    for module in (camera_usb, microphone_usb, speaker_usb):
        monkeypatch.setattr(module, "_module_available", lambda _name: False)
    monkeypatch.setattr(camera_usb.synthetic, "only_synthetic", lambda: False)
    caplog.set_level(logging.WARNING)
    assert camera_usb.USBCamera.discover() == []
    assert microphone_usb.USBMicrophone.discover() == []
    assert speaker_usb.USBSpeaker.discover() == []
    discovered = _errors(caplog)
    caplog.clear()
    assert microphone_usb.USBMicrophone().connect() is False
    connected = _errors(caplog)
    if engine == "checkout":
        assert "Install with:  pip install 'monorobot[camera]'" in discovered
        assert discovered.count("Install with:  pip install 'monorobot[audio]'") == 2
        assert connected == "sounddevice is not installed. Run:  pip install 'monorobot[audio]'"
    else:
        assert "pip install" not in discovered + connected
        for kind in ("camera", "microphone", "speaker"):
            assert f"`monorobot device add {kind} <name>`" in discovered
        # connect() runs only for a device robot.yaml already names: adding it again is not the step.
        assert "device add" not in connected
        assert connected.startswith("sounddevice is not installed. The command line tool's own Python runs this, "
                                    "without the microphone's packages")


@pytest.mark.parametrize("engine", ["checkout", "apps_engine"])
def test_so101_kinematics_without_its_extra(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, engine: str,
) -> None:
    import importlib.util

    from monorobot.hal import kinematics

    request.getfixturevalue(engine)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(kinematics.KinematicsExtraNotInstalled) as raised:
        kinematics._require_kinematics()
    if engine == "checkout":
        assert str(raised.value).endswith("Install with:  pip install 'monorobot[hf_so101_ik]'")
    else:
        assert "pip install" not in str(raised.value)
        assert 'Add "monorobot[hf_so101_ik]" to the dependencies' in str(raised.value)


@pytest.mark.parametrize("engine", ["checkout", "apps_engine"])
def test_the_al5d_without_pyserial(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, engine: str,
) -> None:
    from monorobot.hal.adapters.lynxmotion_al5d.adapter import SSC32Controller

    request.getfixturevalue(engine)
    monkeypatch.setitem(sys.modules, "serial", None)
    caplog.set_level(logging.ERROR)
    assert SSC32Controller("/dev/null").open() is False
    said = _errors(caplog)
    if engine == "checkout":
        assert said == "pyserial is not installed. Reinstall monorobot:  pip install --force-reinstall monorobot"
    else:
        assert "pip install" not in said and "Install Robot App Store again" in said


@pytest.mark.parametrize("engine", ["checkout", "apps_engine"])
def test_the_franka_without_franky(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, engine: str,
) -> None:
    from monorobot.hal.adapters.franka.adapter import FrankaFR3Adapter

    request.getfixturevalue(engine)
    arm = FrankaFR3Adapter(host="192.0.2.1")

    def no_franky() -> None:
        raise ImportError("franky")

    monkeypatch.setattr(arm, "_this_system", lambda: "Linux")
    monkeypatch.setattr(arm, "_this_machine", lambda: "x86_64")
    monkeypatch.setattr(arm, "_import_franky", no_franky)
    caplog.set_level(logging.ERROR)
    assert arm._do_connect() is False
    said = _errors(caplog)
    if engine == "checkout":
        assert said.endswith("franky-control is not installed. Install monorobot's franka extra, on Linux x86_64 (it "
                             "has no build for any other machine).")
    else:
        assert "pip install" not in said and "Install monorobot's" not in said
        assert said == f"FR3: franky-control is not installed. {install_hints.install_hint('franka')}."


@pytest.mark.parametrize("engine", ["checkout", "apps_engine"])
def test_the_kinova_window_words_without_protobuf(request: pytest.FixtureRequest, engine: str) -> None:
    from monorobot.hal.adapters.kinova_gen3 import adapter as kinova
    from monorobot.hal.adapters.kinova_gen3 import link

    request.getfixturevalue(engine)
    exc = link.KortexError("no protobuf")
    exc.__cause__ = ImportError("protobuf")
    words = kinova.KinovaGen3Adapter(host="192.0.2.1")._session_words(exc)
    if engine == "checkout":
        assert words == kinova.WORDS_NO_PROTOBUF == "Protobuf is not installed: install monorobot's kinova_gen3 extra."
    else:
        assert words.startswith("Protobuf is not installed. The command line tool's own Python")
        assert "extra" not in words


def test_device_scan_under_the_apps_engine(apps_engine: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.cli.main import app as cli_app

    monkeypatch.setitem(sys.modules, "cv2", None)
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    result = CliRunner().invoke(cli_app, ["device", "scan"])
    assert result.exit_code == 0, result.output
    assert "pip install" not in result.output
    assert "so microphones and speakers were skipped. In an app folder" in " ".join(result.output.split())


# "pip install", "install monorobot's X extra", "install the X extra", "Reinstall monorobot".
_EXTRA_WORDS = re.compile(
    r"(?<!uv )pip install|[Ii]nstall (monorobot's |the (pinned )?)?[\w{}.]+ extra|[Rr]einstall monorobot")
# The helper's own checkout words are fine, and so is cli/store.py's step after `pull`, which names no extra.
_HELPERS = {"install_hint", "missing", "core_hint", "scan_hint"}
_NOT_A_HINT = {"install_hints.py", "store.py"}


def _strings_outside_the_helper(tree: ast.Module, source: str) -> list[tuple[int, str]]:
    allowed: set[int] = set()
    checkout_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if name in _HELPERS:
                for kw in node.keywords:
                    if kw.arg == "checkout":
                        allowed.update(id(n) for n in ast.walk(kw.value))
                        checkout_names.update(n.id for n in ast.walk(kw.value) if isinstance(n, ast.Name))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                doc = body[0].value.value
                if isinstance(doc, str) and "source checkout" in doc:
                    allowed.add(id(body[0].value))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in checkout_names
                                                for t in node.targets):
            allowed.update(id(n) for n in ast.walk(node.value))
    found = []
    for node in ast.walk(tree):
        if id(node) in allowed:
            continue
        if isinstance(node, ast.JoinedStr) or (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            text = ast.get_source_segment(source, node) or ""
            if _EXTRA_WORDS.search(" ".join(text.split())):
                found.append((node.lineno, text))
    return found


def test_every_missing_extra_hint_goes_through_the_helper() -> None:
    found = []
    for path in sorted((ROOT / "monorobot").rglob("*.py")):
        if path.name in _NOT_A_HINT or "kinova_sdk" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        for number, _text in _strings_outside_the_helper(ast.parse(source), source):
            found.append(f"{path.relative_to(ROOT)}:{number}")
    assert found == []


def test_the_sweep_finds_words_that_bypass_the_helper() -> None:
    source = ('''X = "Install monorobot's franka extra"\n'''
              '''Y = f"install the {EXTRA} extra"\n'''
              '''Z = "Reinstall monorobot:  pip install --force-reinstall monorobot"\n'''
              '''W = missing("franka", why="w", checkout="Install monorobot's franka extra")\n''')
    assert [line for line, _ in _strings_outside_the_helper(ast.parse(source), source)] == [1, 2, 3]
