"""One OpenCV per app environment: the desktop app's payload leaves out every PyPI OpenCV build that bundles
FFmpeg, and ``cv2`` comes from the provided headless wheel."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
import yaml

from monorobot.cli.init import init_project
from monorobot.packaging import constraints, envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.envs import (
    PROVIDED_OPENCV,
    SAME_CV2,
    EnvBuildFailed,
    build_env,
    excluded_opencv,
    refused_opencv,
    requirements_for,
)
from monorobot.packaging.install import install_mrbot
from monorobot.packaging.manifest import Compat, Manifest
from monorobot.words import this_computer
from tests.unit.fake_uv import FakeUv, write_fake_uv

pytestmark = pytest.mark.unit

PAYLOAD_EXCLUDES = [
    "opencv-python", "opencv-contrib-python", "opencv-contrib-python-headless", "opencv-python-rolling",
    "opencv-python-headless-rolling", "opencv-contrib-python-rolling", "opencv-contrib-python-headless-rolling",
]
PAYLOAD_OVERRIDES = ["opencv-python; sys_platform == 'never'"] + [
    f"{name}; sys_platform == 'never'" for name in PAYLOAD_EXCLUDES[1:]
]


@pytest.fixture(autouse=True)
def _engine_env(monkeypatch: pytest.MonkeyPatch):
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    envs.reset_marks()
    yield
    envs.reset_marks()


@pytest.fixture
def payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(constraints, "override_lines", lambda: list(PAYLOAD_OVERRIDES))


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeUv:
    fake = write_fake_uv(tmp_path / "fake-uv")
    monkeypatch.setenv(envs.UV_ENV, str(fake.path))
    return fake


def _project(tmp_path: Path, deps: list[str], *, robot: str = "sim_so101_follower") -> Path:
    project = init_project("pick", parent=tmp_path / "src")
    py = project / "pyproject.toml"
    text = py.read_text(encoding="utf-8")
    start = text.index("dependencies = [")
    end = text.index("\n]\n", start) + 2
    py.write_text(text[:start] + "dependencies = " + json.dumps(deps) + text[end:], encoding="utf-8")
    robot_yaml = project / "robot.yaml"
    config = yaml.safe_load(robot_yaml.read_text())
    config["robot"] = {"type": robot, "isolate": True, "kwargs": {}}
    robot_yaml.write_text(yaml.safe_dump(config))
    return project


def _manifest() -> Manifest:
    return Manifest(name="pick", version="0.1.0", compat=Compat(robots=[], python=">=3.12"))


def test_the_engines_own_overrides_leave_out_opencv_python_only_and_refuse_nothing() -> None:
    assert excluded_opencv() == frozenset({"opencv-python"})
    assert refused_opencv() == frozenset()


def test_the_payloads_overrides_leave_out_every_ffmpeg_build_and_refuse_only_the_contrib_ones(payload: None) -> None:
    assert excluded_opencv() == frozenset(PAYLOAD_EXCLUDES)
    assert PROVIDED_OPENCV not in excluded_opencv()
    assert refused_opencv() == frozenset({
        "opencv-contrib-python", "opencv-contrib-python-headless", "opencv-contrib-python-rolling",
        "opencv-contrib-python-headless-rolling",
    })
    assert SAME_CV2 == frozenset({"opencv-python", "opencv-python-rolling", "opencv-python-headless-rolling"})


def test_lines_that_leave_nothing_out_are_not_exclusions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(constraints, "override_lines", lambda: [
        "opencv-contrib-python==4.13.0.92",                          # a pin, not an exclusion
        "opencv-python-headless; sys_platform == 'never'",           # the one it provides: never refused
        "cmake ; sys_platform == 'never'",                           # not an OpenCV
        "not a requirement ;;",
        'opencv-python-rolling; sys_platform == "never"',            # either quote
    ])
    assert excluded_opencv() == frozenset({"opencv-python-rolling"})


@pytest.mark.parametrize("line", [
    "opencv-contrib-python", "opencv-contrib-python>=4.9", "OpenCV_Contrib_Python==4.13.0.92",
    "opencv-contrib-python-headless", "opencv-contrib-python-rolling", "opencv-contrib-python-headless-rolling[x]>=4",
])
def test_an_apps_own_line_on_a_contrib_build_is_refused_naming_it(tmp_path: Path, payload: None, line: str) -> None:
    with pytest.raises(EnvBuildFailed) as excinfo:
        requirements_for(_project(tmp_path, ["monorobot", "numpy", line]), _manifest())
    asked = line.split("[")[0].split(">")[0].split("=")[0]
    assert excinfo.value.reason == "bad_requirement"
    assert excinfo.value.package == asked
    assert str(excinfo.value) == (
        f"this app asks for {asked}, which Robot App Store doesn't provide on {this_computer()}; "
        "use opencv-python-headless"
    )


def test_the_words_the_window_shows(tmp_path: Path, payload: None) -> None:
    with pytest.raises(EnvBuildFailed) as excinfo:
        requirements_for(_project(tmp_path, ["opencv-contrib-python"]), _manifest())
    said = str(excinfo.value)
    assert "this app asks for opencv-contrib-python, which Robot App Store doesn't provide on this " in said
    assert str(excinfo.value).endswith("; use opencv-python-headless")


@pytest.mark.parametrize("payload_on", [True, False])
@pytest.mark.parametrize("line", ["opencv-python", "opencv-python>=4.8", "OpenCV-Python-Rolling",
                                  "opencv-python-headless-rolling==4.13.0.20250101"])
def test_an_apps_own_opencv_python_line_is_kept_and_gets_the_headless_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload_on: bool, line: str,
) -> None:
    if payload_on:
        monkeypatch.setattr(constraints, "override_lines", lambda: list(PAYLOAD_OVERRIDES))
    req = requirements_for(_project(tmp_path, ["monorobot", line]), _manifest())
    assert req.lines == (line,)
    left_out = line.split(">")[0].split("=")[0].lower() in excluded_opencv()
    assert ("camera" in req.extras) == left_out
    if left_out:
        assert any(path.name == "constraints-camera.txt" for path in req.constraints)


def test_the_provided_opencv_and_a_line_for_another_platform_pass(tmp_path: Path, payload: None) -> None:
    req = requirements_for(_project(tmp_path, [
        "opencv-python-headless>=4.9", 'opencv-contrib-python; sys_platform == "nowhere"',
    ]), _manifest())
    assert req.lines[0] == "opencv-python-headless>=4.9"
    assert len(req.lines) == 2


def test_a_refused_opencv_line_fails_the_build_before_uv_runs(tmp_path: Path, payload: None, fake_uv: FakeUv) -> None:
    path, manifest = install_mrbot(build_mrbot(_project(tmp_path, ["monorobot", "opencv-contrib-python"]),
                                               author_handle="acme"), force=True)
    with pytest.raises(EnvBuildFailed) as excinfo:
        build_env(manifest.name, path)
    assert (excinfo.value.reason, excinfo.value.package) == ("bad_requirement", "opencv-contrib-python")
    assert fake_uv.calls() == []


def _metadata(name: str, version: str, *requires: str) -> tuple[str, str]:
    lines = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}",
             *(f"Requires-Dist: {r}" for r in requires), "", "A long description. Requires-Dist: opencv-python"]
    return f"lib/python3.12/site-packages/{name.replace('-', '_')}-{version}.dist-info/METADATA", "\n".join(lines)


def _left_out(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "left out" in r.getMessage()]


def test_what_was_left_out_and_for_whom_is_logged_once(
    tmp_path: Path, payload: None, fake_uv: FakeUv, caplog: pytest.LogCaptureFixture,
) -> None:
    fake_uv.configure(install_files=dict([
        _metadata("vision-kit", "1.0", "numpy>=1", "opencv-contrib-python>=4.8"),
        _metadata("unitree-sdk2py", "1.0", "opencv-python"),
        _metadata("plotter", "2.0", 'opencv-python-rolling; extra == "gui"', "numpy"),    # only for an extra
        _metadata("numpy", "2.0"),
        _metadata(PROVIDED_OPENCV, "4.13.0.92", "numpy>=2"),
    ]))
    path, manifest = install_mrbot(build_mrbot(_project(tmp_path, ["monorobot", "numpy", "opencv-python>=4.8"]),
                                               author_handle="acme"), force=True)
    lines: list[str] = []
    with caplog.at_level(logging.INFO, logger="monorobot.envs"):
        assert build_env(manifest.name, path, log=lines.append).state == "ready"
    said = _left_out(caplog)
    assert said == [
        "pick: left out opencv-python (asked for by the app, unitree_sdk2py): cv2 comes from opencv-python-headless "
        "instead, the same module; left out opencv-contrib-python (asked for by vision_kit), which Robot App Store "
        f"doesn't provide on {this_computer()}: its contrib modules won't import"
    ]
    assert [line for line in lines if "left out" in line] == [said[0].removeprefix("pick: ")]


def test_an_env_without_the_headless_wheel_says_it_has_no_cv2(
    tmp_path: Path, payload: None, fake_uv: FakeUv, caplog: pytest.LogCaptureFixture,
) -> None:
    fake_uv.configure(install_files=dict([_metadata("unitree-sdk2py", "1.0", "opencv-python")]))
    path, manifest = install_mrbot(build_mrbot(_project(tmp_path, ["monorobot"]), author_handle="acme"), force=True)
    with caplog.at_level(logging.INFO, logger="monorobot.envs"):
        assert build_env(manifest.name, path).state == "ready"
    assert _left_out(caplog) == [
        "pick: left out opencv-python (asked for by unitree_sdk2py): this env has no cv2: the app can ask for "
        "opencv-python-headless"
    ]


def test_nothing_is_logged_when_no_dependency_asks_for_a_left_out_opencv(
    tmp_path: Path, payload: None, fake_uv: FakeUv, caplog: pytest.LogCaptureFixture,
) -> None:
    fake_uv.configure(install_files=dict([_metadata("numpy", "2.0"), _metadata("cam", "1.0", PROVIDED_OPENCV)]))
    path, manifest = install_mrbot(build_mrbot(_project(tmp_path, ["monorobot"]), author_handle="acme"), force=True)
    with caplog.at_level(logging.INFO, logger="monorobot.envs"):
        assert build_env(manifest.name, path).state == "ready"
    assert not [r for r in caplog.records if "left out" in r.getMessage()]
