"""The run report: the App writes it once the robot and its peers are up, when serve asks.

``MONOROBOT_SERVE_REPORT`` names the file.
"""

from __future__ import annotations

import json
import logging
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from monorobot.sdk.app import RUN_REPORT_SCHEMA, SERVE_REPORT_ENV, App
from monorobot.sdk.app_config import AppConfig

pytestmark = pytest.mark.timeout(30)

SHM = {"shm_name": "mr_wrist_5132", "slot_shape": [480, 640, 3], "slot_dtype": "uint8", "num_slots": 3}


class _Device:
    def __init__(self, pid: int | None) -> None:
        self.pid = pid

    def get_metadata(self) -> dict[str, Any]:
        endpoints = {"cmd": "tcp://127.0.0.1:61005", "notify": "tcp://127.0.0.1:61006", "shm": SHM}
        return {"kind": "camera", "isolated": True, "pid": self.pid, "endpoints": endpoints}


class _Isolated:
    def __init__(self, robot_type: str, pid: int, port: int) -> None:
        self.type = robot_type
        self.pid = pid
        self.port = port
        self.devices: dict[str, Any] = {}
        self.latched = False

    def process_info(self) -> dict[str, Any]:
        return {"pid": self.pid, "cmd": f"tcp://127.0.0.1:{self.port}", "tel": f"tcp://127.0.0.1:{self.port + 1}"}

    def close(self) -> None:
        pass

    def emergency_stop(self) -> None:
        pass

    def stop_and_latch(self, timeout_s: float | None = None) -> None:
        self.latched = True


class _InProcess:
    def __init__(self, robot_type: str) -> None:
        self.type = robot_type

    def connect(self) -> bool:
        return True

    def disconnect(self) -> None:
        pass

    def emergency_stop(self) -> None:
        pass

    def process_info(self) -> dict[str, Any]:
        raise AssertionError("an in-process robot's own methods are never asked for the report")


@pytest.fixture
def robots(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    built: dict[str, Any] = {}

    def load_adapter(robot_name: str, *, isolate: bool = False, **_kwargs: Any) -> Any:
        if not isolate:
            robot = _InProcess(robot_name)
        else:
            robot = _Isolated(robot_name, pid=5130 + len(built), port=61001 + 2 * len(built))
            if robot_name == "main_arm":
                robot.devices = {"wrist": _Device(5132)}
        built[robot_name] = robot
        return robot

    monkeypatch.setattr("monorobot.hal.registry.load_adapter", load_adapter)
    return built


def _config(*, isolate: bool = True) -> AppConfig:
    return AppConfig.from_dict({
        "rate_hz": 200,
        "robot": {"type": "main_arm", "isolate": isolate},
        "also_uses": [{"name": "leader", "type": "lead_arm", "isolate": isolate}],
    })


class _Reads(App):
    def setup(self) -> None:
        target = os.environ.get(SERVE_REPORT_ENV)
        self.report = json.loads(Path(target).read_text()) if target and Path(target).exists() else None
        self.finish()


def test_the_report_names_each_process_and_endpoint(
    robots: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = tmp_path / "runs" / "r_0123456789ab.report.json"
    monkeypatch.setenv(SERVE_REPORT_ENV, str(report))
    app = _Reads(_config())
    assert app.run() == 0

    assert app.report == {
        "schema": RUN_REPORT_SCHEMA,
        "app_pid": os.getpid(),
        "robot": {"role": "main", "type": "main_arm", "pid": 5130,
                  "cmd": "tcp://127.0.0.1:61001", "tel": "tcp://127.0.0.1:61002"},
        "peers": {"leader": {"type": "lead_arm", "pid": 5131,
                             "cmd": "tcp://127.0.0.1:61003", "tel": "tcp://127.0.0.1:61004"}},
        "devices": {"wrist": {"pid": 5132, "shm": SHM}},
    }
    assert stat.S_IMODE(report.stat().st_mode) == 0o600
    # The run's end file sits next to the report.
    assert sorted(p.name for p in report.parent.iterdir()) == ["r_0123456789ab.end.json", report.name]


def test_robots_in_this_process_have_no_process_of_their_own(
    robots: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(SERVE_REPORT_ENV, str(tmp_path / "report.json"))
    app = _Reads(_config(isolate=False))
    assert app.run() == 0
    none = {"pid": None, "cmd": None, "tel": None}
    assert app.report is not None
    assert app.report["robot"] == {"role": "main", "type": "main_arm", **none}
    assert app.report["peers"] == {"leader": {"type": "lead_arm", **none}}
    assert app.report["devices"] == {}


def test_without_the_variable_nothing_is_written(robots: dict[str, Any], tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SERVE_REPORT_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    app = _Reads(_config())
    assert app.run() == 0
    assert app.report is None and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("watched", [True, False])
def test_a_report_that_cant_be_written_fails_the_start_with_every_robot_holding(
    robots: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    watched: bool,
) -> None:
    """The report is how serve reaches each driver, so an app whose report cannot be written never runs."""
    import threading

    monkeypatch.setattr(App, "stdin_watched", threading.Event())
    if watched:
        App.stdin_watched.set()                                     # what watch_stdin() sets
    report = tmp_path / "runs" / "report.json"
    report.mkdir(parents=True)                      # a folder where the report goes; its end file is fine
    monkeypatch.setenv(SERVE_REPORT_ENV, str(report))
    app = _Reads(_config())
    with caplog.at_level(logging.ERROR, logger="monorobot.sdk.app"):
        assert app.run() == 1
    assert not hasattr(app, "report")                              # setup() never ran
    assert isinstance(app.error, RuntimeError)
    assert any("could not write the run report" in m for m in caplog.messages)
    assert [robots[name].latched for name in ("main_arm", "lead_arm")] == [True, True]


class _Connects(_InProcess):
    connects: list[str] = []

    def connect(self) -> bool:
        _Connects.connects.append(self.type)
        return True


def test_no_robot_starts_when_the_runs_end_file_cant_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Serve reads a missing end file as "no robot began its start", so an app that cannot write it starts none."""
    built: list[str] = []

    def load_adapter(robot_name: str, **_kwargs: Any) -> Any:
        built.append(robot_name)
        return _Connects(robot_name)

    monkeypatch.setattr("monorobot.hal.registry.load_adapter", load_adapter)
    monkeypatch.setattr(_Connects, "connects", [])
    (tmp_path / "runs").write_text("")                                 # a file where the folder should be
    monkeypatch.setenv(SERVE_REPORT_ENV, str(tmp_path / "runs" / "r_0123456789ab.report.json"))
    app = _Reads(_config(isolate=False))
    with caplog.at_level(logging.WARNING, logger="monorobot.sdk.app"):
        assert app.run() == 1
    assert (built, _Connects.connects) == ([], [])
    assert not hasattr(app, "report")                                  # setup() never ran
    said = [m for m in caplog.messages if "end file" in m]
    assert said[-1] == "App: could not write the run's end file, so no robot was started"
    assert (tmp_path / "runs").is_file()

    (tmp_path / "runs").unlink()
    assert _Reads(_config(isolate=False)).run() == 0
    assert _Connects.connects == ["main_arm", "lead_arm"]


def test_the_report_is_written_once_after_the_peers_and_before_setup(
    robots: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot import fileio

    events: list[Any] = []
    write = fileio.write_private_atomic

    def recording(path: Path | str, data: bytes | str, mode: int = 0o600) -> Path:
        if Path(path).name == "report.json":            # not the run's end file, written as robots come and go
            events.append(("report", sorted(robots)))
        return write(path, data, mode)

    class _Ticks(App):
        def setup(self) -> None:
            events.append("setup")

        def loop(self) -> None:
            if self.tick >= 3:
                self.finish()

    monkeypatch.setattr(fileio, "write_private_atomic", recording)
    monkeypatch.setenv(SERVE_REPORT_ENV, str(tmp_path / "report.json"))
    assert _Ticks(_config()).run() == 0
    assert events == [("report", ["lead_arm", "main_arm"]), "setup"]


def test_an_optional_peer_that_did_not_start_is_not_in_the_report(
    robots: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    from monorobot.hal import registry

    build = registry.load_adapter

    def load_adapter(robot_name: str, **kwargs: Any) -> Any:
        if robot_name == "lead_arm":
            raise RuntimeError("the leader is unplugged")
        return build(robot_name, **kwargs)

    monkeypatch.setattr("monorobot.hal.registry.load_adapter", load_adapter)
    monkeypatch.setenv(SERVE_REPORT_ENV, str(tmp_path / "report.json"))
    config = AppConfig.from_dict({
        "rate_hz": 200,
        "robot": {"type": "main_arm", "isolate": True},
        "also_uses": [{"name": "leader", "type": "lead_arm", "required": False, "isolate": True}],
    })
    app = _Reads(config)
    with caplog.at_level(logging.WARNING):
        assert app.run() == 0
    assert app.report is not None
    assert app.report["robot"]["pid"] == 5130 and app.report["peers"] == {}
    assert "leader not found, running without it (the leader is unplugged)" in caplog.messages


def test_a_relative_report_path_is_under_the_monorobot_home(
    robots: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.paths import monorobot_home

    app_folder = tmp_path / "apps" / "teleop"      # monorobot start runs the app in its folder
    app_folder.mkdir(parents=True)
    monkeypatch.chdir(app_folder)
    monkeypatch.setenv(SERVE_REPORT_ENV, "runs/r_0123456789ab.report.json")
    assert _Reads(_config()).run() == 0

    report = monorobot_home() / "runs" / "r_0123456789ab.report.json"
    assert json.loads(report.read_text())["schema"] == RUN_REPORT_SCHEMA
    assert stat.S_IMODE(report.stat().st_mode) == 0o600
    assert list(app_folder.iterdir()) == []


def test_the_app_docstring_says_where_an_app_keeps_its_data() -> None:
    assert "MONOROBOT_APP_DATA" in (App.__doc__ or "")
