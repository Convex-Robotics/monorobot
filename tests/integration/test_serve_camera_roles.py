"""Camera roles over HTTP: the saved map's routes, runs by role and by position, and the recording of a robot camera
an app doesn't use."""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from monorobot.paths import monorobot_home
from monorobot.serve.deps import ServeDeps
from monorobot.serve.runs import RUN_FIELDS
from monorobot.serve.server import EngineServer
from tests.integration import test_serve_clip_job as clip_job
from tests.integration.test_serve_clip_job import ENDED, Opens, _call, _install, _ok, _wait

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups and pipes"),
]

STOP_MS = 300
fake_uv = clip_job.fake_uv
home = clip_job.home
WRIST = {"name": "wrist", "required": True, "description": "on the gripper"}
ENV = {"name": "env", "required": False, "description": "looks at the table"}


@pytest.fixture
def two_fake_cameras(fake_uv: Any, switch_env: Any) -> None:
    switch_env(MONOROBOT_FAKE_CAMERAS="2")


def _follower(server: EngineServer, cameras: list[dict[str, Any]]) -> str:
    follower = _ok(server, "POST", "/v0/robots", {"via": "sim", "type": "sim_so101_follower"})["robot"]["id"]
    _ok(server, "PATCH", f"/v0/robots/{follower}", {"cameras": cameras})
    return follower


def _run(server: EngineServer, body: dict[str, Any]) -> dict[str, Any]:
    run = _ok(server, "POST", "/v0/runs", body)["run"]
    _wait(lambda: _ok(server, "GET", f"/v0/runs/{run['id']}")["run"]["state"] != "starting", timeout=90)
    run = _ok(server, "GET", f"/v0/runs/{run['id']}")["run"]
    assert run["state"] == "running", run
    return run


def _stop_ms(server: EngineServer, run_id: str) -> float:
    began = time.perf_counter()
    _ok(server, "POST", "/v0/stop", {"source": "menu"})
    took = (time.perf_counter() - began) * 1000
    _wait(lambda: _ok(server, "GET", f"/v0/runs/{run_id}")["run"]["state"] in ENDED, timeout=30)
    return took


def _refused(server: EngineServer, method: str, path: str, body: Any = None) -> tuple[int, dict[str, Any]]:
    status, answer = _call(server, method, path, body)
    return status, answer["error"]


@pytest.mark.timeout(120)
def test_the_saved_map_over_http(tmp_path: Path, home: Path) -> None:
    _install(tmp_path, "two_cameras")
    _install(tmp_path, "idle")
    server = EngineServer()
    server.start()
    try:
        assert "camera_roles" in _ok(server, "GET", "/v0/health")["capabilities"]
        apps = {app["name"]: app for app in _ok(server, "GET", "/v0/apps")["apps"]}
        assert (apps["two_cameras"]["cameras"], apps["idle"]["cameras"]) == ([WRIST, ENV], [])
        robot = _follower(server, [{"name": "wrist", "index": 0}, {"name": "top", "index": 1}])
        base = f"/v0/robots/{robot}/app-cameras"

        view = _ok(server, "GET", f"{base}/two_cameras")
        assert view["roles"] == [{**WRIST, "camera": "wrist", "source": "same_name", "present": True},
                                 {**ENV, "camera": None, "source": None, "present": False}]
        assert [c["name"] for c in view["cameras"]] == ["wrist", "top"]
        assert (view["saved"], view["complete"], view["missing"], view["ask"]) == ({}, True, [], ["env"])
        assert _ok(server, "GET", f"{base}/idle")["roles"] == []

        for method, path, body, status, code, info in (
            ("GET", "/v0/robots/nobody/app-cameras/two_cameras", None, 404, "robot_unknown", None),
            ("GET", f"{base}/nothing", None, 404, "not_installed", None),
            ("GET", f"{base}/..", None, 404, None, None),
            ("PATCH", f"{base}/two_cameras", {}, 400, "bad_request", None),
            ("PATCH", f"{base}/two_cameras", {"map": []}, 400, "bad_request", None),
            ("PATCH", f"{base}/two_cameras", {"map": {"side": "top"}}, 400, "bad_request", None),
            ("PATCH", f"{base}/two_cameras", {"map": {"wrist": 3}}, 400, "bad_request", None),
            ("PATCH", f"{base}/two_cameras", {"map": {"wrist": "top", "env": "top"}}, 400, "bad_request", None),
            ("PATCH", f"{base}/two_cameras", {"map": {"env": "gone"}}, 404, "no_camera",
             {"role": "env", "camera": "gone", "reason": "unknown"}),
            ("PATCH", "/v0/robots/nobody/app-cameras/two_cameras", {"map": {}}, 404, "robot_unknown", None),
            ("PATCH", f"{base}/nothing", {"map": {}}, 404, "not_installed", None),
        ):
            got, error = _refused(server, method, path, body)
            assert got == status, (path, body, error)
            if code is not None:
                assert error["code"] == code, (path, body, error)
            assert error.get("info") == info
        assert not (monorobot_home() / "app_cameras.json").exists()

        events, _, _ = server.bus.subscribe(topics=("robots",))
        view = _ok(server, "PATCH", f"{base}/two_cameras", {"map": {"env": "top"}})
        assert [(r["camera"], r["source"]) for r in view["roles"]] == [("wrist", "same_name"), ("top", "saved")]
        assert (view["saved"], view["ask"]) == ({"env": "top"}, [])
        assert _ok(server, "GET", f"{base}/two_cameras") == view
        event = events.next(2.0)
        assert event is not None and event.data == {"event": "app_cameras", "robot_id": robot, "app": "two_cameras",
                                                    "app_cameras": view}
        path = monorobot_home() / "app_cameras.json"
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        assert json.loads(path.read_text())["maps"] == {robot: {"two_cameras": {"env": "top"}}}

        other = _follower(server, [{"name": "wrist", "index": 0}, {"name": "top", "index": 1}])
        answers: list[int] = []

        def put(robot_id: str, n: int) -> None:
            status, _ = _call(server, "PATCH", f"/v0/robots/{robot_id}/app-cameras/two_cameras",
                              {"map": {"env": "top" if n % 2 else None}})
            answers.append(status)

        threads = [threading.Thread(target=put, args=(rid, n)) for n in range(12) for rid in (robot, other)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert answers == [200] * 24
        maps = json.loads(path.read_text())["maps"]
        assert set(maps) == {robot, other} and all(set(m["two_cameras"]) == {"env"} for m in maps.values())

        _ok(server, "DELETE", f"/v0/robots/{other}", {})
        assert set(json.loads(path.read_text())["maps"]) == {robot}
    finally:
        server.stop()


@pytest.mark.timeout(240)
def test_a_run_by_role_and_a_legacy_run_by_position(tmp_path: Path, home: Path, two_fake_cameras: None) -> None:
    _install(tmp_path, "two_cameras")
    server = EngineServer()
    server.start()
    try:
        # The robot's cameras are named the other way round from the app's roles.
        robot = _follower(server, [{"name": "env", "index": 0}, {"name": "wrist", "index": 1}])
        run = _run(server, {"app": "two_cameras", "robot_id": robot, "cameras": {}})
        assert list(run) == list(RUN_FIELDS)
        assert run["camera_rule"] == "roles"
        assert run["cameras"] == [{"name": "wrist", "index": 1, "role": "wrist"},
                                  {"name": "env", "index": 0, "role": "env"}]
        assert (run["cameras_left_out"], run["record_camera"]) == ([], "wrist")
        binding = (monorobot_home() / "runs" / f"{run['id']}.binding.yaml").read_text()
        assert binding.endswith("devices:\n  wrist:\n    kwargs:\n      device_index: 1\n"
                                "  env:\n    kwargs:\n      device_index: 0\n")
        _stop_ms(server, run["id"])

        run = _run(server, {"app": "two_cameras", "robot_id": robot})
        assert run["camera_rule"] == "position"
        assert run["cameras"] == [{"name": "env", "index": 0, "role": "wrist"},
                                  {"name": "wrist", "index": 1, "role": "env"}]
        _stop_ms(server, run["id"])

        _ok(server, "PATCH", f"/v0/robots/{robot}/app-cameras/two_cameras", {"map": {"env": None}})
        run = _run(server, {"app": "two_cameras", "robot_id": robot, "cameras": {}})
        assert run["cameras"] == [{"name": "wrist", "index": 1, "role": "wrist"}]
        assert run["cameras_left_out"] == [{"role": "env", "camera": None, "reason": "none"}]
        lines = [line["text"] for line in _ok(server, "GET", f"/v0/runs/{run['id']}/log")["lines"]]
        assert any("camera env left out: no camera for it" in text for text in lines), lines
        _stop_ms(server, run["id"])

        _ok(server, "PATCH", f"/v0/robots/{robot}/app-cameras/two_cameras", {"map": {"wrist": None}})
        status, error = _refused(server, "POST", "/v0/runs", {"app": "two_cameras", "robot_id": robot,
                                                              "cameras": {}})
        assert (status, error["code"], error["info"]) == (409, "no_camera",
                                                          {"role": "wrist", "camera": None, "reason": "none"})
        status, error = _refused(server, "POST", "/v0/runs", {"app": "two_cameras", "robot_id": robot,
                                                              "cameras": {"wrist": "gone"}})
        assert (status, error["info"]["reason"]) == (409, "unknown")
        status, error = _refused(server, "POST", "/v0/runs", {"app": "two_cameras", "robot_id": robot,
                                                              "cameras": {"wrist": "env"}, "record_camera": "nope"})
        assert (status, error["info"]) == (409, {"role": None, "camera": "nope", "reason": "unknown"})
        for bad in ({"cameras": []}, {"cameras": {"side": "env"}}, {"record_camera": 3}):
            status, error = _refused(server, "POST", "/v0/runs", {"app": "two_cameras", "robot_id": robot, **bad})
            assert (status, error["code"]) == (400, "bad_request"), bad
        run = _run(server, {"app": "two_cameras", "robot_id": robot, "cameras": {"wrist": "env"},
                            "record_camera": "env"})
        # The run gave the camera named env to the wrist, so the env role's namesake is taken: it is left out.
        assert run["cameras"] == [{"name": "env", "index": 0, "role": "wrist"}]
        assert run["cameras_left_out"] == [{"role": "env", "camera": None, "reason": "none"}]
        assert run["record_camera"] == "env"
        _stop_ms(server, run["id"])
        assert _ok(server, "GET", f"/v0/robots/{robot}/app-cameras/two_cameras")["saved"] == {"wrist": None}
    finally:
        server.stop()


@pytest.mark.timeout(240)
def test_a_run_with_no_camera_records_the_camera_it_names_and_never_slows_the_stop(
    tmp_path: Path, home: Path, fake_encoder: None,
) -> None:
    _install(tmp_path, "idle")
    opens = Opens()
    server = EngineServer(deps=ServeDeps(camera_source=opens), clips_dir=home / "Movies" / "Robot App Store")
    server.start()
    try:
        robot = _follower(server, [{"name": "top", "index": 0}])

        run = _run(server, {"app": "idle", "robot_id": robot})
        assert (run["cameras"], run["record_camera"]) == ([], None)
        time.sleep(1.0)
        assert _ok(server, "GET", "/v0/recordings")["recordings"] == [] and opens.calls == []
        _stop_ms(server, run["id"])

        run = _run(server, {"app": "idle", "robot_id": robot, "record_camera": "top"})
        assert (run["cameras"], run["record_camera"]) == ([], "top")
        _wait(lambda: any(r["run_id"] == run["id"] and r["to_ms"] >= 3000
                          for r in _ok(server, "GET", "/v0/recordings")["recordings"]), timeout=30)
        rec = _ok(server, "GET", f"/v0/recordings/{run['id']}")["recording"]
        assert (rec["camera"], rec["state"], rec["problem"], rec["width"]) == ("top", "recording", None, 640)
        assert opens.calls == [0]
        assert server.cameras.in_use() == {0: run["id"]}
        status, error = _refused(server, "POST", "/v0/cameras/scan", {})
        assert (status, error["code"]) == (409, "camera_in_use")
        took = _stop_ms(server, run["id"])
        assert took < STOP_MS, took
        _wait(lambda: _ok(server, "GET", f"/v0/recordings/{run['id']}")["recording"]["state"] == "ended", timeout=20)
        ended = _ok(server, "GET", f"/v0/recordings/{run['id']}")["recording"]
        assert ended["problem"] is None and ended["to_ms"] >= 3000

        _ok(server, "PATCH", "/v0/video", {"record_runs": False})
        calls = len(opens.calls)
        run = _run(server, {"app": "idle", "robot_id": robot, "record_camera": "top"})
        time.sleep(1.0)
        assert server.cameras.in_use() == {} and len(opens.calls) == calls
        assert run["id"] not in {r["run_id"] for r in _ok(server, "GET", "/v0/recordings")["recordings"]}
        _stop_ms(server, run["id"])

        status, error = _refused(server, "POST", "/v0/runs", {"app": "idle", "robot_id": robot,
                                                              "record_camera": "side"})
        assert (status, error["code"], error["info"]) == (409, "no_camera",
                                                          {"role": None, "camera": "side", "reason": "unknown"})
    finally:
        server.stop()
