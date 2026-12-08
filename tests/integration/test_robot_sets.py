"""A two-arm SO-101 set made in serve from two single arms, run, stopped and put down, on fake LeRobot buses.

Nothing opens a serial port: the set driver is built in this process from the run settings file.
"""


from __future__ import annotations

import http.client
import json
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.hf_so101 import SO101BimanualAdapter
from monorobot.packaging.envs import AppEnv
from monorobot.packaging.install import INSTALL_RECORD
from monorobot.packaging.manifest import Compat, Manifest
from monorobot.paths import apps_root
from monorobot.sdk.app_config import AppConfig
from monorobot.sdk.bindings import apply_run_settings, load_run_settings
from monorobot.serve.deps import ServeDeps
from monorobot.serve.run_plan import plan_run, write_run_settings
from monorobot.serve.runs import stored_after
from monorobot.serve.server import EngineServer
from tests.robots import fake_lerobot
from tests.robots.record import Recorder
from tests.unit.feetech_fakes import follower
from tests.unit.usb_fakes import FakeComports, FakeProber, past_the_interlock

pytestmark = [pytest.mark.integration, pytest.mark.timeout(60)]

START = 1_791_800_000_000
READY = AppEnv("ready", key="0123456789ab", built_at=START)
LEFT_SERIAL, RIGHT_SERIAL = "5B3D050214", "5A7A017927"
SET_ID = f"usb-set-{LEFT_SERIAL}"
NEAR = [0.02, -0.02, 0.03, 0.01, -0.01]


def _call(server: EngineServer, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=15)
    try:
        headers = {"Host": server.host_header, "Authorization": f"Bearer {server.token}"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def _ok(server: EngineServer, method: str, path: str, body: Any = None) -> Any:
    status, answer = _call(server, method, path, body)
    assert status == 200, answer
    return answer


def _install(name: str, slug: str) -> Path:
    folder = apps_root() / name
    folder.mkdir(parents=True)
    Manifest(name=name, version="0.1.0", compat=Compat(robots=[slug], python=">=3.12", monorobot=">=0.2.0")).save(
        folder / "manifest.json")
    (folder / "main.py").write_text("from monorobot import App\n")
    (folder / "robot.yaml").write_text(f"robot:\n  type: {slug}\n")
    (folder / INSTALL_RECORD).write_text(json.dumps({
        "schema": "monorobot-install/1", "source": "store", "owner": "convex-robotics", "version": "0.1.0",
        "via": "app",
    }))
    return folder


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[types.SimpleNamespace]:
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    for name in ("HF_LEROBOT_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    past_the_interlock(monkeypatch, "monorobot.serve.run_plan")
    monkeypatch.setattr("monorobot.serve.server.switches",
                        types.SimpleNamespace(sim_only=lambda: False, usb_watch_enabled=lambda: False))
    folder = tmp_path / "dev"
    folder.mkdir()
    comports, prober = FakeComports(folder), FakeProber()
    left = comports.plug("cu.usbmodem5B3D0502141", serial=LEFT_SERIAL, location="20-1.2").device
    right = comports.plug("cu.usbmodem5A7A0179271", serial=RIGHT_SERIAL, location="20-1.3").device
    prober.boards.update({left: follower(), right: follower()})
    deps = ServeDeps(clock_ms=lambda: START, comports=comports, open_serial=prober.open_serial,
                     driver_env=lambda family: READY, camera_names=lambda fresh=False: [], camera_scan=lambda **_: [])
    server = EngineServer(deps=deps)
    server.start()
    try:
        yield types.SimpleNamespace(server=server, left=left, right=right, prober=prober, tmp_path=tmp_path)
    finally:
        server.stop()


def test_a_set_is_made_run_stopped_and_put_down(world: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    server = world.server
    for port in (world.left, world.right):
        _ok(server, "POST", "/v0/robots", {"via": "usb", "port": port, "type": "hf_so101_follower"})
    made = _ok(server, "POST", "/v0/robots", {
        "via": "usb", "type": "hf_so101_bimanual", "ports": {"left_port": world.left, "right_port": world.right},
        "absorb": [f"usb-{LEFT_SERIAL}", f"usb-{RIGHT_SERIAL}"]})["robot"]
    assert (made["id"], made["state"]) == (SET_ID, "ready")

    folder = _install("pair", "hf_so101_bimanual")
    plan = plan_run("pair", SET_ID, robots=server.robots, port_free=lambda device: True,
                    probe_role=lambda robot: None, envs=lambda name: READY, run_id="r_0123456789ab")
    config = AppConfig.load(folder / "robot.yaml")
    effective = apply_run_settings(config, load_run_settings(write_run_settings(plan)),
                                   app_robots=["hf_so101_bimanual"])
    kwargs = effective.robot.kwargs
    assert (kwargs["left_port"], kwargs["right_port"]) == (world.left, world.right)
    assert (kwargs["left_robot_id"], kwargs["right_robot_id"]) == (f"usb-{LEFT_SERIAL}", f"usb-{RIGHT_SERIAL}")

    recorder = Recorder(fake_lerobot.moves)
    arms = {port: fake_lerobot.new_arm(recorder) for port in (world.left, world.right)}
    fake_lerobot.install(monkeypatch, arms[world.left], kinematics=False, by_port=arms)
    robot = SO101BimanualAdapter(**kwargs)
    assert robot.connect() is True
    # Each arm took its own calibration id: the packaged default, copied under it.
    calibration = world.tmp_path / "calibration" / "robots" / "so_follower"
    assert sorted(p.name for p in calibration.iterdir()) == sorted(
        [f"usb-{LEFT_SERIAL}.json", f"usb-{RIGHT_SERIAL}.json"])
    assert robot.move_joints(NEAR + NEAR) is True
    stop_at = len(recorder.sent)
    robot.emergency_stop()
    robot.disconnect()
    after = recorder.since(stop_at)
    assert not [s for s in after if s.what == "disable_torque"]
    assert all(all(arm.torque.values()) for arm in arms.values())
    held = stored_after([plan.robot], "stopped", spawned=True, ran=True, ends={"main": robot.exit_effect or ""})
    assert held == {SET_ID: "holding"}
    server.robots.store.update(SET_ID, state="holding", state_since=START)
    server.robots.refresh(SET_ID)
    assert _ok(server, "GET", f"/v0/robots/{SET_ID}")["robot"]["state"] == "holding"

    world.prober.boards[world.left] = {}
    status, answer = _call(server, "POST", f"/v0/robots/{SET_ID}/released-by-hand",
                           {"confirm": True, "how": "power_off"})
    assert (status, answer["error"]["code"], answer["error"]["info"]["setting"]) == (409, "motors_answer", "right_port")
    world.prober.boards[world.right] = {}
    put_down = _ok(server, "POST", f"/v0/robots/{SET_ID}/released-by-hand", {"confirm": True, "how": "power_off"})
    assert put_down["robot"]["state"] == "ready"
    assert server.robots.store.get(SET_ID).state == "rest"
