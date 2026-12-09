"""NAO 6 in its own driver process, on a NAO stand-in that writes each NAOqi call the driver makes to a file."""


from __future__ import annotations

import json
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.aldebaran_nao import NaoAdapter
from monorobot.hal.registry import RegistrationError, get_ports, list_robots, load_adapter, register_adapter
from monorobot.hal.rpc_protocol import LATCHED_ERROR
from tests.robots.fake_nao import FakeNao, moves
from tests.robots.record import Recorder, Sent
from tests.waiting import until

pytestmark = [pytest.mark.integration, pytest.mark.timeout(60)]


class _FileRecorder(Recorder):
    def __init__(self, path: str) -> None:
        super().__init__(moves)
        self._path = path

    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None, *,
            moves: bool | None = None) -> Sent:
        sent = super().add(channel, what, args, kwargs, moves=moves)
        with open(self._path, "a", encoding="utf-8") as out:
            out.write(json.dumps([channel, what, list(args), kwargs or {}], default=str) + "\n")
        return sent


class RecordedNao(NaoAdapter):
    def __init__(self, *, calls_path: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._calls_path = calls_path

    def _do_connect(self) -> bool:
        sys.modules["qi"] = FakeNao(_FileRecorder(self._calls_path)).module()
        return super()._do_connect()


try:
    register_adapter("recorded_nao", RecordedNao, cmd_port=6461, tel_port=6462)
except RegistrationError:
    # Only a second import of this module may find the name taken; a port clash must fail loudly.
    if "recorded_nao" not in list_robots() or get_ports("recorded_nao") != (6461, 6462):
        raise


def _calls(path: Path) -> list[tuple[str, str, list]]:
    if not path.exists():
        return []
    return [(channel, what, args) for channel, what, args, _kwargs in
            (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())]


def _names(path: Path) -> list[str]:
    return [what for _channel, what, _args in _calls(path)]


def _wait_for(path: Path, name: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if name in _names(path):
            return
        time.sleep(0.05)
    raise AssertionError(f"NAO was never sent {name}: {_names(path)}")


@pytest.fixture
def nao(tmp_path: Path, switch_env):
    switch_env(MONOROBOT_SIM_ONLY=None)
    calls = tmp_path / "naoqi.jsonl"
    proxy = load_adapter("recorded_nao", isolate=True, ip="192.0.2.1", calls_path=str(calls))
    try:
        yield proxy, calls
    finally:
        proxy.close()


def test_it_walks_plays_reads_and_crouches_at_the_end(nao) -> None:
    proxy, path = nao
    assert proxy.is_connected() is True
    frame = proxy.get_telemetry()
    assert frame["robot"] == "aldebaran_nao6" and len(frame["joints"]) == 10
    assert proxy.get_left_arm()["joint_positions"] == pytest.approx([0.01, 0.02, 0.03, 0.04, 0.05])
    assert proxy.get_state() == {"fsm_id": None, "fsm_mode": None, "walking_allowed": True, "battery_pct": 80.0}
    proxy.move_base(0.08, 0.0, 0.0)
    assert proxy.gesture("hello") is True
    proxy.close()
    calls = _calls(path)
    names = [what for _channel, what, _args in calls]
    assert names.index("setMoveArmsEnabled") < names.index("wakeUp") < names.index("moveTo")
    walks = [args for _channel, what, args in calls if what == "moveTo"]
    assert walks == [[0.08, 0.0, 0.0]]
    assert names[-2:] == ["stopMove", "rest"]


def test_a_stop_from_the_window_latches_and_the_end_still_crouches(nao) -> None:
    proxy, path = nao
    proxy.move_base(0.05, 0.0, 0.0)
    proxy.stop_and_latch()
    with pytest.raises(RuntimeError, match=LATCHED_ERROR):
        proxy.move_base(0.05, 0.0, 0.0)
    _wait_for(path, "stopMove")
    proxy.close()
    names = _names(path)
    after_stop = names[names.index("stopMove"):]
    assert names.count("moveTo") == 1
    assert after_stop[-1] == "rest" and set(after_stop) == {"stopMove", "rest"}
    assert not {"killAll", "killMove", "killTasksUsingResources", "setStiffnesses", "goToPosture"} & set(after_stop)


def test_a_second_ctrl_c_stops_walking_and_the_end_crouches(nao) -> None:
    proxy, path = nao
    proxy.move_base(0.05, 0.0, 0.0)
    proxy.emergency_stop()
    _wait_for(path, "stopMove")
    proxy.close()
    names = _names(path)
    assert names[-1] == "rest"
    assert not {"killAll", "killMove", "killTasksUsingResources", "setStiffnesses"} & set(names)


def test_the_driver_reads_nao_ten_times_a_second(nao) -> None:
    proxy, _path = nao
    assert proxy._supervisor.tel_hz == NaoAdapter.TELEMETRY_HZ == 10.0


def test_the_longest_walk_to_a_point_fits_inside_the_call_timeout(nao) -> None:
    proxy, _path = nao
    walk = NaoAdapter.CAPABILITIES["walk"]
    longest = walk["navigate_m"][1] / (NaoAdapter.NAVIGATE_SPEED_SHARE * walk["vx"][1])
    assert proxy._rpc_timeout_s == NaoAdapter.RPC_TIMEOUT_S >= longest + 10.0


def test_a_walk_to_a_point_crosses_the_process_line_with_goals_adding_up_to_its_distance(nao) -> None:
    proxy, path = nao
    assert proxy.navigate_to(0.1, 0.0) is True
    goals = [args for _channel, what, args in _calls(path) if what == "moveTo"]
    assert len(goals) >= 2 and sum(math.hypot(x, y) for x, y, _t in goals) <= 0.1 + 1e-9


def test_a_driver_killed_mid_walk_left_at_most_one_tick_sent(nao) -> None:
    proxy, path = nao
    walker = threading.Thread(target=lambda: _quietly(proxy.navigate_to, 1.0, 0.0), daemon=True)
    walker.start()
    _wait_for(path, "moveTo")
    until(lambda: _names(path).count("moveTo") >= 2, "a second goal, sent after one tick")   # about 1 s
    pid = proxy._supervisor.proc.pid
    os.kill(pid, signal.SIGKILL)
    proxy._supervisor.proc.wait(5.0)
    sent = len(_calls(path))
    time.sleep(0.5)
    assert len(_calls(path)) == sent
    goals = [args for _channel, what, args in _calls(path) if what == "moveTo"]
    tick = NaoAdapter.WALK_TICK_S * NaoAdapter.NAVIGATE_SPEED_SHARE * NaoAdapter.CAPABILITIES["walk"]["vx"][1]
    assert len(goals) >= 2 and all(math.hypot(x, y) <= tick + 1e-9 for x, y, _t in goals)
    walker.join(10.0)


def _quietly(call, *args) -> None:
    try:
        call(*args)
    except Exception:  # noqa: BLE001 - the driver was killed under this call
        pass
