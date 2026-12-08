"""A Kinova Gen3 in its own driver process and the park helper's Lower, on a local stand-in for the Kortex API
server that records everything the driver sends it.
"""

from __future__ import annotations

import json
import math
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("google.protobuf")

from monorobot.detect.store import StoredRobot  # noqa: E402
from monorobot.hal.adapters.kinova_gen3.adapter import GEN3_6DOF, GEN3_7DOF, KinovaGen3Adapter  # noqa: E402
from monorobot.hal.park import EXIT_STOPPED  # noqa: E402
from monorobot.hal.registry import (  # noqa: E402
    RegistrationError,
    get_adapter_class,
    get_ports,
    list_robots,
    load_adapter,
    register_adapter,
)
from monorobot.hal.rpc_protocol import LATCHED_ERROR  # noqa: E402
from monorobot.hal.safety import SafetyViolation  # noqa: E402
from monorobot.serve.park import helper_argv  # noqa: E402
from tests.robots import fake_kortex  # noqa: E402
from tests.robots.record import Recorder  # noqa: E402
from tests.sandbox import sandboxed_env  # noqa: E402

pytestmark = pytest.mark.timeout(60)

TARGET = [0.05, 0.30, 0.05, 2.20, 0.05, 0.60, 0.05]


class StandInKinovaGen3(KinovaGen3Adapter):
    def __init__(self, *, api_port: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._stand_in_port = int(api_port)

    def _api_port(self) -> int:
        return self._stand_in_port


try:
    register_adapter("stand_in_kinova_gen3", StandInKinovaGen3, cmd_port=6451, tel_port=6452)
except RegistrationError:
    # Only a second import of this module may find the name taken; a port clash must fail loudly.
    if "stand_in_kinova_gen3" not in list_robots() or get_ports("stand_in_kinova_gen3") != (6451, 6452):
        raise


@pytest.fixture
def gen3(switch_env) -> Iterator[tuple[Any, fake_kortex.FakeKortex]]:
    switch_env(MONOROBOT_SIM_ONLY=None)
    arm = fake_kortex.FakeKortex(Recorder(fake_kortex.moves), speedup=20.0)
    proxy = load_adapter("stand_in_kinova_gen3", isolate=True, host="127.0.0.1", api_port=arm.port)
    try:
        yield proxy, arm
    finally:
        proxy.close()
        arm.stop()
        arm.assert_clean()


def test_a_move_then_a_stop_then_the_close(gen3) -> None:
    proxy, arm = gen3
    assert proxy.is_connected() is True
    assert proxy.move_joints(TARGET, 1.0) is True
    assert proxy.get_joint_positions() == pytest.approx(TARGET, abs=1e-4)
    proxy.emergency_stop()
    proxy.close()

    sent = arm.recorder.sent
    names = [s.what for s in sent]
    assert names[0] == "CreateSession" and names.count("ExecuteAction") == 1
    stop_at = names.index("Stop")
    assert [s for s in sent[:stop_at] if s.moves]
    assert [s.what for s in sent[stop_at:] if s.moves] == []
    assert "CloseSession" in names[stop_at:]


def test_a_stop_from_the_window_latches_the_driver(gen3) -> None:
    proxy, arm = gen3
    proxy.stop_and_latch()
    with pytest.raises(RuntimeError, match=LATCHED_ERROR):
        proxy.move_joints(TARGET, 0.5)
    proxy.close()
    names = [s.what for s in arm.recorder.sent]
    assert "Stop" in names
    assert [s.what for s in arm.recorder.sent if s.moves] == []


def test_a_target_past_a_limit_is_refused_before_it_reaches_the_driver(gen3) -> None:
    proxy, arm = gen3
    beyond = list(TARGET)
    beyond[1] = GEN3_7DOF.limits[1][1] + math.radians(1.0)
    with pytest.raises(SafetyViolation, match="Joint 1"):
        proxy.move_joints(beyond)
    assert [s.what for s in arm.recorder.sent if s.moves] == []


REPO = Path(__file__).resolve().parents[2]
HOST = "127.0.0.1"
HELPER_ENDS = ("released", "lowered", "stopped", "error")
# ``python -m monorobot`` with the driver pointed at the stand-in's port, since the arm's API port is fixed.
STAND_IN_PORT_CHILD = (
    "import os\n"
    "from monorobot.hal.adapters.kinova_gen3 import adapter\n"
    "for cls in (adapter.KinovaGen3Adapter, adapter.KinovaGen3SixAdapter):\n"
    "    cls._api_port = lambda self: int(os.environ['KORTEX_STAND_IN_PORT'])\n"
    "from monorobot.cli.main import app\n"
    "app(prog_name='monorobot')\n"
)


def _park(robot_type: str, arm: fake_kortex.FakeKortex, child_home: Path) -> subprocess.Popen[str]:
    robot = StoredRobot(id="arm-1", type=robot_type, name="Arm", via="address", host=HOST, state="holding")
    argv = helper_argv(Path(sys.executable), robot, [robot])
    assert argv[1:4] == ["-P", "-m", "monorobot"]
    assert f'--kwarg=host="{HOST}"' in argv and "--port" not in argv
    argv[2:4] = ["-c", STAND_IN_PORT_CHILD]
    env = sandboxed_env(child_home, KORTEX_STAND_IN_PORT=str(arm.port))
    return subprocess.Popen(argv, env=env, cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


@pytest.fixture
def held_arm(request: pytest.FixtureRequest, switch_env) -> Iterator[fake_kortex.FakeKortex]:
    switch_env(MONOROBOT_SIM_ONLY=None)
    dof, speedup = request.param
    arm = fake_kortex.FakeKortex(Recorder(fake_kortex.moves), dof=dof, speedup=speedup)
    try:
        yield arm
    finally:
        arm.stop()
        arm.assert_clean()


def _names(arm: fake_kortex.FakeKortex) -> list[str]:
    return [s.what for s in arm.recorder.sent]


@pytest.mark.parametrize(("held_arm", "robot_type", "model"), [
    ((7, 20.0), "kinova_gen3_7dof", GEN3_7DOF),
    ((6, 20.0), "kinova_gen3_6dof", GEN3_6DOF),
], indirect=["held_arm"])
def test_a_lower_through_the_helper_leaves_the_arm_at_retract_held_by_its_controller(
    held_arm: fake_kortex.FakeKortex, child_home: Path, robot_type: str, model: Any,
) -> None:
    child = _park(robot_type, held_arm, child_home)
    assert child.stdout is not None and child.stdin is not None
    events = []
    for line in child.stdout:
        events.append(json.loads(line))
        if events[-1]["event"] in HELPER_ENDS:
            break
    child.stdin.close()
    assert child.wait(timeout=60) == 0, child.stderr.read() if child.stderr else ""
    assert [event["event"] for event in events] == ["connected", "lowering", "lowered"]
    assert events[1]["most_s"] == get_adapter_class(robot_type).LOWER_MOST_S

    names = _names(held_arm)
    assert names[0] == "CreateSession" and names.count("ExecuteAction") == 1
    assert [s.what for s in held_arm.recorder.sent if s.moves] == ["ExecuteAction"], "one move, nothing else"
    assert "CloseSession" in names and "Stop" not in names
    retract = [fake_kortex.wrap_deg(math.degrees(v)) for v in model.retract]
    assert held_arm.joints_deg == pytest.approx(retract, abs=0.01)
    assert all(held_arm.holds())


@pytest.mark.parametrize("held_arm", [(7, 1.0)], indirect=True)
def test_a_stop_mid_lower_through_the_helper_is_the_arms_own_stop(
    held_arm: fake_kortex.FakeKortex, child_home: Path,
) -> None:
    child = _park("kinova_gen3_7dof", held_arm, child_home)
    assert child.stdout is not None and child.stdin is not None
    events = []
    for line in child.stdout:
        events.append(json.loads(line)["event"])
        if events[-1] == "lowering":
            break
    deadline = time.monotonic() + 30.0
    while "ExecuteAction" not in _names(held_arm):
        assert time.monotonic() < deadline, "the Lower never sent its move"
        time.sleep(0.02)
    child.stdin.close()
    events += [json.loads(line)["event"] for line in child.stdout]
    assert child.wait(timeout=15) == EXIT_STOPPED
    assert events == ["connected", "lowering", "stopped"]

    sent = held_arm.recorder.sent
    names = [s.what for s in sent]
    stop_at = names.index("Stop")
    assert [s.what for s in sent[stop_at:] if s.moves] == [], "nothing moves the arm after its Stop"
    assert "CloseSession" in names[stop_at:]
    retract = [fake_kortex.wrap_deg(math.degrees(v)) for v in GEN3_7DOF.retract]
    assert held_arm.joints_deg != pytest.approx(retract, abs=0.5), "it stopped short of Retract"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("held_arm", [(7, 1.0)], indirect=True)
def test_ctrl_c_while_the_arm_has_yet_to_answer_the_lowers_move_is_the_arms_own_stop(
    held_arm: fake_kortex.FakeKortex, child_home: Path,
) -> None:
    """The helper runs its stop on the thread inside the Lower, so the driver must not hold the lock a stop needs
    while it waits for the arm to answer the move."""

    let_go = threading.Event()
    held_arm.before_action_answer = lambda: let_go.wait(30.0)
    child = _park("kinova_gen3_7dof", held_arm, child_home)
    assert child.stdout is not None and child.stdin is not None
    try:
        events = []
        for line in child.stdout:
            events.append(json.loads(line)["event"])
            if events[-1] == "lowering":
                break
        held_arm.recorder.wait_for(lambda s: s.what == "ExecuteAction", timeout=30.0)
        deadline = time.monotonic() + 10.0
        while not held_arm.moving():
            assert time.monotonic() < deadline, "the arm never started on the Lower's move"
            time.sleep(0.005)
        child.send_signal(signal.SIGINT)
        events += [json.loads(line)["event"] for line in child.stdout]
        assert child.wait(timeout=15) == EXIT_STOPPED
    finally:
        let_go.set()
        child.stdin.close()
    assert events == ["connected", "lowering", "stopped"], "the stop never got through: the helper's timer ended it"

    sent = held_arm.recorder.sent
    names = [s.what for s in sent]
    assert "Stop" in names, "no Stop reached the arm"
    stop_at = names.index("Stop")
    assert names.index("ExecuteAction") < stop_at
    assert [s.what for s in sent[stop_at:] if s.moves] == [], "nothing moves the arm after its Stop"
    assert "CloseSession" in names[stop_at:] and not held_arm.moving()
    retract = [fake_kortex.wrap_deg(math.degrees(v)) for v in GEN3_7DOF.retract]
    assert held_arm.joints_deg != pytest.approx(retract, abs=0.5), "it stopped short of Retract"


@pytest.mark.parametrize("held_arm", [(7, 20.0)], indirect=True)
def test_a_login_the_arm_refuses_reaches_the_window_in_the_drivers_own_words(
    held_arm: fake_kortex.FakeKortex, child_home: Path,
) -> None:
    held_arm.password = "changed"
    held = list(held_arm.joints_deg)
    child = _park("kinova_gen3_7dof", held_arm, child_home)
    assert child.stdout is not None and child.stdin is not None
    events = [json.loads(line) for line in child.stdout]
    child.stdin.close()
    assert child.wait(timeout=60) == 1, child.stderr.read() if child.stderr else ""
    words = "Its login is not the factory one, so it can be lowered only from a terminal, where its login can be given."
    assert events == [{"event": "error", "code": "connect_failed", "message": words, "lower_words": words}]

    assert _names(held_arm) == ["CreateSession"]
    assert (held_arm.sessions[0].username, held_arm.sessions[0].password) == ("admin", "admin")
    assert [s.what for s in held_arm.recorder.sent if s.moves] == [], "nothing that moves the arm was sent"
    assert held_arm.joints_deg == held and all(held_arm.holds())
