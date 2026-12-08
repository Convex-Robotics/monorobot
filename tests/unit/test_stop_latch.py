"""The stop latch of a driver process (``subprocess_entry.RpcServer``).

``stop_and_latch`` runs ``emergency_stop()`` at once and latches the process: every later call but reads,
``_ping`` and ``disconnect`` is refused. The server runs on a test thread; a DEALER socket plays the proxy.
"""

from __future__ import annotations

import itertools
import threading
import time
from typing import Any

import pytest
import zmq

from monorobot.hal import subprocess_entry
from monorobot.hal.base import RobotBase
from monorobot.hal.rpc_protocol import (
    IMMEDIATE_METHODS,
    LATCHED_ERROR,
    STOP_AND_LATCH_METHOD,
    Request,
    Response,
    decode_response,
    encode_request,
)

pytestmark = pytest.mark.timeout(30)


class LatchArm(RobotBase):
    """An adapter that records what runs. ``hold_for`` is a long call a stop ends; ``stop_delay_s`` slows the stop."""

    def __init__(self) -> None:
        super().__init__()
        self.ran: list[str] = []
        self.stops = 0
        self.stop_delay_s = 0.0
        self.holding = threading.Event()

    def _do_connect(self) -> bool:
        return True

    def _do_disconnect(self) -> None:
        self.ran.append("disconnect")

    def is_connected(self) -> bool:
        return True

    def emergency_stop(self) -> None:
        self.stops += 1
        time.sleep(self.stop_delay_s)

    def get_joint_positions(self) -> list[float]:
        self.ran.append("get_joint_positions")
        return [0.0] * 5

    def is_moving(self) -> bool:
        self.ran.append("is_moving")
        return False

    def get_telemetry(self) -> dict[str, Any]:
        return {}

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        self.ran.append("move_joints")
        return True

    def gripper_open(self) -> bool:
        self.ran.append("gripper_open")
        return True

    def hold_for(self, seconds: float) -> bool:
        """Block for ``seconds``; False as soon as ``emergency_stop()`` is called meanwhile."""
        stops = self.stops
        self.holding.set()
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self.stops != stops:
                return False
            time.sleep(0.005)
        return True


class Driver:
    def __init__(self, ctx: zmq.Context) -> None:
        self.arm = LatchArm()
        self.server = subprocess_entry.RpcServer(
            adapter=self.arm, robot_name="latch_test", cmd_port=None, tel_port=None, tel_hz=20.0,
        )
        self.thread = threading.Thread(target=self.server.run, daemon=True, name="latch-test-server")
        self.thread.start()
        self.client = ctx.socket(zmq.DEALER)
        self.client.setsockopt(zmq.LINGER, 0)
        self.client.connect(self.server.cmd_endpoint)
        self._ids = itertools.count(1)
        self._replies: dict[int, Response] = {}

    def send(self, method: str, **kwargs: Any) -> int:
        req_id = next(self._ids)
        self.client.send(encode_request(Request(id=req_id, method=method, args=[], kwargs=kwargs)))
        return req_id

    def reply(self, req_id: int, timeout_s: float = 5.0) -> Response:
        deadline = time.monotonic() + timeout_s
        while req_id not in self._replies:
            remaining = deadline - time.monotonic()
            assert remaining > 0, f"no reply to request {req_id}"
            if self.client.poll(int(remaining * 1000)):
                response = decode_response(self.client.recv())
                self._replies[response.id] = response
        return self._replies.pop(req_id)

    def call(self, method: str, **kwargs: Any) -> Response:
        return self.reply(self.send(method, **kwargs))

    def close(self) -> None:
        self.client.close(linger=0)
        self.server.shutdown()
        self.thread.join(timeout=5)


@pytest.fixture
def driver(monkeypatch):
    # The server terminates its context when it ends: give it one of its own, not the process's.
    ctx = zmq.Context()
    monkeypatch.setattr(subprocess_entry.zmq.Context, "instance", lambda *args, **kwargs: ctx)
    running = Driver(ctx)
    yield running
    running.close()


def _refused(response: Response) -> bool:
    return not response.ok and response.error == LATCHED_ERROR and response.error_type == "RuntimeError"


def test_stop_and_latch_is_an_immediate_method() -> None:
    assert STOP_AND_LATCH_METHOD == "stop_and_latch"
    assert {"emergency_stop", "stop_and_latch"} <= IMMEDIATE_METHODS


def test_after_the_latch_motion_is_refused_and_reads_ping_and_disconnect_run(driver) -> None:
    assert driver.call("move_joints", joints=[0.0] * 5).ok
    response = driver.call(STOP_AND_LATCH_METHOD)
    assert response.ok and driver.arm.stops == 1
    assert driver.server.latched is True

    driver.arm.ran.clear()
    assert _refused(driver.call("move_joints", joints=[0.1] * 5))
    assert _refused(driver.call("gripper_open"))
    assert _refused(driver.call("hold_for", seconds=0.01))
    assert driver.arm.ran == []

    assert driver.call("get_joint_positions").result == [0.0] * 5
    assert driver.call("is_moving").ok
    assert driver.call("_ping").ok
    assert driver.call("emergency_stop").ok and driver.arm.stops == 2
    assert driver.call(STOP_AND_LATCH_METHOD).ok and driver.arm.stops == 3   # a second latch is harmless
    assert driver.call("disconnect").ok
    assert driver.arm.ran == ["get_joint_positions", "is_moving", "disconnect"]


def test_the_latch_cuts_in_during_a_long_call_and_refuses_what_waited_behind_it(driver) -> None:
    long_call = driver.send("hold_for", seconds=10.0)
    assert driver.arm.holding.wait(5)
    queued = driver.send("move_joints", joints=[0.2] * 5)        # waits its turn behind the long call
    queued_read = driver.send("get_joint_positions")

    began = time.monotonic()
    assert driver.call(STOP_AND_LATCH_METHOD).ok
    assert time.monotonic() - began < 1.0                          # answered while the long call ran

    assert driver.reply(long_call).result is False                 # the stop ended it
    assert not driver.reply(queued).ok
    assert driver.reply(queued_read).ok
    assert "move_joints" not in driver.arm.ran


def test_a_call_sent_right_after_the_latch_is_refused_even_while_the_stop_still_runs(driver) -> None:
    driver.arm.stop_delay_s = 0.5                                  # emergency_stop() is still running
    latch = driver.send(STOP_AND_LATCH_METHOD)
    move = driver.send("move_joints", joints=[0.3] * 5)
    assert _refused(driver.reply(move))
    assert driver.reply(latch).ok
    assert "move_joints" not in driver.arm.ran


def test_the_latch_reaches_an_adapter_that_takes_it(driver) -> None:
    """An adapter with ``_stop_and_latch()`` (the SO-101 followers) gets it instead of ``emergency_stop()``."""
    latched: list[str] = []
    driver.arm._stop_and_latch = lambda: latched.append("latched")
    assert driver.call(STOP_AND_LATCH_METHOD).ok
    assert latched == ["latched"] and driver.arm.stops == 0
    assert driver.call("emergency_stop").ok and driver.arm.stops == 1     # a plain stop stays a plain stop


def test_disconnect_answers_what_the_adapter_left_the_robot_doing(driver) -> None:
    assert driver.call("disconnect").result is None                       # an adapter that doesn't say
    driver.arm.exit_effect = "hold"
    assert driver.call("disconnect").result == "hold"
    driver.arm.exit_effect = object()                                     # not a word: nothing is said
    response = driver.call("disconnect")
    assert response.ok and response.result is None


def test_emergency_stop_alone_does_not_latch(driver) -> None:
    assert driver.call("emergency_stop").ok
    assert driver.server.latched is False
    assert driver.call("move_joints", joints=[0.0] * 5).ok
    assert driver.arm.ran == ["move_joints"]


def _holds_when_latched(adapter_cls: type) -> bool:
    from monorobot.hal.proxy import build_proxy_class

    return build_proxy_class(adapter_cls).HOLDS_WHEN_LATCHED


def test_only_the_so_arm_followers_hold_through_a_latched_close() -> None:
    """``HOLDS_WHEN_LATCHED`` says a latched ``disconnect()`` moves nothing, so the close starts beside the peers'.

    Pepper's latched close moves nothing too, but the stop leaves it limp, not holding, so it closes after them.
    """
    from monorobot.hal import registry

    opted = {slug for slug in registry._BUILTIN_PACKAGES if _holds_when_latched(registry.get_adapter_class(slug))}
    assert opted == {"hf_so101_follower", "hf_so100_follower", "sim_so101_follower"}


def test_a_subclass_or_another_latch_is_not_opted_in_by_accident() -> None:
    """Not inherited: a subclass may close otherwise (always rest). Not inferred from ``_stop_and_latch``, whose job is
    only to cut a call already under way short."""
    from monorobot.hal.adapters.hf_so101.follower import SO101FollowerAdapter
    from monorobot.hal.adapters.sim_so101 import SimSO101FollowerAdapter

    class RestsAlways(SO101FollowerAdapter):
        pass

    class SaysItHolds(SimSO101FollowerAdapter):
        HOLDS_WHEN_LATCHED = True

    class OwnLatch(LatchArm):
        def _stop_and_latch(self) -> None:
            self.emergency_stop()

    assert _holds_when_latched(RestsAlways) is False
    assert _holds_when_latched(SaysItHolds) is True
    assert _holds_when_latched(OwnLatch) is False
