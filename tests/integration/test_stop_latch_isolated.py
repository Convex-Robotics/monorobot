"""``AdapterProxy.stop_and_latch()`` on the simulated follower in its own driver process.

After the latch nothing moves the arm again, not even ``on_shutdown()``, so the follower's ``on_exit`` holds.
"""

from __future__ import annotations

import json
import signal
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from monorobot.hal.proxy import StoppedByUser
from monorobot.hal.registry import load_adapter
from monorobot.hal.rpc_protocol import LATCHED_ERROR

pytestmark = pytest.mark.timeout(60)

ROBOT_ID = "sim-follower-1"
WORK_POSE = list(np.radians([0.0, -40.0, 20.0, 20.0, 0.0]))


def _state(state_dir: Path) -> dict:
    return json.loads((state_dir / f"{ROBOT_ID}.json").read_text())


def _wait(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


@pytest.fixture
def arm(tmp_path):
    proxy = load_adapter(
        "sim_so101_follower", isolate=True, robot_id=ROBOT_ID, state_dir=str(tmp_path), time_scale=1.0,
    )
    try:
        yield proxy
    finally:
        proxy.close()


def _moved_since(arm, started: float) -> bool:
    """Whether a telemetry frame newer than ``started`` (``time.time()``) shows the arm off the work pose.

    A read would wait behind a long call, and the proxy's newest frame can be older than ``started``.
    """
    frame = arm.get_latest_telemetry()
    return frame is not None and frame["ts"] > started and not np.allclose(frame["joints"], WORK_POSE, atol=1e-3)


def _at_work_pose(arm) -> None:
    # Streamed, as a teleop loop does. The same far goal again and again starts no steady stream (each is more than
    # 10 degrees from the last goal sent), so the follower takes each at most 10 degrees from the arm until it is near.
    _wait(lambda: arm.send_teleop_action(WORK_POSE, 1.0) and np.allclose(arm.get_joint_positions(), WORK_POSE,
                                                                       atol=1e-4))


def _stream(arm, goal: list[float], done: threading.Event) -> None:
    while not done.is_set():
        try:
            arm.send_teleop_action(goal, 1.0)
        except RuntimeError:
            return
        time.sleep(0.02)


def test_the_latch_freezes_a_moving_arm_and_refuses_every_later_motion(arm, tmp_path) -> None:
    _at_work_pose(arm)
    far = list(np.radians([110.0, -40.0, 20.0, 20.0, 0.0]))
    started = time.time()
    done = threading.Event()
    loop = threading.Thread(target=_stream, args=(arm, far, done))
    loop.start()                                      # 110 degrees at 180 deg/s: about 0.6 s
    _wait(lambda: _moved_since(arm, started))
    arm.stop_and_latch()
    done.set()
    loop.join(timeout=5)
    frozen = arm.get_joint_positions()
    assert not np.allclose(frozen, far, atol=1e-3)    # stopped on the way
    time.sleep(0.3)
    assert np.allclose(arm.get_joint_positions(), frozen, atol=1e-9)
    _wait(lambda: _state(tmp_path)["held"] is True)

    for call in (
        lambda: arm.move_joints(WORK_POSE),
        lambda: arm.send_teleop_action(WORK_POSE, 0.5),
        lambda: arm.gripper_open(),
        lambda: arm.move_to_home(),
        lambda: arm.move_to_pose((0.25, 0.0, 0.15)),
    ):
        # StoppedByUser, so the app ends as a stop, not an error; still a RuntimeError.
        with pytest.raises(StoppedByUser, match=LATCHED_ERROR) as refused:
            call()
        assert isinstance(refused.value, RuntimeError)
        assert str(refused.value).startswith("[SimSO101FollowerAdapter.")
    time.sleep(0.2)
    assert np.allclose(arm.get_joint_positions(), frozen, atol=1e-9)
    assert arm.is_connected()                         # reads still run


def test_a_latched_arm_holds_through_the_end_of_the_app(arm, tmp_path) -> None:
    """What ``on_shutdown()`` sends after the latch is refused, and ``on_exit: rest`` holds instead of folding."""
    _at_work_pose(arm)
    arm.stop_and_latch()
    with pytest.raises(RuntimeError, match=LATCHED_ERROR):
        arm.move_joints(list(np.radians([0.0, -98.0, 94.0, -94.0, 0.0])))    # the app's on_shutdown()
    arm.close()                                       # disconnect: on_exit is "rest"
    state = _state(tmp_path)
    assert (state["torque"], state["held"]) == ("on", True)
    assert np.allclose(state["joints_deg"], np.degrees(WORK_POSE), atol=0.01)


def test_stop_and_latch_answers_during_a_long_call(arm) -> None:
    _at_work_pose(arm)
    result: list[object] = []

    def long_move() -> None:
        try:
            result.append(arm.move_to_pose((0.25, 0.10, 0.15), speed=0.01))
        except Exception as exc:  # noqa: BLE001 - the assertion below shows it
            result.append(exc)

    started = time.time()
    move = threading.Thread(target=long_move)
    move.start()
    _wait(lambda: _moved_since(arm, started))
    began = time.monotonic()
    arm.stop_and_latch(timeout_s=5.0)
    took = time.monotonic() - began
    move.join(timeout=10)
    assert result == [False]
    assert took < 1.0, f"stop_and_latch took {took:.3f} s behind a long call"


def _stamp_ms(line: str) -> float:
    """The driver's own stamp on a log line (``%(asctime)s``: ``2026-10-27 20:51:38,247``), in ms."""
    when, ms = line.split(" INFO ")[0].rsplit(",", 1)
    return time.mktime(time.strptime(when, "%Y-%m-%d %H:%M:%S")) * 1000 + int(ms)


def test_a_confirmed_latch_says_the_arm_holds_through_its_close(arm, tmp_path) -> None:
    """The proxy knows its driver latched the arm, and that this adapter's close then moves nothing (it holds)."""
    assert (arm.latched, arm.HOLDS_WHEN_LATCHED) == (False, True)
    arm.stop_and_latch()
    assert arm.latched is True
    leader = load_adapter("sim_so101_leader", isolate=True, robot_id="sim-leader-1", state_dir=str(tmp_path))
    try:
        leader.stop_and_latch()
        assert (leader.latched, leader.HOLDS_WHEN_LATCHED) == (True, False)     # its latch cuts torque: no driver latch
    finally:
        leader.close()


def test_the_driver_ends_its_loop_as_sigterm_arrives(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``close()``'s SIGTERM wakes the driver's loop at once, not at the end of its 200 ms poll."""
    monkeypatch.setenv("MONOROBOT_LOG_LEVEL", "INFO")              # the driver's own lines, with its stamps
    arm = load_adapter(
        "sim_so101_follower", isolate=True, robot_id=ROBOT_ID, state_dir=str(tmp_path), time_scale=1.0,
    )
    try:
        arm.stop_and_latch()
    finally:
        arm.close()
    lines = arm._supervisor.stderr_tail(60)
    got = next(line for line in lines if "subprocess_entry: signal 15 received" in line)
    ended = next(line for line in lines if "subprocess_entry: disconnecting adapter" in line)
    took = _stamp_ms(ended) - _stamp_ms(got)
    assert took < 100, f"the driver's loop ended {took:.0f} ms after its SIGTERM"


def test_a_driver_whose_parent_blocked_sigterm_still_ends_as_it_arrives(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Linux desktop shell blocks SIGTERM and every driver inherits the block; close()'s SIGTERM must still reach
    the driver's handler, not leave it to the heartbeat watchdog 1.5 s later."""
    from tests.sandbox import signals_blocked

    monkeypatch.setenv("MONOROBOT_LOG_LEVEL", "INFO")
    with signals_blocked(signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        arm = load_adapter(
            "sim_so101_follower", isolate=True, robot_id=ROBOT_ID, state_dir=str(tmp_path), time_scale=1.0,
        )
    try:
        arm.stop_and_latch()
    finally:
        arm.close()
    lines = arm._supervisor.stderr_tail(60)
    got = [line for line in lines if "subprocess_entry: signal 15 received" in line]
    assert got, "the driver's SIGTERM handler never ran:\n" + "\n".join(lines)
    ended = next(line for line in lines if "subprocess_entry: disconnecting adapter" in line)
    assert _stamp_ms(ended) - _stamp_ms(got[0]) < 100
