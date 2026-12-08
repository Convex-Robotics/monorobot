"""End-to-end SO-101 teleop hardware test: the leader, moved by hand, mirrored onto the follower.

Uses the packaged calibrations unless ``SO101_LEADER_USE_DEFAULT_CALIB`` or ``SO101_FOLLOWER_USE_DEFAULT_CALIB``
is set to something other than 1.

    SO101_LEADER_PORT=/dev/tty.usbmodemXXXX SO101_PORT=/dev/tty.usbmodemYYYY \\
        uv run pytest tests/hardware/test_so101_teleop.py -v -s

Move the leader by hand during ``test_mirror_short``, gently on a first run: the follower mirrors every jerk.
"""

from __future__ import annotations

import math
import os
import time

import pytest

pytestmark = pytest.mark.hardware

def _lerobot_installed() -> bool:
    import importlib.util

    try:
        return (
            importlib.util.find_spec("lerobot.robots.so_follower") is not None
            and importlib.util.find_spec("lerobot.teleoperators.so_leader") is not None
        )
    except ModuleNotFoundError:  # find_spec imports the parent package, lerobot itself
        return False

SO101_LEADER_PORT = os.environ.get("SO101_LEADER_PORT")
SO101_FOLLOWER_PORT = os.environ.get("SO101_PORT")
LEADER_USE_DEFAULT = os.environ.get("SO101_LEADER_USE_DEFAULT_CALIB", "1") == "1"
FOLLOWER_USE_DEFAULT = os.environ.get("SO101_FOLLOWER_USE_DEFAULT_CALIB", "1") == "1"

skip_no_leader_port = pytest.mark.skipif(
    not SO101_LEADER_PORT,
    reason="Set SO101_LEADER_PORT to run bimanual teleop tests",
)
skip_no_follower_port = pytest.mark.skipif(
    not SO101_FOLLOWER_PORT,
    reason="Set SO101_PORT (follower) to run bimanual teleop tests",
)
skip_no_lerobot = pytest.mark.skipif(
    not _lerobot_installed(),
    reason="lerobot not installed. Run `uv sync --extra dev --extra hf_so101`.",
)

@pytest.fixture(scope="session")
def bridge():
    import logging

    from monorobot.hal.adapters.hf_so101.follower import SO101FollowerAdapter
    from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter
    from monorobot.hal.base import TorqueMode
    from monorobot.sdk.teleop import TeleopBridge

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s %(name)s] %(message)s")

    leader = SO101LeaderAdapter(
        port=SO101_LEADER_PORT,
        calibrate_on_connect=False,
        require_calibration=True,
        use_default_calibration=LEADER_USE_DEFAULT,
        initial_torque_mode=TorqueMode.OFF,
    )
    follower = SO101FollowerAdapter(
        port=SO101_FOLLOWER_PORT,
        calibrate_on_connect=False,
        require_calibration=True,
        use_default_calibration=FOLLOWER_USE_DEFAULT,
    )

    # macOS can hold a USB serial port for a second or two after a disconnect.
    def _connect_with_retry(adapter, name: str) -> bool:
        for attempt in (1, 2):
            print(f"    ▶ Connecting {name} (attempt {attempt})…", flush=True)
            if adapter.connect():
                return True
            print(
                f"    ⚠  {name} connect returned False on attempt {attempt}. "
                "Sleeping 3s then retrying." if attempt == 1 else
                f"    ✗ {name} connect failed twice — see WARNING/ERROR logs above.",
                flush=True,
            )
            if attempt == 1:
                time.sleep(3.0)
        return False

    if not _connect_with_retry(leader, "leader"):
        pytest.skip(
            f"Leader connect failed after retries (port={SO101_LEADER_PORT}). "
            "Check the WARNING/ERROR log lines above for the underlying reason."
        )
    if not _connect_with_retry(follower, "follower"):
        leader.disconnect()
        pytest.skip(
            f"Follower connect failed after retries (port={SO101_FOLLOWER_PORT}). "
            "Check the WARNING/ERROR log lines above for the underlying reason."
        )

    follower.move_to_home()
    time.sleep(2.0)

    b = TeleopBridge(leader=leader, follower=follower)
    yield b

    try:
        follower.move_to_home()
        time.sleep(2.0)
    finally:
        try:
            leader.set_torque_mode(TorqueMode.OFF)
        except Exception:  # noqa: BLE001
            pass
        leader.disconnect()
        follower.disconnect()

def _print(msg: str) -> None:
    print(f"    ▶ {msg}", flush=True)

@skip_no_leader_port
@skip_no_follower_port
@skip_no_lerobot
class TestSO101Teleop:
    def test_both_arms_connected(self, bridge):
        assert bridge.leader.is_connected() is True
        assert bridge.follower.is_connected() is True

    def test_mirror_short(self, bridge):
        """The first mirror() step snaps the follower to wherever the leader was left, so the first 3 s are ignored."""
        _print("Homing follower and reading start pose")
        bridge.follower.move_to_home()
        time.sleep(2.0)

        _print("Reading leader's current (starting) pose")
        leader_start = bridge.leader.get_joint_positions()
        _print(
            "  leader is at: "
            + " ".join(f"{math.degrees(j):+.1f}°" for j in leader_start)
        )
        _print(
            "  (if you left it in a non-home pose, the follower will snap "
            "to match it during the first ~2s — that's expected, not teleop)"
        )

        _print("MIRRORING starts in 1s — MOVE THE LEADER BY HAND during the next 15s.")
        _print("(Don't just watch — actually pick up the leader and move it around.)")
        time.sleep(1.0)

        WARMUP_SECONDS = 3.0
        MIRROR_SECONDS = 15.0
        history: list[tuple[float, list[float], list[float]]] = []
        t_start = time.time()

        def _record(leader_joints, follower_joints):
            history.append((time.time() - t_start, list(leader_joints), list(follower_joints)))

        bridge.mirror(rate_hz=25, duration_s=MIRROR_SECONDS, on_step=_record)

        measurement = [
            (t, lj, fj) for (t, lj, fj) in history if t >= WARMUP_SECONDS
        ]
        assert len(measurement) > 50, (
            f"Not enough post-warmup samples ({len(measurement)}). "
            "Something went wrong with the mirror loop timing."
        )

        leader_positions_over_time = [lj for _, lj, _ in measurement]
        per_joint_leader_range = [
            max(p[i] for p in leader_positions_over_time)
            - min(p[i] for p in leader_positions_over_time)
            for i in range(5)
        ]
        _print("")
        _print(
            "Leader range during measurement window:  "
            + " ".join(f"{math.degrees(r):+.1f}°" for r in per_joint_leader_range)
        )
        max_leader_range = max(per_joint_leader_range)

        if max_leader_range < math.radians(10):
            pytest.fail(
                f"Leader itself only moved {math.degrees(max_leader_range):.1f}° "
                f"during the {MIRROR_SECONDS - WARMUP_SECONDS:.0f}s measurement "
                "window. This is NOT teleop — you didn't touch the leader. "
                "(A follower-only pose change from initial snap does not "
                "count.) Please re-run and physically move the leader arm "
                "by hand while the test says 'MIRRORING'."
            )

        # 15 degrees allows for tracking lag and servo settling.
        follower_positions_over_time = [fj for _, _, fj in measurement]
        per_joint_follower_range = [
            max(p[i] for p in follower_positions_over_time)
            - min(p[i] for p in follower_positions_over_time)
            for i in range(5)
        ]
        _print(
            "Follower range during measurement window: "
            + " ".join(f"{math.degrees(r):+.1f}°" for r in per_joint_follower_range)
        )

        tracking_failures = []
        for i in range(5):
            if per_joint_leader_range[i] > math.radians(5):
                diff = abs(per_joint_leader_range[i] - per_joint_follower_range[i])
                if diff > math.radians(15):
                    tracking_failures.append(
                        f"joint {i} (index {i}): leader moved "
                        f"{math.degrees(per_joint_leader_range[i]):.1f}° "
                        f"but follower only moved "
                        f"{math.degrees(per_joint_follower_range[i]):.1f}° "
                        f"(diff {math.degrees(diff):.1f}°)"
                    )

        if tracking_failures:
            pytest.fail(
                "Follower did not track leader on some joints:\n  "
                + "\n  ".join(tracking_failures)
            )

        _print(
            f"✓ Real teleop verified — leader moved "
            f"{math.degrees(max_leader_range):.1f}°, follower tracked."
        )

    def test_mirror_returns_home_cleanly(self, bridge):
        assert bridge.follower.move_to_home() is True
        time.sleep(2.0)
        joints = bridge.follower.get_joint_positions()
        for i, j in enumerate(joints):
            assert abs(j) < math.radians(8), (
                f"joint {i} at {math.degrees(j):.1f}° — didn't fully return home after teleop"
            )
