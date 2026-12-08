"""The SO-100 follower in its own driver process, on the stand-in for LeRobot 0.6.1: a stop is its last motion.

The driver process puts the stand-in in place itself and writes everything sent to it to a file, so the test reads
what the arm would have been sent. A target past the SO-100's limits is refused before it leaves this process.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest

from monorobot.hal.adapters.hf_so101.so100 import JOINT_LIMITS_RAD, SO100FollowerAdapter
from monorobot.hal.registry import RegistrationError, load_adapter, register_adapter
from monorobot.hal.safety import SafetyViolation
from tests.robots import fake_lerobot

pytestmark = pytest.mark.timeout(60)

STOP = "emergency_stop begins"


class _FileRecorder:
    """Writes each thing sent to the stand-in as one JSON line."""

    def __init__(self, path: str) -> None:
        self._path = path

    def add(self, channel: str, what: str, args: tuple = (), kwargs: dict | None = None) -> None:
        with open(self._path, "a", encoding="utf-8") as out:
            out.write(json.dumps([what, list(args), dict(kwargs or {})], default=str) + "\n")


class RecordedSO100Follower(SO100FollowerAdapter):
    """``SO100FollowerAdapter`` on the LeRobot stand-in, with LeRobot's calibration folder under ``calibration_dir``."""

    # The proxy reads the flag from the class's own __dict__ only; this test class passes on the driver's own.
    HOLDS_WHEN_LATCHED: ClassVar[bool] = vars(SO100FollowerAdapter)["HOLDS_WHEN_LATCHED"]

    def __init__(self, *, calls_path: str, calibration_dir: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._calls_path = calls_path
        self._calibration_dir = Path(calibration_dir)
        self._fake_arm = fake_lerobot.new_arm(_FileRecorder(calls_path))   # type: ignore[arg-type]

    def _do_connect(self) -> bool:
        sys.modules.update(fake_lerobot.modules(self._fake_arm, kinematics=False))
        return super()._do_connect()

    def _cache_calibration_path(self) -> Path:
        return self._calibration_dir / "robots" / "so_follower" / f"{self._robot_id}.json"

    def emergency_stop(self) -> None:
        self._fake_arm.recorder.add(fake_lerobot.CHANNEL, STOP)
        super().emergency_stop()


try:
    register_adapter("recorded_so100_follower", RecordedSO100Follower, cmd_port=6431, tel_port=6432)
except RegistrationError:
    pass  # this module was imported twice in one interpreter


def _calls(path: Path) -> list[tuple[str, list, dict]]:
    return [tuple(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]  # type: ignore[misc]


@pytest.fixture
def so100(tmp_path: Path, switch_env):
    # The SO-100 adapter class loads only with the interlock off; its stand-in for LeRobot opens nothing.
    switch_env(MONOROBOT_SIM_ONLY=None)
    calls = tmp_path / "lerobot.jsonl"
    calibration = tmp_path / "arm.json"
    calibration.write_text("{}", encoding="utf-8")
    proxy = load_adapter(
        "recorded_so100_follower", isolate=True, port="/dev/fake-so100", robot_id="isolated",
        calibration_path=str(calibration), calls_path=str(calls), calibration_dir=str(tmp_path / "calibration"),
    )
    try:
        yield proxy, calls
    finally:
        proxy.close()


def test_connect_move_stop_close_and_the_stop_is_the_last_motion(so100) -> None:
    proxy, path = so100
    assert proxy.HOLDS_WHEN_LATCHED is True           # a latched close moves nothing: it closes beside its peers
    target = [0.02, -0.02, 0.03, 0.01, -0.01]
    assert proxy.move_joints(target) is True
    assert proxy.get_joint_positions() == pytest.approx(target, abs=1e-9)
    proxy.emergency_stop()
    proxy.close()                                    # on_exit="rest", but the last command was a stop: it holds

    calls = _calls(path)
    goals = [args[0] for what, args, _ in calls if what == "send_action"]
    assert [goals[0][name] for name in ("shoulder_pan", "elbow_flex")] == pytest.approx(
        [math.degrees(0.02), math.degrees(0.03)])
    stop_at = max(i for i, (what, _args, _kw) in enumerate(calls) if what == STOP)
    after = calls[stop_at + 1:]
    motion = [(what, args) for what, args, _ in after if what in fake_lerobot.MOTION]
    assert len(motion) == 1 and motion[0][0] == "send_action"          # the stop's freeze, where the arm is
    assert motion[0][1][0] == pytest.approx(goals[0])
    assert ("disconnect", [], {"disable_torque": False}) in [tuple(c) for c in after]   # torque stays on
    assert "disable_torque" not in [what for what, _args, _kw in after]


def test_a_target_past_a_limit_is_refused_before_it_reaches_the_driver(so100) -> None:
    proxy, path = so100
    beyond = [0.0, 0.0, JOINT_LIMITS_RAD[2][1] + math.radians(1.0), 0.0, 0.0]
    with pytest.raises(SafetyViolation, match="Joint 2"):
        proxy.move_joints(beyond)
    assert not [what for what, _args, _kw in _calls(path) if what in fake_lerobot.MOTION]
