"""OpenArm 2.0 and 1.0 on ``FakeDamiaoArm``, one per bus, through the stand-in for python-can.

Each rig turns off every arm it built when it closes, so no keep-alive outlives its test."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.enactic_openarm import adapter as openarm
from monorobot.hal.adapters.enactic_openarm.adapter import ADAPTERS
from monorobot.hal.base import RobotBase
from tests.robots.fake_can import Frame
from tests.robots.fake_damiao import GRIPPER, FakeDamiaoArm, fake_can_for
from tests.robots.fake_sdk import install_modules
from tests.robots.rigs import Grip, Rig, RigFactory, gripper_command, slow_next_send

ONE = {"channel": "can0"}
TWO = {"right_channel": "can0", "left_channel": "can1"}
RIGHT_TARGET = [0.2, 0.3, 0.2, 0.5, 0.2, 0.2, 0.2]
LEFT_TARGET = [0.2, -0.3, 0.2, 0.5, 0.2, 0.2, 0.2]
# joint 1 by 1 rad: at the full speed of a preview move (0.5 rad/s on joint 1) it takes 2 s.
SLOW = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
BAD_ONE = [{"channel": ""}, {"side": "middle"}, {"fd": "yes"}, {"offsets": [0.0] * 7},
           {"offsets": [0.0] * 7 + [4.0]}, {"offsets": [float("nan")] * 8}]
BAD_TWO = [{"right_channel": ""}, {"left_channel": "can0"}, {"fd": 1}, {"right_offsets": [0.0] * 9},
           {"left_offsets": [0.0] * 7 + [-3.5]}]
# The gripper's speed in the gripper check: an opening of 0.79 rad (2.0) or 1.05 rad (1.0) takes 1.6 s or 2.1 s.
GRIP_RAD_S = 0.5
SHORT_OF_END_RAD = 0.05


class _SlowGripperArm(FakeDamiaoArm):
    def __init__(self) -> None:
        super().__init__()
        self.grip_rad_s: float | None = None
        self._grip_at: float | None = None

    def on_frame(self, frame: Frame) -> list[Frame]:
        if self.grip_rad_s is None or frame.arbitration_id != 0x301 + GRIPPER:
            return super().on_frame(frame)
        with self.lock:
            before = self.motors[GRIPPER].position
        answers = super().on_frame(frame)
        with self.lock:
            motor, now = self.motors[GRIPPER], time.monotonic()
            step = 0.0 if self._grip_at is None else self.grip_rad_s * (now - self._grip_at)
            self._grip_at = now
            motor.position = before + max(-step, min(step, motor.position - before))
            return [self._state(GRIPPER)] if answers else answers


def _factory(slug: str, settings: dict[str, Any], target: list[float], slow: Callable[[Any], Any] | None,
             bad: list[dict[str, Any]], speed_cap: float | None = None) -> RigFactory:
    """``speed_cap`` replaces the driver's share of the velocity table, so the suite's long moves run faster."""
    cls = ADAPTERS[slug]

    def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        # The stand-in answers at once and connect asks 40 questions an arm, so poll every 0.5 ms, not every 5 ms.
        monkeypatch.setattr(openarm, "POLL_S", 0.0005)
        if speed_cap is not None:
            monkeypatch.setattr(openarm, "PREVIEW_SPEED_CAP", speed_cap)
        arms = {channel: _SlowGripperArm() for channel in ("can0", "can1")}
        module, recorder = fake_can_for(arms)
        install_modules(monkeypatch, {"can": module})
        built: list[RobotBase] = []

        def build() -> RobotBase:
            adapter = cls(**settings)
            built.append(adapter)
            return adapter

        def break_connect() -> None:
            for arm in arms.values():
                arm.silent = set(range(8))

        def close() -> None:
            for adapter in built:
                release = getattr(adapter, "release", None)
                (release if callable(release) else adapter.disconnect)()

        used: list[_SlowGripperArm] = [arms[channel] for channel in ("can0", "can1") if channel in settings.values()]
        gripper_id = f"0x{0x301 + GRIPPER:x}"

        def held(mark: int) -> bool:
            frames = [sent for sent in recorder.since(mark) if sent.what == gripper_id]

            def held_short(arm: FakeDamiaoArm) -> bool:
                with arm.lock:
                    targets = [d[2] for d in arm.decoded if d[0] == "posforce" and d[1] == GRIPPER]
                    here = arm.motors[GRIPPER].position
                # The command opens a closed gripper, so its end is the target farthest from closed.
                end = max(targets, key=abs, default=0.0)
                return (bool(targets) and abs(targets[-1] - here) < 1e-3 and abs(end - here) > SHORT_OF_END_RAD)

            return len(frames) >= len(used) and all(held_short(arm) for arm in used)

        def slow_gripper() -> RobotBase:
            for arm in used:
                arm.grip_rad_s = GRIP_RAD_S
            return build()

        grip = None if slow is None else Grip(command=gripper_command, slow_stop=slow_next_send(recorder).arm,
                                               held=held, build=slow_gripper)
        return Rig(slug=slug, settings=dict(settings), recorder=recorder, build=build, close=close,
                   target=list(target), slow_move=slow, break_connect=break_connect, bad_settings=list(bad),
                   grip=grip)

    return rig


RIGS = {
    "enactic_openarm": _factory("enactic_openarm", ONE, RIGHT_TARGET,
                                lambda adapter: adapter.move_joints(SLOW, 1.0), BAD_ONE),
    # The pair moves both arms through every check, so its rig runs four times the driver's speed cap; its slow
    # move asks for a quarter of that, so it still takes 2 s.
    "enactic_openarm_bimanual": _factory("enactic_openarm_bimanual", TWO, LEFT_TARGET + RIGHT_TARGET,
                                         lambda adapter: adapter.move_joints(SLOW + SLOW, 0.25), BAD_TWO,
                                         speed_cap=4 * openarm.PREVIEW_SPEED_CAP),
    # A leader takes no move at all: it has nothing a stop could end.
    "enactic_openarm_leader": _factory("enactic_openarm_leader", ONE, RIGHT_TARGET, None, BAD_ONE),
    "enactic_openarm_bimanual_leader": _factory("enactic_openarm_bimanual_leader", TWO, LEFT_TARGET + RIGHT_TARGET,
                                                None, BAD_TWO),
    # OpenArm 1.0: the same motors and bus, so the same stand-in, settings and targets.
    "enactic_openarm_v1": _factory("enactic_openarm_v1", ONE, RIGHT_TARGET,
                                   lambda adapter: adapter.move_joints(SLOW, 1.0), BAD_ONE),
    "enactic_openarm_v1_bimanual": _factory("enactic_openarm_v1_bimanual", TWO, LEFT_TARGET + RIGHT_TARGET,
                                            lambda adapter: adapter.move_joints(SLOW + SLOW, 0.25), BAD_TWO,
                                            speed_cap=4 * openarm.PREVIEW_SPEED_CAP),
}
