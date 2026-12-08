"""The Kinova Gen3 (7 and 6 joints) on the local stand-in for the Kortex API server (``tests/robots/fake_kortex``).

The stand-in's clock runs ``SPEEDUP`` times the wall clock. Needs protobuf (the ``kinova_gen3`` extra); without it
the rig skips."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.base import RobotBase
from tests.robots.record import Recorder
from tests.robots.rigs import Grip, Rig, RigFactory, gripper_command

# Near the stand-in's start pose, inside every limit.
TARGETS = {
    "kinova_gen3_7dof": [0.05, 0.30, 0.05, 2.20, 0.05, 0.60, 0.05],
    "kinova_gen3_6dof": [0.05, 0.30, 2.20, 0.05, 0.60, 0.05],
}
# Far from it: joint 1 to 2 rad at a tenth of the speed cap takes about 86 s, a twentieth of that on the stand-in.
FAR = {
    "kinova_gen3_7dof": [2.0, 0.26, 0.0, 2.27, 0.0, 0.61, 0.0],
    "kinova_gen3_6dof": [2.0, 0.26, 2.27, 0.0, 0.61, 0.0],
}
SPEEDUP = 20.0

BAD_SETTINGS = [
    {"host": ""}, {"host": "   "}, {"host": 7}, {"username": ""}, {"username": 3}, {"password": None},
]


BESIDE_RAD = 0.05
# The fingers' whole stroke on the grip check's stand-in: a gripper command that lasts until the Stop.
FINGER_STROKE_S = 2.0


def slowest_start(model: Any, joint_seconds: Callable[..., float], share: float) -> list[float]:
    """Retract with one endless joint just beside its angle, on the side the driver times the long way round,
    almost a full turn. No move a Lower sends is longer than a full turn of one joint."""
    retract = [float(v) for v in model.retract]
    starts = []
    for joint in model.continuous:
        for side in (-BESIDE_RAD, BESIDE_RAD):
            start = list(retract)
            start[joint] += side
            if model.limits[joint][0] <= start[joint] <= model.limits[joint][1]:
                starts.append(start)
    return max(starts, key=lambda start: joint_seconds(model, start, retract, share))


def _factory(slug: str) -> RigFactory:
    def rig(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Rig:
        pytest.importorskip("google.protobuf")
        from monorobot.hal.adapters.kinova_gen3 import adapter, link
        from tests.robots import fake_kortex

        cls = adapter.KinovaGen3Adapter if slug == "kinova_gen3_7dof" else adapter.KinovaGen3SixAdapter
        recorder = Recorder(fake_kortex.moves)
        arm = fake_kortex.FakeKortex(recorder, dof=cls.MODEL.dof, speedup=SPEEDUP)
        monkeypatch.setattr(link, "API_PORT", arm.port)
        settings = {"host": "127.0.0.1"}

        def build() -> RobotBase:
            return cls(**settings)

        def close() -> None:
            arm.stop()
            arm.assert_clean()

        def planned_s() -> float:
            return sum(arm.decoded(sent).reach_joint_angles.constraint.value
                       for sent in recorder.sent if sent.what == "ExecuteAction")

        slow: Callable[[RobotBase], object] = lambda a: a.move_joints(FAR[slug], 0.1)  # noqa: E731

        def slow_stop(seconds: float) -> None:
            def late() -> None:
                arm.before_stop_answer = None
                time.sleep(seconds)

            arm.before_stop_answer = late if seconds > 0 else None

        def gripper(adapter: RobotBase) -> object:
            arm.finger_stroke_s = FINGER_STROKE_S
            return gripper_command(adapter)

        def held(mark: int) -> bool:
            return any(s.what == "SendGripperCommand" and not s.moves for s in recorder.since(mark))

        return Rig(
            slug=slug, settings=settings, recorder=recorder, build=build, close=close, target=TARGETS[slug],
            slow_move=slow, break_connect=arm.close_listener, bad_settings=BAD_SETTINGS, hold_at=arm.hold_at,
            motors_on=arm.holds, rest_pose=list(cls.MODEL.retract),
            slowest_start=slowest_start(cls.MODEL, adapter.joint_seconds, adapter.LOWER_SHARE),
            planned_wait_s=planned_s, grip=Grip(command=gripper, slow_stop=slow_stop, held=held),
        )

    return rig


RIGS = {slug: _factory(slug) for slug in ("kinova_gen3_7dof", "kinova_gen3_6dof")}
