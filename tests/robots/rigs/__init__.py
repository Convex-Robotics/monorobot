"""Rigs: each builds one driver against its fake, for the conformance suite.

Each ``<family>.py`` here holds ``RIGS: dict[str, Callable[[pytest.MonkeyPatch, Path], Rig]]``, slug to factory.
The folder is globbed, so a new driver adds a file and edits nothing else.
"""

from __future__ import annotations

import importlib
import threading
import time
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.base import RobotBase
from tests.robots.record import Recorder


@dataclass
class Grip:
    """What the check of a Stop during a gripper command needs from a rig whose robot has a gripper."""

    command: Callable[[RobotBase], Any]       # a gripper command that moves the stand-in's gripper
    # The stop's first call to the robot takes this many seconds more on the stand-in; 0 takes it back.
    slow_stop: Callable[[float], None]
    # Since this recorder mark, the gripper was sent its own stop or a hold where it is; never true of a gripper
    # sent nothing at the stop.
    held: Callable[[int], bool]
    # The command runs at least 0.5 s on the stand-in unless a stop ends it. False: it returns at once, and the check
    # asks only that the stop holds the gripper.
    lasts: bool = True
    # The driver the check builds when it differs from the rig's own, such as a gripper given as a setting.
    build: Callable[[], RobotBase] | None = None


# How far short of its command's end, 0.0 closed to 1.0 open, a simulated gripper held by a stop must be.
SIM_SHORT_OF_END = 0.02


class SlowCall:
    """After ``arm(seconds)``, the next ``wait()`` on the same thread sleeps that long, once. Other threads never
    wait."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owed: dict[int, float] = {}

    def arm(self, seconds: float) -> None:
        with self._lock:
            if seconds > 0:
                self._owed[threading.get_ident()] = seconds
            else:
                self._owed.pop(threading.get_ident(), None)

    def wait(self) -> None:
        with self._lock:
            seconds = self._owed.pop(threading.get_ident(), 0.0)
        if seconds:
            time.sleep(seconds)


def slow_next_send(recorder: Recorder) -> SlowCall:
    """A ``Grip.slow_stop`` for a stand-in that records each call as it takes it: the call waits after it is
    recorded and before the stand-in answers."""
    slow = SlowCall()
    add = recorder.add

    def slowed(*args: Any, **kwargs: Any) -> Any:
        sent = add(*args, **kwargs)
        slow.wait()
        return sent

    recorder.add = slowed  # type: ignore[method-assign]
    return slow


def sim_gripper_held(recorder: Recorder, arm: Any) -> bool:
    """A ``Grip.held`` for a simulated arm whose ``set_goal(joints, gripper)`` the rig records: the gripper's goal is
    where it is, short of the end its last goal sent it to."""
    ends = [sent.args[1] if len(sent.args) > 1 else sent.kwargs.get("gripper")
            for sent in recorder.sent if sent.what == "set_goal"]
    ends = [end for end in ends if end is not None]
    with arm.lock:
        here, goal = arm.gripper, arm.gripper_goal
    return bool(ends) and goal == here and abs(here - min(1.0, max(0.0, float(ends[-1])))) > SIM_SHORT_OF_END


def gripper_command(adapter: RobotBase) -> Any:
    """Open a gripper that is mostly closed, else close it: either way its fingers have a long way to go."""
    width = adapter.gripper_get_width()  # type: ignore[attr-defined]
    return adapter.gripper_close() if width > 0.5 else adapter.gripper_open()  # type: ignore[attr-defined]


@dataclass
class Rig:
    slug: str
    settings: dict[str, Any]                       # constructor settings pointing at the fake
    recorder: Recorder
    build: Callable[[], RobotBase]                 # the adapter class with settings; must open nothing
    close: Callable[[], None]                      # stops the fakes
    target: list[float] | None                     # a joint target inside the limits; None with no joints
    slow_move: Callable[[RobotBase], Any] | None   # blocks at least 0.5 s on the fake; None when moves don't block
    break_connect: Callable[[], None] | None       # the next connect fails; None to skip that check
    # Each is laid over ``settings``; building the adapter class with the result raises ValueError.
    bad_settings: list[dict[str, Any]] = field(default_factory=list)
    # A walking humanoid's rig: (channel, what, args, kwargs) -> True for a call that would make the robot go limp.
    limp: Callable[[str, str, tuple, dict], bool] | None = None
    # A rig whose class sets ``LOWER`` gives these three; every other rig leaves them None.
    hold_at: Callable[[list[float]], None] | None = None   # the fake arm holds at these joints (radians), motors on
    motors_on: Callable[[], list[bool]] | None = None      # which of its motors are on
    rest_pose: list[float] | None = None                   # the joints its driver lowers it to, from the driver's table
    # Optional, for the check of ``LOWER_MOST_S``: the start whose Lower takes longest, and the seconds the driver's
    # moves asked the arm to take since the rig was made. Without them the check lowers from ``target``.
    slowest_start: list[float] | None = None
    planned_wait_s: Callable[[], float] | None = None
    grip: Grip | None = None


RigFactory = Callable[[pytest.MonkeyPatch, Path], Rig]

# How long a head rig's slow move takes at most, in seconds; the conformance suite stops it well before.
SLOW_HEAD_MOVE_S = 5.0


def slow_head_move(adapter: RobotBase) -> Any:
    """A head rig's ``slow_move``. The head's fake must take the whole duration too."""
    from monorobot.hal.limits import declared_range

    head = adapter.CAPABILITIES["head"]
    middle = [sum(declared_range(head, key)) / 2 for key in ("roll", "pitch", "yaw")]
    lower, upper = declared_range(head, "duration_s")
    return adapter.move_head(*middle, duration=max(lower, min(upper, SLOW_HEAD_MOVE_S)))


class _ShortSleeps:
    def __init__(self, longest_s: float) -> None:
        self._longest_s = longest_s

    def sleep(self, seconds: float) -> None:
        time.sleep(min(seconds, self._longest_s))

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


def short_sleeps(monkeypatch: pytest.MonkeyPatch, module: types.ModuleType, longest_s: float) -> None:
    """Cap ``module``'s sleeps at ``longest_s``, for a driver that sleeps a fixed time its fake does not need. The
    process's ``time`` stays as it is."""
    assert module.time is time, f"{module.__name__} does not use the time module by that name"
    monkeypatch.setattr(module, "time", _ShortSleeps(longest_s))


def all_rigs() -> dict[str, RigFactory]:
    found: dict[str, RigFactory] = {}
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.stem.startswith("_"):
            continue
        module = importlib.import_module(f"{__name__}.{path.stem}")
        for slug, factory in module.RIGS.items():
            if slug in found:
                raise RuntimeError(f"two rigs for {slug}: one is in {path.name}")
            found[slug] = factory
    return found


__all__ = ["SIM_SHORT_OF_END", "SLOW_HEAD_MOVE_S", "Grip", "Rig", "RigFactory", "SlowCall", "all_rigs",
           "gripper_command", "short_sleeps", "sim_gripper_held", "slow_head_move", "slow_next_send"]
