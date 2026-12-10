"""The UFACTORY first owner's checklist (xArm 5, 6, 7, Lite 6, 850): what the arm says about itself, then small
checked moves, each one asked first.

Preview: not yet run on a real robot. The driver has only been run against a stand-in for xarm-python-sdk 1.18.12.
This script is for the first person who runs it on a real arm: it checks what the stand-in could not (the arm's own
answers, which way each joint turns, how a stop ends a move and where the arm stays after it, the gripper) and
writes a small JSON report.

    uv run --extra ufactory_xarm python scripts/check_xarm.py --type ufactory_xarm6 --host 192.168.1.208

Before you start: the arm is clamped down, the space around it is clear, and the emergency stop button is in your
hand. Nothing moves before you have answered. Step 1 asks before it connects, because connecting turns the arm's
motors on and sets it ready (none of that moves it). The driver refuses to connect to an arm that reports an error
or a warning; step 1 then offers to clear them (the driver's clear_errors(), which moves nothing), asking first, and
connects again. Step 2 only reads. Step 3 offers to turn each
joint in turn by 2 degrees and back, at a twentieth of the top speed, asking before each joint. Step 4 starts one
slow turn of the last joint and stops it after a second. Step 5, with a gripper set, closes and opens it. The end
stops the arm and leaves it where it is, motors on.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import json
import math
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

READS = 10
STEADY_DEG = 0.2                 # every reading of a joint within this of the others: the arm is still
NUDGE_DEG = 2.0
NUDGE_TOLERANCE_DEG = 0.5
NUDGE_SPEED = 0.05
SLOW_MOVE_DEG = 15.0
SLOW_SPEED = 0.05
STOP_AFTER_S = 1.0
STILL_DEG = 0.05
STILL_FOR_S = 0.3
STILL_WITHIN_S = 5.0
GRIPPERS = ("none", "xarm_gripper", "g2", "lite6")


def _engine_version() -> str:
    try:
        return importlib.metadata.version("monorobot")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


class _Ended(Exception):
    """A step failed with a driver error; the run ends there."""


@dataclass
class Step:
    number: int
    name: str
    result: str                  # PASS, FAIL or SKIP
    saw: str


@dataclass
class Checklist:
    """One run. ``ask`` and ``say`` talk to the person; ``make_adapter`` builds the driver from the settings."""

    slug: str
    settings: dict[str, Any]
    ask: Callable[[str], str] = input
    say: Callable[[str], None] = print
    make_adapter: Callable[..., Any] | None = None
    steps: list[Step] = field(default_factory=list)
    adapter: Any = None
    info: dict[str, str] = field(default_factory=dict)

    def record(self, number: int, name: str, result: str, saw: str) -> None:
        self.steps.append(Step(number, name, result, saw))
        self.say(f"{result} {name}: {saw}")

    def yes(self, question: str) -> bool:
        return self.ask(f"{question} [yes/no] ").strip().lower() in ("y", "yes")

    def failed(self) -> bool:
        return any(step.result == "FAIL" for step in self.steps)

    # ------------------------------------------------------------------------------------------ steps

    def step0(self) -> bool:
        self.say(f"monorobot {_engine_version()}, robot type {self.slug}, settings {self.settings}")
        self.say("The driver is a preview: not yet run on a real robot.")
        if not self.yes("Is the arm's emergency stop button in your hand, and the space around the arm clear?"):
            self.record(0, "ready", "FAIL", "the emergency stop is not in reach; nothing was done")
            return False
        self.record(0, "ready", "PASS", "the emergency stop is in reach")
        return True

    def step1(self) -> bool:
        if not self.yes("Connect now? Connecting turns the arm's motors on and sets it ready to move. It does not "
                        "move the arm, and it refuses an arm that reports an error or a warning."):
            self.record(1, "connect", "SKIP", "not asked for; nothing was sent")
            return False
        build = self.make_adapter or _driver(self.slug)
        self.adapter = build(**self.settings)
        connected = self.adapter.connect()
        codes = getattr(self.adapter, "refused_codes", None)
        if not connected and codes:
            if not self.yes(f"The arm reports error {codes[0]} and warning {codes[1]} (the maker's error list says "
                            f"what each means). With the cause fixed and the arm clear, clear them now (the "
                            f"driver's clear_errors(); it moves nothing) and connect again?"):
                self.record(1, "connect", "FAIL", f"the arm reports error {codes[0]} and warning {codes[1]}; "
                                                  f"they were not cleared and nothing was enabled")
                return False
            if not self.adapter.clear_errors():
                self.record(1, "connect", "FAIL", f"error {codes[0]} and warning {codes[1]} could not be cleared; "
                                                  f"the driver's log says why")
                return False
            self.say(f"Cleared error {codes[0]} and warning {codes[1]}.")
            connected = self.adapter.connect()
        if not connected:
            self.record(1, "connect", "FAIL", "the driver did not connect; its log says why")
            return False
        errors = self.adapter.get_error_codes()
        self.info = {
            "firmware": self.adapter.get_controller_version(),
            "serial": self.adapter.get_serial_number(),
            "state": self.adapter.get_arm_state(),
            "error and warning": f"{errors[0]} and {errors[1]}",
        }
        self.record(1, "connect", "PASS", ", ".join(f"{k} {v}" for k, v in self.info.items()))
        return True

    def step2(self) -> bool:
        caps = type(self.adapter).CAPABILITIES
        lo, hi = caps["joint_limits_lo"], caps["joint_limits_hi"]
        count = len(lo)
        readings = []
        for _ in range(READS):
            readings.append(self.adapter.get_joint_positions())
            time.sleep(0.05)
        outside = [i for i in range(count) for r in readings if not lo[i] <= r[i] <= hi[i]]
        spread = max(math.degrees(max(r[i] for r in readings) - min(r[i] for r in readings)) for i in range(count))
        degrees = [round(math.degrees(v), 2) for v in readings[-1]]
        if outside:
            self.record(2, "joints", "FAIL", f"joints {sorted(set(outside))} read outside the declared limits: "
                                             f"{degrees} degrees")
            return False
        if spread > STEADY_DEG:
            self.record(2, "joints", "FAIL", f"the readings moved by {spread:.2f} degrees while the arm was still")
            return False
        self.record(2, "joints", "PASS", f"{READS} readings inside the limits, steady within {spread:.3f} degrees: "
                                         f"{degrees}")
        return True

    def step3(self) -> None:
        caps = type(self.adapter).CAPABILITIES
        count = len(caps["joint_limits_lo"])
        for i in range(count):
            name = f"joint {i + 1}"
            if not self.yes(f"Turn {name} by {NUDGE_DEG:g} degrees and back, slowly?"):
                self.record(3, f"nudge {name}", "SKIP", "not asked for")
                continue
            start = self.adapter.get_joint_positions()
            lo, hi = caps["joint_limits_lo"][i], caps["joint_limits_hi"][i]
            goal = list(start)
            goal[i] += math.radians(NUDGE_DEG)
            if goal[i] > hi:
                goal[i] = start[i] - math.radians(NUDGE_DEG)
            if not lo <= goal[i] <= hi:
                self.record(3, f"nudge {name}", "SKIP", f"{NUDGE_DEG:g} degrees either way would cross a limit of "
                                                        f"{name}; it was not moved")
                continue
            moved = self.adapter.move_joints(goal, NUDGE_SPEED)
            there = self.adapter.get_joint_positions()
            back = self.adapter.move_joints(start, NUDGE_SPEED)
            turned = math.degrees(there[i] - start[i])
            wanted = math.degrees(goal[i] - start[i])
            others = max(abs(math.degrees(there[j] - start[j])) for j in range(count) if j != i)
            good = moved and back and abs(turned - wanted) <= NUDGE_TOLERANCE_DEG and others <= NUDGE_TOLERANCE_DEG
            self.record(3, f"nudge {name}", "PASS" if good else "FAIL",
                        f"asked {wanted:+.2f} degrees, read {turned:+.2f}, other joints within {others:.2f}; "
                        f"moves returned {moved} and {back}. Did it turn the way the maker's drawing shows?")

    def _still_after(self, since: float) -> float | None:
        """Seconds from ``since`` until the arm stood still, or None if it did not within ``STILL_WITHIN_S``."""
        still_for, last = 0.0, self.adapter.get_joint_positions()
        while time.monotonic() - since < STILL_WITHIN_S:
            time.sleep(0.05)
            now = self.adapter.get_joint_positions()
            if max(abs(math.degrees(a - b)) for a, b in zip(now, last, strict=True)) <= STILL_DEG:
                still_for += 0.05
                if still_for >= STILL_FOR_S:
                    return time.monotonic() - since - still_for
            else:
                still_for = 0.0
            last = now
        return None

    def step4(self) -> None:
        last = len(type(self.adapter).CAPABILITIES["joint_limits_lo"])
        if not self.yes(f"Start a slow {SLOW_MOVE_DEG:g} degree turn of joint {last} and stop it after "
                        f"{STOP_AFTER_S:g} s?"):
            self.record(4, "stop", "SKIP", "not asked for")
            return
        start = self.adapter.get_joint_positions()
        goal = list(start)
        goal[-1] += math.radians(SLOW_MOVE_DEG) * (1 if start[-1] < 0 else -1)
        out: dict[str, Any] = {}
        thread = threading.Thread(target=lambda: out.setdefault("moved", self.adapter.move_joints(goal, SLOW_SPEED)),
                                  daemon=True)
        thread.start()
        time.sleep(STOP_AFTER_S)
        stopped_at = time.monotonic()
        self.adapter.emergency_stop()
        thread.join(5.0)
        took = self._still_after(stopped_at)
        state = self.adapter.get_arm_state()
        good = out.get("moved") is False and took is not None and state.startswith("stopped")
        timing = f"still {took:.2f} s after the stop" if took is not None else \
            f"not still within {STILL_WITHIN_S:g} s"
        self.record(4, "stop", "PASS" if good else "FAIL",
                    f"the move returned {out.get('moved')!r}; {timing}; the arm says it is {state}")

    def step5(self) -> None:
        gripper = self.settings.get("gripper", "none")
        if gripper == "none":
            self.record(5, "gripper", "SKIP", "no gripper set (give --gripper to check one)")
            return
        if not self.yes(f"Close the gripper ({gripper}), then open it fully? Keep fingers out of it."):
            self.record(5, "gripper", "SKIP", "not asked for")
            return
        closed = self.adapter.gripper_close()
        shut = self.adapter.gripper_get_width()
        opened = self.adapter.gripper_open()
        wide = self.adapter.gripper_get_width()
        seen = self.yes("Did the gripper close, then open fully?")
        good = closed and opened and seen and (gripper == "lite6" or (shut <= 0.05 and wide >= 0.95))
        saw = f"close returned {closed}, read {shut:.2f} open; open returned {opened}, read {wide:.2f}"
        if gripper == "xarm_gripper":
            saw += "; measure the opening between the fingers: the driver takes it for 85 mm"
        self.record(5, "gripper", "PASS" if good else "FAIL", saw)

    def step6(self) -> None:
        self.adapter.disconnect()
        stayed = self.yes("The driver has stopped the arm and let go. Did the arm stay where it was, without "
                          "sinking?")
        self.record(6, "end", "PASS" if stayed else "FAIL",
                    "it stays where it stops, as its stop effect says" if stayed
                    else "it did not stay where it stopped; its stop effect says it does")

    def _guarded(self, number: int, name: str, step: Callable[[], Any]) -> Any:
        """Run one step; an exception from the driver is a FAIL of that step (and ends the run), not a traceback."""
        try:
            return step()
        except Exception as exc:  # noqa: BLE001 - every driver error goes in the report
            self.record(number, name, "FAIL", f"the driver raised {type(exc).__name__}: {exc}")
            raise _Ended from exc

    def run(self) -> int:
        steps = [(0, "ready", self.step0), (1, "connect", self.step1), (2, "joints", self.step2)]
        later = [(3, "nudge", self.step3), (4, "stop", self.step4), (5, "gripper", self.step5),
                 (6, "end", self.step6)]
        try:
            if all(self._guarded(*step) for step in steps):
                for step in later:
                    self._guarded(*step)
        except _Ended:
            pass
        finally:
            if self.adapter is not None and self.adapter.is_connected():
                self.adapter.disconnect()
        return 1 if self.failed() else 0

    def report(self) -> dict[str, Any]:
        return {
            "robot": self.slug, "engine": _engine_version(), "arm": self.info,
            "date": datetime.date.today().isoformat(),
            "steps": [{"step": s.number, "check": s.name, "result": s.result, "saw": s.saw} for s in self.steps],
        }


def _driver(slug: str) -> Callable[..., Any]:
    from monorobot.hal.adapters.ufactory_xarm.adapter import ADAPTERS

    return ADAPTERS[slug]


def main(argv: list[str] | None = None) -> int:
    from monorobot.hal.adapters.ufactory_xarm.adapter import ADAPTERS

    parser = argparse.ArgumentParser(description="The UFACTORY first owner's checklist.")
    parser.add_argument("--type", required=True, choices=sorted(ADAPTERS), help="the robot type of your arm")
    parser.add_argument("--host", required=True, help="the arm's address; never guessed")
    parser.add_argument("--gripper", choices=GRIPPERS, default="none", help="the gripper on the arm, if any")
    parser.add_argument("--report", type=Path, default=Path("xarm_check.json"), help="where to write the report")
    args = parser.parse_args(argv)
    settings: dict[str, Any] = {"host": args.host}
    if args.gripper != "none":
        settings["gripper"] = args.gripper
    checklist = Checklist(args.type, settings)
    code = 1
    try:
        code = checklist.run()
    finally:
        args.report.write_text(json.dumps(checklist.report(), indent=2) + "\n", encoding="utf-8")
        print(f"Report written to {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
