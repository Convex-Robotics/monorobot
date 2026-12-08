"""The Elephant Robotics myCobot 280, myCobot 320 and mechArm 270 (M5) first owner's checklist: what the arm says
about itself, then small checked moves, each one asked first.

Preview: the driver has only run against a stand-in for the arm's serial commands, written from pymycobot 4.0.7.
Writes a JSON report.

    uv run python scripts/check_mycobot.py --slug elephant_mycobot_280 --port /dev/cu.usbserial-0001   (macOS)
    uv run python scripts/check_mycobot.py --slug elephant_mecharm_270 --port /dev/ttyUSB0              (Linux)

Start with the arm on, its base board running the maker's Transponder firmware, its USB-C cable in, the space clear
and one hand on the arm: opening the port may restart the base board. On Linux, join the dialout group and log in
again first. The arm has no brakes and falls when its power is cut.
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
STEADY_DEG = 0.3
NUDGE_DEG = 5.0
NUDGE_TOLERANCE_DEG = 1.5
NUDGE_SPEED = 0.1
TIMED_DEG = 30.0
TIMED_SPEED = 1.0
SLOW_MOVE_DEG = 20.0
SLOW_SPEED = 0.1
STOP_AFTER_S = 1.0
STILL_DEG = 0.2
STILL_FOR_S = 0.3
STILL_WITHIN_S = 3.0


def _engine_version() -> str:
    try:
        return importlib.metadata.version("monorobot")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


@dataclass
class Step:
    number: int
    name: str
    result: str
    saw: str


@dataclass
class Checklist:
    slug: str
    settings: dict[str, Any]
    ask: Callable[[str], str] = input
    say: Callable[[str], None] = print
    make_adapter: Callable[..., Any] | None = None
    steps: list[Step] = field(default_factory=list)
    adapter: Any = None
    info: dict[str, Any] = field(default_factory=dict)

    def record(self, number: int, name: str, result: str, saw: str) -> None:
        self.steps.append(Step(number, name, result, saw))
        self.say(f"{result} {name}: {saw}")

    def yes(self, question: str) -> bool:
        return self.ask(f"{question} [yes/no] ").strip().lower() in ("y", "yes")

    def failed(self) -> bool:
        return any(step.result == "FAIL" for step in self.steps)

    def _degrees(self) -> list[float]:
        return [math.degrees(v) for v in self.adapter.get_joint_positions()]

    def _turn(self, joint: int, by_deg: float) -> list[float] | None:
        limits = self.adapter.get_joint_limits()
        start = self.adapter.get_joint_positions()
        for way in (1.0, -1.0):
            goal = list(start)
            goal[joint] += way * math.radians(by_deg)
            if all(lo <= v <= hi for v, (lo, hi) in zip(goal, limits, strict=True)):
                return goal
        return None


    def step0(self) -> bool:
        self.say(f"monorobot {_engine_version()}, robot type {self.slug}, settings {self.settings}")
        self.say("The driver is a preview: not yet run on a real robot.")
        self.say("Opening the port may restart the arm's base board. Hold the arm with one hand while it opens.")
        if not self.yes("Are you holding the arm, with the space around it clear?"):
            self.record(0, "ready", "FAIL", "the arm is not held; nothing was done")
            return False
        self.record(0, "ready", "PASS", "the arm is held")
        return True

    def step1(self) -> bool:
        build = self.make_adapter or _driver(self.slug)
        self.adapter = build(**self.settings)
        connected = self.adapter.connect()
        limp = self.yes("While the port opened, did the arm go limp, sag or move by itself?")
        self.info["limp at open"] = limp
        if limp:
            self.record(1, "port open", "FAIL", "the arm went limp or moved when its port opened: hold it every time "
                                                 "it is connected, and tell us")
        else:
            self.record(1, "port open", "PASS", "the arm held still while its port opened")
        if not connected:
            self.record(1, "connect", "FAIL", "the driver did not connect; its log says why")
            return False
        versions = self.adapter.get_firmware_versions()
        self.info.update({"system version": versions["system"], "base board version": versions["basic"]})
        degrees = [round(v, 2) for v in self._degrees()]
        self.info["angles"] = degrees
        self.record(1, "connect", "PASS", f"system {versions['system']}, base board {versions['basic']}, angles "
                                          f"{degrees} degrees")
        return not limp

    def step2(self) -> bool:
        readings = []
        for _ in range(READS):
            readings.append(self._degrees())
            time.sleep(0.05)
        spread = max(max(r[i] for r in readings) - min(r[i] for r in readings) for i in range(6))
        error = self.adapter.get_error_info()
        if spread > STEADY_DEG:
            self.record(2, "joints", "FAIL", f"the readings moved by {spread:.2f} degrees while the arm was still")
            return False
        self.record(2, "joints", "PASS", f"{READS} readings steady within {spread:.2f} degrees; the arm reports "
                                         f"{error['words']} (code {error['code']})")
        return True

    def step3(self) -> None:
        goal = self._turn(5, NUDGE_DEG)
        if goal is None or not self.yes(f"Let go of the arm, then turn joint 6 by {NUDGE_DEG:g} degrees and back, "
                                        f"slowly?"):
            self.record(3, "nudge joint 6", "SKIP", "not asked for" if goal is not None else "no room in its limits")
            return
        start = self.adapter.get_joint_positions()
        moved = self.adapter.move_joints(goal, NUDGE_SPEED)
        there = self.adapter.get_joint_positions()
        back = self.adapter.move_joints(start, NUDGE_SPEED)
        turned = math.degrees(there[5] - start[5])
        wanted = math.degrees(goal[5] - start[5])
        others = max(abs(math.degrees(there[j] - start[j])) for j in range(5))
        good = moved and back and abs(turned - wanted) <= NUDGE_TOLERANCE_DEG and others <= NUDGE_TOLERANCE_DEG
        way = "positive" if wanted > 0 else "negative"
        saw = (f"asked {wanted:+.1f} degrees, read {turned:+.1f}, other joints within {others:.1f}; moves returned "
               f"{moved} and {back}")
        if good:
            right_way = self.yes(f"Did joint 6 turn the {way} way the maker's drawing shows, and back?")
            saw += f"; turned the {way} way the maker's drawing shows: {right_way}"
            good = right_way
        self.record(3, "nudge joint 6", "PASS" if good else "FAIL", saw)

    def step4(self) -> None:
        number = self.adapter.speed_number(TIMED_SPEED)
        mapped = self.adapter.joint_speed_deg_s(number)
        goal = self._turn(0, TIMED_DEG)
        if goal is None or not self.yes(f"Time a {TIMED_DEG:g} degree turn of joint 1 (the base) at speed number "
                                        f"{number}, and back? The driver's map says {mapped:.0f} deg/s."):
            self.record(4, "timed turn", "SKIP", "not asked for" if goal is not None else "no room in its limits")
            return
        start = self.adapter.get_joint_positions()
        began = time.monotonic()
        moved = self.adapter.move_joints(goal, TIMED_SPEED)
        took = time.monotonic() - began
        turned = abs(math.degrees(self.adapter.get_joint_positions()[0] - start[0]))
        back = self.adapter.move_joints(start, TIMED_SPEED)
        if moved and took > 0:
            measured: float | str = round(turned / took, 1)
            saw = (f"{turned:.1f} degrees at speed number {number} took {took:.2f} s: about {measured:.0f} deg/s, "
                   f"with the driver's 10 Hz readings (the map says {mapped:.0f})")
        else:
            measured = "not measured: the move did not get there (the driver stops a move at its time limit)"
            saw = (f"the move to {TIMED_DEG:g} degrees did not get there: it turned {turned:.1f} degrees in "
                   f"{took:.2f} s and was stopped, so no speed was measured (the map says {mapped:.0f})")
        self.info["timed turn"] = {"speed number": number, "measured deg/s": measured, "map deg/s": mapped}
        self.record(4, "timed turn", "PASS" if moved and back else "FAIL",
                    f"{saw}; moves returned {moved} and {back}")

    def _still_after(self, since: float) -> float | None:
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

    def step5(self) -> None:
        goal = self._turn(0, SLOW_MOVE_DEG)
        if goal is None or not self.yes(f"Start a slow {SLOW_MOVE_DEG:g} degree turn of joint 1 and stop it after "
                                        f"{STOP_AFTER_S:g} s? The servos should hold where it stops."):
            self.record(5, "stop", "SKIP", "not asked for" if goal is not None else "no room in its limits")
            return
        out: dict[str, Any] = {}
        thread = threading.Thread(target=lambda: out.setdefault("moved", self.adapter.move_joints(goal, SLOW_SPEED)),
                                  daemon=True)
        thread.start()
        time.sleep(STOP_AFTER_S)
        stopped_at = time.monotonic()
        self.adapter.emergency_stop()
        thread.join(5.0)
        took = self._still_after(stopped_at)
        held = self.yes("Did the arm stop and hold where it stopped, without dropping?")
        good = out.get("moved") is False and took is not None and held
        self.record(5, "stop", "PASS" if good else "FAIL",
                    f"the move returned {out.get('moved')!r}; still {took:.2f} s after the stop; held: {held}"
                    if took is not None else f"the move returned {out.get('moved')!r}; not still within "
                                             f"{STILL_WITHIN_S:g} s; held: {held}")

    def step6(self) -> None:
        self.adapter.disconnect()
        self.say("The arm stays where it is, holding while it has power. Support it before you switch it off: it "
                 "has no brakes and falls when its power is cut.")
        self.record(6, "end", "PASS", "the close sent nothing; the arm holds where it is")

    def run(self) -> int:
        try:
            if self.step0() and self.step1() and self.step2():
                self.step3()
                self.step4()
                self.step5()
                self.step6()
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
    from monorobot.hal.adapters.elephant_mycobot.adapter import ADAPTERS

    return ADAPTERS[slug]


def main(argv: list[str] | None = None) -> int:
    from monorobot.hal.adapters.elephant_mycobot.adapter import ADAPTERS

    parser = argparse.ArgumentParser(description="The myCobot 280, myCobot 320 and mechArm 270 first owner's "
                                                 "checklist.")
    parser.add_argument("--slug", required=True, choices=sorted(ADAPTERS), help="the robot type of your arm")
    parser.add_argument("--port", required=True, help="the arm's serial device; never guessed")
    parser.add_argument("--report", type=Path, default=Path("mycobot_check.json"), help="where to write the report")
    args = parser.parse_args(argv)
    checklist = Checklist(args.slug, {"port": args.port})
    code = checklist.run()
    args.report.write_text(json.dumps(checklist.report(), indent=2) + "\n", encoding="utf-8")
    print(f"Report written to {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
