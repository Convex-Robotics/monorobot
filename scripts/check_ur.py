"""The Universal Robots first owner's checklist: what the controller says about itself, then small checked moves,
each one asked first.

Preview: not yet run on a real robot. The driver has only been run against a stand-in for the controller's
dashboard, script and RTDE interfaces. This script is for the first person who runs it on a real arm: it checks
what the stand-in could not (the controller's own answers, which way each joint turns, how a stop ends a move,
what a lost link does) and writes a small JSON report.

    uv run python scripts/check_ur.py --type universal_robots_ur5e --host 192.168.1.10

Before you start: the arm is in Remote Control (e-Series), the RTDE service is on in its security settings, the
space around it is clear, and the emergency stop button is in your hand. Nothing moves before you have answered.
Steps 0 to 2 only read. Step 3 offers to power the arm on and release its brakes (releasing moves it a little).
Step 4 offers to turn each joint in turn by 2 degrees and back, at a twentieth of the top speed, asking before each
joint; step 5 starts one slow move of the last wrist joint and stops it; step 6 starts the same slow move and then
stops the driver's heartbeat, as if the network had gone, and checks that the controller's own watchdog stops the arm
within about half a second. Each asks first and can be skipped. The arm has no built-in gripper, so step 7 is
skipped. The end stops the arm and leaves it powered where it is.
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
# The watchdog stops the program after half a second with no heartbeat; the arm then needs a moment to stand.
LOST_LINK_STILL_WITHIN_S = 1.5


def _engine_version() -> str:
    try:
        return importlib.metadata.version("monorobot")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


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
        build = self.make_adapter or _driver(self.slug)
        self.adapter = build(**self.settings)
        if not self.adapter.connect():
            self.record(1, "connect", "FAIL", "the driver did not connect; its log says why")
            return False
        self.info = {
            "software": self.adapter.get_controller_version(),
            "robot mode": self.adapter.get_robot_mode(),
            "safety mode": self.adapter.get_safety_mode(),
            "remote control": str(self.adapter.is_in_remote_control()),
        }
        self.record(1, "connect", "PASS", ", ".join(f"{k} {v}" for k, v in self.info.items()))
        return True

    def step2(self) -> bool:
        caps = type(self.adapter).CAPABILITIES
        lo, hi = caps["joint_limits_lo"], caps["joint_limits_hi"]
        readings = []
        for _ in range(READS):
            readings.append(self.adapter.get_joint_positions())
            time.sleep(0.05)
        outside = [i for i in range(6) for r in readings if not lo[i] <= r[i] <= hi[i]]
        spread = max(math.degrees(max(r[i] for r in readings) - min(r[i] for r in readings)) for i in range(6))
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

    def step3(self) -> bool:
        if self.adapter.get_robot_mode() == "RUNNING":
            self.record(3, "power on", "SKIP", "the arm was already running")
            return True
        if not self.yes("The arm is not running. Power it on and release its brakes now? Releasing moves it a "
                        "little."):
            self.record(3, "power on", "SKIP", "not asked for; the moves are skipped too")
            return False
        ok = self.adapter.power_on_and_release()
        self.record(3, "power on", "PASS" if ok else "FAIL", f"robot mode {self.adapter.get_robot_mode()}")
        return ok

    def step4(self) -> None:
        names = ("shoulder pan", "shoulder lift", "elbow", "wrist 1", "wrist 2", "wrist 3")
        caps = type(self.adapter).CAPABILITIES
        for i, name in enumerate(names):
            if not self.yes(f"Turn the {name} joint by {NUDGE_DEG:g} degrees and back, slowly?"):
                self.record(4, f"nudge {name}", "SKIP", "not asked for")
                continue
            start = self.adapter.get_joint_positions()
            goal = list(start)
            goal[i] += math.radians(NUDGE_DEG)
            if goal[i] > caps["joint_limits_hi"][i]:
                goal[i] = start[i] - math.radians(NUDGE_DEG)
            moved = self.adapter.move_joints(goal, NUDGE_SPEED)
            there = self.adapter.get_joint_positions()
            back = self.adapter.move_joints(start, NUDGE_SPEED)
            turned = math.degrees(there[i] - start[i])
            wanted = math.degrees(goal[i] - start[i])
            others = max(abs(math.degrees(there[j] - start[j])) for j in range(6) if j != i)
            good = moved and back and abs(turned - wanted) <= NUDGE_TOLERANCE_DEG and others <= NUDGE_TOLERANCE_DEG
            self.record(4, f"nudge {name}", "PASS" if good else "FAIL",
                        f"asked {wanted:+.2f} degrees, read {turned:+.2f}, other joints within {others:.2f}; "
                        f"moves returned {moved} and {back}. Did it turn the way the maker's drawing shows?")

    def _slow_wrist_move(self) -> tuple[threading.Thread, dict[str, Any]]:
        start = self.adapter.get_joint_positions()
        goal = list(start)
        goal[5] += math.radians(SLOW_MOVE_DEG) * (1 if start[5] < 0 else -1)
        out: dict[str, Any] = {}
        thread = threading.Thread(target=lambda: out.setdefault("moved", self.adapter.move_joints(goal, SLOW_SPEED)),
                                  daemon=True)
        thread.start()
        return thread, out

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

    def step5(self) -> None:
        if not self.yes(f"Start a slow {SLOW_MOVE_DEG:g} degree turn of wrist 3 and stop it after "
                        f"{STOP_AFTER_S:g} s?"):
            self.record(5, "stop", "SKIP", "not asked for")
            return
        thread, out = self._slow_wrist_move()
        time.sleep(STOP_AFTER_S)
        stopped_at = time.monotonic()
        self.adapter.emergency_stop()
        thread.join(5.0)
        took = self._still_after(stopped_at)
        good = out.get("moved") is False and took is not None
        self.record(5, "stop", "PASS" if good else "FAIL",
                    f"the move returned {out.get('moved')!r}; still {took:.2f} s after the stop" if took is not None
                    else f"the move returned {out.get('moved')!r}; not still within {STILL_WITHIN_S:g} s")

    def step6(self) -> None:
        if not self.yes(f"Start a slow {SLOW_MOVE_DEG:g} degree turn of wrist 3, then stop the driver's heartbeat "
                        f"after {STOP_AFTER_S:g} s, as if the network had gone? The arm's own watchdog should stop "
                        f"it."):
            self.record(6, "lost link", "SKIP", "not asked for")
            return
        thread, out = self._slow_wrist_move()
        time.sleep(STOP_AFTER_S)
        went = time.monotonic()
        self.adapter._hold_heartbeat()
        try:
            took = self._still_after(went)
            thread.join(5.0)
        finally:
            # Whatever happened, the arm is stopped before the heartbeat comes back.
            self.adapter.emergency_stop()
            self.adapter._release_heartbeat()
        good = out.get("moved") is False and took is not None and took <= LOST_LINK_STILL_WITHIN_S
        self.record(6, "lost link", "PASS" if good else "FAIL",
                    f"the move returned {out.get('moved')!r}; still {took:.2f} s after the heartbeat stopped "
                    f"(at most {LOST_LINK_STILL_WITHIN_S:g} s wanted)" if took is not None
                    else f"the move returned {out.get('moved')!r}; not still within {STILL_WITHIN_S:g} s of the "
                         f"heartbeat stopping")

    def step7(self) -> None:
        self.record(7, "gripper", "SKIP", "the arm has no built-in gripper")

    def step8(self) -> None:
        self.adapter.disconnect()
        stayed = self.yes("The driver has stopped and let go. Did the arm stay where it was, powered, without "
                          "sinking?")
        self.record(8, "end", "PASS" if stayed else "FAIL",
                    "it stays where it stops, as its stop effect says" if stayed
                    else "it did not stay where it stopped; its stop effect says it does")

    def run(self) -> int:
        try:
            if self.step0() and self.step1() and self.step2():
                if self.step3():
                    self.step4()
                    self.step5()
                    self.step6()
                self.step7()
                self.step8()
        finally:
            if self.adapter is not None and self.adapter.is_connected():
                self.adapter.disconnect()
        return 1 if self.failed() else 0

    def report(self) -> dict[str, Any]:
        return {
            "robot": self.slug, "engine": _engine_version(), "controller": self.info,
            "date": datetime.date.today().isoformat(),
            "steps": [{"step": s.number, "check": s.name, "result": s.result, "saw": s.saw} for s in self.steps],
        }


def _driver(slug: str) -> Callable[..., Any]:
    from monorobot.hal.adapters.universal_robots.adapter import ADAPTERS

    return ADAPTERS[slug]


def main(argv: list[str] | None = None) -> int:
    from monorobot.hal.adapters.universal_robots.adapter import ADAPTERS

    parser = argparse.ArgumentParser(description="The Universal Robots first owner's checklist.")
    parser.add_argument("--type", required=True, choices=sorted(ADAPTERS), help="the robot type of your arm")
    parser.add_argument("--host", required=True, help="the controller's address; never guessed")
    parser.add_argument("--report", type=Path, default=Path("ur_check.json"), help="where to write the report")
    args = parser.parse_args(argv)
    checklist = Checklist(args.type, {"host": args.host})
    code = checklist.run()
    args.report.write_text(json.dumps(checklist.report(), indent=2) + "\n", encoding="utf-8")
    print(f"Report written to {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
