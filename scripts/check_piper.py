"""The AgileX Piper and NERO first owner's checklist: what the arm says about itself, then small checked moves, each
one asked first.

Preview: not yet run on a real robot. The driver has only been run against a stand-in for the arm's CAN messages,
written from the maker's protocol. This script is for the first person who runs it on a real arm: it checks what the
stand-in could not (the arm's own answers, which way each joint turns, how the damped stop ends a move, the reset
after it) and writes a small JSON report.

    uv run --extra agilex_piper python scripts/check_piper.py --type agilex_piper --channel can0           (Linux)
    uv run --extra agilex_piper python scripts/check_piper.py --type agilex_piper --interface slcan \\
        --channel /dev/cu.usbmodem1                                                                        (macOS)

Before you start: the arm is on, its USB-CAN module is plugged in (on Linux, `sudo ip link set can0 up type can
bitrate 1000000`), the space around it is clear, something soft is under it, and its power switch is in your hand.
The stop of this arm lowers it slowly onto whatever is under it. Nothing moves before you have answered.
Steps 0 to 3 only read. Step 4 offers to turn each joint in turn by 2 degrees and back, at a twentieth of the top
speed, asking before each joint (the first one switches the motors on: the arm stiffens where it is). Step 5 offers
to open and close the gripper. Step 6 starts one slow move of the last joint and stops it with the damped stop, and
step 7 offers the reset after it, which lets the arm go limp. Each asks first and can be skipped. The end closes the
driver. With the motors on, it asks first: the close then does what the end of an app does, a slow move to the home
pose (every joint at 0) and then the same damped stop; a no sends the damped stop where the arm is.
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
# A joint at rest on a limit (a Piper's joints 2 and 3 fold to exactly 0) may read a little past it: a note, not a FAIL.
READING_SLACK_DEG = 0.5
NUDGE_DEG = 2.0
NUDGE_TOLERANCE_DEG = 1.0
NUDGE_SPEED = 0.05
SLOW_MOVE_DEG = 15.0
SLOW_SPEED = 0.05
STOP_AFTER_S = 1.0
STILL_DEG = 0.05
STILL_FOR_S = 0.3
# The damped stop lowers the arm slowly, so it may take a while to come to rest.
STILL_WITHIN_S = 10.0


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
    moved: bool = False

    def record(self, number: int, name: str, result: str, saw: str) -> None:
        self.steps.append(Step(number, name, result, saw))
        self.say(f"{result} {name}: {saw}")

    def yes(self, question: str) -> bool:
        return self.ask(f"{question} [yes/no] ").strip().lower() in ("y", "yes")

    def failed(self) -> bool:
        return any(step.result == "FAIL" for step in self.steps)

    def _joint_count(self) -> int:
        return len(self.adapter.get_joint_limits())

    # ------------------------------------------------------------------------------------------ steps

    def step0(self) -> bool:
        self.say(f"monorobot {_engine_version()}, robot type {self.slug}, settings {self.settings}")
        self.say("The driver is a preview: not yet run on a real robot.")
        self.say("This arm's stop lowers it slowly onto whatever is under it, so put something soft under it.")
        if not self.yes("Is the arm's power switch in your hand, the space around it clear and something soft "
                        "under it?"):
            self.record(0, "ready", "FAIL", "the power switch is not in reach; nothing was done")
            return False
        self.record(0, "ready", "PASS", "the power switch is in reach")
        return True

    def step1(self) -> bool:
        build = self.make_adapter or _driver(self.slug)
        self.adapter = build(**self.settings)
        if not self.adapter.connect():
            self.record(1, "connect", "FAIL", "the driver did not connect; its log says why")
            return False
        self.info = {
            "firmware": self.adapter.get_firmware_version(),
            "profile": self.adapter.get_firmware_profile(),
            "status": self.adapter.get_arm_status(),
            "control mode": self.adapter.get_control_mode(),
            "motors enabled": str(self.adapter.is_motors_enabled()),
        }
        self.record(1, "connect", "PASS", ", ".join(f"{k} {v}" for k, v in self.info.items()))
        return True

    def step2(self) -> bool:
        limits = self.adapter.get_joint_limits()
        count = len(limits)
        readings = []
        for _ in range(READS):
            readings.append(self.adapter.get_joint_positions())
            time.sleep(0.05)
        slack = math.radians(READING_SLACK_DEG)

        def past(i: int, value: float) -> float:
            return max(limits[i][0] - value, value - limits[i][1], 0.0)

        outside = sorted({i + 1 for r in readings for i in range(count) if past(i, r[i]) > slack})
        near = sorted({i + 1 for r in readings for i in range(count) if 0.0 < past(i, r[i]) <= slack})
        spread = max(math.degrees(max(r[i] for r in readings) - min(r[i] for r in readings)) for i in range(count))
        degrees = [round(math.degrees(v), 2) for v in readings[-1]]
        if outside:
            self.record(2, "joints", "FAIL", f"joints {outside} read more than {READING_SLACK_DEG:g} degrees outside "
                                             f"the limits: {degrees} degrees")
            return False
        if spread > STEADY_DEG:
            self.record(2, "joints", "FAIL", f"the readings moved by {spread:.2f} degrees while the arm was still")
            return False
        note = (f"; joints {near} read a little past a limit (within {READING_SLACK_DEG:g} degrees), as at rest on "
                f"it" if near else "")
        self.record(2, "joints", "PASS", f"{READS} readings inside the limits, steady within {spread:.3f} degrees: "
                                         f"{degrees}{note}")
        if count == 7:
            # NERO's seventh joint is read from a frame no protocol table confirms: ask before trusting it.
            if self.yes(f"Joint 7 reads {degrees[6]:+.1f} degrees. Is that where it is (on the arm's own web page or "
                        f"by eye)?"):
                self.record(2, "joint 7", "PASS", f"joint 7 reads {degrees[6]:+.1f} degrees, as the arm is")
            else:
                self.record(2, "joint 7", "FAIL", f"joint 7 reads {degrees[6]:+.1f} degrees, not where it is; do not "
                                                  f"move the arm with this driver")
                return False
        return True

    def step3(self) -> None:
        reported = self.adapter.get_reported_limits()
        used = self.adapter.get_joint_limits()
        missing = [i + 1 for i, pair in enumerate(reported) if not pair]
        shown = "; ".join(f"J{i + 1} {math.degrees(lo):.1f}..{math.degrees(hi):.1f}" for i, (lo, hi) in enumerate(used))
        if missing:
            self.record(3, "limits", "FAIL", f"joints {missing} did not report their limits; the declared ones are "
                                             f"used: {shown} degrees")
        else:
            self.record(3, "limits", "PASS", f"every joint reported its limits; moves are checked against {shown} "
                                             f"degrees")

    def _first_move_note(self) -> str:
        if self.moved:
            return ""
        note = " The motors switch on first: the arm stiffens where it is."
        if self._joint_count() == 7:
            # The NERO's enable word, 0xFF for every motor, is not confirmed on a real NERO.
            note += (" This driver switches a NERO's motors on with a value no protocol table confirms: watch that "
                     "every joint stiffens, and switch the arm off if one does not.")
        return note

    def step4(self) -> bool:
        limits = self.adapter.get_joint_limits()
        any_asked = False
        for i in range(len(limits)):
            if not self.yes(f"Turn joint {i + 1} by {NUDGE_DEG:g} degrees and back, slowly?{self._first_move_note()}"):
                self.record(4, f"nudge joint {i + 1}", "SKIP", "not asked for")
                continue
            any_asked = True
            # A joint resting a little past a limit is moved from just inside it, so no target is outside.
            start = [min(max(v, lo), hi) for v, (lo, hi) in zip(self.adapter.get_joint_positions(), limits,
                                                                  strict=True)]
            goal = list(start)
            goal[i] += math.radians(NUDGE_DEG)
            if goal[i] > limits[i][1]:
                goal[i] = start[i] - math.radians(NUDGE_DEG)
            if goal[i] < limits[i][0]:
                self.record(4, f"nudge joint {i + 1}", "SKIP", "no room inside its limits")
                continue
            way = "positive" if goal[i] > start[i] else "negative"
            self.moved = True
            moved = self.adapter.move_joints(goal, NUDGE_SPEED)
            there = self.adapter.get_joint_positions()
            back = self.adapter.move_joints(start, NUDGE_SPEED)
            turned = math.degrees(there[i] - start[i])
            wanted = math.degrees(goal[i] - start[i])
            others = max(abs(math.degrees(there[j] - start[j])) for j in range(len(start)) if j != i)
            good = moved and back and abs(turned - wanted) <= NUDGE_TOLERANCE_DEG and others <= NUDGE_TOLERANCE_DEG
            saw = (f"asked {wanted:+.2f} degrees, read {turned:+.2f}, other joints within {others:.2f}; moves returned "
                   f"{moved} and {back}")
            if good:
                right_way = self.yes(f"Did joint {i + 1} turn the {way} way the maker's drawing shows, and back?")
                saw += f"; turned the {way} way the maker's drawing shows: {right_way}"
                good = right_way
            self.record(4, f"nudge joint {i + 1}", "PASS" if good else "FAIL", saw)
        return any_asked

    def step5(self) -> None:
        if not self.adapter.CAPABILITIES.get("has_gripper"):
            self.record(5, "gripper", "SKIP", "this driver drives no gripper on this arm")
            return
        if not self.yes("Open the gripper fully, then close it?"):
            self.record(5, "gripper", "SKIP", "not asked for")
            return
        self.moved = True
        opened = self.adapter.gripper_open()
        wide = self.adapter.gripper_get_width()
        closed = self.adapter.gripper_close(force=1.0)
        shut = self.adapter.gripper_get_width()
        good = opened and closed and wide > 0.9 and shut < 0.1
        self.record(5, "gripper", "PASS" if good else "FAIL",
                    f"open returned {opened} at {wide:.2f} of its stroke, close returned {closed} at {shut:.2f}")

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

    def step6(self) -> bool:
        if not self.yes(f"Start a slow {SLOW_MOVE_DEG:g} degree turn of the last joint and stop it after "
                        f"{STOP_AFTER_S:g} s? The stop lowers the arm slowly onto what is under it."):
            self.record(6, "stop", "SKIP", "not asked for")
            return False
        limits = self.adapter.get_joint_limits()
        last = len(limits) - 1
        start = self.adapter.get_joint_positions()
        goal = list(start)
        step = math.radians(SLOW_MOVE_DEG)
        goal[last] = start[last] + step if start[last] + step <= limits[last][1] else start[last] - step
        out: dict[str, Any] = {}
        self.moved = True
        thread = threading.Thread(target=lambda: out.setdefault("moved", self.adapter.move_joints(goal, SLOW_SPEED)),
                                  daemon=True)
        thread.start()
        time.sleep(STOP_AFTER_S)
        stopped_at = time.monotonic()
        self.adapter.emergency_stop()
        thread.join(5.0)
        took = self._still_after(stopped_at)
        status = self.adapter.get_arm_status()
        slow = self.yes("Did the arm lower itself slowly, without falling?")
        good = out.get("moved") is False and took is not None and status == "emergency stop" and slow
        self.record(6, "stop", "PASS" if good else "FAIL",
                    f"the move returned {out.get('moved')!r}; still {took:.2f} s after the stop; the arm says "
                    f"{status!r}; lowered slowly: {slow}" if took is not None
                    else f"the move returned {out.get('moved')!r}; not still within {STILL_WITHIN_S:g} s")
        return True

    def step7(self) -> None:
        if not self.yes("Reset the arm now? It goes limp at once: do it only with the arm resting on something or "
                        "held."):
            self.record(7, "reset", "SKIP", "not asked for; the arm stays in its stop until it is reset or "
                                            "switched off and on")
            return
        ok = self.adapter.reset_after_stop()
        self.record(7, "reset", "PASS" if ok else "FAIL", f"the arm says {self.adapter.get_arm_status()!r}")

    def step8(self) -> None:
        on = self.adapter.is_motors_enabled() and self.adapter.get_arm_status() == "normal"
        if not on:
            self.adapter.disconnect()
            self.record(8, "end", "PASS", "the motors were off or the arm was in its stop, so the close sent nothing")
            return
        if not self.yes("The motors are on. As at the end of an app, the close moves the arm slowly to its home pose "
                        "(every joint at 0), then sends the damped stop. Close that way now? A no sends the damped "
                        "stop where the arm is."):
            self.adapter.emergency_stop()
            self.adapter.disconnect()
            self.record(8, "end", "SKIP", "not asked for; the damped stop went out where the arm was")
            return
        self.adapter.disconnect()
        ended = self.yes("Did the arm move slowly to its home pose, then lower itself slowly, without falling?")
        self.record(8, "end", "PASS" if ended else "FAIL",
                    "it moved home, then settled under the damped stop" if ended
                    else "it did not move home slowly and then settle; the end of an app should")

    def run(self) -> int:
        try:
            if self.step0() and self.step1() and self.step2():
                self.step3()
                self.step4()
                self.step5()
                if self.step6():
                    self.step7()
                self.step8()
        finally:
            if self.adapter is not None and self.adapter.is_connected():
                # Cut short: the damped stop where the arm is, so the close does not move it home unasked.
                if self.adapter.is_motors_enabled():
                    self.adapter.emergency_stop()
                self.adapter.disconnect()
        return 1 if self.failed() else 0

    def report(self) -> dict[str, Any]:
        return {
            "robot": self.slug, "engine": _engine_version(), "arm": self.info,
            "date": datetime.date.today().isoformat(),
            "steps": [{"step": s.number, "check": s.name, "result": s.result, "saw": s.saw} for s in self.steps],
        }


def _driver(slug: str) -> Callable[..., Any]:
    from monorobot.hal.adapters.agilex_piper.adapter import ADAPTERS

    return ADAPTERS[slug]


def main(argv: list[str] | None = None) -> int:
    from monorobot.hal.adapters.agilex_piper.adapter import ADAPTERS

    parser = argparse.ArgumentParser(description="The AgileX Piper and NERO first owner's checklist.")
    parser.add_argument("--type", required=True, choices=sorted(ADAPTERS), help="the robot type of your arm")
    parser.add_argument("--channel", required=True, help="can0 on Linux, the USB-CAN module's serial device on "
                                                         "macOS; never guessed")
    parser.add_argument("--interface", choices=("socketcan", "slcan"), help="socketcan on Linux, slcan on macOS "
                                                                           "(the default for this system)")
    parser.add_argument("--firmware", help="only when the arm does not say its firmware: S-V1.8-8, or 1.12 on a "
                                           "NERO")
    parser.add_argument("--fresh-start", action="store_true",
                        help="only for a Piper on firmware below S-V1.8-5: the arm was switched off and on just now")
    parser.add_argument("--report", type=Path, default=Path("piper_check.json"), help="where to write the report")
    args = parser.parse_args(argv)
    settings: dict[str, Any] = {"channel": args.channel}
    if args.interface:
        settings["interface"] = args.interface
    if args.firmware:
        settings["firmware"] = args.firmware
    if args.fresh_start:
        settings["fresh_start"] = True
    checklist = Checklist(args.type, settings)
    code = checklist.run()
    args.report.write_text(json.dumps(checklist.report(), indent=2) + "\n", encoding="utf-8")
    print(f"Report written to {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
