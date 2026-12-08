"""The Reachy Mini first owner's checklist: what the daemon says about itself, then small checked moves, each one
asked first.

Preview: not yet run on a real robot. The driver has only been run against a stand-in for the Reachy Mini daemon.
This script is for the first person who runs it on a real Reachy Mini: it checks what the stand-in could not (the
daemon's own answers, which way each part turns, how a stop ends a move) and writes a small JSON report. It needs
no extra: the driver speaks the daemon's HTTP API with the standard library.

    uv run python scripts/check_reachy_mini.py --host localhost            # a Lite, its daemon on this computer
    uv run python scripts/check_reachy_mini.py --host reachy-mini.local    # a Wireless

Before you start: the daemon runs (for a Lite, start it with the maker's desktop app or reachy-mini-daemon; a
Wireless starts its own when it is on), the space around the robot is clear, and you can cut its power.
Nothing moves before you have answered. Steps 0 to 2 only read. Step 3 offers to wake the robot up when its motors
are off (it turns its body to face front, lifts its head and plays a short sound on its speaker). Step 4 offers to
turn each part in turn a little and back (the head's roll, pitch and yaw, the body, each antenna), asking before
each, then asks you which way it went; step 5 starts one slow turn of the head and stops it; step 6 offers to look
at a point ahead and to the left, then asks you whether the head faced it; step 7 offers to put the robot to sleep
(it turns its body to face front, lowers its head, and the daemon turns the motors off). Each asks first and can
be skipped. The end lets go and leaves the robot where it is. This script never asks the daemon for the camera,
the microphones, the sound direction or the IMU.

Not checked here: the stop reaches the moves started through the daemon's HTTP API, which are the only ones the
daemon lists. A move another program runs through the maker's Python SDK is not listed, so the stop does not end
it; if you run such a program, check that by hand, with the robot's power in reach.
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

SLUG = "pollen_reachy_mini"
READS = 10
STEADY_DEG = 0.5                 # every reading within this of the others: the robot is still
MOVE_S = 1.0
TOLERANCE_DEG = 3.0
SLOW_MOVE_DEG = 30.0
SLOW_MOVE_S = 4.0
STOP_AFTER_S = 1.0
STILL_DEG = 0.2
STILL_FOR_S = 0.3
STILL_WITHIN_S = 3.0
LOOK_AT = (0.5, 0.2, 0.0)
# Each nudge: what to call it, the key of get_head_pose() it moves, and how far, in degrees.
NUDGES = (("head roll", "roll", 10.0), ("head pitch", "pitch", 10.0), ("head yaw", "yaw", 15.0),
          ("body", "body_yaw", 20.0), ("right antenna", "right_antenna", 30.0),
          ("left antenna", "left_antenna", 30.0))
# Which way a part goes for a larger and for a smaller value, as the driver's angles are defined (+x ahead, +y to
# the robot's left, +z up, turns by the right-hand rule). An antenna's way is not known here: you say whether it
# was the one that moved.
WAYS = {"roll": ("tip its top toward the robot's right", "tip its top toward the robot's left"),
        "pitch": ("tip down", "tip up"), "yaw": ("turn to the robot's left", "turn to the robot's right"),
        "body_yaw": ("turn to the robot's left", "turn to the robot's right")}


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

    def _degrees(self, pose: dict[str, float]) -> dict[str, float]:
        return {key: round(math.degrees(value), 2) for key, value in pose.items()}

    # ------------------------------------------------------------------------------------------ steps

    def step0(self) -> bool:
        self.say(f"monorobot {_engine_version()}, robot type {SLUG}, settings {self.settings}")
        self.say("The driver is a preview: not yet run on a real robot.")
        if not self.yes("Is the space around the robot clear, and can you cut its power if you need to?"):
            self.record(0, "ready", "FAIL", "the robot's power is not in reach; nothing was done")
            return False
        self.record(0, "ready", "PASS", "the robot's power is in reach")
        return True

    def step1(self) -> bool:
        build = self.make_adapter or _driver()
        self.adapter = build(**self.settings)
        if not self.adapter.connect():
            self.record(1, "connect", "FAIL", "the driver did not connect; its log says why")
            return False
        self.info = {**self.adapter.get_daemon_info(), "motors": self.adapter.get_motor_mode()}
        self.record(1, "connect", "PASS", ", ".join(f"{k} {v}" for k, v in self.info.items()))
        return True

    def step2(self) -> bool:
        head = type(self.adapter).CAPABILITIES["head"]
        bounds = {"roll": head["roll"], "pitch": head["pitch"], "yaw": head["yaw"], "body_yaw": head["body_yaw"],
                  "right_antenna": head["antenna"], "left_antenna": head["antenna"]}
        readings = []
        for _ in range(READS):
            readings.append(self.adapter.get_head_pose())
            time.sleep(0.05)
        outside = sorted({key for r in readings for key, (lo, hi) in bounds.items() if not lo <= r[key] <= hi})
        spread = max(math.degrees(max(r[k] for r in readings) - min(r[k] for r in readings)) for k in bounds)
        last = self._degrees(readings[-1])
        if outside:
            self.record(2, "pose", "FAIL", f"{outside} read outside the declared limits: {last} degrees")
            return False
        if spread > STEADY_DEG:
            self.record(2, "pose", "FAIL", f"the readings moved by {spread:.2f} degrees while the robot was still")
            return False
        self.record(2, "pose", "PASS", f"{READS} readings inside the limits, steady within {spread:.3f} degrees: "
                                       f"{last}")
        return True

    def step3(self) -> bool:
        if self.adapter.get_motor_mode() == "enabled":
            self.record(3, "wake up", "SKIP", "the motors were already on")
            return True
        if not self.yes("The motors are off (the robot is asleep). Wake it up now? It turns its body to face "
                        "front, lifts its head and plays a short sound."):
            self.record(3, "wake up", "SKIP", "not asked for; the moves are skipped too")
            return False
        ok = self.adapter.wake_up()
        self.record(3, "wake up", "PASS" if ok else "FAIL",
                    f"wake_up() returned {ok}; motors {self.adapter.get_motor_mode()}; head "
                    f"{self._degrees(self.adapter.get_head_pose())} degrees")
        return ok

    def _move(self, key: str, pose: dict[str, float], value: float) -> bool:
        if key in ("roll", "pitch", "yaw"):
            angles = {k: pose[k] for k in ("roll", "pitch", "yaw")}
            angles[key] = value
            return self.adapter.move_head(angles["roll"], angles["pitch"], angles["yaw"], duration=MOVE_S)
        if key == "body_yaw":
            return self.adapter.turn_body(value, duration=MOVE_S)
        right = value if key == "right_antenna" else pose["right_antenna"]
        left = value if key == "left_antenna" else pose["left_antenna"]
        return self.adapter.set_antennas(right, left, duration=MOVE_S)

    def step4(self) -> None:
        head = type(self.adapter).CAPABILITIES["head"]
        for name, key, degrees in NUDGES:
            if not self.yes(f"Turn the {name} by {degrees:g} degrees and back, over {MOVE_S:g} s each way?"):
                self.record(4, f"nudge {name}", "SKIP", "not asked for")
                continue
            start = self.adapter.get_head_pose()
            lo, hi = head["antenna" if key.endswith("antenna") else key]
            goal = start[key] + math.radians(degrees)
            if goal > hi:
                goal = start[key] - math.radians(degrees)
            goal = min(max(goal, lo), hi)
            moved = self._move(key, start, goal)
            there = self.adapter.get_head_pose()
            back = self._move(key, there, start[key])
            turned = math.degrees(there[key] - start[key])
            wanted = math.degrees(goal - start[key])
            # The head's yaw is counted from the body, so a turn of the body leaves it as it was too.
            others = max(abs(math.degrees(there[k] - start[k])) for k in start if k != key)
            if key in WAYS:
                way = WAYS[key][0 if wanted > 0 else 1]
                seen = self.yes(f"Did the {name} {way} by about {abs(wanted):.0f} degrees, then come back?")
            else:
                seen = self.yes(f"Did the {name} turn, and only it, by about {abs(wanted):.0f} degrees, then come "
                                f"back?")
            good = moved and back and seen and abs(turned - wanted) <= TOLERANCE_DEG and others <= TOLERANCE_DEG
            self.record(4, f"nudge {name}", "PASS" if good else "FAIL",
                        f"asked {wanted:+.1f} degrees, read {turned:+.1f}, the rest within {others:.1f}; moves "
                        f"returned {moved} and {back}; you said it went the way asked: {'yes' if seen else 'no'}")

    def _still_after(self, since: float) -> float | None:
        """Seconds from ``since`` until the head stood still, or None if it did not within ``STILL_WITHIN_S``."""
        still_for, last = 0.0, self.adapter.get_head_pose()
        while time.monotonic() - since < STILL_WITHIN_S:
            time.sleep(0.05)
            now = self.adapter.get_head_pose()
            if max(abs(math.degrees(now[k] - last[k])) for k in now) <= STILL_DEG:
                still_for += 0.05
                if still_for >= STILL_FOR_S:
                    return time.monotonic() - since - still_for
            else:
                still_for = 0.0
            last = now
        return None

    def step5(self) -> None:
        if not self.yes(f"Start a slow {SLOW_MOVE_DEG:g} degree turn of the head over {SLOW_MOVE_S:g} s and stop "
                        f"it after {STOP_AFTER_S:g} s?"):
            self.record(5, "stop", "SKIP", "not asked for")
            return
        start = self.adapter.get_head_pose()
        goal = start["yaw"] + math.radians(SLOW_MOVE_DEG) * (1 if start["yaw"] <= 0 else -1)
        out: dict[str, Any] = {}
        thread = threading.Thread(target=lambda: out.setdefault("moved", self.adapter.move_head(
            start["roll"], start["pitch"], goal, duration=SLOW_MOVE_S)), daemon=True)
        thread.start()
        time.sleep(STOP_AFTER_S)
        stopped_at = time.monotonic()
        self.adapter.emergency_stop()
        thread.join(5.0)
        took = self._still_after(stopped_at)
        turned = math.degrees(self.adapter.get_head_pose()["yaw"] - start["yaw"])
        motors = self.adapter.get_motor_mode()
        good = out.get("moved") is False and took is not None and abs(turned) < SLOW_MOVE_DEG and motors == "enabled"
        self.record(5, "stop", "PASS" if good else "FAIL",
                    f"the move returned {out.get('moved')!r}; it turned {turned:+.1f} of {SLOW_MOVE_DEG:g} degrees; "
                    + (f"still {took:.2f} s after the stop" if took is not None
                       else f"not still within {STILL_WITHIN_S:g} s") + f"; motors {motors}")

    def step6(self) -> None:
        x, y, z = LOOK_AT
        if not self.yes(f"Look at a point {x:g} m ahead and {y:g} m to the left, at the head's height?"):
            self.record(6, "look at", "SKIP", "not asked for")
            return
        body = self.adapter.get_head_pose()["body_yaw"]
        ok = self.adapter.look_at(x, y, z, duration=MOVE_S)
        pose = self.adapter.get_head_pose()
        wanted = math.degrees(math.atan2(y, x) - body)
        read = math.degrees(pose["yaw"])
        seen = self.yes(f"Did the head face the point, {x:g} m ahead of the base and {y:g} m to the robot's left?")
        good = ok and seen and abs(read - wanted) <= TOLERANCE_DEG
        self.record(6, "look at", "PASS" if good else "FAIL",
                    f"look_at() returned {ok}; the head's yaw from the body is {read:+.1f} degrees, "
                    f"{wanted:+.1f} wanted; you said it faced the point: {'yes' if seen else 'no'}")

    def step7(self) -> None:
        if not self.yes("Put the robot to sleep now? It turns its body to face front, lowers its head, plays a "
                        "short sound, and the daemon turns its motors off."):
            self.record(7, "sleep", "SKIP", "not asked for; the robot stays awake")
            return
        ok = self.adapter.sleep()
        motors = self.adapter.get_motor_mode()
        self.record(7, "sleep", "PASS" if ok and motors == "disabled" else "FAIL",
                    f"sleep() returned {ok}; motors {motors}")

    def step8(self) -> None:
        self.adapter.disconnect()
        stayed = self.yes("The driver has let go. Did the robot stay where it was?")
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
            "robot": SLUG, "engine": _engine_version(), "daemon": self.info,
            "date": datetime.date.today().isoformat(),
            "steps": [{"step": s.number, "check": s.name, "result": s.result, "saw": s.saw} for s in self.steps],
        }


def _driver() -> Callable[..., Any]:
    from monorobot.hal.adapters.pollen_reachy_mini import ReachyMiniAdapter

    return ReachyMiniAdapter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The Reachy Mini first owner's checklist.")
    parser.add_argument("--host", required=True,
                        help="where the daemon runs: localhost for a Lite, reachy-mini.local or the robot's "
                             "address for a Wireless; never guessed")
    parser.add_argument("--port", type=int, default=8000, help="the daemon's port (8000)")
    parser.add_argument("--report", type=Path, default=Path("reachy_mini_check.json"),
                        help="where to write the report")
    args = parser.parse_args(argv)
    checklist = Checklist({"host": args.host, "net_port": args.port})
    try:
        code = checklist.run()
    finally:
        args.report.write_text(json.dumps(checklist.report(), indent=2) + "\n", encoding="utf-8")
        print(f"Report written to {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
