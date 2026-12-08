"""The Franka FR3 and Panda first owner's checklists: what the arm says about itself, then small checked moves, each
one asked first.

Preview: the FR3 driver has only run against a stand-in for franky-control 2.0.0, the Panda driver against one for
panda-python 1.1.1. Writes a JSON report.

    uv run --extra franka python scripts/check_franka.py --host 172.16.0.2
    uv run --extra franka python scripts/check_franka.py --model panda --host 172.16.0.2

Linux x86_64 only, on the computer cabled to the arm's Control unit, with a real-time kernel. Before you start,
release the brakes and activate FCI in Desk, clear the space and hold the emergency stop (the external activation
device is not one).
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import json
import math
import platform
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

SLUG = "franka_fr3"
PANDA_SLUG = "franka_panda"
# libfranka 0.9's server version: a Panda with robot system 4.2.1 or later.
PANDA_SERVER_VERSION = 5
PANDA_TURN_DEG = 5.0
PANDA_TURN_SPEED = 0.1
# The Panda's moves are compliant: it may land a little off its target.
PANDA_TURN_TOLERANCE_DEG = 1.0
JOINTS = 7
READS = 10
STEADY_DEG = 0.2
NUDGE_DEG = 2.0
NUDGE_TOLERANCE_DEG = 0.5
NUDGE_SPEED = 0.5
STOP_TURN_DEG_S = 6.0
SLOW_MOVE_DEG = 30.0
STOP_AFTER_S = 1.0
# Shares of the commanded speed: turned before the stop (the arm speeds up first), and still per reading after it.
TURNED_SHARE = 0.25
STILL_SHARE = 0.1
COAST_S = 0.5
SAMPLE_S = 0.05
STILL_FOR_S = 0.3
STILL_WITHIN_S = 5.0
WIDTH_TOLERANCE_M = 0.005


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
    SLUG: ClassVar[str] = SLUG
    LIMITS: ClassVar[str] = "the maker's safe rectangular set"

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


    def step0(self) -> bool:
        self.say(f"monorobot {_engine_version()}, robot type {self.SLUG}, settings {self.settings}")
        self.say("The driver is a preview: not yet run on a real robot.")
        if not self.yes("In Desk, are the brakes released and FCI active? Is the arm's emergency stop in your hand "
                        "(the external activation device is not one), and the space around the arm clear?"):
            self.record(0, "ready", "FAIL", "not ready; nothing was done")
            return False
        self.record(0, "ready", "PASS", "brakes released, FCI active, the emergency stop is in reach")
        return True

    def step1(self) -> bool:
        build = self.make_adapter or _driver()
        self.adapter = build(**self.settings)
        if not self.adapter.connect():
            self.record(1, "connect", "FAIL", "the driver did not connect; its log says why")
            return False
        self.info = {
            "robot mode": self.adapter.get_robot_mode(),
            "in error": str(self.adapter.is_in_error()),
            "hand": "yes" if self.adapter.has_hand() else "no",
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
        outside = [i for i in range(JOINTS) for r in readings if not lo[i] <= r[i] <= hi[i]]
        spread = max(math.degrees(max(r[i] for r in readings) - min(r[i] for r in readings)) for i in range(JOINTS))
        degrees = [round(math.degrees(v), 2) for v in readings[-1]]
        if outside:
            self.record(2, "joints", "FAIL", f"joints {[i + 1 for i in sorted(set(outside))]} read outside the "
                                             f"declared limits ({self.LIMITS}): {degrees} "
                                             f"degrees. Guide the arm inside them in Desk first.")
            return False
        if spread > STEADY_DEG:
            self.record(2, "joints", "FAIL", f"the readings moved by {spread:.2f} degrees while the arm was still")
            return False
        self.record(2, "joints", "PASS", f"{READS} readings inside the limits, steady within {spread:.3f} degrees: "
                                         f"{degrees}")
        return True

    def step3(self) -> bool:
        if not self.adapter.is_in_error():
            self.record(3, "errors", "SKIP", "the arm reports no error")
            return True
        if not self.yes("The arm reports an error. Clear it now (franky's recover_from_errors)?"):
            self.record(3, "errors", "SKIP", "not asked for; the moves are skipped too")
            return False
        ok = self.adapter.recover_from_errors() and not self.adapter.is_in_error()
        self.record(3, "errors", "PASS" if ok else "FAIL", f"robot mode {self.adapter.get_robot_mode()}")
        return ok

    def step4(self) -> None:
        caps = type(self.adapter).CAPABILITIES
        for i in range(JOINTS):
            name = f"joint {i + 1}"
            if not self.yes(f"Turn {name} by {NUDGE_DEG:g} degrees and back, slowly?"):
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
            others = max(abs(math.degrees(there[j] - start[j])) for j in range(JOINTS) if j != i)
            good = moved and back and abs(turned - wanted) <= NUDGE_TOLERANCE_DEG and others <= NUDGE_TOLERANCE_DEG
            self.record(4, f"nudge {name}", "PASS" if good else "FAIL",
                        f"asked {wanted:+.2f} degrees, read {turned:+.2f}, other joints within {others:.2f}; "
                        f"moves returned {moved} and {back}. Did it turn the way the maker's drawing shows?")

    def _still_after(self, since: float, per_sample_deg: float) -> tuple[float | None, list[float]]:
        still_for, last = 0.0, self.adapter.get_joint_positions()
        while time.monotonic() - since < STILL_WITHIN_S:
            time.sleep(SAMPLE_S)
            now = self.adapter.get_joint_positions()
            if max(abs(math.degrees(a - b)) for a, b in zip(now, last, strict=True)) < per_sample_deg:
                still_for += SAMPLE_S
                if still_for >= STILL_FOR_S:
                    return time.monotonic() - since - still_for, now
            else:
                still_for = 0.0
            last = now
        return None, last

    def step5(self) -> None:
        if not self.yes(f"Start a {SLOW_MOVE_DEG:g} degree turn of joint 7 at {STOP_TURN_DEG_S:g} degrees a second "
                        f"and stop it after {STOP_AFTER_S:g} s?"):
            self.record(5, "stop", "SKIP", "not asked for")
            return
        # The arm runs at speed * dynamics of its speed limit.
        top = type(self.adapter).CAPABILITIES["extras"]["joint_speed_rad_s"][6]
        dynamics = float(getattr(self.adapter, "dynamics", self.settings.get("dynamics", 0.1)))
        speed = min(1.0, math.radians(STOP_TURN_DEG_S) / (dynamics * top))
        deg_s = math.degrees(speed * dynamics * top)
        start = self.adapter.get_joint_positions()
        goal = list(start)
        goal[6] += math.radians(SLOW_MOVE_DEG) * (1 if start[6] < 0 else -1)
        out: dict[str, Any] = {}
        thread = threading.Thread(target=lambda: out.setdefault("moved", self.adapter.move_joints(goal, speed)),
                                  daemon=True)
        thread.start()
        time.sleep(STOP_AFTER_S)
        at_stop = self.adapter.get_joint_positions()
        stopped_at = time.monotonic()
        self.adapter.emergency_stop()
        thread.join(5.0)
        took, last = self._still_after(stopped_at, STILL_SHARE * deg_s * SAMPLE_S)
        turned = abs(math.degrees(at_stop[6] - start[6]))
        coast = abs(math.degrees(last[6] - at_stop[6]))
        problems = []
        if out.get("moved") is not False:
            problems.append(f"the move returned {out.get('moved')!r}, not False")
        if turned < TURNED_SHARE * deg_s * STOP_AFTER_S:
            problems.append("joint 7 had hardly turned when the stop came, so the stop was not tested")
        if took is None:
            problems.append(f"the arm was not still within {STILL_WITHIN_S:g} s")
        if coast > COAST_S * deg_s:
            problems.append(f"joint 7 went on turning after the stop, more than {COAST_S * deg_s:.1f} degrees")
        saw = (f"commanded {deg_s:.1f} degrees a second; joint 7 turned {turned:.2f} degrees before the stop and "
               f"{coast:.2f} after it")
        if took is not None:
            saw += f"; still {took:.2f} s after the stop"
        self.record(5, "stop", "FAIL" if problems else "PASS", "; ".join([*problems, saw]))

    def step6(self) -> None:
        if not self.adapter.has_hand():
            self.record(6, "gripper", "SKIP", "no Franka Hand answered at connect")
            return
        if not self.yes("Open the hand, close it on nothing, and open it again? Keep your fingers clear."):
            self.record(6, "gripper", "SKIP", "not asked for")
            return
        opened = self.adapter.gripper_open()
        wide = self.adapter.gripper_get_width()
        closed = self.adapter.gripper_close()
        shut = self.adapter.gripper_get_width()
        again = self.adapter.gripper_open()
        width = 0.08
        good = opened and closed and again and abs(wide - 1.0) * width <= WIDTH_TOLERANCE_M \
            and shut * width <= WIDTH_TOLERANCE_M
        self.record(6, "gripper", "PASS" if good else "FAIL",
                    f"open read {wide * width * 1000:.1f} mm, closed {shut * width * 1000:.1f} mm; the calls "
                    f"returned {opened}, {closed} and {again}")

    def step7(self) -> None:
        self.adapter.disconnect()
        stayed = self.yes("The driver has stopped and let go. Did the arm stay where it was, without sinking?")
        self.record(7, "end", "PASS" if stayed else "FAIL",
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
        finally:
            if self.adapter is not None and self.adapter.is_connected():
                self.adapter.disconnect()
        return 1 if self.failed() else 0

    def report(self) -> dict[str, Any]:
        return {
            "robot": self.SLUG, "engine": _engine_version(), "arm": self.info,
            "settings": {k: v for k, v in self.settings.items() if k != "host"},
            "date": datetime.date.today().isoformat(),
            "steps": [{"step": s.number, "check": s.name, "result": s.result, "saw": s.saw} for s in self.steps],
        }


def _driver() -> Callable[..., Any]:
    from monorobot.hal.adapters.franka import FrankaFR3Adapter

    return FrankaFR3Adapter


def realtime_kernel(sysfs: Path = Path("/sys/kernel/realtime"), version: str | None = None) -> tuple[bool, str]:
    version = platform.uname().version if version is None else version
    try:
        flag = sysfs.read_text(encoding="utf-8").strip()
    except OSError:
        flag = ""
    if flag == "1" or "PREEMPT_RT" in version:
        return True, f"yes ({version})"
    return False, f"no: this kernel is not real-time ({version}); the maker asks for one"


@dataclass
class PandaChecklist(Checklist):
    SLUG: ClassVar[str] = PANDA_SLUG
    LIMITS: ClassVar[str] = "the maker's FER table, 0.05 rad inside each end"

    realtime: Callable[[], tuple[bool, str]] = realtime_kernel

    def step0(self) -> bool:
        self.say(f"monorobot {_engine_version()}, robot type {self.SLUG}, settings {self.settings}")
        self.say("The driver is a preview: not yet run on a real robot.")
        realtime, words = self.realtime()
        self.say(f"Real-time kernel: {words}")
        self.info["real-time kernel"] = "yes" if realtime else "no"
        self.say("Its moves are a torque loop on this computer, so the real-time kernel matters.")
        answer = self.ask("In Desk, release the brakes and click Activate FCI. Have the arm's emergency stop in your "
                          "hand (the external activation device is not one) and the space around the arm clear. "
                          "Then press Enter, or type no to stop here. ")
        if answer.strip().lower() in ("n", "no"):
            self.record(0, "ready", "FAIL", "not ready; nothing was done")
            return False
        self.record(0, "ready", "PASS", f"brakes released, FCI active, the emergency stop is in reach; real-time "
                                        f"kernel {self.info['real-time kernel']}")
        return True

    def step1(self) -> bool:
        build = self.make_adapter or _panda_driver()
        self.adapter = build(**self.settings)
        if not self.adapter.connect():
            self.record(1, "connect", "FAIL", "the driver did not connect; its log says why")
            return False
        server = self.adapter.get_server_version()
        self.info.update({
            "robot server version": str(server),
            "robot mode": self.adapter.get_robot_mode(),
            "in error": str(self.adapter.is_in_error()),
            "hand": "yes" if self.adapter.has_hand() else "no",
        })
        saw = ", ".join(f"{k} {v}" for k, v in self.info.items())
        if server != PANDA_SERVER_VERSION:
            self.record(1, "connect", "FAIL", f"{saw}; a Panda on robot system 4.2.1 or later says "
                                              f"{PANDA_SERVER_VERSION}")
            return False
        self.record(1, "connect", "PASS", saw)
        return True

    def step3(self) -> bool:
        mode, error = self.adapter.get_robot_mode(), self.adapter.is_in_error()
        if mode == "Idle" and not error:
            self.record(3, "errors", "SKIP", "the arm is Idle and reports no error")
            return True
        said = f"is in {mode} mode" + (" and reports an error" if error else "")
        if not self.yes(f"The arm {said}; no move starts until it is Idle with no error. With the arm clear, run "
                        f"the maker's error recovery now (recover_from_errors)?"):
            self.record(3, "errors", "SKIP", f"the arm {said}; not asked for, so the moves are skipped too")
            return False
        ok = self.adapter.recover_from_errors()
        self.record(3, "errors", "PASS" if ok else "FAIL", f"robot mode {self.adapter.get_robot_mode()}")
        return ok

    def step4(self) -> None:
        name = "joint 7"
        if not self.yes(f"Turn {name} by {PANDA_TURN_DEG:g} degrees at speed {PANDA_TURN_SPEED:g}, then back?"):
            self.record(4, f"turn {name}", "SKIP", "not asked for")
            return
        caps = type(self.adapter).CAPABILITIES
        start = self.adapter.get_joint_positions()
        goal = list(start)
        goal[6] += math.radians(PANDA_TURN_DEG)
        if goal[6] > caps["joint_limits_hi"][6]:
            goal[6] = start[6] - math.radians(PANDA_TURN_DEG)
        moved = self.adapter.move_joints(goal, PANDA_TURN_SPEED)
        there = self.adapter.get_joint_positions()
        back = self.adapter.move_joints(start, PANDA_TURN_SPEED)
        turned = math.degrees(there[6] - start[6])
        wanted = math.degrees(goal[6] - start[6])
        others = max(abs(math.degrees(there[j] - start[j])) for j in range(6))
        good = moved and back and abs(turned - wanted) <= PANDA_TURN_TOLERANCE_DEG \
            and others <= PANDA_TURN_TOLERANCE_DEG
        self.record(4, f"turn {name}", "PASS" if good else "FAIL",
                    f"asked {wanted:+.2f} degrees, read {turned:+.2f}, other joints within {others:.2f}; moves "
                    f"returned {moved} and {back}. Did it turn the way the maker's drawing shows?")


def _panda_driver() -> Callable[..., Any]:
    from monorobot.hal.adapters.franka import FrankaPandaAdapter

    return FrankaPandaAdapter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The Franka FR3 or Panda first owner's checklist (Linux x86_64 only).")
    parser.add_argument("--model", choices=("fr3", "panda"), default="fr3", help="which arm: fr3 or panda")
    parser.add_argument("--host", required=True, help="the Control unit's address; never guessed")
    parser.add_argument("--realtime", choices=("enforce", "ignore"), default="enforce",
                        help="'ignore' connects without a real-time kernel, for a test only")
    parser.add_argument("--dynamics", type=float, default=0.1, help="the top speed factor of every move, up to 0.3")
    parser.add_argument("--report", type=Path, default=None,
                        help="where to write the report (franka_check.json, or franka_panda_check.json)")
    args = parser.parse_args(argv)
    settings = {"host": args.host, "realtime": args.realtime, "dynamics": args.dynamics}
    checklist = PandaChecklist(settings) if args.model == "panda" else Checklist(settings)
    if args.report is None:
        args.report = Path("franka_panda_check.json" if args.model == "panda" else "franka_check.json")
    code = checklist.run()
    args.report.write_text(json.dumps(checklist.report(), indent=2) + "\n", encoding="utf-8")
    print(f"Report written to {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
