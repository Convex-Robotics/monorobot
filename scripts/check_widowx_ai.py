"""The WidowX AI first owner's checklist, follower or leader: what the controller says about itself, then small
checked moves, each one asked first.

    uv run --extra trossen_arm python scripts/check_widowx_ai.py --host 192.168.1.2
    uv run --extra trossen_arm python scripts/check_widowx_ai.py --host 192.168.1.3 --leader

The computer needs a manual address on the controller's network (192.168.1.x).
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import json
import logging
import math
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

READS = 10
STEADY_DEG = 0.2
NUDGE_DEG = 5.0
NUDGE_JOINT = 5
NUDGE_TOLERANCE_DEG = 1.0
NUDGE_SPEED = 0.05
SLOW_MOVE_DEG = 15.0
SLOW_SPEED = 0.02
STOP_AFTER_S = 1.0
STILL_DEG = 0.05
STILL_FOR_S = 0.3
STILL_WITHIN_S = 5.0
HOLD_WATCH_S = 3.0
SAG_DEG = 0.5
WEIGHTLESS_S = 10.0
END_NUDGE_DEG = 1.0
SLEEP_TOLERANCE_DEG = 2.0
# The driver's arrival tolerance, 0.02 rad.
LOWER_TOLERANCE_DEG = 1.2
CTRL_C_WORDS = ("stopped with Ctrl+C: the arm holds where it stopped while its controller has power. Support the "
                "wrist, then switch the controller off")


def _engine_version() -> str:
    try:
        return importlib.metadata.version("monorobot")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


class _Ended(Exception):
    pass


class _Lines(logging.Handler):
    """Keeps the driver's log lines; ``errors`` holds the places of the error lines in ``lines``."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[str] = []
        self.errors: list[int] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno >= logging.ERROR:
            self.errors.append(len(self.lines))
        self.lines.append(record.getMessage())

    def last_error(self, since: int) -> str | None:
        found = [i for i in self.errors if i >= since]
        return self.lines[found[-1]] if found else None


@dataclass
class Step:
    number: int
    name: str
    result: str
    saw: str


@dataclass
class Checklist:
    leader: bool
    settings: dict[str, Any]
    ask: Callable[[str], str] = input
    say: Callable[[str], None] = print
    make_adapter: Callable[..., Any] | None = None
    weightless_s: float = WEIGHTLESS_S
    steps: list[Step] = field(default_factory=list)
    adapter: Any = None
    info: dict[str, Any] = field(default_factory=dict)
    log: _Lines = field(default_factory=_Lines)
    interrupted: bool = False

    @property
    def slug(self) -> str:
        return "trossen_wxai_leader" if self.leader else "trossen_wxai"

    def record(self, number: int, name: str, result: str, saw: str) -> None:
        self.steps.append(Step(number, name, result, saw))
        self.say(f"{result} {name}: {saw}")

    def yes(self, question: str) -> bool:
        return self.ask(f"{question} [yes/no] ").strip().lower() in ("y", "yes")

    def failed(self) -> bool:
        return any(step.result == "FAIL" for step in self.steps)

    def _build(self) -> Any:
        if self.make_adapter is not None:
            return self.make_adapter(**self.settings)
        from monorobot.hal.adapters.trossen_arm.adapter import ADAPTERS

        return ADAPTERS[self.slug](**self.settings)

    def _degrees(self, joints: list[float]) -> list[float]:
        return [round(math.degrees(v), 2) for v in joints]

    def _stoppable(self, call: Callable[[], Any], number: int, name: str, done: Callable[[Any], bool]) -> Any:
        """Runs ``call()`` with Ctrl+C stopping the arm from its own thread, since an interrupt raised inside the
        driver's call would send no stop. A Ctrl+C ends the run."""
        from monorobot.hal.park import ctrl_c_stops

        with ctrl_c_stops(self.adapter) as stopped:
            result = call()
        if stopped():
            if not done(result):
                self.record(number, name, "SKIP", CTRL_C_WORDS)
                raise _Ended
            self.interrupted = True
        return result

    def step0(self) -> bool:
        self.say(f"monorobot {_engine_version()}, robot type {self.slug}, settings {self.settings}")
        self.say("The driver is a preview: not yet run on a real robot.")
        if not self.yes("Is the arm clamped down, the space around it clear, and its controller's power switch in "
                        "your reach?"):
            self.record(0, "ready", "FAIL", "the arm is not ready; nothing was done")
            return False
        self.record(0, "ready", "PASS", "the arm is clamped, clear, and its power is in reach")
        return True

    def step1(self) -> bool:
        if not self.yes("Connect now? The arm will connect and hold where it is; nothing moves. Connect refuses a "
                        "controller that is not on firmware 1.11.x or reports an error, and never clears an error."):
            self.record(1, "connect", "SKIP", "not asked for; nothing was sent")
            return False
        self.adapter = self._build()
        start = len(self.log.lines)
        if not self.adapter.connect():
            said = " | ".join(self.log.lines[start:]) or "nothing was logged"
            self.info["connect refused"] = said
            self.record(1, "connect", "FAIL", f"the driver did not connect. What it and the maker's library said: "
                                              f"{said}")
            return False
        self.info.update({
            "controller firmware": self.adapter.get_controller_version(),
            "library": self.adapter.get_driver_version(),
            "modes": self.adapter.get_modes(),
            "error": self.adapter.get_error_information(),
        })
        self.record(1, "connect", "PASS", ", ".join(f"{k} {v}" for k, v in self.info.items()))
        return True

    def step2(self) -> bool:
        from monorobot.hal.adapters.trossen_arm.adapter import LIMITS_RAD, SOURCE_RAD

        readings = []
        for _ in range(READS):
            readings.append(self.adapter.get_joint_positions())
            time.sleep(0.05)
        last = readings[-1]
        outside = sorted({i for r in readings for i, (v, (lo, hi)) in enumerate(zip(r, SOURCE_RAD, strict=True))
                          if not lo <= v <= hi})
        spread = max(math.degrees(max(r[i] for r in readings) - min(r[i] for r in readings)) for i in range(6))
        if outside:
            self.record(2, "joints", "FAIL", f"joints {outside} read outside the maker's limits: "
                                             f"{self._degrees(last)} degrees")
            return False
        if spread > STEADY_DEG:
            self.record(2, "joints", "FAIL", f"the readings moved by {spread:.2f} degrees while the arm was still")
            return False
        margin = [i for i, (v, (lo, hi)) in enumerate(zip(last, LIMITS_RAD, strict=True)) if not lo <= v <= hi]
        note = f"; joints {margin} sit past the driver's margin (the sleep pose does)" if margin else ""
        self.record(2, "joints", "PASS", f"{READS} readings inside the maker's limits, steady within {spread:.3f} "
                                         f"degrees: {self._degrees(last)}{note}")
        return True

    def _nudge_goal(self, start: list[float], degrees: float) -> list[float] | None:
        from monorobot.hal.adapters.trossen_arm.adapter import LIMITS_RAD

        for sign in (1, -1):
            goal = list(start)
            goal[NUDGE_JOINT] += sign * math.radians(degrees)
            if all(lo <= v <= hi for v, (lo, hi) in zip(goal, LIMITS_RAD, strict=True)):
                return goal
        return None

    def step3(self) -> None:
        if not self.yes(f"Turn joint {NUDGE_JOINT} by {NUDGE_DEG:g} degrees and back, slowly?"):
            self.record(3, "nudge", "SKIP", "not asked for")
            return
        start = self.adapter.get_joint_positions()
        goal = self._nudge_goal(start, NUDGE_DEG)
        if goal is None:
            self.record(3, "nudge", "SKIP", "the arm sits past the driver's margin on some joint (at its sleep "
                                            "pose?), so no move was sent; move it off the sleep pose and run again")
            return
        moved = self.adapter.move_joints(goal, NUDGE_SPEED)
        # A move returns within 0.02 rad of its goal; the arm settles before the read.
        self._still_after(time.monotonic())
        there = self.adapter.get_joint_positions()
        back = self.adapter.move_joints(start, NUDGE_SPEED)
        turned = math.degrees(there[NUDGE_JOINT] - start[NUDGE_JOINT])
        wanted = math.degrees(goal[NUDGE_JOINT] - start[NUDGE_JOINT])
        others = max(abs(math.degrees(there[j] - start[j])) for j in range(6) if j != NUDGE_JOINT)
        good = moved and back and abs(turned - wanted) <= NUDGE_TOLERANCE_DEG and others <= NUDGE_TOLERANCE_DEG
        self.record(3, "nudge", "PASS" if good else "FAIL",
                    f"asked {wanted:+.2f} degrees, read {turned:+.2f}, other joints within {others:.2f}; moves "
                    f"returned {moved} and {back}. Did it turn the way the maker's drawing shows?")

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

    def step4(self) -> None:
        if not self.yes(f"Start a slow {SLOW_MOVE_DEG:g} degree turn of joint {NUDGE_JOINT} and stop it after "
                        f"{STOP_AFTER_S:g} s? The arm should then hold where it stopped."):
            self.record(4, "stop", "SKIP", "not asked for")
            return
        start = self.adapter.get_joint_positions()
        goal = self._nudge_goal(start, SLOW_MOVE_DEG)
        if goal is None:
            self.record(4, "stop", "SKIP", "no room for the turn inside the driver's margin; nothing was sent")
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
        held = self.adapter.get_joint_positions()
        time.sleep(HOLD_WATCH_S)
        later = self.adapter.get_joint_positions()
        sag = max(abs(math.degrees(a - b)) for a, b in zip(later, held, strict=True))
        modes = self.adapter.get_modes()
        good = out.get("moved") is False and took is not None and sag <= SAG_DEG and "idle" not in modes
        timing = f"still {took:.2f} s after the stop" if took is not None else f"not still within {STILL_WITHIN_S:g} s"
        self.record(4, "stop", "PASS" if good else "FAIL",
                    f"the move returned {out.get('moved')!r}; {timing}; moved {sag:.2f} degrees in the "
                    f"{HOLD_WATCH_S:g} s after; the controller's modes {modes}")

    def step5(self) -> None:
        if self.leader:
            self._leader_modes()
        else:
            self._gripper()

    def _gripper(self) -> None:
        if not self.yes("Put a soft object (a sponge, a foam block) between the gripper's fingers, keep your own "
                        "fingers out, then close the gripper on it and open it fully?"):
            self.record(5, "gripper", "SKIP", "not asked for")
            return
        closed = self.adapter.gripper_close()
        shut = self.adapter.gripper_get_width()
        opened = self.adapter.gripper_open()
        wide = self.adapter.gripper_get_width()
        held = self.yes(f"Did the gripper hold the object without crushing it (the force limit was "
                        f"{self.settings.get('gripper_force_n', 20.0)} N), then open fully?")
        measured = self.ask("Measure the gap between the fingers now, fully open, in millimetres (the driver takes "
                            "it for 80 mm; empty to skip): ").strip()
        good = closed and opened and held and wide >= 0.95
        self.record(5, "gripper", "PASS" if good else "FAIL",
                    f"close returned {closed}, read {shut:.2f} open; open returned {opened}, read {wide:.2f}; the "
                    f"gap measured fully open: {measured or 'not measured'} mm")

    def _leader_modes(self) -> None:
        from monorobot.hal.base import TorqueMode

        self.adapter.set_torque_mode(TorqueMode.HOLD)
        firm = self.yes("The leader is in HOLD. Push it gently by hand: does it hold where it is and come back?")
        self.record(5, "leader hold", "PASS" if firm else "FAIL",
                    "it held" if firm else "it did not hold in HOLD")
        if TorqueMode.GRAVITY_COMP not in type(self.adapter).SUPPORTED_TORQUE_MODES:
            self.record(5, "leader weightless", "SKIP", "the driver does not offer it")
            return
        if not self.yes(f"Put the leader in its weightless mode for {self.weightless_s:g} s while you hold it and "
                        f"move it by hand? One command is sent, then nothing more."):
            self.record(5, "leader weightless", "SKIP", "not asked for")
            return
        sent = self.adapter.set_torque_mode(TorqueMode.GRAVITY_COMP)
        time.sleep(self.weightless_s)
        back = self.adapter.set_torque_mode(TorqueMode.HOLD)
        floated = self.yes(f"Did it stay weightless the whole {self.weightless_s:g} s, without sinking or "
                           f"stiffening, and hold again at the end?")
        self.record(5, "leader weightless", "PASS" if sent and back and floated else "FAIL",
                    f"weightless sent {sent}, HOLD again {back}; whether one command kept it weightless: "
                    f"{'yes' if floated else 'no'}")

    def step6(self) -> None:
        self.adapter.disconnect()
        stayed = self.yes("After the Stop, the driver only closed its connection; the controller now holds the arm "
                          "in its idle mode. Did the arm stay where it was, without sinking?")
        self.record(6, "end after a stop", "PASS" if stayed else "FAIL",
                    "it stays where it stopped" if stayed else "it did not stay where it stopped")

    def step7(self) -> None:
        from monorobot.hal.adapters.trossen_arm.adapter import SLEEP_RAD

        if self.leader:
            self._leader_end()
            return
        if not self.yes("Last: connect again, turn joint 5 by 1 degree, then end the driver as an app's end does. "
                        "The arm will move by itself, slowly, to its sleep pose (every joint at 0, folded down). "
                        "Is the space under and around it clear?"):
            self.record(7, "app end", "SKIP", "not asked for")
            return
        self.adapter = self._build()
        if not self.adapter.connect():
            self.record(7, "app end", "FAIL", "the driver did not connect again; its log says why")
            return
        start = self.adapter.get_joint_positions()
        goal = self._nudge_goal(start, END_NUDGE_DEG)
        if goal is None or not self.adapter.move_joints(goal, NUDGE_SPEED):
            self.record(7, "app end", "FAIL", "the 1 degree turn was not made, so the end would not move the arm")
            return
        self._stoppable(self.adapter.disconnect, 7, "app end", lambda _: False)
        probe = self._build()
        where = None
        if probe.connect():
            where = probe.get_joint_positions()
            probe.disconnect()
        off = None if where is None else max(abs(math.degrees(a - b)) for a, b in zip(where, SLEEP_RAD, strict=True))
        seen = self.yes("Did the arm move slowly to its sleep pose and stay there?")
        good = seen and off is not None and off <= SLEEP_TOLERANCE_DEG
        self.record(7, "app end", "PASS" if good else "FAIL",
                    f"read {'nothing' if off is None else f'{off:.2f} degrees'} from the sleep pose after the end")

    def _leader_end(self) -> None:
        if not self.yes("Last: connect again, turn joint 5 by 1 degree, then end the driver as an app's end does. "
                        "A leader is left where it is: the controller holds it in its idle mode. Go ahead?"):
            self.record(7, "app end", "SKIP", "not asked for")
            return
        self.adapter = self._build()
        if not self.adapter.connect():
            self.record(7, "app end", "FAIL", "the driver did not connect again; its log says why")
            return
        start = self.adapter.get_joint_positions()
        goal = self._nudge_goal(start, END_NUDGE_DEG)
        if goal is None or not self.adapter.move_joints(goal, NUDGE_SPEED):
            self.record(7, "app end", "FAIL", "the 1 degree turn was not made")
            return
        ended = self.adapter.get_joint_positions()
        self.adapter.disconnect()
        probe = self._build()
        where = None
        if probe.connect():
            where = probe.get_joint_positions()
            probe.disconnect()
        off = None if where is None else max(abs(math.degrees(a - b)) for a, b in zip(where, ended, strict=True))
        seen = self.yes("Did the leader stay where it was, without sinking?")
        good = seen and off is not None and off <= SLEEP_TOLERANCE_DEG
        self.record(7, "app end", "PASS" if good else "FAIL",
                    f"read {'nothing' if off is None else f'{off:.2f} degrees'} from where it ended")

    def step8(self) -> None:
        from monorobot.hal.adapters.trossen_arm.adapter import SLEEP_RAD

        if not self.yes("Lower: connect again and move the arm slowly to its sleep pose, as the app's Lower does. If "
                        "its way is blocked it may rise first. Its controller then holds it there with its motors. "
                        "Is the space under and around it clear?"):
            self.record(8, "lower", "SKIP", "not asked for")
            return
        self.adapter = self._build()
        start = len(self.log.lines)
        if not self.adapter.connect():
            said = " | ".join(self.log.lines[start:]) or "nothing was logged"
            self.info["lower: connect refused"] = said
            why = self.adapter.lower_words or self.log.last_error(start) or "nothing was logged"
            self.record(8, "lower", "FAIL", f"the driver did not connect again: {why}")
            return
        lowered = self._stoppable(self.adapter.lower_to_rest, 8, "lower", lambda done: done is True)
        switch = self.adapter.moved_at_switch_rad
        moved = "no switch was needed" if switch is None else \
            f"each joint moved {[round(math.degrees(v), 3) for v in switch]} degrees at the switch to position mode"
        self.info["lower: moved at the switch"] = moved
        probe = self._build()
        where = None
        if probe.connect():
            where = probe.get_joint_positions()
            probe.disconnect()
        off = None if where is None else max(abs(math.degrees(a - b)) for a, b in zip(where, SLEEP_RAD, strict=True))
        seen = self.yes("Did the arm move slowly to its sleep pose and stay there, held?")
        good = lowered and seen and off is not None and off <= LOWER_TOLERANCE_DEG
        self.record(8, "lower", "PASS" if good else "FAIL",
                    f"the Lower returned {lowered} ({self.adapter.lower_words or 'no words'}); {moved}; read "
                    f"{'nothing' if off is None else f'{off:.2f} degrees'} from the sleep pose after it")
        if not lowered:
            return
        if not self.yes("Last, to learn what the window should say: support the wrist with one hand, then switch "
                        "the Arm Controller's power off. Ready to do that now?"):
            self.record(8, "power cut at sleep", "SKIP", "not asked for")
            return
        answer = self.ask("With the power cut, did the wrist move? Say how far and which way (empty if it did "
                          "not): ").strip()
        self.info["wrist when the power was cut at sleep"] = answer or "it did not move"
        self.record(8, "power cut at sleep", "PASS", f"the wrist, with the power cut: {answer or 'it did not move'}")

    def _guarded(self, number: int, name: str, step: Callable[[], Any]) -> Any:
        try:
            return step()
        except Exception as exc:  # noqa: BLE001 - every driver error goes in the report
            self.record(number, name, "FAIL", f"the driver raised {type(exc).__name__}: {exc}")
            raise _Ended from exc

    def run(self) -> int:
        driver_log = logging.getLogger("monorobot.hal.adapters.trossen_arm")
        driver_log.addHandler(self.log)
        driver_log.setLevel(logging.INFO)
        steps = [(0, "ready", self.step0), (1, "connect", self.step1), (2, "joints", self.step2)]
        later = [(3, "nudge", self.step3), (4, "stop", self.step4), (5, "gripper or leader", self.step5),
                 (6, "end after a stop", self.step6), (7, "app end", self.step7), (8, "lower", self.step8)]
        try:
            if all(self._guarded(*step) for step in steps):
                for step in later:
                    self._guarded(*step)
                    if self.interrupted:
                        break
        except _Ended:
            pass
        finally:
            if self.adapter is not None and self.adapter.is_connected():
                self.adapter.emergency_stop()
                self.adapter.disconnect()
            driver_log.removeHandler(self.log)
        return 1 if self.failed() else 0

    def report(self) -> dict[str, Any]:
        return {
            "robot": self.slug, "engine": _engine_version(), "arm": self.info,
            "date": datetime.date.today().isoformat(), "driver log": self.log.lines,
            "steps": [{"step": s.number, "check": s.name, "result": s.result, "saw": s.saw} for s in self.steps],
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The WidowX AI first owner's checklist.")
    parser.add_argument("--host", required=True, help="the Arm Controller's address (factory: 192.168.1.2); never "
                                                      "guessed")
    parser.add_argument("--leader", action="store_true", help="the arm is a leader (its handle, no gripper)")
    parser.add_argument("--gripper-force", type=float, default=None, help="the follower's gripper force limit in N")
    parser.add_argument("--report", type=Path, default=Path("widowx_ai_check.json"), help="where to write the report")
    args = parser.parse_args(argv)
    settings: dict[str, Any] = {"host": args.host}
    if args.gripper_force is not None and not args.leader:
        settings["gripper_force_n"] = args.gripper_force
    checklist = Checklist(args.leader, settings)
    code = 1
    try:
        code = checklist.run()
    finally:
        args.report.write_text(json.dumps(checklist.report(), indent=2) + "\n", encoding="utf-8")
        print(f"Report written to {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
