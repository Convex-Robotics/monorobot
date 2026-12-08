"""The RB-Y1 A and M first owner's checklist: reads the robot's state, readies it, then makes small checked moves,
each asked first, and writes a JSON report.

    uv run --extra rainbow_rby1 python scripts/check_rby1.py --model a --host 192.168.30.1

Readying follows the maker's helper (``examples/python/00_helper.py``). Turning the servos on can move a joint whose
brake is released.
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

PORT = 50051
WRIST = 6
NUDGE_DEG = 5.0
NUDGE_SPEED = 0.3
NUDGE_TOLERANCE_DEG = 0.5
TORSO_STILL_DEG = 0.1
SLOW_TURN_DEG = 30.0
SLOW_SPEED = 0.1
STOP_AFTER_S = 1.0
AFTER_STOP_S = 2.0
HOLD_DEG = 0.5
BASE_SPEED_M_S = 0.1
BASE_FOR_S = 0.5
SDK_MODELS = {"a": "A", "m": "M"}


def _engine_version() -> str:
    try:
        return importlib.metadata.version("monorobot")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _import_sdk() -> Any:
    import rby1_sdk

    return rby1_sdk


@dataclass
class Step:
    number: int
    name: str
    result: str
    saw: str


@dataclass
class Checklist:
    model: str
    host: str
    ask: Callable[[str], str] = input
    say: Callable[[str], None] = print
    sdk: Callable[[], Any] = _import_sdk
    make_adapter: Callable[..., Any] | None = None
    sleep: Callable[[float], None] = time.sleep
    steps: list[Step] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
    adapter: Any = None
    robot: Any = None
    rby: Any = None

    def record(self, number: int, name: str, result: str, saw: str) -> None:
        self.steps.append(Step(number, name, result, saw))
        self.say(f"{result} {name}: {saw}")

    def yes(self, question: str) -> bool:
        return self.ask(f"{question} [yes/no] ").strip().lower() in ("y", "yes")

    def failed(self) -> bool:
        return any(step.result == "FAIL" for step in self.steps)

    @property
    def slug(self) -> str:
        return f"rainbow_rby1_{self.model}"

    def step0(self) -> bool:
        self.say(f"monorobot {_engine_version()}, robot type {self.slug}, host {self.host}")
        self.say("The driver is a preview: not yet run on a real robot. The RB-Y1 weighs about 131 kg.")
        if not self.yes("Is the floor around the robot clear, and does a second person keep a hand on its hardware "
                        "E-stop for the whole run?"):
            self.record(0, "ready", "FAIL", "not ready; nothing was done")
            return False
        self.record(0, "ready", "PASS", "the floor is clear and a person is at the E-stop")
        return True

    def _states(self) -> dict[str, Any]:
        manager = self.robot.get_control_manager_state()
        return {
            "power on": bool(self.robot.is_power_on(".*")),
            "servos on": bool(self.robot.is_servo_on(".*")),
            "control manager": str(getattr(manager.state, "name", manager.state)),
            "unlimited mode": bool(manager.unlimited_mode_enabled),
        }

    def step1(self) -> bool:
        try:
            self.rby = self.sdk()
        except ImportError:
            self.record(1, "states", "FAIL", "rby1-sdk is not installed: run with --extra rainbow_rby1 (macOS 14 or "
                                             "later on Apple silicon, or Linux, Python 3.12 or 3.13)")
            return False
        self.robot = self.rby.create_robot(f"{self.host}:{PORT}", self.model)
        if not self.robot.connect():
            self.record(1, "states", "FAIL", f"no answer from {self.host}:{PORT}")
            self.robot = None
            return False
        info = self.robot.get_robot_info()
        self.info = {
            "model": str(info.robot_model_name), "model version": str(info.robot_model_version),
            "joints with a brake": [str(j.name) for j in info.joint_infos if bool(j.has_brake)],
            **self._states(),
        }
        self.record(1, "states", "PASS", ", ".join(f"{k} {v}" for k, v in self.info.items()))
        return True

    def _ready(self, states: dict[str, Any]) -> bool:
        return states["power on"] and states["servos on"] and states["control manager"] == "Enabled" \
            and not states["unlimited mode"]

    def step2(self) -> bool:
        states = self._states()
        if self._ready(states):
            self.record(2, "readied", "SKIP", "the robot is ready already")
            return True
        if not self.yes(f"The robot is not ready ({states}). Power it on, turn its servos on, reset a fault of the "
                        "control manager if it reports one, and enable the control manager with its limits on, "
                        "as the maker's helper does? Turning the servos on can move a joint whose brake is released"):
            self.record(2, "readied", "SKIP", "not asked for; nothing else is done")
            return False
        robot, rby = self.robot, self.rby
        done = []
        if not robot.is_power_on(".*"):
            done.append(f"power on {robot.power_on('.*')}")
        if not robot.is_servo_on(".*"):
            done.append(f"servos on {robot.servo_on('.*')}")
        if robot.get_control_manager_state().state in (rby.ControlManagerState.State.MajorFault,
                                                       rby.ControlManagerState.State.MinorFault):
            done.append(f"fault reset {robot.reset_fault_control_manager()}")
        manager = robot.get_control_manager_state()
        if manager.state != rby.ControlManagerState.State.Enabled or manager.unlimited_mode_enabled:
            done.append(f"control manager enabled {robot.enable_control_manager(unlimited_mode_enabled=False)}")
        states = self._states()
        self.info.update(states)
        self.record(2, "readied", "PASS" if self._ready(states) else "FAIL", f"{'; '.join(done)}; now {states}")
        return self._ready(states)

    def step3(self) -> bool:
        if self.make_adapter is None:
            from monorobot.hal.adapters.rainbow_rby1 import RBY1AAdapter, RBY1MAdapter

            build: Callable[..., Any] = RBY1AAdapter if self.model == "a" else RBY1MAdapter
        else:
            build = self.make_adapter
        self.adapter = build(host=self.host)
        if not self.adapter.connect():
            self.record(3, "connect", "FAIL", "the driver did not connect; its log says why")
            return False
        arms = [round(math.degrees(v), 1) for v in self.adapter.get_joint_positions()]
        self.record(3, "connect", "PASS", f"arms {arms} degrees, left then right")
        return True

    def step4(self) -> None:
        if not self.yes(f"Turn the left wrist (joint 6) by {NUDGE_DEG:g} degrees and back, slowly?"):
            self.record(4, "wrist and torso", "SKIP", "not asked for")
            return
        torso_before = self.adapter.get_torso_angles()
        start = self.adapter.get_left_arm().get_joint_positions()
        lo, hi = type(self.adapter).arm_limits("left")[WRIST]
        goal = list(start)
        goal[WRIST] += math.radians(NUDGE_DEG) * (1 if start[WRIST] + math.radians(NUDGE_DEG) <= hi else -1)
        goal[WRIST] = min(max(goal[WRIST], lo), hi)
        moved = self.adapter.move_joints(goal, NUDGE_SPEED)
        there = self.adapter.get_left_arm().get_joint_positions()
        back = self.adapter.move_joints(start, NUDGE_SPEED)
        torso_after = self.adapter.get_torso_angles()
        turned = math.degrees(there[WRIST] - start[WRIST])
        wanted = math.degrees(goal[WRIST] - start[WRIST])
        torso_moved = max(abs(math.degrees(a - b)) for a, b in zip(torso_before, torso_after, strict=True))
        good = moved and back and abs(turned - wanted) <= NUDGE_TOLERANCE_DEG and torso_moved <= TORSO_STILL_DEG
        self.info["torso before"] = [round(math.degrees(v), 3) for v in torso_before]
        self.info["torso after"] = [round(math.degrees(v), 3) for v in torso_after]
        self.record(4, "wrist and torso", "PASS" if good else "FAIL",
                    f"asked {wanted:+.2f} degrees, read {turned:+.2f}; moves returned {moved} and {back}; the torso "
                    f"moved at most {torso_moved:.3f} degrees (before {self.info['torso before']}, after "
                    f"{self.info['torso after']})")

    def step5(self) -> None:
        if not self.yes(f"Start a slow {SLOW_TURN_DEG:g} degree turn of the left wrist and stop it after "
                        f"{STOP_AFTER_S:g} s?"):
            self.record(5, "stop", "SKIP", "not asked for")
            return
        start = self.adapter.get_left_arm().get_joint_positions()
        lo, hi = type(self.adapter).arm_limits("left")[WRIST]
        goal = list(start)
        sign = 1 if start[WRIST] + math.radians(SLOW_TURN_DEG) <= hi else -1
        goal[WRIST] = min(max(start[WRIST] + sign * math.radians(SLOW_TURN_DEG), lo), hi)
        out: dict[str, Any] = {}
        thread = threading.Thread(target=lambda: out.setdefault("moved", self.adapter.move_joints(goal, SLOW_SPEED)),
                                  daemon=True)
        thread.start()
        self.sleep(STOP_AFTER_S)
        at_stop = self.adapter.get_joint_positions()
        self.adapter.emergency_stop()
        thread.join(5.0)
        self.sleep(AFTER_STOP_S)
        after = self.adapter.get_joint_positions()
        drift = max(abs(math.degrees(a - b)) for a, b in zip(at_stop, after, strict=True))
        turned = abs(math.degrees(at_stop[WRIST] - start[WRIST]))
        held = drift <= HOLD_DEG
        self.info["arms after a stop"] = "held" if held else f"moved up to {drift:.2f} degrees"
        problems = []
        if out.get("moved") is not False:
            problems.append(f"the move returned {out.get('moved')!r}, not False")
        if turned < 0.5:
            problems.append("the wrist had hardly turned when the stop came, so the stop was not tested")
        saw = (f"the wrist turned {turned:.2f} degrees before the stop; in the {AFTER_STOP_S:g} s after it the arms "
               f"moved at most {drift:.2f} degrees: " + ("they hold after a stop" if held else "they do not hold"))
        self.record(5, "stop", "FAIL" if problems else "PASS", "; ".join([*problems, saw]))

    def step6(self) -> None:
        if not self.yes(f"With the second person at the E-stop and the floor clear: drive the base forward at "
                        f"{BASE_SPEED_M_S:g} m/s for {BASE_FOR_S:g} s, then stop it?"):
            self.record(6, "base", "SKIP", "not asked for")
            return
        self.adapter.move_base(BASE_SPEED_M_S, 0.0, 0.0)
        self.sleep(BASE_FOR_S)
        self.adapter.stop_base()
        good = self.yes("Did the base roll forward a few centimetres, then stop?")
        self.record(6, "base", "PASS" if good else "FAIL",
                    "it rolled forward and stopped" if good else "it did not roll forward and stop as asked")

    def step7(self) -> None:
        self.adapter.disconnect()
        stayed = self.yes("The driver has closed its session. Did the robot stay where it was, the arms not sinking?")
        self.record(7, "end", "PASS" if stayed else "FAIL",
                    "it stays where it is" if stayed else "it did not stay where it was")

    def run(self) -> int:
        try:
            if self.step0() and self.step1() and self.step2() and self.step3():
                self.step4()
                self.step5()
                self.step6()
                self.step7()
        finally:
            if self.adapter is not None and self.adapter.is_connected():
                self.adapter.disconnect()
            if self.robot is not None:
                self.robot.disconnect()
        return 1 if self.failed() else 0

    def report(self) -> dict[str, Any]:
        return {
            "robot": self.slug, "engine": _engine_version(), "robot says": self.info,
            "date": datetime.date.today().isoformat(),
            "steps": [{"step": s.number, "check": s.name, "result": s.result, "saw": s.saw} for s in self.steps],
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The RB-Y1 A and M first owner's checklist.")
    parser.add_argument("--model", choices=sorted(SDK_MODELS), required=True, help="a (two wheels) or m (mecanum)")
    parser.add_argument("--host", required=True, help="the robot's address; never guessed")
    parser.add_argument("--report", type=Path, default=Path("rby1_check.json"), help="where to write the report")
    args = parser.parse_args(argv)
    checklist = Checklist(args.model, args.host)
    code = checklist.run()
    args.report.write_text(json.dumps(checklist.report(), indent=2) + "\n", encoding="utf-8")
    print(f"Report written to {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
