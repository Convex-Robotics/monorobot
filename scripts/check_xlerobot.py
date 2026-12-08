"""The first owner's checklist for XLeRobot with its omni base: small checked moves, each one asked first.

    uv run --extra hf_so101 python scripts/check_xlerobot.py \\
        --left-port /dev/tty.usbmodemAAAA --right-port /dev/tty.usbmodemBBBB [--robot-id my_xlerobot]

If the driver stops or a cable comes out, the wheels keep their last speed until the robot's power is cut, so they
stay off the ground for every step.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SLUG = "xlerobot_omni"
WRIST_ROLL = 4
PANS = (0, 5)
NUDGE_DEG = 5.0
NUDGE_TOLERANCE_DEG = 1.5
SLOW_MOVE_DEG = 15.0
STOP_AFTER_S = 1.0
STILL_DEG = 0.3
WHEEL_SPEED_M_S = 0.05
WHEEL_SPIN_S = 1.0
# Servo ids beside each board's arm (1 to 6): the head's two on the left board, the three wheels on the right.
BESIDE = {"left": [7, 8], "right": [7, 8, 9]}
OFF_THE_GROUND = "Lift XLeRobot so its wheels are off the ground, and keep them off for every step, then press Enter."
POWER_WORDS = "Its arms hold only while the power station has charge."


@dataclass
class Step:
    name: str
    result: str
    saw: str


@dataclass
class Checklist:
    settings: dict[str, Any]
    make: Callable[[dict[str, Any]], Any]
    probe: Callable[[str], Any] | None = None
    ask: Callable[[str], str] = input
    say: Callable[[str], None] = print
    sleep: Callable[[float], None] = time.sleep
    steps: list[Step] = field(default_factory=list)
    robot: Any = None

    def note(self, name: str, result: str, saw: str) -> None:
        self.steps.append(Step(name, result, saw))
        self.say(f"{result} {name}: {saw}")

    def yes(self, question: str) -> bool:
        return self.ask(f"{question} [y/n] ").strip().lower() in ("y", "yes")

    def go(self, name: str, what: str) -> bool:
        if self.ask(f"\n>>> {what}  [Enter to go, s to skip] ").strip().lower() in ("s", "skip"):
            self.note(name, "SKIP", "skipped")
            return False
        return True

    def ready(self) -> bool:
        self.say("Preview: not yet run on a real robot. This checklist records what the real robot does.")
        self.say(f"robot type {SLUG}; settings {json.dumps(self.settings)}")
        self.say(f"If the driver stops or a cable comes out, the wheels keep their last speed. {POWER_WORDS}")
        ok = self.yes("Are both arms clear of people and things, the power station charged, and its switch within "
                      "your reach?")
        self.note("ready", "PASS" if ok else "FAIL", "the person said " + ("yes" if ok else "no"))
        return ok

    def read_boards(self) -> None:
        """Reads each board's servos without writing to them."""
        if self.probe is None:
            self.note("read boards", "SKIP", "no probe given")
            return
        seen, ok = [], True
        for side in ("left", "right"):
            port = self.settings[f"{side}_port"]
            try:
                body = self.probe(port).to_dict()
            except Exception as exc:  # noqa: BLE001 - told to the person
                self.note("read boards", "FAIL", f"{side} ({port}): {exc}")
                return
            arm = [m["id"] for m in body.get("motors", [])]
            beside = body.get("wheels", [])
            ok = ok and arm == [1, 2, 3, 4, 5, 6] and beside == BESIDE[side]
            seen.append(f"{side}: arm servos {arm}, torque {[m['torque'] for m in body.get('motors', [])]}, "
                        f"beside them {beside} (want {BESIDE[side]})")
        if not ok:
            seen.append("the head's servos 7 and 8 belong on the left board and the wheels 7 to 9 on the right: "
                        "if they show the other way, the cables are swapped")
        self.note("read boards", "PASS" if ok else "FAIL", "; ".join(seen))

    def connect(self) -> bool:
        if not self.go("connect", "Connect. This turns torque on where each arm and the head are; nothing moves."):
            return False
        self.robot = self.make(self.settings)
        if not self.robot.connect():
            self.note("connect", "FAIL", "connect() returned False; the log lines above say why")
            return False
        self.note("connect", "PASS", f"joints {[round(math.degrees(q), 1) for q in self.robot.get_joint_positions()]}")
        return True

    def forward(self) -> None:
        if not self.go("forward", f"The wheels turn for {WHEEL_SPIN_S:g} s at {WHEEL_SPEED_M_S:g} m/s forward."):
            return
        ends = time.monotonic() + WHEEL_SPIN_S
        # Resend the speed before the base's tick stops it.
        while time.monotonic() < ends:
            self.robot.move_base(WHEEL_SPEED_M_S, 0.0, 0.0)
            self.sleep(0.2)
        self.robot.stop_base()
        side = self.ask("Which side of the base did the wheels drive toward (the head's side, the back, or "
                        "another)? ").strip()
        self.note("forward", "PASS" if side else "FAIL", f"forward is the side with: {side or 'no answer'}")

    def stop_the_wheels(self) -> None:
        if not self.go("stop the wheels", "The wheels spin, then a stop: they stop and both arms hold."):
            return
        # One speed only: the stop at 0.25 s comes before the base's tick would stop the wheels.
        self.robot.move_base(WHEEL_SPEED_M_S, 0.0, 0.0)
        self.sleep(0.25)
        self.robot.emergency_stop()
        stopped = self.yes("Did the wheels stop at once?")
        self.note("stop the wheels", "PASS" if stopped else "FAIL", f"the person said {stopped}")

    def nudge(self, side: str) -> None:
        name = f"wrist roll {side}"
        if not self.go(name, f"Turn the {side} wrist roll {NUDGE_DEG:g} degrees and back."):
            return
        view = getattr(self.robot, f"get_{side}_arm")()
        start = list(view.get_joint_positions())
        there = list(start)
        there[WRIST_ROLL] += math.radians(NUDGE_DEG)
        read = view.get_joint_positions
        reached = view.move_joints(there) and abs(math.degrees(read()[WRIST_ROLL] - there[WRIST_ROLL])) \
            <= NUDGE_TOLERANCE_DEG
        back = view.move_joints(start) and abs(math.degrees(read()[WRIST_ROLL] - start[WRIST_ROLL])) \
            <= NUDGE_TOLERANCE_DEG
        self.note(name, "PASS" if reached and back else "FAIL",
                  f"reached {reached}, back {back}, now {math.degrees(read()[WRIST_ROLL]):.1f} degrees")

    def stop_both_arms(self) -> None:
        if not self.go("stop both arms", f"A slow {SLOW_MOVE_DEG:g} degree turn of both shoulder pans, stopped after "
                                         f"{STOP_AFTER_S:g} s. Both arms hold where they stop."):
            return
        target = list(self.robot.get_joint_positions())
        for i in PANS:
            target[i] += math.radians(SLOW_MOVE_DEG)
        out: dict[str, Any] = {}
        thread = threading.Thread(target=lambda: out.setdefault("moved", self.robot.move_joints(target, speed=0.05)),
                                  daemon=True)
        thread.start()
        self.sleep(STOP_AFTER_S)
        self.robot.emergency_stop()
        thread.join(5.0)
        first = self.robot.get_joint_positions()
        self.sleep(0.5)
        drift = max(abs(math.degrees(a - b)) for a, b in zip(first, self.robot.get_joint_positions(), strict=True))
        ok = out.get("moved") is False and drift <= STILL_DEG
        self.note("stop both arms", "PASS" if ok else "FAIL",
                  f"the move returned {out.get('moved')!r}; drift {drift:.2f} degrees")

    def head(self) -> None:
        held = self.yes("Did the head stay still and hold, with no move and no droop, through every step so far?")
        self.note("head held", "PASS" if held else "FAIL", f"the person said {held}")

    def fold_at_the_end(self) -> None:
        if not self.go("app end", "The end of an app: both arms fold slowly to rest, then their torque goes off "
                                  "there. The head keeps holding."):
            self.robot.disconnect()
            return
        robot, self.robot = self.robot, None
        # The fold to rest runs only when a move, not a stop, was the last command.
        robot.move_joints(robot.get_joint_positions())
        for arm in robot._arms.values():
            arm._on_exit = "rest"
        robot.disconnect()
        effect = getattr(robot, "exit_effect", None)
        head = self.yes("Is the head still holding where it was? (Switch the robot off to let it go.)")
        self.note("app end", "PASS" if effect == "rest" and head else "FAIL",
                  f"exit_effect {effect!r}; the head still holds: {head}")

    def run(self) -> dict[str, Any]:
        try:
            if self.ready():
                self.read_boards()
                self.ask(f"\n>>> {OFF_THE_GROUND} ")
                if self.connect():
                    self.forward()
                    self.stop_the_wheels()
                    for side in ("left", "right"):
                        self.nudge(side)
                    self.stop_both_arms()
                    self.head()
                    self.fold_at_the_end()
        finally:
            if self.robot is not None:
                self.robot.disconnect()
        results = {step.result for step in self.steps}
        verdict = "failed" if "FAIL" in results else ("incomplete" if "SKIP" in results else "passed")
        return {"slug": SLUG, "when": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                "settings": self.settings, "verdict": verdict, "steps": [step.__dict__ for step in self.steps]}


def _make(settings: dict[str, Any]) -> Any:
    from monorobot.hal import registry

    # The arms hold on exit; they fold to rest only when the last step has asked.
    return registry.get_adapter_class(SLUG)(**{**settings, "on_exit": "hold"})


def _probe(port: str) -> Any:
    from monorobot.detect import so101

    return so101.probe(port)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--left-port", help="the board of the left arm and the head")
    parser.add_argument("--right-port", help="the board of the right arm and the wheels")
    parser.add_argument("--robot-id", default=SLUG, help="XLeRobot's calibration id (robots/xlerobot/<id>.json)")
    parser.add_argument("--report", type=Path, default=Path("xlerobot-check.json"))
    args = parser.parse_args(argv)
    if not (args.left_port and args.right_port):
        parser.error("XLeRobot needs --left-port and --right-port; no port is ever guessed")
    settings = {"left_port": args.left_port, "right_port": args.right_port, "robot_id": args.robot_id}
    report = Checklist(settings, _make, probe=_probe).run()
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n{report['verdict']}: the report is in {args.report}")
    return 0 if report["verdict"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
