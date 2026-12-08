"""The first owner's checklist for the two-arm SO-101 sets and for LeKiwi: small checked moves, each one asked first.

    uv run --extra hf_so101 python scripts/check_so101_pairs.py --slug hf_so101_bimanual \\
        --left-port /dev/tty.usbmodemAAAA --right-port /dev/tty.usbmodemBBBB
    uv run --extra hf_so101 python scripts/check_so101_pairs.py --slug hf_so101_bimanual \\
        --left-port ... --right-port ... --leader-left-port ... --leader-right-port ...
    uv run --extra hf_so101 python scripts/check_so101_pairs.py --slug lerobot_lekiwi --port /dev/tty.usbmodemCCCC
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

PAIR = "hf_so101_bimanual"
LEKIWI = "lerobot_lekiwi"
SLUGS = (PAIR, LEKIWI)
WRIST_ROLL = 4
NUDGE_DEG = 5.0
NUDGE_TOLERANCE_DEG = 1.5
SLOW_MOVE_DEG = 15.0
STOP_AFTER_S = 1.0
STILL_DEG = 0.3
TELEOP_S = 10.0
TELEOP_HZ = 30.0
WHEEL_SPEED_M_S = 0.05
WHEEL_SPIN_S = 1.0


@dataclass
class Step:
    name: str
    result: str
    saw: str


@dataclass
class Checklist:
    slug: str
    settings: dict[str, Any]
    make: Callable[[str, dict[str, Any]], Any]
    probe: Callable[[str], Any] | None = None
    leader_settings: dict[str, Any] | None = None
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
        self.say(f"robot type {self.slug}; settings {json.dumps(self.settings)}")
        ok = self.yes("Is every arm clear of people and things, and the power switch within your reach?")
        self.note("ready", "PASS" if ok else "FAIL", "the person said " + ("yes" if ok else "no"))
        return ok

    def read_motors(self, ports: dict[str, str]) -> None:
        """Reads each board's motors without writing to them."""
        if self.probe is None:
            self.note("read motors", "SKIP", "no probe given")
            return
        seen = []
        for side, port in ports.items():
            try:
                body = self.probe(port).to_dict()
            except Exception as exc:  # noqa: BLE001 - told to the person
                self.note("read motors", "FAIL", f"{side} ({port}): {exc}")
                return
            torque = [m["torque"] for m in body.get("motors", [])]
            seen.append(f"{side}: ok {body['ok']}, type {body.get('type')}, torque {torque}")
        self.note("read motors", "PASS", "; ".join(seen))

    def connect(self) -> bool:
        if not self.go("connect", "Connect. This turns torque on where each arm is; nothing moves."):
            return False
        self.robot = self.make(self.slug, self.settings)
        if not self.robot.connect():
            self.note("connect", "FAIL", "connect() returned False; the log lines above say why")
            return False
        self.note("connect", "PASS", f"joints {[round(math.degrees(q), 1) for q in self.robot.get_joint_positions()]}")
        return True

    def nudge(self, name: str, move: Callable[[list[float]], bool], read: Callable[[], list[float]]) -> None:
        if not self.go(name, f"Turn the {name.removeprefix('wrist roll ')} wrist roll {NUDGE_DEG:g} degrees and back."):
            return
        start = list(read())
        there = list(start)
        there[WRIST_ROLL] += math.radians(NUDGE_DEG)
        reached = move(there) and abs(math.degrees(read()[WRIST_ROLL] - there[WRIST_ROLL])) <= NUDGE_TOLERANCE_DEG
        back = move(start) and abs(math.degrees(read()[WRIST_ROLL] - start[WRIST_ROLL])) <= NUDGE_TOLERANCE_DEG
        self.note(name, "PASS" if reached and back else "FAIL",
                  f"reached {reached}, back {back}, now {math.degrees(read()[WRIST_ROLL]):.1f} degrees")

    def stop_a_slow_move(self, name: str, move: Callable[[list[float]], bool]) -> None:
        if not self.go(name, f"A slow {SLOW_MOVE_DEG:g} degree turn of the shoulder pan, stopped after "
                             f"{STOP_AFTER_S:g} s. The arm holds where it stops."):
            return
        start = self.robot.get_joint_positions()
        target = list(start)
        for i in range(0, len(target), 5):
            target[i] += math.radians(SLOW_MOVE_DEG)
        out: dict[str, Any] = {}
        thread = threading.Thread(target=lambda: out.setdefault("moved", move(target)), daemon=True)
        thread.start()
        self.sleep(STOP_AFTER_S)
        self.robot.emergency_stop()
        thread.join(5.0)
        first = self.robot.get_joint_positions()
        self.sleep(0.5)
        drift = max(abs(math.degrees(a - b)) for a, b in zip(first, self.robot.get_joint_positions(), strict=True))
        ok = out.get("moved") is False and drift <= STILL_DEG
        self.note(name, "PASS" if ok else "FAIL", f"the move returned {out.get('moved')!r}; drift {drift:.2f} degrees")

    def fold_at_the_end(self) -> None:
        if not self.go("app end", "The end of an app: the arm(s) fold slowly to rest, then torque goes off there."):
            self.robot.disconnect()
            return
        robot, self.robot = self.robot, None
        # The fold to rest runs only when a move, not a stop, was the last command.
        robot.move_joints(robot.get_joint_positions())
        arms = getattr(robot, "_arms", None) or {"arm": getattr(robot, "_arm", None)}
        for arm in arms.values():
            if arm is not None:
                arm._on_exit = "rest"
        robot.disconnect()
        effect = getattr(robot, "exit_effect", None)
        self.note("app end", "PASS" if effect == "rest" else "FAIL", f"exit_effect {effect!r}")

    def run_pair(self) -> None:
        self.read_motors({"left": self.settings["left_port"], "right": self.settings["right_port"]})
        if not self.connect():
            return
        for side in ("left", "right"):
            view = getattr(self.robot, f"get_{side}_arm")()
            self.nudge(f"wrist roll {side}", view.move_joints, view.get_joint_positions)
        self.stop_a_slow_move("stop both", lambda target: self.robot.move_joints(target, speed=0.05))
        if self.leader_settings is not None:
            self.teleop()
        self.fold_at_the_end()

    def teleop(self) -> None:
        if not self.go("teleop", f"Move both leaders for {TELEOP_S:g} s; the followers copy them."):
            return
        from monorobot.sdk.teleop import TeleopBridge

        leaders = self.make("hf_so101_bimanual_leader", self.leader_settings or {})
        if not leaders.connect():
            self.note("teleop", "FAIL", "the leaders did not connect")
            return
        try:
            bridge = TeleopBridge(leaders, self.robot)
            ends = time.monotonic() + TELEOP_S
            while time.monotonic() < ends:
                bridge.step(rate_hz=TELEOP_HZ)
                self.sleep(1.0 / TELEOP_HZ)
            gap = max(abs(math.degrees(a - b)) for a, b in
                      zip(leaders.get_joint_positions(), self.robot.get_joint_positions(), strict=True))
        finally:
            leaders.disconnect()
        followed = self.yes("Did both followers follow their leaders?")
        self.note("teleop", "PASS" if followed else "FAIL", f"the person said {followed}; last gap {gap:.1f} degrees")

    def run_lekiwi(self) -> None:
        self.read_motors({"board": self.settings["port"]})
        self.ask("\n>>> Lift LeKiwi so its wheels are off the ground, then press Enter. ")
        if not self.connect():
            return
        if self.go("forward", f"The wheels turn for {WHEEL_SPIN_S:g} s at {WHEEL_SPEED_M_S:g} m/s forward."):
            self._spin(WHEEL_SPIN_S)
            self.robot.stop_base()
            side = self.ask("Which side of the base did the wheels drive toward (the front camera's side, the "
                            "arm's side, or another)? ").strip()
            self.note("forward", "PASS" if side else "FAIL", f"forward is the side with: {side or 'no answer'}")
        if self.go("stop the wheels", "The wheels spin, then a stop: they stop and the arm holds."):
            # One speed only: the stop at 0.25 s comes before the base's tick would stop the wheels.
            self.robot.move_base(WHEEL_SPEED_M_S, 0.0, 0.0)
            self.sleep(0.25)
            self.robot.emergency_stop()
            stopped = self.yes("Did the wheels stop at once?")
            self.note("stop the wheels", "PASS" if stopped else "FAIL", f"the person said {stopped}")
        self.nudge("wrist roll arm", self.robot.move_joints, self.robot.get_joint_positions)
        self.stop_a_slow_move("stop the arm", lambda target: self.robot.move_joints(target, speed=0.05))
        self.fold_at_the_end()

    def _spin(self, seconds: float) -> None:
        """Drives forward for ``seconds``, resending the speed before the base's tick stops it."""
        ends = time.monotonic() + seconds
        while time.monotonic() < ends:
            self.robot.move_base(WHEEL_SPEED_M_S, 0.0, 0.0)
            self.sleep(0.2)

    def run(self) -> dict[str, Any]:
        try:
            if self.ready():
                (self.run_pair if self.slug == PAIR else self.run_lekiwi)()
        finally:
            if self.robot is not None:
                self.robot.disconnect()
        results = {step.result for step in self.steps}
        verdict = "failed" if "FAIL" in results else ("incomplete" if "SKIP" in results else "passed")
        return {"slug": self.slug, "when": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                "settings": self.settings, "verdict": verdict,
                "steps": [step.__dict__ for step in self.steps]}


def _make(slug: str, settings: dict[str, Any]) -> Any:
    from monorobot.hal import registry

    # The arm holds on exit; it folds to rest only when the last step has asked.
    return registry.get_adapter_class(slug)(**{**settings, "on_exit": "hold"})


def _probe(port: str) -> Any:
    from monorobot.detect import so101

    return so101.probe(port)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slug", choices=SLUGS, required=True)
    parser.add_argument("--left-port")
    parser.add_argument("--right-port")
    parser.add_argument("--leader-left-port")
    parser.add_argument("--leader-right-port")
    parser.add_argument("--port", help="LeKiwi's board")
    parser.add_argument("--report", type=Path, default=Path("so101-pairs-check.json"))
    args = parser.parse_args(argv)
    leaders = None
    if args.slug == PAIR:
        if not (args.left_port and args.right_port):
            parser.error("a two-arm set needs --left-port and --right-port; no port is ever guessed")
        settings = {"left_port": args.left_port, "right_port": args.right_port}
        if args.leader_left_port or args.leader_right_port:
            if not (args.leader_left_port and args.leader_right_port):
                parser.error("give both --leader-left-port and --leader-right-port")
            leaders = {"left_port": args.leader_left_port, "right_port": args.leader_right_port}
    else:
        if not args.port:
            parser.error("LeKiwi needs --port; no port is ever guessed")
        settings = {"port": args.port}
    report = Checklist(args.slug, settings, _make, probe=_probe, leader_settings=leaders).run()
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n{report['verdict']}: the report is in {args.report}")
    return 0 if report["verdict"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
