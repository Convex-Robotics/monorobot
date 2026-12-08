"""The OpenArm first owner's checklist, for 2.0 and 1.0: what each motor says about itself, the arm's zero, then
small checked moves, the Stop, the end of an app, the release and the motors' timeout, each one asked first.

Preview: the driver has only run against a stand-in for the Damiao motors' CAN messages, written from the maker's
openarm_can library. Writes a JSON report.

    uv run --extra enactic_openarm python scripts/check_openarm.py --slug enactic_openarm --channel can0
    uv run --extra enactic_openarm python scripts/check_openarm.py --slug enactic_openarm_bimanual \\
        --right-channel can0 --left-channel can1
    uv run --extra enactic_openarm python scripts/check_openarm.py --version 1.0 --slug enactic_openarm_v1 \\
        --channel can0

Before you start: the bus is up (`sudo ip link set can0 type can bitrate 1000000 dbitrate 5000000 fd on`, then
`sudo ip link set can0 up`), the arm hangs straight down with its motors off, the space around it is clear, and you
can reach the arm and its power switch. A turned-off motor holds nothing: when the motors turn off, the arm drops.

On OpenArm 1.0 the left gripper's sign is not confirmed, and the 2.0 hold gains are not yet measured on a 1.0 arm.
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

FOLLOWERS = ("enactic_openarm", "enactic_openarm_bimanual", "enactic_openarm_v1", "enactic_openarm_v1_bimanual")
LEADERS = ("enactic_openarm_leader", "enactic_openarm_bimanual_leader")
VERSIONS = ("2.0", "1.0")
NEAR_ZERO_DEG = 5.0
NUDGE_DEG = 5.0
NUDGE_SPEED = 0.2
NUDGE_TOLERANCE_DEG = 1.5
SAG_OUT_DEG = 30.0
SLOW_MOVE_DEG = 20.0
SLOW_SPEED = 0.1
STOP_AFTER_S = 1.0
AFTER_STOP_S = 1.0
WATCHDOG_SLACK_S = 0.5
GRIPPER_CLOSED_DEG = 5.0
GRIPPER_OPEN_SHARE = 0.5
READ_SETTLE_S = 0.2
LEVEL_OUT_DEG = 85.0
LEVEL_SPEED = 0.5
LEVEL_HOLD_S = 10.0
LEVEL_SAG_DEG = 5.0
LEVEL_DRIFT_DEG = 1.0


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
    motors: list[dict[str, Any]] = field(default_factory=list)
    version: str | None = None

    def __post_init__(self) -> None:
        own = _version_of(self.slug)
        if self.version is None:
            self.version = own or "2.0"
        elif own is not None and own != self.version:
            raise ValueError(f"{self.slug} is an OpenArm {own}, not {self.version}")

    def record(self, number: int, name: str, result: str, saw: str) -> None:
        self.steps.append(Step(number, name, result, saw))
        self.say(f"{result} {name}: {saw}")

    def yes(self, question: str) -> bool:
        return self.ask(f"{question} [yes/no] ").strip().lower() in ("y", "yes")

    def failed(self) -> bool:
        return any(step.result == "FAIL" for step in self.steps)

    @property
    def pair(self) -> bool:
        return "bimanual" in self.slug

    def _build(self) -> Any:
        build = self.make_adapter or _driver(self.slug)
        return build(**self.settings)

    def _inside(self, name: str, joints: list[float]) -> list[float]:
        """A joint resting on a bound may read a hair past it."""
        limits = self.adapter.get_joint_limits()
        if name.startswith("left"):
            limits = limits[:7]
        elif name.startswith("right"):
            limits = limits[7:]
        return [min(max(v, lo), hi) for v, (lo, hi) in zip(joints, limits, strict=True)]

    def _arms(self) -> list[tuple[str, Any]]:
        if self.pair:
            return [("left arm", self.adapter.get_left_arm()), ("right arm", self.adapter.get_right_arm())]
        return [("arm", self.adapter)]


    def step0(self) -> bool:
        self.say(f"monorobot {_engine_version()}, robot type {self.slug}, settings {self.settings}")
        self.say("The driver is a preview: not yet run on a real robot.")
        self.say("A turned-off motor holds nothing: when the motors turn off, the arm drops.")
        if not self.yes("Does the arm hang straight down with its motors off, over a clear area, with its power "
                        "switch in your reach?"):
            self.record(0, "ready", "FAIL", "the arm is not ready; nothing was done")
            return False
        self.record(0, "ready", "PASS", "the arm hangs over a clear area, its power switch in reach")
        return True

    def step1(self) -> bool:
        self.adapter = self._build()
        if not self.adapter.connect():
            self.record(1, "connect", "FAIL", "the driver did not connect; its log says why")
            return False
        self.motors = self.adapter.get_motor_registers()
        for info in self.motors:
            self.say(f"  {info['motor']}: firmware {info['firmware']}, mode {info['mode']}, timeout "
                     f"{info['timeout_ms']} ms, bit rate {info['bit_rate']}")
        bad = [info["motor"] for info in self.motors if not info["timeout_ms"]]
        if bad:
            self.record(1, "motors", "FAIL", f"the timeout of {', '.join(bad)} is 0 or unread: read the maker's "
                                             f"motor setup page")
            return False
        self.record(1, "motors", "PASS", f"{len(self.motors)} motors answered, every timeout set")
        return True

    def step2(self) -> bool:
        joints = self.adapter.get_joint_positions()
        names = [f"{side} joint {i}" for side in ("left", "right") for i in range(1, 8)] if self.pair else \
            [f"joint {i}" for i in range(1, 8)]
        for name, value in zip(names, joints, strict=True):
            self.say(f"  {name}: {math.degrees(value):.1f} degrees")
        far = [name for name, value in zip(names, joints, strict=True) if abs(math.degrees(value)) > NEAR_ZERO_DEG]
        if far:
            self.say(f"  These read more than {NEAR_ZERO_DEG:g} degrees from 0: {', '.join(far)}")
        if not self.yes("With the arm hanging straight down, do all the joints read near 0? If a joint reads far "
                        "from 0 while the arm hangs straight down, its zero is not set: stop here and run the "
                        "maker's zero calibration."):
            self.record(2, "zero", "FAIL", "the owner says the zero does not match; nothing was turned on")
            return False
        self.record(2, "zero", "PASS" if not far else "FAIL",
                    "every joint reads near 0 while the arm hangs" if not far else
                    f"the owner said yes, but {', '.join(far)} read far from 0")
        return not far


    def step3(self) -> bool:
        if not self.yes("The motors will turn on and hold where the arm is. Keep a hand near it. Go?"):
            self.record(3, "motors on", "SKIP", "not asked for; nothing was turned on")
            return False
        held = self.adapter.move_joints(self._inside("both", self.adapter.get_joint_positions()), NUDGE_SPEED)
        on = held and self.adapter.is_motors_enabled()
        self.record(3, "motors on", "PASS" if on else "FAIL",
                    "every motor is on and holds where the arm was" if on else
                    f"not every motor came on: {self.adapter.get_motor_status()}")
        return bool(on)

    def step4(self) -> None:
        for joint in (7, 1):
            if not self.yes(f"Turn joint {joint} by {NUDGE_DEG:g} degrees and back?"):
                self.record(4, f"nudge joint {joint}", "SKIP", "not asked for")
                continue
            results = []
            for name, arm in self._arms():
                start = self._inside(name, arm.get_joint_positions())
                there = list(start)
                there[joint - 1] += math.radians(NUDGE_DEG)
                went = arm.move_joints(there, NUDGE_SPEED)
                reached = arm.get_joint_positions()[joint - 1]
                back = arm.move_joints(start, NUDGE_SPEED)
                moved = math.degrees(reached - start[joint - 1])
                results.append((name, went and back and abs(moved - NUDGE_DEG) <= NUDGE_TOLERANCE_DEG, moved))
            ok = all(r[1] for r in results)
            self.record(4, f"nudge joint {joint}", "PASS" if ok else "FAIL",
                        "; ".join(f"{name} moved {moved:.1f} degrees and back" for name, _, moved in results))

    def step5(self) -> None:
        if not self.yes(f"Measure the sag: joint 2 turns out by {SAG_OUT_DEG:g} degrees with the elbow straight, "
                        f"then back. The arm moves sideways: is that space clear?"):
            self.record(5, "sag", "SKIP", "not asked for")
            return
        notes = []
        for name, arm in self._arms():
            start = self._inside(name, arm.get_joint_positions())
            out = [0.0] * 7
            out[3] = start[3]
            side_sign = -1.0 if name.startswith("left") or self.settings.get("side") == "left" else 1.0
            out[1] = side_sign * math.radians(SAG_OUT_DEG)
            arm.move_joints(out, NUDGE_SPEED)
            time.sleep(0.5)
            sag = math.degrees(out[1] - arm.get_joint_positions()[1]) * side_sign
            arm.move_joints(start, NUDGE_SPEED)
            notes.append(f"{name}: joint 2 sits {sag:.1f} degrees below its target")
        self.record(5, "sag", "PASS", "; ".join(notes))

    def step6(self) -> None:
        if self.version == "1.0" and not any(s.name == "gripper sign" and s.result == "PASS" for s in self.steps):
            self.record(6, "gripper", "SKIP", "the gripper's sign was not checked (step 11): it does not grip")
            return
        if not self.yes("Put a soft object (a sponge) between the gripper's fingers. Open the gripper, then close it "
                        "on the object?"):
            self.record(6, "gripper", "SKIP", "not asked for")
            return
        opened = self.adapter.gripper_open()
        closed = self.adapter.gripper_close()
        gentle = self.yes("Did the gripper close gently on the object, without crushing it?")
        self.record(6, "gripper", "PASS" if opened and closed and gentle else "FAIL",
                    f"opened {opened}, closed {closed}, width now {self.adapter.gripper_get_width():.2f}; "
                    f"the owner says the grip was {'gentle' if gentle else 'not gentle'}")

    def step7(self) -> None:
        if not self.yes(f"Start a slow {SLOW_MOVE_DEG:g} degree move of joint 1 and stop it after "
                        f"{STOP_AFTER_S:g} s? The arm then holds where it stopped."):
            self.record(7, "stop", "SKIP", "not asked for")
            return
        name, arm = self._arms()[-1]
        start = self._inside(name, arm.get_joint_positions())
        far = list(start)
        far[0] += math.radians(SLOW_MOVE_DEG)
        out: dict[str, Any] = {}
        mover = threading.Thread(target=lambda: out.setdefault("moved", arm.move_joints(far, SLOW_SPEED)),
                                 daemon=True)
        mover.start()
        time.sleep(STOP_AFTER_S)
        self.adapter.emergency_stop()
        mover.join(5.0)
        at_stop = self.adapter.get_joint_positions()
        time.sleep(AFTER_STOP_S)
        after = self.adapter.get_joint_positions()
        drift = max(abs(math.degrees(a - b)) for a, b in zip(at_stop, after, strict=True))
        held = out.get("moved") is False and self.adapter.is_motors_enabled()
        self.record(7, "stop", "PASS" if held else "FAIL",
                    f"the {name} stopped and held, motors on; it moved {drift:.2f} degrees in the "
                    f"{AFTER_STOP_S:g} s after the Stop" if held else
                    f"the move returned {out.get('moved')!r}; motors {self.adapter.get_motor_status()}")

    def step8(self) -> None:
        if not self.yes("The end of an app: the arm moves by itself, slowly, to hang straight down, then its motors "
                        "turn off. Keep the space below it clear. Run it now?"):
            self.record(8, "end of an app", "SKIP", "not asked for; the arm holds where it is")
            return
        lowered = self.adapter.lower_to_rest()
        ended = lowered and self.yes("Did the arm move slowly to hang straight down, then go limp without falling?")
        self.record(8, "end of an app", "PASS" if ended else "FAIL",
                    "it moved to hang straight down, then its motors turned off" if ended else
                    f"lowered {lowered}; it did not end hanging with its motors off")

    def _hold_again(self) -> bool:
        if self.adapter is not None:
            self.adapter.release()
        self.adapter = self._build()
        return bool(self.adapter.connect() and self.adapter.move_joints(
            self._inside("both", self.adapter.get_joint_positions()), NUDGE_SPEED))

    def step9(self) -> None:
        if not self.yes("Support the arm now: its motors will turn on, holding where it is, then turn off, and it "
                        "will drop into your hands. Ready?"):
            self.record(9, "release", "SKIP", "not asked for")
            return
        if not self._hold_again():
            self.record(9, "release", "FAIL", "the motors did not come on again; the driver's log says why")
            return
        self.adapter.release()
        limp = self.yes("Did the arm go limp in your hands?")
        self.record(9, "release", "PASS" if limp else "FAIL",
                    "every motor turned off at once" if limp else "the arm did not go limp")

    def step10(self) -> None:
        timeouts = [info["timeout_ms"] for info in self.motors if info["timeout_ms"]]
        if not timeouts:
            self.record(10, "timeout", "SKIP", "no timeout was read")
            return
        wait_s = max(timeouts) / 1000.0 + WATCHDOG_SLACK_S
        if not self.yes(f"Keep supporting the arm: its motors turn on, then the driver stops sending for "
                        f"{wait_s:.1f} s, and each motor should turn off after its timeout. Ready?"):
            self.record(10, "timeout", "SKIP", "not asked for; what happens when the computer stops is unknown")
            return
        if not self._hold_again():
            self.record(10, "timeout", "FAIL", "the motors did not come on again; the driver's log says why")
            return
        self.adapter._pause_keep_alive(wait_s)
        time.sleep(wait_s + WATCHDOG_SLACK_S)
        statuses = self.adapter.get_motor_status()
        names = [info["motor"] for info in self.motors]
        still_on = [name for name, status in zip(names, statuses, strict=False) if status == "enabled"]
        self.adapter.release()
        if still_on:
            self.record(10, "timeout", "FAIL", f"still on after {wait_s:.1f} s with no command: "
                                               f"{', '.join(still_on)}. If the driver stops, these keep their last "
                                               f"target")
        else:
            self.record(10, "timeout", "PASS", f"every motor turned off within {wait_s:.1f} s with no command "
                                               f"({', '.join(sorted(set(statuses)))}): if the computer or the "
                                               f"driver stops, the arm falls")


    def step11(self) -> None:
        from monorobot.hal.adapters.enactic_openarm.adapter import V1_GRIPPER_MOTOR_OPEN_RAD

        if not self.yes("The gripper's sign: with the motors off, you hold the gripper closed, then fully open, by "
                        "hand, and the angle of its motor is read each time. Do the fingers move by hand?"):
            self.record(11, "gripper sign", "SKIP", "not asked for; the gripper will not grip in this run")
            return
        sides = ("left", "right") if self.pair else (str(self.settings.get("side", "right")),)
        self.ask("Hold each gripper closed, then press Enter. ")
        time.sleep(READ_SETTLE_S)
        closed = self.adapter._gripper_angles()
        self.ask("Now hold each gripper fully open, then press Enter. ")
        time.sleep(READ_SETTLE_S)
        opened = self.adapter._gripper_angles()
        notes, ok = [], True
        for side in sides:
            want = V1_GRIPPER_MOTOR_OPEN_RAD[side]
            shut, wide = math.degrees(closed[side]), math.degrees(opened[side])
            notes.append(f"{side}: closed {shut:.1f} degrees, open {wide:.1f} degrees (the driver opens it to "
                         f"{math.degrees(want):.1f})")
            if abs(shut) > GRIPPER_CLOSED_DEG:
                ok = False
                notes.append(f"the {side} gripper does not read near 0 closed: its zero is not set")
            if opened[side] * want <= 0 or abs(opened[side]) < GRIPPER_OPEN_SHARE * abs(want):
                ok = False
                notes.append(f"the {side} gripper opens the other way from the driver, or not far enough: do not "
                             f"grip, and report it")
        self.record(11, "gripper sign", "PASS" if ok else "FAIL", "; ".join(notes))

    def step12(self) -> bool:
        """False when an arm could not be brought back, which stops the run."""
        from monorobot.hal.adapters.enactic_openarm.adapter import REST_JOINT4_RAD

        if not self.yes(f"Hold the arm out: joint 2 turns out by {LEVEL_OUT_DEG:g} degrees with the elbow straight, "
                        f"holds {LEVEL_HOLD_S:g} s, then comes back. The arm sweeps out to the side: is that space "
                        f"clear, with nothing it could hit?"):
            self.record(12, "hold level", "SKIP", "not asked for; the 2.0 hold gains are not yet measured on a 1.0 "
                                                  "arm")
            return True
        notes, held_well, reached = [], True, True
        for name, arm in self._arms():
            start = self._inside(name, arm.get_joint_positions())
            out = [0.0] * 7
            # The hold never presses the elbow into its stop at 0.
            out[3] = max(start[3], REST_JOINT4_RAD)
            side_sign = -1.0 if name.startswith("left") or self.settings.get("side") == "left" else 1.0
            out[1] = side_sign * math.radians(LEVEL_OUT_DEG)
            if not arm.move_joints(out, LEVEL_SPEED):
                reached = False
                if not arm.move_joints(start, LEVEL_SPEED):
                    notes.append(f"{name}: the arm did not reach the level pose, nor come back: it may still be out "
                                 f"to the side. Support it")
                    self.record(12, "hold level", "FAIL", "; ".join(notes))
                    return False
                notes.append(f"{name}: the arm did not reach the level pose; nothing was held")
                continue
            first = arm.get_joint_positions()
            time.sleep(LEVEL_HOLD_S)
            last = arm.get_joint_positions()
            back = arm.move_joints(start, LEVEL_SPEED)
            below = [math.degrees(t - v) for t, v in zip(out, last, strict=True)]
            drift = [math.degrees(b - a) for a, b in zip(first, last, strict=True)]
            for joint in range(7):
                self.say(f"  {name} joint {joint + 1}: {below[joint]:.2f} degrees off its target, moved "
                         f"{drift[joint]:.2f} degrees in {LEVEL_HOLD_S:g} s")
            worst_off, worst_drift = max(abs(v) for v in below), max(abs(v) for v in drift)
            notes.append(f"{name}: at most {worst_off:.1f} degrees off its target, at most {worst_drift:.2f} "
                         f"degrees of drift in {LEVEL_HOLD_S:g} s")
            held_well = held_well and worst_off <= LEVEL_SAG_DEG and worst_drift <= LEVEL_DRIFT_DEG
            if not back:
                notes.append(f"{name}: the arm did not come back from the level pose: it is still out to the side. "
                             f"Support it")
                self.record(12, "hold level", "FAIL", "; ".join(notes))
                return False
        if not held_well:
            notes.append("the 2.0 hold gains do not hold this 1.0 arm well: report these numbers")
        self.record(12, "hold level", "PASS" if held_well and reached else "FAIL", "; ".join(notes))
        return True


    def run(self) -> int:
        try:
            v1 = self.version == "1.0" and self.slug in FOLLOWERS
            if self.step0() and self.step1() and self.step2() and self.slug in FOLLOWERS and \
                    (not v1 or self._sign_then_go()) and self.step3():
                self.step4()
                self.step5()
                if not v1 or self.step12():
                    self.step6()
                    self.step7()
                    self.step8()
                    self.step9()
                    self.step10()
        finally:
            if self.adapter is not None:
                release = getattr(self.adapter, "release", None)
                if callable(release) and self.adapter.is_connected() and self.adapter.is_motors_enabled():
                    self.say("The checklist ended with the motors on: the arm holds. Support it; the close turns "
                             "its motors off.")
                    self.ask("Press Enter when you support the arm. ")
                    release()
                else:
                    self.adapter.disconnect()
        return 1 if self.failed() else 0

    def _sign_then_go(self) -> bool:
        self.step11()
        return not any(s.name == "gripper sign" and s.result == "FAIL" for s in self.steps)

    def report(self) -> dict[str, Any]:
        return {
            "robot": self.slug, "version": self.version, "engine": _engine_version(), "motors": self.motors,
            "date": datetime.date.today().isoformat(),
            "steps": [{"step": s.number, "check": s.name, "result": s.result, "saw": s.saw} for s in self.steps],
        }


def _version_of(slug: str) -> str | None:
    if slug in LEADERS:
        return None
    return "1.0" if slug.startswith("enactic_openarm_v1") else "2.0"


def _driver(slug: str) -> Callable[..., Any]:
    from monorobot.hal.adapters.enactic_openarm.adapter import ADAPTERS

    return ADAPTERS[slug]


def _offsets(text: str | None) -> list[float] | None:
    if text is None:
        return None
    return [float(v) for v in text.split(",")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The OpenArm first owner's checklist, for 2.0 and 1.0.")
    parser.add_argument("--slug", required=True, choices=FOLLOWERS + LEADERS, help="the robot type of your arm")
    parser.add_argument("--version", choices=VERSIONS, help="your arm's OpenArm version: 1.0 runs the gripper sign "
                                                            "and hold-level steps (default: the robot type's)")
    parser.add_argument("--channel", help="one arm: its CAN channel (can0); never guessed")
    parser.add_argument("--side", choices=("right", "left"), default="right", help="one arm: which arm it is")
    parser.add_argument("--right-channel", help="two arms: the right arm's CAN channel (can0)")
    parser.add_argument("--left-channel", help="two arms: the left arm's CAN channel (can1)")
    parser.add_argument("--offsets", help="one arm: eight radians, comma-separated, joints 1 to 7 then the gripper")
    parser.add_argument("--right-offsets", help="two arms: the right arm's eight offsets")
    parser.add_argument("--left-offsets", help="two arms: the left arm's eight offsets")
    parser.add_argument("--classic-can", action="store_true", help="classic CAN at 1 Mbit/s instead of CAN-FD")
    parser.add_argument("--report", type=Path, default=Path("openarm_check.json"), help="where to write the report")
    args = parser.parse_args(argv)
    settings: dict[str, Any] = {"fd": not args.classic_can}
    if "bimanual" in args.slug:
        if not (args.right_channel and args.left_channel):
            parser.error("two arms need --right-channel and --left-channel")
        settings.update(right_channel=args.right_channel, left_channel=args.left_channel)
        for key in ("right_offsets", "left_offsets"):
            if getattr(args, key) is not None:
                settings[key] = _offsets(getattr(args, key))
    else:
        if not args.channel:
            parser.error("one arm needs --channel")
        settings.update(channel=args.channel, side=args.side)
        if args.offsets is not None:
            settings["offsets"] = _offsets(args.offsets)
    own = _version_of(args.slug)
    if args.version is not None and own is not None and args.version != own:
        parser.error(f"{args.slug} is an OpenArm {own}: for a {args.version} arm use "
                     f"{'enactic_openarm_v1' if args.version == '1.0' else 'enactic_openarm'}"
                     f"{'_bimanual' if 'bimanual' in args.slug else ''}")
    checklist = Checklist(args.slug, settings, version=args.version)
    code = checklist.run()
    args.report.write_text(json.dumps(checklist.report(), indent=2) + "\n", encoding="utf-8")
    print(f"Report written to {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
