"""The SO-100 first owner's checklist: what the arm says about itself, then small checked moves, each one asked first.

Preview: not yet run on a real robot. The SO-100 driver has only been run against stand-ins for LeRobot 0.6.1.
This script is for the first person who runs it on a real SO-100: it checks what the stand-ins could not (the
arm's own readings, which way each joint turns, how a stop ends a move) and writes a small JSON report.

    uv run --extra hf_so101 python scripts/check_so100.py --port /dev/tty.usbmodemXXXX \\
        --calibration-path ~/so100_follower.json
    uv run --extra hf_so101 python scripts/check_so100.py --port /dev/tty.usbmodemXXXX --leader

Nothing moves before you have answered. Steps 0 to 2 only read. Step 1 reads the motors first and connects only
when they answer as the arm being checked (``--leader`` or not), unless you say you are sure. Step 2 also reads the
end stops LeRobot recorded when the arm was calibrated (the sweep you made to each joint's stops) and checks the
driver's limits and rest pose against them: the driver's limits assume the maker's URDF limits are the arm's end
stops, which nobody has checked on a real SO-100. Step 3 turns one joint by 2 degrees and back, step 4 starts one
slow move and stops it, step 5 opens and closes the gripper; each asks first and can be skipped. The arm is opened
with ``on_exit="hold"``, so the end moves nothing: the arm keeps holding with torque on, and you support it before
you switch its power off. The leader (``--leader``) is never driven: it is moved by hand.

The report counts as passed only when every step ran and passed. A run with a step skipped is "incomplete", and
the script exits non-zero.

The port is never guessed. The arm needs a calibration: LeRobot's file for ``--robot-id``, or ``--calibration-path``.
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
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SLUGS = {False: "hf_so100_follower", True: "hf_so100_leader"}
READS = 10
STEADY_DEG = 1.0                # every reading of a joint within this of the others
OUTSIDE_DEG = 10.0              # past a limit by more than this: the arm's zero is not the driver's; nothing moves
NUDGE_DEG = 2.0
NUDGE_TOLERANCE_DEG = 1.0
SLOW_MOVE_DEG = 15.0
STOP_AFTER_S = 1.0
STILL_DEG = 0.2
STILL_FOR_S = 0.3
STILL_WITHIN_S = 5.0
DIRECTIONS = ("forward", "back", "left", "right", "up", "down")
STEPS_A_TURN = 4095             # an STS3215's steps in one turn, as LeRobot's degrees count them
STOP_SLACK_DEG = 1.0            # a limit may sit this far past a recorded stop and still pass
REST_INSIDE_DEG = 2.0           # the rest pose this far inside a recorded stop, or the fold may never arrive
# The steps a run must have done and passed to count: the follower's all, the leader's without the driven ones.
NEEDED = {False: (0, 1, 2, 3, 4, 5, 6), True: (0, 1, 2, 3, 6)}


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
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
    """The run: ``ask`` and ``say`` talk to the person, ``adapter`` is the arm once connected."""

    leader: bool
    settings: dict[str, Any]
    ask: Callable[[str], str] = input
    say: Callable[[str], None] = print
    make_adapter: Callable[..., Any] | None = None
    probe: Callable[[str, str], Any] | None = None
    tip: Callable[[Sequence[float]], np.ndarray] | None = None
    steps: list[Step] = field(default_factory=list)
    motors: dict[str, Any] | None = None
    adapter: Any = None
    safe_to_move: bool = True
    stops_deg: dict[str, list[float]] | None = None

    @property
    def slug(self) -> str:
        return SLUGS[self.leader]

    # -- talking ---------------------------------------------------------------------------------------------

    def note(self, number: int, name: str, result: str, saw: str) -> None:
        self.steps.append(Step(number, name, result, saw))
        self.say(f"{result} {name}: {saw}")

    def yes(self, question: str) -> bool:
        return self.ask(f"{question} [y/n] ").strip().lower() in ("y", "yes")

    def go(self, what: str) -> bool:
        """Ask before a step; True to run it, False to skip it (type s)."""
        answer = self.ask(f"\n>>> {what}  [Enter to go, s to skip] ").strip().lower()
        return answer not in ("s", "skip")

    # -- the steps -------------------------------------------------------------------------------------------

    def step0(self) -> bool:
        from monorobot import __version__

        self.say("Preview: not yet run on a real robot. This checklist records what a real SO-100 does; its "
                 "report counts only when every step ran and passed.")
        self.say(f"engine {__version__}, lerobot {_version('lerobot')}, robot type {self.slug}")
        for key, value in self.settings.items():
            self.say(f"  {key}: {value}")
        if not self.leader:
            ready = self.yes("Is the arm clear of people and things, and its power switch within your reach?")
        else:
            ready = self.yes("Is the leader on the table, free to move by hand?")
        self.note(0, "ready", "PASS" if ready else "FAIL", "the person said yes" if ready else "the person said no")
        return ready

    def step1(self) -> bool:
        if not self.go("Step 1: read the motors, then connect. Reading moves nothing; connecting turns torque on "
                       "where the arm is (the follower) and moves nothing."):
            self.note(1, "connect", "SKIP", "skipped")
            return False
        if self.probe is not None and not self._answers_as_this_arm():
            return False
        self.adapter = self.make_adapter() if self.make_adapter is not None else None
        if self.adapter is None or not self.adapter.connect():
            self.note(1, "connect", "FAIL", "connect() returned False; see the log lines above")
            return False
        frame = self.adapter.get_telemetry()
        self.note(1, "connect", "PASS", f"connected; telemetry extra {frame.extra}")
        return True

    def _answers_as_this_arm(self) -> bool:
        """The read-only probe, asked as the arm being checked. True to connect: it answered as that arm, or the
        person said they are sure it is one."""
        assert self.probe is not None
        role = "leader" if self.leader else "follower"
        try:
            result = self.probe(self.settings["port"], self.slug)
        except Exception as exc:  # noqa: BLE001 - shown to the person, who decides
            why = f"the read-only probe failed: {exc}"
        else:
            self.motors = result.to_dict()
            self.say(f"  the motors answer: {self.motors}")
            if result.ok is True and result.type == self.slug:
                return True
            if result.ok is False:
                why = f"the motors do not answer as an SO arm: {self.motors.get('reason')}"
            elif result.type:
                why = f"the motors answer as {result.type}, not {self.slug}"
            else:
                why = f"the motors cannot tell which role this arm has (role {result.role!r})"
        self.say(f"  {why}. Checking a leader as a follower would drive it with torque on.")
        if self.yes(f"Are you sure this is an SO-100 {role}, and want to connect anyway?"):
            self.say(f"  connecting as {self.slug}, as you said")
            return True
        self.note(1, "connect", "FAIL", f"not connected: {why}")
        return False

    def step2_stops(self, limits_deg: Sequence[tuple[float, float]], names: Sequence[str],
                    rest_pose_deg: dict[str, float]) -> None:
        """The end stops LeRobot recorded at calibration, against the driver's limits and rest pose. Reads a file."""
        try:
            path = self.adapter._cache_calibration_path()
            calibration = json.loads(Path(path).read_text(encoding="utf-8"))
            stops = {}
            for name in names:
                entry = calibration[name]
                half = (float(entry["range_max"]) - float(entry["range_min"])) / 2 * 360 / STEPS_A_TURN
                if not 0 < half <= 180:
                    raise ValueError(f"{name}: range {entry['range_min']}..{entry['range_max']}")
                stops[name] = [-half, half]
        except Exception as exc:  # noqa: BLE001 - told to the person
            self.note(2, "end stops", "FAIL", f"could not read the end stops from the arm's calibration: {exc}")
            return
        self.stops_deg = stops
        shown = ", ".join(f"{n} +/-{stops[n][1]:.1f}" for n in names)
        problems = []
        for i, name in enumerate(names):
            lo, hi = limits_deg[i]
            stop_lo, stop_hi = stops[name]
            if lo < stop_lo - STOP_SLACK_DEG or hi > stop_hi + STOP_SLACK_DEG:
                problems.append(f"{name}'s limit {lo:.1f}..{hi:.1f} goes past its stops")
            rest = rest_pose_deg.get(name)
            if rest is not None and not stop_lo + REST_INSIDE_DEG <= rest <= stop_hi - REST_INSIDE_DEG:
                problems.append(f"{name}'s rest pose {rest:.1f} is not {REST_INSIDE_DEG:.0f} degrees inside its stops")
        self.note(2, "end stops", "FAIL" if problems else "PASS",
                  f"recorded stops (degrees) {shown}" + (f"; {'; '.join(problems)}" if problems else ""))

    def step2(self, limits_deg: Sequence[tuple[float, float]], names: Sequence[str]) -> None:
        readings = np.array([np.degrees(self.adapter.get_joint_positions()) for _ in range(READS)])
        spread = readings.max(axis=0) - readings.min(axis=0)
        last = readings[-1]
        outside = []
        for i, name in enumerate(names):
            lo, hi = limits_deg[i]
            past = max(lo - last[i], last[i] - hi, 0.0)
            if past > 0:
                outside.append((name, past))
        shown = ", ".join(f"{n} {v:.1f}" for n, v in zip(names, last, strict=True))
        if any(s > STEADY_DEG for s in spread):
            self.note(2, "steady", "FAIL", f"a joint's readings spread {spread.max():.1f} degrees over {READS} reads")
        else:
            self.note(2, "steady", "PASS", f"{READS} reads within {spread.max():.2f} degrees")
        if outside:
            worst = max(past for _, past in outside)
            self.note(2, "inside the limits", "FAIL", f"{shown}; past a limit: "
                      + ", ".join(f"{n} by {p:.1f} degrees" for n, p in outside))
            if worst > OUTSIDE_DEG:
                self.safe_to_move = False
                self.say("  More than 10 degrees past a limit: the arm's zero is not the one the driver expects. "
                         "Nothing will be moved. Calibrate the arm again, then run this again.")
        else:
            self.note(2, "inside the limits", "PASS", shown)
        if self.tip is not None:
            point = self.tip(self.adapter.get_joint_positions())
            looks_right = self.yes(f"The driver puts the gripper's tip {point[0] * 100:.0f} cm in front of the base, "
                                   f"{point[1] * 100:.0f} cm to its left and {point[2] * 100:.0f} cm above the "
                                   "table. Is that about right?")
            self.note(2, "tip where the driver says", "PASS" if looks_right else "FAIL",
                      f"tip at {np.round(point, 3).tolist()} m; the person said {'yes' if looks_right else 'no'}")

    def _direction(self, joints: np.ndarray, i: int, sign: float) -> str:
        if self.tip is None:
            return ""
        nudged = joints.copy()
        nudged[i] += sign * math.radians(NUDGE_DEG)
        move = self.tip(nudged) - self.tip(joints)
        axis = int(np.argmax(np.abs(move)))
        return DIRECTIONS[axis * 2 + (0 if move[axis] > 0 else 1)]

    def step3(self, limits_deg: Sequence[tuple[float, float]], names: Sequence[str]) -> None:
        from monorobot.hal.pacing import MIN_SPEED

        for i, name in enumerate(names):
            start = np.array(self.adapter.get_joint_positions(), dtype=float)
            sign = 1.0 if math.degrees(start[i]) + NUDGE_DEG <= limits_deg[i][1] else -1.0
            way = self._direction(start, i, sign)
            told = f" (the tip should go {way})" if way else ""
            if self.leader:
                if not self.go(f"Step 3, {name}: move {name} by hand by a few degrees{told}, hold it there"):
                    self.note(3, f"{name} turns as the driver says", "SKIP", "skipped")
                    continue
                moved = math.degrees(self.adapter.get_joint_positions()[i] - start[i])
                agrees = moved * sign > 0
                self.note(3, f"{name} turns as the driver says", "PASS" if agrees else "FAIL",
                          f"read {moved:+.1f} degrees for a move{told or ' by hand'}")
                continue
            if not self.go(f"Step 3, {name}: turn {name} {sign * NUDGE_DEG:+.0f} degrees at the lowest speed{told}, "
                           "then back"):
                self.note(3, f"{name} turns as the driver says", "SKIP", "skipped")
                continue
            target = start.copy()
            target[i] += sign * math.radians(NUDGE_DEG)
            self.adapter.move_joints(target.tolist(), speed=MIN_SPEED)
            time.sleep(0.5)
            moved = math.degrees(self.adapter.get_joint_positions()[i] - start[i])
            self.adapter.move_joints(start.tolist(), speed=MIN_SPEED)
            right_size = abs(moved - sign * NUDGE_DEG) <= NUDGE_TOLERANCE_DEG
            saw_way = self.yes(f"Did the tip go {way}?") if way else True
            ok = right_size and saw_way
            self.note(3, f"{name} turns as the driver says", "PASS" if ok else "FAIL",
                      f"asked {sign * NUDGE_DEG:+.1f}, read {moved:+.1f} degrees"
                      + (f"; the person said the tip {'did' if saw_way else 'did not'} go {way}" if way else ""))

    def step4(self, limits_deg: Sequence[tuple[float, float]]) -> None:
        from monorobot.hal.pacing import MIN_SPEED

        if not self.go(f"Step 4: start a slow {SLOW_MOVE_DEG:.0f}-degree turn of shoulder_pan and stop it after "
                       f"{STOP_AFTER_S:.0f} s"):
            self.note(4, "a stop ends a move", "SKIP", "skipped")
            return
        start = np.array(self.adapter.get_joint_positions(), dtype=float)
        sign = 1.0 if math.degrees(start[0]) + SLOW_MOVE_DEG <= limits_deg[0][1] else -1.0
        target = start.copy()
        target[0] += sign * math.radians(SLOW_MOVE_DEG)
        out: dict[str, Any] = {}
        mover = threading.Thread(target=lambda: out.setdefault("result", self.adapter.move_joints(
            target.tolist(), speed=MIN_SPEED)), daemon=True)
        mover.start()
        time.sleep(STOP_AFTER_S)
        stopped_at = time.monotonic()
        self.adapter.emergency_stop()
        mover.join(5.0)
        still_after = self._time_to_still(stopped_at)
        held = self.yes("Did the arm stop and hold where it was (not drop, not go on)?")
        ok = out.get("result") is False and still_after is not None and held
        self.note(4, "a stop ends a move", "PASS" if ok else "FAIL",
                  f"the move returned {out.get('result')!r}; still {still_after:.2f} s after the stop"
                  if still_after is not None else f"the move returned {out.get('result')!r}; not still within "
                  f"{STILL_WITHIN_S:.0f} s")
        self.note(4, "stop effect is holds", "PASS" if held else "FAIL",
                  "the person saw it hold" if held else "the person did not see it hold")
        if self.go("Step 4, back: turn shoulder_pan slowly back to where it started"):
            self.adapter.move_joints(start.tolist(), speed=MIN_SPEED)

    def _time_to_still(self, since: float) -> float | None:
        last = np.array(self.adapter.get_joint_positions())
        still_from = time.monotonic()
        while time.monotonic() - since < STILL_WITHIN_S:
            time.sleep(0.05)
            now = np.array(self.adapter.get_joint_positions())
            if np.max(np.abs(np.degrees(now - last))) > STILL_DEG:
                still_from = time.monotonic()
            last = now
            if time.monotonic() - still_from >= STILL_FOR_S:
                return still_from - since
        return None

    def step5(self) -> None:
        if not self.go("Step 5: open the gripper fully. Keep fingers out of it"):
            self.note(5, "gripper", "SKIP", "skipped")
            return
        self.adapter.gripper_open()
        time.sleep(1.0)
        opened = self.adapter.gripper_get_width()
        if not self.go("Step 5: close the gripper. Keep fingers out of it"):
            self.note(5, "gripper", "SKIP", f"opened to {opened:.2f}; closing skipped")
            return
        self.adapter.gripper_close()
        time.sleep(1.0)
        closed = self.adapter.gripper_get_width()
        ok = opened > 0.8 and closed < 0.2
        self.note(5, "gripper", "PASS" if ok else "FAIL", f"open read {opened:.2f}, closed read {closed:.2f} "
                  "(0 closed, 1 open)")

    def step6(self) -> None:
        self.adapter.disconnect()
        if self.leader:
            self.note(6, "disconnect", "PASS", "disconnected; the leader is limp")
            return
        holds = self.yes("The driver has let go of the port. Does the arm still hold where it was, with torque on?")
        self.note(6, "disconnect holds", "PASS" if holds else "FAIL",
                  f"exit_effect {getattr(self.adapter, 'exit_effect', None)!r}; the person said "
                  f"{'it holds' if holds else 'it does not hold'}")
        self.say("Support the arm before you switch its power off: it holds only while powered.")

    def run(self, limits_deg: Sequence[tuple[float, float]], names: Sequence[str]) -> list[Step]:
        if not self.step0():
            return self.steps
        if not self.step1():
            return self.steps
        from monorobot.hal.adapters.hf_so101.so100 import REST_POSE_DEG

        try:
            self.step2_stops(limits_deg, names, REST_POSE_DEG)
            self.step2(limits_deg, names)
            if self.safe_to_move:
                self.step3(limits_deg, names)
                if not self.leader:
                    self.step4(limits_deg)
                    self.step5()
        except BaseException:
            # Ctrl-C or a failure: stop where it is, then let go of the port; with on_exit="hold" nothing moves.
            self.adapter.emergency_stop()
            self.adapter.disconnect()
            raise
        self.step6()
        return self.steps

    def report(self) -> dict[str, Any]:
        from monorobot import __version__

        firmware = None
        if self.motors is not None:
            firmware = self.motors.get("firmware")
        verdict, not_done = self.verdict()
        return {
            "robot": self.slug,
            "engine": __version__,
            "lerobot": _version("lerobot"),
            "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "firmware": firmware,
            "motors": self.motors,
            "stops_deg": self.stops_deg,
            "steps": [step.__dict__ for step in self.steps],
            "result": verdict,
            "not_done": not_done,
            "passed": verdict == "passed",
        }

    def verdict(self) -> tuple[str, list[str]]:
        """"failed" when a check failed; "incomplete" when a step the run needs was skipped or never reached, with
        which; "passed" only when every needed step ran and every check passed."""
        if any(step.result == "FAIL" for step in self.steps):
            return "failed", []
        not_done = [f"{step.number} {step.name}" for step in self.steps if step.result != "PASS"]
        ran = {step.number for step in self.steps if step.result == "PASS"}
        not_done += [f"step {n}" for n in NEEDED[self.leader] if n not in ran and not any(
            s.number == n for s in self.steps)]
        return ("incomplete", not_done) if not_done else ("passed", [])


def _probe_with_firmware(port: str, slug: str) -> Any:
    """The read-only probe asked as ``slug``, plus each motor's firmware version (registers 0 and 1). Writes nothing."""
    from monorobot.detect import serial_open, so101
    from monorobot.detect.feetech import FeetechBus

    result = so101.probe(port, type=slug)
    ser = serial_open.open_quiet(port, so101.BAUDRATE, so101.TIMEOUT_S)
    try:
        bus = FeetechBus(ser)
        versions = {}
        for motor_id in so101.MOTOR_IDS:
            data = bus.read(motor_id, 0, 2)
            versions[motor_id] = None if data is None else f"{data[0]}.{data[1]}"
    finally:
        ser.close()

    class _WithFirmware:
        ok = result.ok
        type = result.type

        def to_dict(self) -> dict[str, Any]:
            return {**result.to_dict(), "firmware": versions}

    return _WithFirmware()


def _tip_of_the_urdf() -> Callable[[Sequence[float]], np.ndarray]:
    from monorobot.hal.adapters.hf_so101.follower import ARM_MOTOR_NAMES
    from monorobot.hal.adapters.hf_so101.so100 import SO100
    from monorobot.hal.kinematics import URDFChainKinematics

    chain = URDFChainKinematics(SO100.urdf, ARM_MOTOR_NAMES, target_frame=SO100.target_frame)
    return lambda joints: chain.fk(list(joints))[:3, 3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", required=True, help="the arm's serial port; it is never guessed")
    parser.add_argument("--robot-id", default=None, help="LeRobot's calibration id (default: the robot type)")
    parser.add_argument("--calibration-path", default=None, help="a LeRobot calibration file to use")
    parser.add_argument("--leader", action="store_true", help="check an SO-100 leader instead of a follower")
    parser.add_argument("--report", default="so100-report.json", help="where to write the report")
    args = parser.parse_args(argv)

    from monorobot.hal.adapters.hf_so101.follower import ARM_MOTOR_NAMES
    from monorobot.hal.adapters.hf_so101.so100 import JOINT_LIMITS_DEG, SO100FollowerAdapter, SO100LeaderAdapter

    slug = SLUGS[args.leader]
    settings: dict[str, Any] = {"port": args.port, "robot_id": args.robot_id or slug, "on_exit": "hold"}
    if args.calibration_path:
        settings["calibration_path"] = str(Path(args.calibration_path).expanduser())
    cls = SO100LeaderAdapter if args.leader else SO100FollowerAdapter
    checklist = Checklist(leader=args.leader, settings=settings, make_adapter=lambda: cls(**settings),
                          probe=_probe_with_firmware, tip=_tip_of_the_urdf())
    try:
        checklist.run(JOINT_LIMITS_DEG, ARM_MOTOR_NAMES)
    except KeyboardInterrupt:
        checklist.note(9, "finished", "FAIL", "stopped with Ctrl-C")
        checklist.say("The arm holds where it is; support it before you switch its power off.")
    report = checklist.report()
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["result"] == "passed":
        verdict = "Every step ran and every check passed."
    elif report["result"] == "failed":
        verdict = "A check failed."
    else:
        verdict = "Incomplete: not done: " + ", ".join(report["not_done"]) + ". This report shows nothing about them."
    checklist.say(f"\nReport written to {args.report}. {verdict}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
