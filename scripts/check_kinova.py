"""The Kinova Gen3 first owner's checklist (7 or 6 joints): what the arm says about itself, then small moves, each
one asked first.

Preview: the driver has only run against a stand-in for the Kortex API 2.8.0 server. Writes a JSON report.

    uv run --extra kinova_gen3 python scripts/check_kinova.py --slug kinova_gen3_7dof --host 192.168.1.10

Start with the arm on, on this computer's network, in single-level servoing, with firmware 2.8, the space around it
clear and its own emergency stop in your hand.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import importlib.metadata
import json
import logging
import math
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SLUGS = ("kinova_gen3_7dof", "kinova_gen3_6dof")
READS = 10
STEADY_DEG = 0.2
TURN_DEG = 5.0
TURN_SPEED = 0.5
TURN_TOLERANCE_DEG = 0.5
ACROSS_DEG = 3.0
NEAR_ZERO_DEG = 10.0
LONG_WAY_DEG = 20.0
STOP_TURN_DEG = 20.0
STOP_SPEED = 0.2
STOP_AFTER_S = 1.0
SAMPLE_S = 0.05
STILL_FOR_S = 0.5
STILL_WITHIN_S = 5.0
STILL_DEG = 0.05
GRIP_STOP_AFTER_S = 0.3
GRIP_STILL = 0.01
# The driver's arrival tolerance, 0.02 rad.
LOWER_TOLERANCE_DEG = 1.2
CTRL_C_WORDS = ("stopped with Ctrl+C: the arm holds where it stopped while it has power. Support the wrist, then "
                "switch it off with its power button")


class _Stopped(Exception):
    pass


class _Errors(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def _connect_saying_why(adapter: Any) -> str | None:
    errors = _Errors()
    driver_log = logging.getLogger("monorobot.hal.adapters.kinova_gen3")
    driver_log.addHandler(errors)
    try:
        if adapter.connect():
            return None
    finally:
        driver_log.removeHandler(errors)
    return adapter.lower_words or (errors.lines[-1] if errors.lines else "nothing was logged")


def _engine_version() -> str:
    try:
        return importlib.metadata.version("monorobot")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _driver(slug: str) -> Callable[..., Any]:
    from monorobot.hal.adapters.kinova_gen3 import KinovaGen3Adapter, KinovaGen3SixAdapter

    return KinovaGen3Adapter if slug == "kinova_gen3_7dof" else KinovaGen3SixAdapter


def _link(**settings: Any) -> Any:
    from monorobot.hal.adapters.kinova_gen3 import link

    port = settings.pop("port", None)
    return link.KortexLink(**settings, **({} if port is None else {"port": port}))


def _short_way_deg(a: float, b: float) -> float:
    """The short way round from ``a`` to ``b``, in degrees."""
    return math.degrees(math.remainder(math.radians(b - a), 2 * math.pi))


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
    make_link: Callable[..., Any] | None = None
    link_port: int | None = None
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

    def _model(self) -> Any:
        return (self.make_adapter or _driver(self.slug)).MODEL

    def _stoppable(self, adapter: Any, call: Callable[[], Any], name: str) -> Any:
        """Ctrl+C stops ``adapter`` from another thread: a KeyboardInterrupt inside the driver's call, which may hold
        the lock its Stop needs, would leave the arm with no Stop sent."""
        from monorobot.hal.park import ctrl_c_stops

        with ctrl_c_stops(adapter) as stopped:
            result = call()
        if stopped() and result is not True:
            self.record(8, name, "SKIP", CTRL_C_WORDS)
            raise _Stopped
        return result

    @contextlib.contextmanager
    def _moving(self, number: int, name: str) -> Iterator[None]:
        """The arm carries a move out to its end unless sent a Stop. This driver's Stop does not refuse the next
        move, so each block holds one move only."""
        from monorobot.hal.park import ctrl_c_stops

        with ctrl_c_stops(self.adapter) as stopped:
            yield
        if stopped():
            self.record(number, name, "SKIP", CTRL_C_WORDS)
            raise _Stopped


    def step0(self) -> bool:
        self.say(f"monorobot {_engine_version()}, robot type {self.slug}, host {self.settings.get('host')}")
        self.say("The driver is a preview: not yet run on a real robot.")
        if not self.yes("Is the arm on and in single-level servoing, the space around it clear, and its own "
                        "emergency stop in your hand?"):
            self.record(0, "ready", "FAIL", "not ready; nothing was done")
            return False
        self.record(0, "ready", "PASS", "the arm is on and its emergency stop is in reach")
        return True

    def _open_link(self) -> Any:
        settings = {"host": self.settings["host"], "username": self.settings.get("username", "admin"),
                    "password": self.settings.get("password", "admin")}
        if self.link_port is not None:
            settings["port"] = self.link_port
        session = (self.make_link or _link)(**settings)
        session.open()
        return session

    def step1_and_2(self) -> bool:
        try:
            session = self._open_link()
        except Exception as exc:  # noqa: BLE001 - said in the report
            self.record(1, "read", "FAIL", f"no session with the arm: {exc}")
            return False
        try:
            pb, base, options = session.pb, session.base, session.options()
            config = base.GetProductConfiguration(options=options)
            self.info = {
                "model": pb.Product.ModelId.Name(config.model),
                "joints": str(config.degree_of_freedom),
                "firmware": base.GetFirmwareBundleVersions(options=options).main_bundle_version,
                "servoing mode": pb.Base.ServoingMode.Name(base.GetServoingMode(options=options).servoing_mode),
                "arm state": pb.Common.ArmState.Name(base.GetArmState(options=options).active_state),
                "brake type": pb.Product.BrakeType.Name(config.brake_type),
                "end effector": pb.Product.EndEffectorType.Name(config.end_effector_type),
            }
            model = self._model()
            right = self.info["model"] == "MODEL_ID_L53" and config.degree_of_freedom == model.dof
            self.record(1, "read", "PASS" if right else "FAIL",
                        ", ".join(f"{k} {v}" for k, v in self.info.items())
                        + ("" if right else f": not a Gen3 with {model.dof} joints"))
            self.say(f"The arm reports {self.info['brake type']}. Write it on the robot's page: whether the arm "
                     f"sags when its power is cut follows from it.")
            if self.info["arm state"] != "ARMSTATE_IN_FAULT":
                self.record(2, "faults", "SKIP", f"no fault ({self.info['arm state']})")
                return right
            if not self.yes("The arm reports a fault. Have you found its cause, and shall the fault be cleared now "
                            "(the maker's ClearFaults)?"):
                self.record(2, "faults", "SKIP", "not asked for; the moves are skipped too")
                return False
            base.ClearFaults(options=options)
            time.sleep(1.0)
            state = pb.Common.ArmState.Name(base.GetArmState(options=options).active_state)
            self.record(2, "faults", "PASS" if state == "ARMSTATE_SERVOING_READY" else "FAIL", f"arm state {state}")
            return right and state == "ARMSTATE_SERVOING_READY"
        except Exception as exc:  # noqa: BLE001 - said in the report
            self.record(1, "read", "FAIL", f"reading the arm failed: {exc}")
            return False
        finally:
            session.close()

    def step3(self) -> bool:
        build = self.make_adapter or _driver(self.slug)
        self.adapter = build(**self.settings)
        if not self.adapter.connect():
            self.record(3, "connect", "FAIL", "the driver did not connect; its log says why")
            return False
        caps = type(self.adapter).CAPABILITIES
        lo, hi = caps["joint_limits_lo"], caps["joint_limits_hi"]
        readings = []
        for _ in range(READS):
            readings.append(self.adapter.get_joint_positions())
            time.sleep(SAMPLE_S)
        joints = len(readings[0])
        spread = max(math.degrees(max(r[i] for r in readings) - min(r[i] for r in readings)) for i in range(joints))
        outside = sorted({i + 1 for r in readings for i in range(joints) if not lo[i] <= r[i] <= hi[i]})
        degrees = [round(math.degrees(v), 2) for v in readings[-1]]
        if outside:
            self.record(3, "joints", "FAIL", f"joints {outside} read outside the driver's limits: {degrees} degrees. "
                                             f"Move the arm inside them with the maker's web app first.")
            return False
        if spread > STEADY_DEG:
            self.record(3, "joints", "FAIL", f"the readings moved by {spread:.2f} degrees while the arm was still")
            return False
        self.record(3, "joints", "PASS", f"{READS} readings inside the limits, steady within {spread:.3f} degrees: "
                                         f"{degrees}")
        return True

    def step4(self) -> None:
        last = len(self.adapter.get_joint_positions()) - 1
        if not self.yes(f"Turn the last joint (joint {last + 1}) by {TURN_DEG:g} degrees and back, slowly?"):
            self.record(4, "turn the last joint", "SKIP", "not asked for")
            return
        start = self.adapter.get_joint_positions()
        goal = list(start)
        hi = type(self.adapter).CAPABILITIES["joint_limits_hi"][last]
        goal[last] += math.radians(TURN_DEG) * (1 if start[last] + math.radians(TURN_DEG) <= hi else -1)
        with self._moving(4, "turn the last joint"):
            moved = self.adapter.move_joints(goal, TURN_SPEED)
        there = self.adapter.get_joint_positions()
        with self._moving(4, "turn the last joint"):
            back = self.adapter.move_joints(start, TURN_SPEED)
        turned = _short_way_deg(math.degrees(start[last]), math.degrees(there[last]))
        wanted = _short_way_deg(math.degrees(start[last]), math.degrees(goal[last]))
        good = moved and back and abs(turned - wanted) <= TURN_TOLERANCE_DEG
        self.record(4, "turn the last joint", "PASS" if good else "FAIL",
                    f"asked {wanted:+.2f} degrees, read {turned:+.2f}; moves returned {moved} and {back}. Did it "
                    f"turn the way the maker's drawing shows?")

    def _watched_move(self, goal: list[float], joint: int, short_from: float) -> tuple[bool, float]:
        out: dict[str, bool] = {}
        thread = threading.Thread(target=lambda: out.setdefault("r", self.adapter.move_joints(goal, TURN_SPEED)))
        thread.start()
        farthest = 0.0
        low, high = sorted((short_from, math.degrees(goal[joint])))
        while thread.is_alive():
            reading = math.degrees(self.adapter.get_joint_positions()[joint])
            past = max(0.0, _short_way_deg(high, reading), _short_way_deg(reading, low))
            farthest = max(farthest, past)
            time.sleep(SAMPLE_S)
        thread.join()
        return out.get("r", False), farthest

    def step5(self) -> None:
        model = self._model()
        for index in model.continuous:
            name = f"joint {index + 1}"
            start = self.adapter.get_joint_positions()
            reading = math.degrees(start[index])
            if abs(reading) > NEAR_ZERO_DEG:
                self.record(5, f"across 0, {name}", "SKIP",
                            f"it reads {reading:+.1f} degrees, more than {NEAR_ZERO_DEG:g} from 0, and nothing was "
                            f"moved. To check it, turn it near 0 with the maker's web app and run the checklist again")
                continue
            if not self.yes(f"{name} turns without end and reads {reading:+.1f} degrees. Turn it slowly to "
                            f"+{ACROSS_DEG:g} degrees ({abs(ACROSS_DEG - reading):.1f} degrees from here), then across "
                            f"0 to -{ACROSS_DEG:g} ({2 * ACROSS_DEG:g} degrees), then back to {reading:+.1f} "
                            f"({abs(reading + ACROSS_DEG):.1f} degrees), and watch which way round it goes? Each move "
                            f"is sent the short way but timed as if it went the long way round, so it is slow; the "
                            f"driver stops the arm if the joint starts the long way round."):
                self.record(5, f"across 0, {name}", "SKIP", "not asked for")
                continue
            plus, minus = list(start), list(start)
            plus[index], minus[index] = math.radians(ACROSS_DEG), -math.radians(ACROSS_DEG)
            with self._moving(5, f"across 0, {name}"):
                first = self.adapter.move_joints(plus, TURN_SPEED)
            with self._moving(5, f"across 0, {name}"):
                across, farthest = self._watched_move(minus, index, ACROSS_DEG)
                stopped_long = bool(getattr(self.adapter, "stopped_the_long_way", False))
            with self._moving(5, f"across 0, {name}"):
                back = self.adapter.move_joints(start, TURN_SPEED)
            long_way = farthest > LONG_WAY_DEG or stopped_long
            good = first and across and back and not long_way
            self.record(5, f"across 0, {name}", "PASS" if good else "FAIL",
                        f"went {'the long way round' if long_way else 'the short way'} (farthest {farthest:.1f} "
                        f"degrees off it{'; the driver stopped it' if stopped_long else ''}); moves returned "
                        f"{first}, {across} and {back}")

    def step6(self) -> None:
        last = len(self.adapter.get_joint_positions()) - 1
        if not self.yes(f"Start a slow {STOP_TURN_DEG:g} degree turn of joint {last + 1}, stop it after a second, and "
                        f"check that it stopped?"):
            self.record(6, "stop", "SKIP", "not asked for")
            return
        start = self.adapter.get_joint_positions()
        goal = list(start)
        hi = type(self.adapter).CAPABILITIES["joint_limits_hi"][last]
        step = math.radians(STOP_TURN_DEG)
        goal[last] += step if start[last] + step <= hi else -step
        out: dict[str, bool] = {}
        with self._moving(6, "stop"):
            thread = threading.Thread(target=lambda: out.setdefault("r", self.adapter.move_joints(goal, STOP_SPEED)))
            thread.start()
            time.sleep(STOP_AFTER_S)
            before = self.adapter.get_joint_positions()[last]
            self.adapter.emergency_stop()
            thread.join(STILL_WITHIN_S)
            stopped_at = time.monotonic()
            last_reading, still_since = self.adapter.get_joint_positions()[last], time.monotonic()
            still = False
            while time.monotonic() - stopped_at < STILL_WITHIN_S:
                time.sleep(SAMPLE_S)
                reading = self.adapter.get_joint_positions()[last]
                if abs(math.degrees(reading - last_reading)) > STILL_DEG:
                    still_since = time.monotonic()
                elif time.monotonic() - still_since >= STILL_FOR_S:
                    still = True
                    break
                last_reading = reading
        turned = abs(_short_way_deg(math.degrees(start[last]), math.degrees(before)))
        good = out.get("r") is False and turned > 0.0 and still
        self.record(6, "stop", "PASS" if good else "FAIL",
                    f"the move returned {out.get('r')!r}, turned {turned:.2f} degrees before the stop, "
                    f"{'still' if still else 'still moving'} after it; the arm holds where it stopped. Does it?")
        away = abs(_short_way_deg(math.degrees(start[last]), math.degrees(self.adapter.get_joint_positions()[last])))
        if self.yes(f"Turn joint {last + 1} back to where it started ({away:.1f} degrees), slowly?"):
            with self._moving(6, "turn back after the stop"):
                self.adapter.move_joints(start, TURN_SPEED)

    def step7(self) -> None:
        if not self.adapter.has_gripper():
            self.record(7, "gripper", "SKIP", "the arm reports no gripper fitted")
            return
        if not self.yes("Open the gripper, close it on nothing, and open it again?"):
            self.record(7, "gripper", "SKIP", "not asked for")
            return
        with self._moving(7, "gripper"):
            opened = self.adapter.gripper_open()
        wide = self.adapter.gripper_get_width()
        with self._moving(7, "gripper"):
            closed = self.adapter.gripper_close()
        shut = self.adapter.gripper_get_width()
        with self._moving(7, "gripper"):
            again = self.adapter.gripper_open()
        good = opened and closed and again and wide > 0.9 and shut < 0.1
        self.record(7, "gripper", "PASS" if good else "FAIL",
                    f"open {opened} at {wide:.2f}, closed {closed} at {shut:.2f}, open again {again}")
        self.gripper_stop()

    def gripper_stop(self) -> None:
        """Whether the arm's Stop ends a gripper command is not confirmed; the driver also sends it a speed of 0."""
        if not self.yes("Start closing the gripper, stop it after a moment, and check that the fingers stopped?"):
            self.record(7, "gripper stop", "SKIP", "not asked for")
            return
        out: dict[str, bool] = {}
        with self._moving(7, "gripper stop"):
            thread = threading.Thread(target=lambda: out.setdefault("r", self.adapter.gripper_close()))
            thread.start()
            time.sleep(GRIP_STOP_AFTER_S)
            self.adapter.emergency_stop()
            thread.join(STILL_WITHIN_S)
            stopped_at = time.monotonic()
            last_width, still_since = self.adapter.gripper_get_width(), time.monotonic()
            still = False
            while time.monotonic() - stopped_at < STILL_WITHIN_S:
                time.sleep(SAMPLE_S)
                width = self.adapter.gripper_get_width()
                if abs(width - last_width) > GRIP_STILL:
                    still_since = time.monotonic()
                elif time.monotonic() - still_since >= STILL_FOR_S:
                    still = True
                    break
                last_width = width
        partway = 2 * GRIP_STILL < last_width < 1.0 - 2 * GRIP_STILL
        good = out.get("r") is False and partway and still
        self.record(7, "gripper stop", "PASS" if good else "FAIL",
                    f"the close returned {out.get('r')!r}; after the stop the gripper is open {last_width:.2f} "
                    f"(0 closed, 1 open), {'still' if still else 'still moving'}. Did the fingers stop?")

    def _watch(self, adapter: Any, done: threading.Event, out: list[list[float]]) -> None:
        while not done.is_set():
            try:
                out.append(adapter.get_joint_positions())
            except RuntimeError:
                return
            time.sleep(SAMPLE_S)

    def _ways(self, readings: list[list[float]]) -> str:
        model = self._model()
        words = []
        for j in model.continuous:
            turned = sum(_short_way_deg(math.degrees(a[j]), math.degrees(b[j])) for a, b in zip(readings, readings[1:],
                                                                                      strict=False))
            if abs(turned) < 0.5:
                continue
            short = _short_way_deg(math.degrees(readings[0][j]), math.degrees(readings[-1][j]))
            way = "the short way" if abs(turned - short) < LONG_WAY_DEG else "the long way round"
            words.append(f"joint {j + 1} turned {turned:+.1f} degrees, {way}")
        return "; ".join(words) or "no joint that turns without end moved"

    def step8(self) -> None:
        model = self._model()
        if not self.yes("Lower: move the arm slowly to the maker's Retract pose, as the app's Lower does, in one "
                        "move, checked first against the surface it is mounted on. Its controller then holds it "
                        "there with its motors. Is the space around it clear, and its emergency stop in your hand?"):
            self.record(8, "lower", "SKIP", "not asked for")
            return
        self.adapter.disconnect()
        build = self.make_adapter or _driver(self.slug)
        self.adapter = build(**self.settings)
        why = _connect_saying_why(self.adapter)
        if why is not None:
            self.record(8, "lower", "FAIL", f"the driver did not connect: {why}")
            return
        readings: list[list[float]] = [self.adapter.get_joint_positions()]
        done = threading.Event()
        watcher = threading.Thread(target=self._watch, args=(self.adapter, done, readings), daemon=True)
        watcher.start()
        try:
            lowered = self._stoppable(self.adapter, self.adapter.lower_to_rest, "lower")
        finally:
            done.set()
        watcher.join(2.0)
        probe = build(**self.settings)
        where = None
        if probe.connect():
            where = probe.get_joint_positions()
            probe.disconnect()
        if where is not None:
            readings.append(where)
        off = None if where is None else max(abs(_short_way_deg(math.degrees(b), math.degrees(a)))
                                             for a, b in zip(where, model.retract, strict=True))
        ways = self._ways(readings)
        self.info["lower: which way round"] = ways
        seen = self.yes("Did the arm move slowly to Retract and stay there, held?")
        good = lowered and seen and off is not None and off <= LOWER_TOLERANCE_DEG
        self.record(8, "lower", "PASS" if good else "FAIL",
                    f"the Lower returned {lowered} ({self.adapter.lower_words or 'no words'}); {ways}; read "
                    f"{'nothing' if off is None else f'{off:.2f} degrees'} from Retract after it")
        if not lowered:
            return
        if not self.yes("Open the arm's web app and take control there, then try the Lower again? The arm is at "
                        "Retract, so it should not move; the window tells another program in control by the arm's "
                        "answer to the first move."):
            self.record(8, "lower with the web app", "SKIP", "not asked for")
            return
        again = build(**self.settings)
        answered = "the driver did not connect"
        if again.connect():
            self._stoppable(again, again.lower_to_rest, "lower with the web app")
            answered = again.lower_words or "the arm took the move"
        saw = self.ask("What did the arm or its web app show? (empty for nothing): ").strip()
        self.info["lower with the web app in control"] = f"{answered}; the owner saw: {saw or 'nothing'}"
        self.record(8, "lower with the web app", "PASS", f"the driver said: {answered}; you saw: {saw or 'nothing'}")

    def run(self) -> bool:
        try:
            if self.step0() and self.step1_and_2() and self.step3():
                self.step4()
                self.step5()
                self.step6()
                self.step7()
                self.step8()
        except _Stopped:
            self.say(f"The run ended there: {CTRL_C_WORDS}.")
        finally:
            if self.adapter is not None:
                self.adapter.disconnect()
        self.say("Done. The arm stays where it is." + (" Some steps FAILED." if self.failed() else ""))
        return not self.failed()

    def report(self) -> dict[str, Any]:
        return {
            "checklist": "check_kinova", "robot_type": self.slug, "engine": _engine_version(),
            "when": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "arm": self.info, "steps": [step.__dict__ for step in self.steps],
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--slug", choices=SLUGS, default="kinova_gen3_7dof")
    parser.add_argument("--host", required=True, help="the arm's address")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--password", default="admin")
    parser.add_argument("--report", type=Path, default=Path("kinova_checklist.json"))
    args = parser.parse_args(argv)
    checklist = Checklist(args.slug, {"host": args.host, "username": args.username, "password": args.password})
    ok = checklist.run()
    args.report.write_text(json.dumps(checklist.report(), indent=2) + "\n", encoding="utf-8")
    print(f"Report written to {args.report}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
