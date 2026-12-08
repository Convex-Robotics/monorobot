"""The first owner's checklist for the Dynamixel arms (the Interbotix X-series: WidowX 250 S, ViperX 300 S and each of
the two as a leader, PincherX 100 and 150, ReactorX 150 and 200, WidowX 200 and 250, ViperX 250 and 300; ROBOTIS
OMX-F, OMX-L and OpenMANIPULATOR-X; the Koch v1.1 follower and leader): what each servo says about itself, the setup
write, then small checked moves, the Stop, the gripper and the end of an app, each one asked first.

Preview: the drivers have only run against a stand-in for Dynamixel X-series servos on protocol 2.0. Writes a JSON
report.

    uv run --extra interbotix_xsarm python scripts/check_dynamixel_arm.py --slug interbotix_wx250s \\
        --port /dev/ttyUSB0

Start with the arm on its sleep pose, power on and torque off, the space clear and its power switch in reach. A servo
with torque off holds nothing, and one that overloads or overheats turns its own torque off: the arm drops. A Koch
v1.1 arm needs its LeRobot calibration first (``lerobot-calibrate``).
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

NUDGE_DEG = 5.0
NUDGE_SPEED = 0.2
NUDGE_TOLERANCE_DEG = 1.5
SLOW_MOVE_DEG = 20.0
SLOW_SPEED = 0.1
STOP_AFTER_S = 1.0
AFTER_STOP_S = 1.0
HOLD_DRIFT_DEG = 2.0
SETTLE_S = 3.0
LOWER_ASK = ("The arm will move slowly to its sleep pose, then turn its motors off. If its way is blocked it may rise "
             "first. Keep the area clear.")
LOWER_ASK_DIRECT = "The arm will move slowly to its sleep pose, then turn its motors off. Keep the area clear."
CTRL_C_WORDS = ("stopped with Ctrl+C: the arm holds where it stopped, with torque on, while it has power. Support it, "
                "then switch its power off")


class _Stopped(Exception):
    pass


def _engine_version() -> str:
    try:
        return importlib.metadata.version("monorobot")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _adapter_class(slug: str) -> type:
    from monorobot.hal import registry

    return registry.get_adapter_class(slug)


@dataclass
class Step:
    number: int
    name: str
    result: str
    saw: str


@dataclass
class Checklist:
    slug: str
    port: str
    ask: Callable[[str], str] = input
    say: Callable[[str], None] = print
    sdk: Any = None
    steps: list[Step] = field(default_factory=list)
    adapter: Any = None
    servos: list[dict[str, Any]] = field(default_factory=list)
    stop_sent: bool = False
    settings: dict[str, Any] = field(default_factory=dict)
    interrupted: bool = False

    def record(self, number: int, name: str, result: str, saw: str) -> None:
        self.steps.append(Step(number, name, result, saw))
        self.say(f"{result} {name}: {saw}")

    def yes(self, question: str) -> bool:
        return self.ask(f"{question} [yes/no] ").strip().lower() in ("y", "yes")

    def failed(self) -> bool:
        return any(step.result == "FAIL" for step in self.steps)

    def _stoppable(self, adapter: Any, call: Callable[[], Any], number: int, name: str,
                   done: Callable[[Any], bool]) -> Any:
        """Ctrl+C stops ``adapter`` from another thread: a KeyboardInterrupt inside a bus packet would write no hold,
        and a stop on this thread would have its own packets refused."""
        from monorobot.hal.park import ctrl_c_stops

        with ctrl_c_stops(adapter) as stopped:
            result = call()
        if stopped():
            if not done(result):
                self.record(number, name, "SKIP", CTRL_C_WORDS)
                raise _Stopped
            self.interrupted = True
        return result

    @property
    def cls(self) -> type:
        return _adapter_class(self.slug)

    @property
    def leader(self) -> bool:
        from monorobot.hal.base import LeaderArm

        return issubclass(self.cls, LeaderArm)

    def build(self) -> Any:
        return self.cls(port=self.port, **self.settings)

    def _calibration(self) -> None:
        driver = self.build()
        path = getattr(driver, "calibration_path", None)
        if path is None:
            return
        from monorobot.hal.adapters.robotis_omx import koch

        calibration, why = koch.read_calibration(path(), self.cls.TABLE)
        self.say(f"  its LeRobot calibration: {path()}{'' if calibration is not None else f' ({why})'}")
        if calibration is None or self.leader:
            return
        try:
            _, cuts = koch.joint_ranges(calibration)
        except ValueError as exc:
            self.say(f"  its limits can't be cut from it: {exc}")
            return
        names = self.cls.TABLE.joints
        self.say("  the limits it writes, Min and Max Position Limit in ticks: "
                 + ", ".join(f"{name} {lo} to {hi}" for name, (lo, hi) in zip(names, cuts, strict=True)))


    def step0(self) -> bool:
        from monorobot.hal.adapters.dynamixel_bus import registers as reg
        from monorobot.hal.adapters.dynamixel_bus.bus import BusError, DynamixelBus
        from monorobot.hal.adapters.interbotix_xsarm.adapter import check_models, differences, read_setup

        self.say(f"monorobot {_engine_version()}, robot type {self.slug}, port {self.port}")
        self.say("The driver is a preview: not yet run on a real robot.")
        table = self.cls.TABLE
        bus = DynamixelBus(self.sdk, self.port, 1_000_000, table.model)
        try:
            bus.open()
            check_models(bus, table, self.port, one_past=not self.leader)
            _, seconds = bus.timed_sync_read(reg.PRESENT_POSITION, table.ids)
            setup = read_setup(bus, table)
            temperature = bus.sync_read(reg.PRESENT_TEMPERATURE, table.ids)
        except (BusError, RuntimeError) as exc:
            self.record(0, "what each servo says", "FAIL", str(exc))
            return False
        finally:
            bus.close()
        for servo in table.servos:
            values = setup[servo.id]
            drive = int(values[reg.DRIVE_MODE.name] or 0)
            line = {
                "id": servo.id, "servo": servo.name, "model": reg.MODEL_NAMES.get(servo.model, servo.model),
                "firmware": values[reg.FIRMWARE_VERSION.name], "mode": values[reg.OPERATING_MODE.name],
                "drive_reverse": int(reg.bit(drive, reg.DRIVE_REVERSE_BIT)),
                "drive_time_profile": int(reg.bit(drive, reg.DRIVE_TIME_PROFILE_BIT)),
                "drive_torque_on_by_goal": int(reg.bit(drive, reg.DRIVE_TORQUE_ON_BY_GOAL_BIT)),
                "secondary_id": values[reg.SECONDARY_ID.name],
                "limits": [values[reg.MIN_POSITION_LIMIT.name], values[reg.MAX_POSITION_LIMIT.name]],
                "startup": values[reg.STARTUP_CONFIGURATION.name], "shutdown": values[reg.SHUTDOWN.name],
                "torque": values[reg.TORQUE_ENABLE.name], "temperature_c": temperature[servo.id],
            }
            self.servos.append(line)
            if servo.id == table.gripper_id:
                self.say(f"  the gripper: {line}")
            else:
                self.say(f"  {line}")
        self.say(f"  one read of the {len(table.ids)} servos took {seconds * 1000:.1f} ms")
        self._calibration()
        found = differences(table, setup)
        for diff in found:
            self.say(f"  differs from the maker's setup: {diff.words}{'' if diff.writable else ' (never written)'}")
        self.record(0, "what each servo says", "PASS", f"{len(table.ids)} servos, {len(found)} values differ")
        return True

    def step1(self) -> bool:
        pose = "its sleep pose" if self.cls.TABLE.sleep is not None else "something that holds it up"
        if not self.leader and not self.yes(f"Does the arm rest on {pose}, with torque off? The driver may write the "
                                            "setup values above now."):
            self.record(1, "the setup write", "SKIP", "the arm was not resting")
            return False
        self.adapter = self.build()
        if not self.adapter.connect():
            self.record(1, "connect", "FAIL", "the driver refused; its log says why")
            return False
        if self.leader:
            joints = [round(math.degrees(v), 1) for v in self.adapter.get_joint_positions()]
            self.record(1, "connect and read", "PASS", f"joints {joints} degrees")
            return True
        self.record(1, "connect and the setup write", "PASS",
                    f"step rate {self.adapter.get_step_rate():.0f} Hz, telemetry at most "
                    f"{self.adapter.get_telemetry_rate():.0f} Hz; setup now {self.adapter.get_servo_setup()}")
        return True


    def step2(self) -> bool:
        if not self.yes("Turn torque on? The arm will hold where it is. Keep a hand near it."):
            self.record(2, "torque on", "SKIP", "not asked for")
            return False
        joints = self.adapter.get_joint_positions()
        ok = self.adapter.move_joints(self._inside(joints), NUDGE_SPEED)
        self.record(2, "torque on", "PASS" if ok else "FAIL", f"holding at {self._deg(joints)} degrees")
        return ok

    def _inside(self, joints: list[float]) -> list[float]:
        limits = self.adapter.get_joint_limits()
        return [min(max(v, lo), hi) for v, (lo, hi) in zip(joints, limits, strict=True)]

    @staticmethod
    def _deg(joints: list[float]) -> list[float]:
        return [round(math.degrees(v), 1) for v in joints]

    def step3(self) -> bool:
        if not self.yes(f"Turn the wrist rotate, then the waist, by {NUDGE_DEG:.0f} degrees and back?"):
            self.record(3, "small moves", "SKIP", "not asked for")
            return True
        names = list(self.cls.TABLE.joints)
        for index in (len(names) - 1, 0):
            start = self.adapter.get_joint_positions()
            target = list(start)
            target[index] += math.radians(NUDGE_DEG)
            ok = self.adapter.move_joints(self._inside(target), NUDGE_SPEED)
            reached = self.adapter.get_joint_positions()[index]
            back = self.adapter.move_joints(self._inside(start), NUDGE_SPEED)
            off = abs(math.degrees(reached - self._inside(target)[index]))
            if not (ok and back and off <= NUDGE_TOLERANCE_DEG):
                self.record(3, f"{names[index]} by {NUDGE_DEG:.0f} degrees", "FAIL", f"off by {off:.1f} degrees")
                return False
            self.record(3, f"{names[index]} by {NUDGE_DEG:.0f} degrees", "PASS", f"off by {off:.1f} degrees")
        return True

    def step4(self) -> bool:
        if not self.yes(f"Start a slow {SLOW_MOVE_DEG:.0f} degree waist move and stop it after {STOP_AFTER_S:.0f} s? "
                        "The arm should hold where it stops."):
            self.record(4, "the stop", "SKIP", "not asked for")
            return True
        start = self.adapter.get_joint_positions()
        target = list(start)
        target[0] += math.radians(SLOW_MOVE_DEG)
        out: dict[str, Any] = {}
        thread = threading.Thread(target=lambda: out.setdefault("moved", self.adapter.move_joints(
            self._inside(target), SLOW_SPEED)), daemon=True)
        thread.start()
        time.sleep(STOP_AFTER_S)
        self.stop_sent = True
        self.adapter.emergency_stop()
        thread.join(5.0)
        stopped_at = self.adapter.get_joint_positions()
        time.sleep(AFTER_STOP_S)
        later = self.adapter.get_joint_positions()
        drift = max(abs(math.degrees(a - b)) for a, b in zip(stopped_at, later, strict=True))
        held = out.get("moved") is False and drift <= HOLD_DRIFT_DEG
        self.record(4, "the stop", "PASS" if held else "FAIL", f"the move returned {out.get('moved')!r}; it moved "
                    f"{drift:.1f} degrees in the {AFTER_STOP_S:.0f} s after")
        return held

    def step5(self) -> bool:
        adapter = self.adapter
        if not self.cls.TABLE.gripper or not self.yes("Put a soft object between the fingers. Close the gripper on "
                                                      "it?"):
            self.record(5, "the gripper", "SKIP", "not asked for")
            return True
        opened = adapter.gripper_open()
        closed = adapter.gripper_close()
        width = adapter.gripper_get_width()
        self.record(5, "the gripper", "PASS" if opened and closed else "FAIL", f"holding at {width:.2f} of its "
                    f"opening; if it let go, its overload tripped (read its Shutdown above)")
        return opened and closed

    def step6(self) -> bool:
        if self.cls.TABLE.sleep is None:
            if not self.yes("Run the end of an app? It has no rest pose, so it holds where it is with torque on. "
                            "Then support it and switch it off."):
                self.record(6, "the end of an app", "SKIP", "not asked for")
                return True
            self.adapter.disconnect()
            effect = self.adapter.exit_effect
            self.record(6, "the end of an app", "PASS" if effect == "hold" else "FAIL",
                        f"it ended with {effect!r}: support it, then switch it off")
            return effect == "hold"
        if not self.yes("Run the end of an app? The arm moves by itself to its sleep pose, then torque turns off."):
            self.record(6, "the end of an app", "SKIP", "not asked for")
            return True
        adapter = self.adapter
        self._stoppable(adapter, adapter.disconnect, 6, "the end of an app", lambda _: adapter.exit_effect == "rest")
        effect = self.adapter.exit_effect
        self.record(6, "the end of an app", "PASS" if effect == "rest" else "FAIL", f"it ended with {effect!r}")
        return effect == "rest"

    def step7(self) -> bool:
        if self.cls.TABLE.sleep is None or getattr(self.cls, "LOWER", None) is None:
            self.record(7, "Lower and release", "SKIP", "this arm has no Lower: it has no rest pose")
            return True
        resting = self.adapter is None or not self.adapter.is_connected()
        first = " It first moves to its home pose and holds there." if resting else ""
        ask = LOWER_ASK if self.cls.TABLE.staged is not None else LOWER_ASK_DIRECT
        if not self.yes(f"Run Lower and release?{first} {ask}"):
            self.record(7, "Lower and release", "SKIP", "not asked for")
            return True
        if resting:
            self.adapter = self.build()
            adapter = self.adapter
            if not adapter.connect() or not self._stoppable(adapter, adapter.move_to_home, 7, "Lower and release",
                                                            lambda _: False):
                self.record(7, "Lower and release", "FAIL", "it did not reach its home pose; its log says why")
                return False
        # Stopped first, so this driver's disconnect leaves the arm holding, as an app's Stop does.
        self.adapter.emergency_stop()
        self.adapter.disconnect()
        lower = self.build()
        if not lower.connect():
            self.record(7, "Lower and release", "FAIL", "the driver did not take the holding arm over; its log says "
                        "why")
            return False
        released = self._stoppable(lower, lower.lower_to_rest, 7, "Lower and release", lambda done: done is True)
        arrived = lower.arrived_at
        ended, later = self._read_twice()
        sleep = self.cls.TABLE.sleep
        if arrived is None:
            self.record(7, "Lower and release", "PASS" if released else "FAIL",
                        f"returned {released!r} ({lower.lower_words or 'no words'}); torque was not turned off at its "
                        f"sleep pose, so there is no arrival or settle to measure")
            return released
        error = [round(math.degrees(a - b), 1) for a, b in zip(arrived, sleep, strict=True)]
        at_once = [round(math.degrees(b - a), 1) for a, b in zip(arrived, ended, strict=True)]
        settled = [round(math.degrees(b - a), 1) for a, b in zip(arrived, later, strict=True)]
        self.record(7, "Lower and release", "PASS" if released else "FAIL",
                    f"returned {released!r} ({lower.lower_words or 'no words'}); each joint arrived {error} degrees "
                    f"from its sleep pose, then moved {settled} degrees from there in the {SETTLE_S:.0f} s after "
                    f"torque off ({at_once} by the first read after it)")
        return released

    def _read_twice(self) -> tuple[list[float], list[float]]:
        from monorobot.hal.adapters.dynamixel_bus import registers as reg
        from monorobot.hal.adapters.dynamixel_bus.bus import DynamixelBus, ticks_to_rad

        table = self.cls.TABLE
        bus = DynamixelBus(self.sdk, self.port, 1_000_000, table.model)
        bus.open()
        try:
            first = bus.sync_read(reg.PRESENT_POSITION, table.joint_ids)
            time.sleep(SETTLE_S)
            second = bus.sync_read(reg.PRESENT_POSITION, table.joint_ids)
        finally:
            bus.close()
        return ([ticks_to_rad(first[i]) for i in table.joint_ids], [ticks_to_rad(second[i]) for i in table.joint_ids])

    def reconnect(self) -> None:
        """After a Stop the driver is latched, so a new one attaches to the holding arm. Only then: a driver never
        stopped folds to its sleep pose and turns torque off on disconnect."""
        self.adapter.disconnect()
        self.adapter = self.build()
        if not self.adapter.connect():
            raise RuntimeError("the driver did not attach to the holding arm; its log says why")

    def run(self) -> int:
        if not self.step0() or not self.step1():
            return self.report()
        if self.leader:
            self.adapter.disconnect()
            return self.report()
        try:
            if self.step2() and self.step3():
                self.step4()
                if self.stop_sent:
                    self.reconnect()
                self.step5()
                self.step6()
                if not self.interrupted:
                    self.step7()
        except _Stopped:
            self.say(f"The run ended there: {CTRL_C_WORDS}.")
        if self.adapter is not None and self.adapter.is_connected():
            self.adapter.disconnect()
        return self.report()

    def report(self) -> int:
        out = {
            "when": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), "slug": self.slug,
            "engine": _engine_version(), "servos": self.servos,
            "step_rate_hz": None if self.adapter is None or self.leader else self.adapter.get_step_rate(),
            "telemetry_hz": None if self.adapter is None or self.leader else self.adapter.get_telemetry_rate(),
            "steps": [step.__dict__ for step in self.steps],
        }
        path = Path(f"check_dynamixel_arm-{self.slug}.json")
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        if out["step_rate_hz"] is not None:
            self.say(f"Step rate measured: {out['step_rate_hz']:.0f} Hz, telemetry at most "
                     f"{out['telemetry_hz']:.0f} Hz (for the robot's page).")
        self.say(f"Report written to {path}")
        return 1 if self.failed() else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--slug", required=True, help="the robot type, e.g. interbotix_wx250s")
    parser.add_argument("--port", required=True, help="the board's serial port; never guessed")
    parser.add_argument("--robot-id", help="a Koch v1.1 arm's LeRobot calibration id (its file name without .json); "
                                           "the driver's own by default")
    args = parser.parse_args(argv)
    try:
        import dynamixel_sdk
    except ImportError:
        print("This needs dynamixel-sdk: run it with --extra interbotix_xsarm or --extra robotis_omx.")
        return 2
    settings = {} if args.robot_id is None else {"robot_id": args.robot_id}
    return Checklist(args.slug, args.port, sdk=dynamixel_sdk, settings=settings).run()


if __name__ == "__main__":
    sys.exit(main())
