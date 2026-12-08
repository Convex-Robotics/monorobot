"""The Unitree Go2 EDU and Go2-W first owner's checklist: what the dog says about itself, then a short walk, the
driver's stop and a damp, each one asked first.

    uv run --extra unitree_go2 python scripts/check_unitree_go2.py --slug unitree_go2 --host 192.168.123.161
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import json
import logging
import math
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SLUGS = ("unitree_go2", "unitree_go2w")
STAND_WAIT_S = 3.0
WALK_SPEED_M_S = 0.1
STILL_M_S = 0.02
COAST_LIMIT_S = 3.0
DRIVER_WALK_S = 1.0
DAMP_WAIT_S = 2.0


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


class _Ended(Exception):
    pass


class _Said(logging.Handler):
    """Keeps the driver's log lines for the report."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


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
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    steps: list[Step] = field(default_factory=list)
    adapter: Any = None
    sport: Any = None
    stop: Any = None
    state: Any = None
    damped: bool = False
    info: dict[str, Any] = field(default_factory=dict)
    said: _Said = field(default_factory=_Said)

    def record(self, number: int, name: str, result: str, saw: str) -> None:
        self.steps.append(Step(number, name, result, saw))
        self.say(f"{result} {name}: {saw}")

    def yes(self, question: str) -> bool:
        return self.ask(f"{question} [yes/no] ").strip().lower() in ("y", "yes")

    def failed(self) -> bool:
        return any(step.result == "FAIL" for step in self.steps)

    def _speed(self) -> float | None:
        sample = self.state.Read(0.5) if self.state is not None else None
        if sample is None:
            return None
        return math.hypot(float(sample.velocity[0]), float(sample.velocity[1]))

    def _state_words(self) -> str:
        sample = self.state.Read(0.5) if self.state is not None else None
        if sample is None:
            return "no state"
        return (f"mode {sample.mode}, body height {float(sample.body_height):.3f} m, speed "
                f"{math.hypot(float(sample.velocity[0]), float(sample.velocity[1])):.3f} m/s")

    def step0(self) -> bool:
        from monorobot.hal.adapters.unitree_go2.adapter import SDK_COMMIT

        self.info = {"engine": _version("monorobot"), "sdk commit": SDK_COMMIT, "cyclonedds": _version("cyclonedds")}
        self.say(f"monorobot {self.info['engine']}, the maker's SDK at {SDK_COMMIT[:7]}, cyclonedds "
                 f"{self.info['cyclonedds']}; robot type {self.slug}, settings {self.settings}")
        self.say("The driver is a preview: not yet run on a real robot.")
        self.record(0, "versions", "PASS", ", ".join(f"{k} {v}" for k, v in self.info.items()))
        return True

    def step1(self) -> bool:
        from monorobot.hal.adapters.unitree_go2.adapter import local_address_for

        host = self.settings["host"]
        try:
            address = local_address_for(host)
        except OSError as exc:
            self.record(1, "route", "FAIL", f"no route from this computer to {host}: {exc}. Is this computer on the "
                                            f"robot's network (192.168.123.x over Ethernet)?")
            return False
        self.info["this computer"] = address
        self.record(1, "route", "PASS", f"this computer reaches {host} from {address}")
        return True

    def step2(self) -> bool:
        from monorobot.hal.adapters.unitree_go2 import adapter as driver

        build = self.make_adapter or _driver(self.slug)
        self.adapter = build(**self.settings)
        logging.getLogger(driver.__name__).addHandler(self.said)
        if not self.adapter.connect():
            words = driver.NOTHING_CAME if platform.system() == "Darwin" else \
                "Nothing came from the robot. Is it on, and wired to this computer?"
            self.record(2, "state", "FAIL", f"no rt/sportmodestate within {driver.STATE_WAIT_S:g} s. {words}")
            return False
        self.sport, self.stop, self.state = _sdk_clients(driver.MOTION_TIMEOUT_S, driver.STOP_TIMEOUT_S)
        frame = self.adapter.get_telemetry()
        degrees = [round(math.degrees(v), 1) for v in frame.joints]
        self.info.update(state=self._state_words(), battery=frame.battery_pct, joints=degrees)
        self.record(2, "state", "PASS", f"{self.info['state']}, battery {frame.battery_pct}, joints (degrees) "
                                        f"{degrees}")
        return True

    def step3(self) -> None:
        if not self.yes(f"The dog will stand and walk {WALK_SPEED_M_S:g} m/s forward for 1 s. Clear 2 m around it, "
                        f"hold the maker's remote. Go?"):
            self.record(3, "one move", "SKIP", "not asked for; nothing was sent")
            return
        from monorobot.hal.adapters.unitree_go2 import adapter as driver

        # An API timeout means the dog is still standing up, so it counts as accepted, as in the driver.
        stood = self.sport.RecoveryStand()
        if stood not in (driver.RC_OK, driver.RC_API_TIMEOUT):
            self.record(3, "one move", "FAIL", f"RecoveryStand returned {stood}, so no Move was sent")
            return
        self.sleep(STAND_WAIT_S)
        sent = self.sport.Move(WALK_SPEED_M_S, 0.0, 0.0)
        start = self.clock()
        self.sleep(0.3)
        stopped_after = None
        while self.clock() - start < COAST_LIMIT_S:
            speed = self._speed()
            if speed is not None and speed < STILL_M_S:
                stopped_after = self.clock() - start
                break
            self.sleep(0.05)
        stop = self.stop.StopMove()
        self.info["stops on its own after one Move (s)"] = stopped_after
        timing = f"it reported zero speed {stopped_after:.2f} s after the one Move" if stopped_after is not None \
            else f"it still walked {COAST_LIMIT_S:g} s after the one Move"
        self.record(3, "one move", "PASS" if sent == 0 and stop == 0 else "FAIL",
                    f"RecoveryStand returned {stood}, Move {sent}, StopMove {stop}; {timing}. The driver's own "
                    f"watchdog sends StopMove 0.5 s after the last move_base; this is what the robot does alone")

    def step4(self) -> None:
        if not self.yes(f"The dog will walk {WALK_SPEED_M_S:g} m/s forward through the driver, then the driver "
                        f"stops it: StopMove, and Damp (it lies down) only if it does not stop. Go?"):
            self.record(4, "driver stop", "SKIP", "not asked for")
            return
        mark = len(self.said.lines)
        end = self.clock() + DRIVER_WALK_S
        while self.clock() < end:
            self.adapter.move_base(WALK_SPEED_M_S, 0.0, 0.0)
            self.sleep(0.1)
        self.adapter.emergency_stop()
        thread = self.adapter._stop_thread
        if thread is not None:
            thread.join(10.0)
        lines = self.said.lines[mark:]
        damped = any("Damp sent" in line for line in lines)
        failed = any("did not answer the stop" in line for line in lines)
        self.damped = self.damped or damped
        words = "it damped (the dog lay down)" if damped else "it did not damp (the dog stayed standing)"
        self.record(4, "driver stop", "FAIL" if failed else "PASS",
                    f"{words}; then {self._state_words()}. The driver said: {' / '.join(lines) or 'nothing'}")

    def step5(self) -> None:
        if not self.yes("Damp the dog now? It lies down with its motors soft. Do it on a soft floor."):
            self.record(5, "damp", "SKIP", "not asked for")
            return
        code = self.stop.Damp()
        self.sleep(DAMP_WAIT_S)
        self.damped = self.damped or code == 0
        self.record(5, "damp", "PASS" if code == 0 else "FAIL", f"Damp returned {code}; then {self._state_words()}")

    def step6(self) -> None:
        if self.damped or self.yes("Closing the driver damps the dog (it lies down). Close it now?"):
            self.adapter.disconnect()
            self.record(6, "end", "PASS", "the driver closed; the dog lies down")
        else:
            self.record(6, "end", "SKIP", "the driver was left open, so the dog stays as it is until this ends")

    def _guarded(self, number: int, name: str, step: Callable[[], Any]) -> Any:
        try:
            return step()
        except Exception as exc:  # noqa: BLE001 - every driver error goes in the report
            self.record(number, name, "FAIL", f"the driver raised {type(exc).__name__}: {exc}")
            raise _Ended from exc

    def run(self) -> int:
        steps = [(0, "versions", self.step0), (1, "route", self.step1), (2, "state", self.step2)]
        later = [(3, "one move", self.step3), (4, "driver stop", self.step4), (5, "damp", self.step5),
                 (6, "end", self.step6)]
        try:
            if all(self._guarded(*step) for step in steps):
                for step in later:
                    self._guarded(*step)
        except _Ended:
            pass
        return 1 if self.failed() else 0

    def report(self) -> dict[str, Any]:
        return {
            "robot": self.slug, "dog": self.info, "date": datetime.date.today().isoformat(),
            "steps": [{"step": s.number, "check": s.name, "result": s.result, "saw": s.saw} for s in self.steps],
        }


def _driver(slug: str) -> Callable[..., Any]:
    from monorobot.hal.adapters.unitree_go2 import Go2Adapter, Go2WAdapter

    return {"unitree_go2": Go2Adapter, "unitree_go2w": Go2WAdapter}[slug]


def _sdk_clients(motion_timeout: float, stop_timeout: float) -> tuple[Any, Any, Any]:
    """Opens a motion and a stop sport client with the driver's timeouts, and a state subscriber."""
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.core.channel import ChannelSubscriber
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.go2.sport.sport_client import SportClient
    from monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    sport = SportClient()
    sport.SetTimeout(motion_timeout)
    sport.Init()
    stop = SportClient()
    stop.SetTimeout(stop_timeout)
    stop.Init()
    state = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    state.Init()
    return sport, stop, state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The Unitree Go2 EDU and Go2-W first owner's checklist.")
    parser.add_argument("--slug", required=True, choices=SLUGS, help="the robot type of your dog")
    parser.add_argument("--host", required=True, help="the dog's address (192.168.123.161 over Ethernet)")
    parser.add_argument("--report", type=Path, default=Path("unitree_go2_check.json"),
                        help="where to write the report")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    checklist = Checklist(args.slug, {"host": args.host})
    code = 1
    try:
        code = checklist.run()
    finally:
        args.report.write_text(json.dumps(checklist.report(), indent=2) + "\n", encoding="utf-8")
        print(f"Report written to {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
