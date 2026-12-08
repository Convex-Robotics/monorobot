"""The NAO 6 first owner's checklist: what NAO says about itself, then the wake-up, one short walk with a stop, each
gesture and the crouch at the end, each one asked first.

Preview: the driver has only run against a stand-in for NAOqi's ALMotion, ALRobotPosture and ALAnimationPlayer.
Writes a JSON report.

    uv run --extra aldebaran_nao python scripts/check_nao.py --ip <NAO's address>

Keep a person within reach during every run. Start with NAO sitting or crouched on a flat floor with 1 m clear around
it. The checklist never kills a motion, never changes stiffness by itself and never turns the fall manager on or off.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import json
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

WALK_SPEED_M_S = 0.03
WALK_S = 2.0
STOP_WAIT_S = 5.0
NEAR = "Keep a person within reach of NAO during every run."


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


class _Ended(Exception):
    pass


class _Said(logging.Handler):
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
    settings: dict[str, Any]
    ask: Callable[[str], str] = lambda question: input(question)
    say: Callable[[str], None] = print
    make_adapter: Callable[..., Any] | None = None
    sleep: Callable[[float], None] = time.sleep
    steps: list[Step] = field(default_factory=list)
    adapter: Any = None
    info: dict[str, Any] = field(default_factory=dict)
    said: _Said = field(default_factory=_Said)

    def record(self, number: int, name: str, result: str, saw: str) -> None:
        self.steps.append(Step(number, name, result, saw))
        self.say(f"{result} {name}: {saw}")

    def yes(self, question: str) -> bool:
        return self.ask(f"{question} [yes/no] ").strip().lower() in ("y", "yes")

    def failed(self) -> bool:
        return any(step.result == "FAIL" for step in self.steps)

    def _driver(self) -> Any:
        from monorobot.hal.adapters.aldebaran_nao import adapter as driver

        return driver


    def step0(self) -> bool:
        self.info = {"engine": _version("monorobot"), "qi": _version("qi")}
        self.say(f"monorobot {self.info['engine']}, qi {self.info['qi']}; robot type aldebaran_nao6, settings "
                 f"{self.settings}")
        self.say("The driver is a preview: not yet run on a real robot.")
        self.say(NEAR)
        self.record(0, "versions", "PASS", ", ".join(f"{k} {v}" for k, v in self.info.items()))
        return True

    def step1(self) -> bool:
        import qi

        url = f"tcp://{self.settings['ip']}:{self.settings.get('port', 9559)}"
        session = qi.Session()
        try:
            session.connect(url)
        except Exception as exc:  # noqa: BLE001 - said in the report
            self.record(1, "what NAO says", "FAIL", f"could not reach NAOqi at {url}: {exc}. Is NAO on and on this "
                                                    f"network? Press its chest button to hear its address.")
            return False
        try:
            seen = {
                "robot type": str(session.service("ALRobotModel").getRobotType()),
                "NAOqi": str(session.service("ALSystem").systemVersion()),
                "fall manager": "on" if session.service("ALMotion").getFallManagerEnabled() else "off",
                "battery (%)": session.service("ALBattery").getBatteryCharge(),
                "posture": str(session.service("ALRobotPosture").getPostureFamily()),
            }
        finally:
            session.close()
        self.info.update(seen)
        words = ", ".join(f"{k} {v}" for k, v in seen.items())
        ready = seen["posture"] in self._driver().CONNECT_FROM and seen["fall manager"] == "on"
        if not ready:
            self.record(1, "what NAO says", "FAIL", f"{words}. Sit or crouch NAO, with its fall manager on, then run "
                                                    f"this again")
            return False
        self.record(1, "what NAO says", "PASS", words)
        return True

    def step2(self) -> bool:
        if not self.yes("NAO will wake up and stand up. Hold a hand near it. Go?"):
            self.record(2, "wake up", "SKIP", "not asked for; nothing was sent")
            return False
        driver = self._driver()
        build = self.make_adapter or driver.NaoAdapter
        self.adapter = build(**self.settings)
        logging.getLogger(driver.__name__).addHandler(self.said)
        mark = len(self.said.lines)
        if not self.adapter.connect():
            self.record(2, "wake up", "FAIL", f"the driver refused: {' / '.join(self.said.lines[mark:]) or 'no words'}")
            return False
        state = self.adapter.get_state()
        self.info["walking allowed"] = state["walking_allowed"]
        self.record(2, "wake up", "PASS", f"NAO is {self.adapter.get_posture_family()}; walking "
                                          f"{'allowed' if state['walking_allowed'] else 'refused'}")
        return True

    def step3(self) -> None:
        if not self.yes(f"NAO will walk {WALK_SPEED_M_S:g} m/s forward, asked for {WALK_S:g} s, and the driver stops "
                        f"it halfway. It needs 1 m clear in front. Go?"):
            self.record(3, "walk and stop", "SKIP", "not asked for; nothing was sent")
            return
        half = WALK_S / 2
        self.adapter.move_base(WALK_SPEED_M_S, 0.0, 0.0)
        self.sleep(half / 2)
        self.adapter.move_base(WALK_SPEED_M_S, 0.0, 0.0)
        self.sleep(half / 2)
        mark = len(self.said.lines)
        self.adapter.emergency_stop()
        stopped = self._stop_answered(mark)
        moved = self.yes("Did NAO step forward?")
        standing = self.yes("Did NAO stop and does it stand, still and balanced?")
        self.info.update(walked=moved, stood_after_the_stop=standing)
        ok = stopped and standing
        stop = "answered" if stopped else "did not answer"
        self.record(3, "walk and stop", "PASS" if ok else "FAIL",
                    f"{'it walked' if moved else 'it did not walk'}; stopMove() {stop}; "
                    f"{'NAO stands' if standing else 'NAO did not stay standing'}")

    def _stop_answered(self, mark: int) -> bool:
        deadline = time.monotonic() + STOP_WAIT_S
        while time.monotonic() < deadline:
            lines = self.said.lines[mark:]
            if any("NAO stays standing" in line for line in lines):
                return True
            if any("nothing more was sent" in line for line in lines):
                return False
            time.sleep(0.02)
        return False

    def step4(self) -> None:
        if not self.adapter.get_state()["walking_allowed"]:
            self.record(4, "gestures", "SKIP", "NAO cannot walk or play gestures now (see the driver's words); "
                                               "nothing was sent")
            return
        played: dict[str, str] = {}
        legs: list[str] = []
        failed = False
        for name in self._driver().GESTURES:
            if not self.yes(f"NAO will play the gesture {name!r}. Watch its legs. Go?"):
                played[name] = "skipped"
                continue
            done = self.adapter.gesture(name)
            failed = failed or not done
            if self.yes(f"Did NAO's legs move during {name!r}?"):
                legs.append(name)
            played[name] = "played" if done else "did not finish"
        self.info["gestures"] = played
        self.info["gestures that moved the legs"] = legs
        if all(result == "skipped" for result in played.values()):
            self.record(4, "gestures", "SKIP", "not asked for")
            return
        self.record(4, "gestures", "FAIL" if failed else "PASS",
                    "; ".join(f"{k} {v}" for k, v in played.items())
                    + (f"; the legs moved during {', '.join(legs)}" if legs else "; no gesture moved the legs"))

    def step5(self) -> None:
        self.ask("NAO will now crouch with the maker's rest move, then relax. Hold a hand near it. Press Enter. ")
        self.adapter.disconnect()
        crouched = self.yes("Is NAO crouched and relaxed?")
        self.record(5, "crouch", "PASS" if crouched else "FAIL",
                    "NAO crouched and relaxed" if crouched else "NAO did not crouch: crouch it by hand, holding it")

    def _guarded(self, number: int, name: str, step: Callable[[], Any]) -> Any:
        try:
            return step()
        except Exception as exc:  # noqa: BLE001 - every driver error goes in the report
            self.record(number, name, "FAIL", f"the driver raised {type(exc).__name__}: {exc}")
            raise _Ended from exc

    def run(self) -> int:
        steps = [(0, "versions", self.step0), (1, "what NAO says", self.step1), (2, "wake up", self.step2)]
        try:
            if all(self._guarded(*step) for step in steps):
                self._guarded(3, "walk and stop", self.step3)
                self._guarded(4, "gestures", self.step4)
        except _Ended:
            pass
        finally:
            if self.adapter is not None and self.adapter.is_connected():
                try:
                    self.step5()
                except Exception as exc:  # noqa: BLE001 - the report says it
                    self.record(5, "crouch", "FAIL", f"the driver raised {type(exc).__name__}: {exc}")
        return 1 if self.failed() else 0

    def report(self) -> dict[str, Any]:
        return {
            "robot": "aldebaran_nao6", "nao": self.info, "date": datetime.date.today().isoformat(),
            "steps": [{"step": s.number, "check": s.name, "result": s.result, "saw": s.saw} for s in self.steps],
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The NAO 6 first owner's checklist.")
    parser.add_argument("--ip", required=True, help="NAO's address (press its chest button to hear it)")
    parser.add_argument("--port", type=int, default=9559, help="NAOqi's port")
    parser.add_argument("--report", type=Path, default=Path("nao_check.json"), help="where to write the report")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    checklist = Checklist({"ip": args.ip, "port": args.port})
    code = 1
    try:
        code = checklist.run()
    finally:
        args.report.write_text(json.dumps(checklist.report(), indent=2) + "\n", encoding="utf-8")
        print(f"Report written to {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
