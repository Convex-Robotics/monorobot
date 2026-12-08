"""The Unitree G1 EDU and R1 EDU first owner's checklist: what the robot says about itself, then one short walk, the
driver's stop and the gestures, each one asked first.

    uv run --extra unitree_humanoid python scripts/check_unitree_humanoid.py \
        --slug unitree_g1_29dof --host <the robot's address>
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import json
import logging
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SLUGS = ("unitree_g1_29dof", "unitree_g1_23dof", "unitree_r1")
STATE_WAIT_S = 10.0
WALK_SPEED_M_S = 0.1
FASTER_M_S = 0.2
STOP_WAIT_S = 2.0
# rt/lowstate slots 12 to 28 are the waist and the arms; 15 to 28 are the arms.
SLOTS = range(12, 29)
ARM_SLOTS = range(15, 29)
MOVED_RAD = 0.05
HANDS_UP = 15
# The maker's Python SDK sends a gesture as {"data": id} and its C++ SDK as {"action_id": id}; which one the robot
# reads is not confirmed.
REQUEST_FORMS = {"python sdk (sent)": json.dumps({"data": HANDS_UP}), "c++ sdk": json.dumps({"action_id": HANDS_UP})}
REMOTE = ("Hold the maker's remote during every run. The app's Stop stops walking and keeps the robot standing. To "
          "make it go limp, use the remote's damping (L2+B): a standing robot falls when damped.")


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


class _Ended(Exception):
    pass


class _Said(logging.Handler):
    """Keeps the driver's log lines for the steps to read."""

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
    release: bool = False
    ask: Callable[[str], str] = lambda question: input(question)
    say: Callable[[str], None] = print
    make_adapter: Callable[..., Any] | None = None
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    state_wait: float = STATE_WAIT_S
    steps: list[Step] = field(default_factory=list)
    adapter: Any = None
    info: dict[str, Any] = field(default_factory=dict)
    times: dict[str, float] = field(default_factory=dict)
    said: _Said = field(default_factory=_Said)

    @property
    def g1(self) -> bool:
        return self.slug.startswith("unitree_g1")

    def record(self, number: int, name: str, result: str, saw: str) -> None:
        self.steps.append(Step(number, name, result, saw))
        self.say(f"{result} {name}: {saw}")

    def yes(self, question: str) -> bool:
        return self.ask(f"{question} [yes/no] ").strip().lower() in ("y", "yes")

    def failed(self) -> bool:
        return any(step.result == "FAIL" for step in self.steps)

    def _driver(self) -> Any:
        from monorobot.hal.adapters.unitree_humanoid import adapter as driver

        return driver

    def step0(self) -> bool:
        driver = self._driver()
        self.info = {"engine": _version("monorobot"), "sdk commit": driver.SDK_COMMIT,
                     "cyclonedds": _version("cyclonedds")}
        self.say(f"monorobot {self.info['engine']}, the maker's SDK at {driver.SDK_COMMIT[:7]}, cyclonedds "
                 f"{self.info['cyclonedds']}; robot type {self.slug}, settings {self.settings}")
        self.say("The driver is a preview: not yet run on a real robot.")
        self.say(REMOTE)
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
        driver = self._driver()
        driver.STATE_WAIT_S = self.state_wait
        build = self.make_adapter or _driver_class(self.slug)
        self.adapter = build(**self.settings)
        logging.getLogger(driver.__name__).addHandler(self.said)
        mark = len(self.said.lines)
        if not self.adapter.connect():
            lines = self.said.lines[mark:]
            if any("rt/lowstate" in line for line in lines) or not lines:
                words = driver.NOTHING_CAME if platform.system() == "Darwin" else \
                    "Nothing came from the robot. Is it on, and wired to this computer?"
                self.record(2, "state", "FAIL", f"no rt/lowstate within {self.state_wait:g} s. {words}")
            else:
                self.record(2, "state", "FAIL", f"the driver refused this robot: {' / '.join(lines)}")
            return False
        state = self.adapter.get_state()
        mode = self.adapter._mode_machine
        fsm = self.adapter.fsm_words(state["fsm_id"], state["fsm_mode"])
        self.info.update(mode_machine=mode, fsm=fsm, walking_allowed=state["walking_allowed"])
        if self.g1:
            self.info["taught motions"] = list(self.adapter._taught)
        walks = "it walks there" if state["walking_allowed"] else \
            "the driver does not walk it there: start its walking control with the maker's remote"
        self.record(2, "state", "PASS", f"mode_machine {mode}, {fsm}; {walks}")
        return True

    def step_release(self) -> None:
        if not self.g1:
            self.record(3, "release", "FAIL", "--release is for the G1 only: the R1 has no arm action service")
            return
        if not self.yes("The arms will move down from the gesture they hold. Clear the space around them. Go?"):
            self.record(3, "release", "SKIP", "not asked for; nothing was sent")
            return
        driver = self._driver()
        code = self.adapter._call(self.adapter._arm, "ExecuteAction", driver.RELEASE_ARMS)
        if code == 0:
            self.adapter._held = None
        self.record(3, "release", "PASS" if code == 0 else "FAIL", f"the release {driver.code_words(code)}")

    def step3(self) -> None:
        if not self.yes(f"The robot will walk {WALK_SPEED_M_S:g} m/s forward for 1 s. It must be on its gantry or "
                        f"have 2 m clear, and someone must hold the maker's remote. Go?"):
            self.record(3, "one walk", "SKIP", "not asked for; nothing was sent")
            return
        speeds = [WALK_SPEED_M_S]
        self.adapter.move_base(WALK_SPEED_M_S, 0.0, 0.0)
        self.sleep(1.0)
        moved = self.yes("Did the robot step forward?")
        if not moved and self.yes(f"Nothing moved. Some robots' software walks only from about {FASTER_M_S:g} m/s. "
                                  f"The robot will walk {FASTER_M_S:g} m/s forward for 1 s. Go?"):
            speeds.append(FASTER_M_S)
            self.adapter.move_base(FASTER_M_S, 0.0, 0.0)
            self.sleep(1.0)
            moved = self.yes("Did the robot step forward?")
        mark = len(self.said.lines)
        self.adapter.stop_base()
        stopped = self._stop_answered(mark)
        self.info["walked at (m/s)"] = speeds[-1] if moved else None
        walked = "it walked" if moved else "it did not walk"
        stop = "answered" if stopped else "did not answer: use the maker's remote"
        sent = ", ".join(f"{s:g}" for s in speeds)
        self.record(3, "one walk", "PASS" if stopped else "FAIL", f"sent {sent} m/s for 1 s; {walked}; the stop {stop}")

    def _stop_answered(self, mark: int) -> bool:
        deadline = time.monotonic() + STOP_WAIT_S
        while time.monotonic() < deadline:
            lines = self.said.lines[mark:]
            if any("stays standing" in line for line in lines):
                return True
            if any("did not answer the stop" in line for line in lines):
                return False
            time.sleep(0.02)
        return False

    def _timed(self, name: str, send: Callable[[], int | None], done: str) -> tuple[int | None, float | None]:
        driver = self._driver()
        start = self.clock()
        code = send()
        if code != 0:
            self.say(f"{name}: {driver.code_words(code)}")
            return code, None
        self.ask(f"Press Enter when {done}. ")
        seconds = self.clock() - start
        self.times[name] = round(seconds, 2)
        return code, seconds

    def step4(self) -> None:
        driver = self._driver()
        # The gestures bypass the driver to be timed, so the driver's state check runs here first.
        if not self.adapter._walking_allowed():
            state = self.adapter.get_state()
            fsm = self.adapter.fsm_words(state["fsm_id"], state["fsm_mode"])
            self.record(4, "gestures", "SKIP", f"the robot is in {fsm}, where the driver plays no gesture: start its "
                                               f"walking control with the maker's remote; nothing was sent")
            return
        played: list[str] = []
        failed = False
        if self.yes("The robot will wave one hand. Go?"):
            code, seconds = self._timed("wave", lambda: self.adapter._call(self.adapter._loco, "SetTaskId", 0),
                                        "the wave has ended")
            failed = failed or code != 0
            played.append(f"wave {driver.code_words(code)}" + (f" in {seconds:.1f} s" if seconds else ""))
        if self.g1 and self.yes("The robot will raise both hands, then lower them. Go?"):
            before = self._slots()
            code, seconds = self._timed(
                "hands_up", lambda: self.adapter._call(self.adapter._arm, "ExecuteAction", HANDS_UP),
                "both hands are up and still")
            if code == 0:
                self.adapter._held = "hands_up"
                during = self._slots()
                if self.slug == "unitree_g1_23dof":
                    self._say_moved_slots(before, during)
                if not self._arms_moved(before, during):
                    failed = True
                code, release = self._timed(
                    "release", lambda: self.adapter._call(self.adapter._arm, "ExecuteAction", driver.RELEASE_ARMS),
                    "both arms are down and still")
                if code == 0:
                    self.adapter._held = None
                failed = failed or code != 0
                played.append(f"hands_up in {seconds:.1f} s, release {driver.code_words(code)}"
                              + (f" in {release:.1f} s" if release else ""))
            else:
                failed = True
                played.append(f"hands_up {driver.code_words(code)}")
        if not played:
            self.record(4, "gestures", "SKIP", "not asked for")
            return
        longest = max(self.times.values(), default=None)
        self.info["gesture times (s)"] = dict(self.times)
        hint = f"; the driver gives each gesture {driver.GESTURE_S:g} s" + \
            (f", the longest here took {longest:.1f} s" if longest else "")
        self.record(4, "gestures", "FAIL" if failed else "PASS", "; ".join(played) + hint)

    def _arms_moved(self, before: list[float], during: list[float]) -> bool:
        """True when the arm action state showed hands_up; otherwise puts both request forms in the report."""
        with self.adapter._state_lock:
            state = self.adapter._arm_state
        moved = [slot for slot, a, b in zip(SLOTS, before, during, strict=False)
                 if slot in ARM_SLOTS and abs(a - b) > MOVED_RAD]
        shown = isinstance(state, dict) and state.get("id") == HANDS_UP
        self.info["arm action state during hands_up"] = state
        self.info["arm slots that moved during hands_up"] = moved
        if shown:
            self.say(f"The arm action state showed hands_up (id {HANDS_UP}): the arms moved.")
            return True
        seen = "nothing came on rt/arm/action/state" if state is None else f"rt/arm/action/state said {state}"
        self.info["request forms"] = dict(REQUEST_FORMS)
        self.say(f"The arms did not move for hands_up as far as the arm action state shows: {seen}. Arm slots of "
                 f"rt/lowstate that moved more than {MOVED_RAD:g} rad: {moved}. The robot answered code 0, so it took "
                 f"the request but may not have read it. The engine sent {REQUEST_FORMS['python sdk (sent)']} (the "
                 f"maker's Python SDK); the maker's C++ SDK sends {REQUEST_FORMS['c++ sdk']}. Both are in the report: "
                 f"send it to us.")
        return False

    def step_taught(self) -> None:
        taught = list(self.info.get("taught motions") or [])
        if not taught:
            self.record(5, "taught motion", "SKIP", "the robot lists no taught motion" if self.g1 else
                        "the R1 has no taught motions")
            return
        if not self.adapter._walking_allowed():
            self.record(5, "taught motion", "SKIP", "the robot is not in a state where the driver plays one; nothing "
                                                    "was sent")
            return
        name = taught[0]
        if not self.yes(f"The robot lists {len(taught)} taught motion(s): {', '.join(taught)}. It will play "
                        f"{name!r}, which you taught it; one that swings the arms wide can unbalance it. Go?"):
            self.record(5, "taught motion", "SKIP", "not asked for; nothing was sent")
            return
        start = self.clock()
        done = self.adapter.gesture(f"taught/{name}")
        seconds = self.clock() - start
        self.times[f"taught/{name}"] = round(seconds, 2)
        moved = self.yes(f"Did the arms play {name!r}?")
        result = "PASS" if done and moved else "FAIL"
        ended = "ended" if done else "did not end"
        played = "played" if moved else "did not play"
        self.record(5, "taught motion", result,
                    f"{name!r} {ended} in {seconds:.1f} s as the driver saw it; the arms {played} it")

    def _slots(self) -> list[float]:
        low = self.adapter._low_state
        return [float(low.motor_state[i].q) for i in SLOTS] if low is not None else []

    def _say_moved_slots(self, before: list[float], during: list[float]) -> None:
        moved = [slot for slot, a, b in zip(SLOTS, before, during, strict=False) if abs(a - b) > MOVED_RAD]
        self.info["slots that moved during hands_up"] = moved
        self.say(f"Slots of rt/lowstate that moved more than 0.05 rad during hands_up: {moved}. The driver reads the "
                 f"left arm from slots 15 to 19 and the right from 22 to 26: say which joints moved.")

    def step6(self) -> None:
        self.adapter.disconnect()
        self.record(6, "end", "PASS", "the driver stopped walking and closed; the robot stays standing (sit it down "
                                      "with the maker's remote)")

    def _guarded(self, number: int, name: str, step: Callable[[], Any]) -> Any:
        try:
            return step()
        except Exception as exc:  # noqa: BLE001 - every driver error goes in the report
            self.record(number, name, "FAIL", f"the driver raised {type(exc).__name__}: {exc}")
            raise _Ended from exc

    def run(self) -> int:
        steps = [(0, "versions", self.step0), (1, "route", self.step1), (2, "state", self.step2)]
        later = [(3, "release", self.step_release)] if self.release else \
            [(3, "one walk", self.step3), (4, "gestures", self.step4), (5, "taught motion", self.step_taught)]
        try:
            if all(self._guarded(*step) for step in steps):
                for step in later:
                    self._guarded(*step)
        except _Ended:
            pass
        finally:
            if self.adapter is not None and self.adapter.is_connected():
                try:
                    self.step6()
                except Exception as exc:  # noqa: BLE001 - the report says it
                    self.record(6, "end", "FAIL", f"the driver raised {type(exc).__name__}: {exc}")
        return 1 if self.failed() else 0

    def report(self) -> dict[str, Any]:
        return {
            "robot": self.slug, "humanoid": self.info, "date": datetime.date.today().isoformat(),
            "steps": [{"step": s.number, "check": s.name, "result": s.result, "saw": s.saw} for s in self.steps],
        }


def _driver_class(slug: str) -> Callable[..., Any]:
    from monorobot.hal.adapters.unitree_humanoid import G1Adapter, G1Adapter23, R1Adapter

    return {"unitree_g1_29dof": G1Adapter, "unitree_g1_23dof": G1Adapter23, "unitree_r1": R1Adapter}[slug]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The Unitree G1 EDU and R1 EDU first owner's checklist.")
    parser.add_argument("--slug", required=True, choices=SLUGS, help="the robot type of your robot")
    parser.add_argument("--host", required=True, help="the robot's address over Ethernet (192.168.123.x)")
    parser.add_argument("--release", action="store_true",
                        help="G1 only: lower the arms from a gesture they still hold, then stop")
    parser.add_argument("--report", type=Path, default=Path("unitree_humanoid_check.json"),
                        help="where to write the report")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    checklist = Checklist(args.slug, {"host": args.host}, release=args.release)
    code = 1
    try:
        code = checklist.run()
    finally:
        args.report.write_text(json.dumps(checklist.report(), indent=2) + "\n", encoding="utf-8")
        print(f"Report written to {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
