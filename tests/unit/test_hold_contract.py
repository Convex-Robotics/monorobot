"""The hold marker, the hold records and the words: what ``monorobot.hal.hold`` promises."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from monorobot.hal import hold
from monorobot.hal.hold import (
    HOLD_SCHEMA,
    HOLD_WORDS,
    HoldRecord,
    HoldsAtStop,
    hold_dir,
    hold_needs_the_process,
    hold_record_path,
    is_local_endpoint,
    mark_hold_ended,
    read_hold_records,
    remove_hold_record,
    take_hold_end,
    write_hold_record,
)
from monorobot.hal.proxy import AdapterProxy, build_proxy_class
from monorobot.hal.registry import get_adapter_class
from monorobot.hal.rpc_protocol import AFTER_LATCH_METHODS, HOLD_METHODS, IMMEDIATE_METHODS
from monorobot.serve.stop import is_driver_endpoint
from tests.robots.fake_process_hold import ProcessHoldArm

HOLDS_TODAY = ("hf_so101_follower", "hf_so100_follower", "sim_so101_follower", "i2rt_yam_pro_follower")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / ".monorobot"))
    return tmp_path / ".monorobot"


def _record(pid: int, cmd: str = "tcp://127.0.0.1:5999", **changes) -> HoldRecord:
    fields = dict(pid=pid, robot="fake_process_hold", cmd=cmd, tel="tcp://127.0.0.1:6000", run_id="r_1",
                  since_ms=1_791_800_000_000)
    fields.update(changes)
    return HoldRecord(**fields)


def _dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def test_the_marker_holds_attributes_only() -> None:
    own = {name: value for name, value in vars(HoldsAtStop).items() if not name.startswith("__")}
    assert own == {"HOLD_NEEDS_THE_PROCESS": False, "LOWER": None, "LOWER_MOST_S": 30.0, "LOWER_CLEARANCE_M": 0.01}
    assert "__init__" not in vars(HoldsAtStop)
    assert not [name for name, value in vars(HoldsAtStop).items() if callable(value) and not name.startswith("__")]


@pytest.mark.parametrize("slug", HOLDS_TODAY)
def test_the_holds_of_today_carry_the_marker_with_no_process(slug: str) -> None:
    cls = get_adapter_class(slug)
    assert issubclass(cls, HoldsAtStop)
    assert cls.HOLD_NEEDS_THE_PROCESS is False
    assert hold_needs_the_process(slug) is False
    for name in ("lower_to_rest", "release"):
        assert not hasattr(cls, name), f"{slug} has {name}"


def test_the_so101_proxy_has_no_hold_and_no_hold_calls() -> None:
    proxy = build_proxy_class(get_adapter_class("hf_so101_follower"))
    assert proxy.HOLD_NEEDS_THE_PROCESS is False
    assert AdapterProxy.HOLD_NEEDS_THE_PROCESS is False
    assert not hasattr(proxy, "lower_to_rest") and not hasattr(proxy, "release")


def test_a_process_hold_proxy_says_so_and_still_has_no_hold_calls() -> None:
    proxy = build_proxy_class(ProcessHoldArm)
    assert proxy.HOLD_NEEDS_THE_PROCESS is True
    assert not hasattr(proxy, "lower_to_rest") and not hasattr(proxy, "release")
    assert hasattr(proxy, "move_joints")


def test_the_hold_calls_are_not_stops_and_not_after_latch_calls() -> None:
    assert HOLD_METHODS == {"hold_lower", "hold_release"}
    assert not HOLD_METHODS & IMMEDIATE_METHODS
    assert not HOLD_METHODS & AFTER_LATCH_METHODS


def test_a_record_round_trips_privately(home: Path) -> None:
    record = _record(os.getpid())
    path = write_hold_record(record)
    assert path == hold_record_path(os.getpid()) == home / "holds" / f"{os.getpid()}.json"
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert oct(hold_dir().stat().st_mode & 0o777) == "0o700"
    assert json.loads(path.read_text())["schema"] == HOLD_SCHEMA
    assert read_hold_records() == [record]
    remove_hold_record(os.getpid())
    assert read_hold_records() == []
    remove_hold_record(os.getpid())


def test_a_record_of_a_dead_process_is_removed(home: Path) -> None:
    pid = _dead_pid()
    write_hold_record(_record(pid))
    assert read_hold_records() == []
    assert not hold_record_path(pid).exists()


def test_a_live_record_has_no_ended_key_as_before(home: Path) -> None:
    assert "ended" not in _record(os.getpid()).to_dict()
    data = {**_record(os.getpid()).to_dict(), "ended": "dropped"}
    assert HoldRecord.from_dict(data) is None


def test_a_hold_its_driver_ended_is_no_live_hold_but_says_how_it_ended(home: Path) -> None:
    record = _record(os.getpid())
    write_hold_record(record)
    mark_hold_ended(record, "lowered")
    assert read_hold_records() == []
    assert json.loads(hold_record_path(os.getpid()).read_text())["ended"] == "lowered"
    # The driver's process still runs, so the mark stays.
    assert take_hold_end(os.getpid()) == "lowered"
    assert hold_record_path(os.getpid()).exists()

    pid = _dead_pid()
    mark_hold_ended(_record(pid), "released")
    assert read_hold_records() == []
    assert hold_record_path(pid).exists()
    assert take_hold_end(pid) == "released"
    assert not hold_record_path(pid).exists()
    assert take_hold_end(pid) is None


def test_a_marked_record_of_a_process_long_gone_is_removed(home: Path) -> None:
    pid = _dead_pid()
    mark_hold_ended(_record(pid), "lowered")
    old = hold.time.time() - hold.ENDED_KEEP_S - 5
    os.utime(hold_record_path(pid), (old, old))
    assert read_hold_records() == []
    assert not hold_record_path(pid).exists()


def test_a_driver_that_died_holding_left_no_end(home: Path) -> None:
    pid = _dead_pid()
    write_hold_record(_record(pid))
    assert take_hold_end(pid) is None


def test_a_record_naming_another_computer_or_out_of_schema_is_skipped(home: Path) -> None:
    write_hold_record(_record(os.getpid(), cmd="tcp://192.168.1.20:5999"))
    assert read_hold_records() == []
    assert hold_record_path(os.getpid()).exists()
    folder = hold_dir()
    (folder / "1.json").write_text(json.dumps({"schema": "other", "pid": 1}))
    (folder / "2.json").write_text("not json")
    other = _record(os.getpid()).to_dict()
    # Its file name is not its pid.
    (folder / "3.json").write_text(json.dumps(other))
    assert read_hold_records() == []


@pytest.mark.parametrize("endpoint", [
    "tcp://127.0.0.1:5571", "tcp://localhost:5", "ipc:///run/user/1000/convex-x-cmd-1.sock",
    "tcp://192.168.1.2:5571", "tcp://127.0.0.1:", "tcp://127.0.0.1:123456", "ipc://relative", "ipc:///a b",
    "tcp://0.0.0.0:5571", "", None, 5571,
])
def test_is_local_endpoint_is_serves_rule(endpoint: object) -> None:
    assert is_local_endpoint(endpoint) == is_driver_endpoint(endpoint)


def test_an_unknown_type_needs_no_process(caplog: pytest.LogCaptureFixture) -> None:
    hold._warned_slugs.discard("no_such_robot")
    assert hold_needs_the_process("no_such_robot") is False
    assert hold_needs_the_process("no_such_robot") is False
    assert sum("no_such_robot" in r.getMessage() for r in caplog.records) == 1


def test_the_words_say_the_arm_falls_when_the_process_ends() -> None:
    assert "computer and its driver keep running" in HOLD_WORDS["holding_label"]
    assert "the arm falls" in HOLD_WORDS["holding_label"]
    assert HOLD_WORDS["release_body"] == "The arm will drop. Support it first."
    assert HOLD_WORDS["app_end"].format(slug="x").count("monorobot robot ") == 2
    for words in HOLD_WORDS.values():
        assert "\u2014" not in words
