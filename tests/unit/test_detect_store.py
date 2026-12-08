"""Unit tests for ``monorobot.detect.store``: ``robots.json`` and robot ids."""

from __future__ import annotations

import json
import logging
import stat
from pathlib import Path

import pytest

from monorobot.detect import store as robot_store
from monorobot.detect.store import (
    SCHEMA,
    RobotStore,
    StoredRobot,
    default_robot_name,
    is_robot_id,
    net_robot_id,
    robots_path,
    set_robot_id,
    sim_robot_id,
    usb_robot_id,
)
from monorobot.paths import monorobot_home

pytestmark = pytest.mark.unit

ENTRY_FIELDS = [
    "id", "type", "name", "via", "usb", "port", "host", "net_port", "calibration_id", "rest_pose_deg", "cameras",
    "role_source", "detection", "state", "state_since", "kept", "hold_unknown", "at_rest", "added_at",
    "last_seen_at",
]

USB = {"serial_number": "5B3D050214", "vid": "1a86", "pid": "55d3", "location": "20-1.2"}
DETECTION = {"usb_id": "1a86:55d3", "port": "/dev/cu.usbmodem5B3D0502141", "motors_answered": [1, 2, 3, 4, 5, 6],
             "missing": [], "volts": 12.1, "role": "follower", "rule": "volts"}


def _lefty(**changes) -> StoredRobot:
    fields = dict(
        id="usb-5B3D050214", type="hf_so101_follower", name="Lefty", via="usb", usb=dict(USB),
        port="/dev/cu.usbmodem5B3D0502141", rest_pose_deg=[0, -100, 95, 70, 0],
        cameras=[{"name": "wrist", "index": 1, "unique_id": "0x1420000046d0825", "label": "Arducam"}],
        role_source="probe", detection=dict(DETECTION), state="rest", state_since=1_791_800_000_000,
        added_at=1_791_800_000_000, last_seen_at=1_791_800_000_500,
    )
    fields.update(changes)
    return StoredRobot(**fields)


def _sim(n: int = 1, role: str = "follower") -> StoredRobot:
    return StoredRobot(id=f"sim-{role}-{n}", type=f"sim_so101_{role}", name=f"SO-101 {role}", via="sim")


def test_usb_ids_follow_the_board() -> None:
    assert usb_robot_id("5B3D050214") == "usb-5B3D050214"
    assert usb_robot_id("  5B3D050214 ", "20-1.2") == "usb-5B3D050214"
    assert usb_robot_id(None, "20-1.2") == "usb-loc-20-1-2"
    assert usb_robot_id("", "20-1.2") == "usb-loc-20-1-2"
    with pytest.raises(ValueError, match="serial number"):
        usb_robot_id(None, None)
    with pytest.raises(ValueError):
        usb_robot_id("  ", "")


def test_ids_keep_only_safe_characters_and_64_at_most() -> None:
    assert usb_robot_id("AB/12:cd ef.9") == "usb-AB-12-cd-ef-9"
    assert usb_robot_id("../../etc") == "usb-------etc"
    long = usb_robot_id("X" * 100)
    assert len(long) == 64 and long.startswith("usb-XXX")
    assert net_robot_id("192.168.1.40") == "net-192-168-1-40"
    assert net_robot_id(" Go2.Local ") == "net-go2-local"
    with pytest.raises(ValueError):
        net_robot_id("  ")
    for made in ("usb-AB-12-cd-ef-9", long, net_robot_id("pepper.local"), usb_robot_id("é", None)):
        assert is_robot_id(made), made
    assert not is_robot_id("usb-a/b") and not is_robot_id("") and not is_robot_id(None)


def test_sim_ids_take_the_smallest_free_number() -> None:
    assert sim_robot_id("follower", []) == "sim-follower-1"
    assert sim_robot_id("follower", ["sim-follower-1", "sim-follower-3"]) == "sim-follower-2"
    assert sim_robot_id("leader", ["sim-follower-1"]) == "sim-leader-1"
    with pytest.raises(ValueError, match="follower or a leader"):
        sim_robot_id("pilot", [])


def test_default_names_come_from_the_types_table() -> None:
    assert default_robot_name("hf_so101_follower") == "SO-101 follower"
    assert default_robot_name("hf_so101_leader") == "SO-101 leader"
    assert default_robot_name("sim_so101_follower") == "SO-101 follower"
    assert default_robot_name("softbank_pepper") == "Pepper"
    assert default_robot_name("@file:./my_arm.py") == "Robot"


def test_an_entry_is_written_in_its_documented_shape_and_order() -> None:
    data = _lefty().to_dict()
    assert list(data) == ENTRY_FIELDS
    assert data["calibration_id"] == "usb-5B3D050214"
    assert data["host"] is None and data["net_port"] is None and data["kept"] is False
    assert StoredRobot.from_dict(data) == _lefty()


def test_a_simulated_robot_has_no_usb_port_or_host() -> None:
    robot = StoredRobot(id="sim-follower-1", type="sim_so101_follower", name="SO-101 follower", via="sim",
                        usb=dict(USB), port="/dev/cu.x", host="h")
    assert (robot.usb, robot.port, robot.host) == (None, None, None)


def test_the_stored_state_is_pessimistic() -> None:
    data = _lefty().to_dict()
    for unknown in ("running", "", None):
        data["state"] = unknown
        assert StoredRobot.from_dict(data).state == "holding"
    del data["state"]
    assert StoredRobot.from_dict(data).state == "holding"


def test_hold_unknown_keeps_why_and_any_other_state_drops_it() -> None:
    why = {"reason": "motors_unreachable", "run_id": "r_0123456789ab", "job_id": None}
    robot = _lefty(state="hold_unknown", hold_unknown=dict(why))
    again = StoredRobot.from_dict(robot.to_dict())
    assert (again.state, again.hold_unknown) == ("hold_unknown", why)
    bare = StoredRobot.from_dict(_lefty().to_dict() | {"state": "hold_unknown", "hold_unknown": "junk"})
    assert bare.hold_unknown == {"reason": "motors_unreachable", "run_id": None, "job_id": None}
    assert StoredRobot.from_dict(robot.to_dict() | {"state": "rest"}).hold_unknown is None
    assert _lefty(state="holding", hold_unknown=dict(why)).hold_unknown is None


def test_at_rest_round_trips_while_holding(tmp_path: Path) -> None:
    robot = _lefty(state="holding", at_rest=True)
    assert robot.to_dict()["at_rest"] is True
    assert StoredRobot.from_dict(robot.to_dict()) == robot
    store = RobotStore(tmp_path / "robots.json")
    store.put(robot)
    again = RobotStore(tmp_path / "robots.json").get(robot.id)
    assert again is not None and (again.state, again.at_rest) == ("holding", True)
    # Written by an engine that knew no at_rest: not folded.
    data = robot.to_dict()
    del data["at_rest"]
    assert StoredRobot.from_dict(data).at_rest is False


@pytest.mark.parametrize("state", ["rest", "hold_unknown"])
def test_at_rest_is_false_outside_holding(state: str) -> None:
    assert _lefty(state=state, at_rest=True).at_rest is False
    assert StoredRobot.from_dict(_lefty().to_dict() | {"state": state, "at_rest": True}).at_rest is False


def test_at_rest_is_true_only_when_it_says_true() -> None:
    for junk in ("yes", 1, "true", None, {}):
        data = _lefty(state="holding").to_dict() | {"at_rest": junk}
        assert StoredRobot.from_dict(data).at_rest is False, junk
    # An unknown stored state reads as holding, but nothing then says it is folded.
    assert StoredRobot.from_dict(_lefty().to_dict() | {"state": "running", "at_rest": True}).at_rest is False


def test_a_change_of_state_clears_at_rest() -> None:
    store = RobotStore()
    store.put(_lefty(state="holding", at_rest=True))
    assert store.update("usb-5B3D050214", name="Righty").at_rest is True     # no state given: kept
    assert store.update("usb-5B3D050214", state="holding").at_rest is False  # a run that held again
    store.update("usb-5B3D050214", state="holding", at_rest=True)
    assert store.update("usb-5B3D050214", state="rest").at_rest is False     # put down
    assert store.update("usb-5B3D050214", state="rest", at_rest=True).at_rest is False
    assert RobotStore().get("usb-5B3D050214").at_rest is False


def test_fields_a_newer_engine_wrote_are_kept() -> None:
    data = _lefty().to_dict() | {"future_field": {"x": 1}}
    again = StoredRobot.from_dict(data).to_dict()
    assert again["future_field"] == {"x": 1}
    assert list(again)[: len(ENTRY_FIELDS)] == ENTRY_FIELDS


@pytest.mark.parametrize("changes, why", [
    ({"id": "usb-a/b"}, "robot id"),
    ({"via": "bluetooth"}, "via"),
    ({"role_source": "guess"}, "role_source"),
    ({"name": "  "}, "name"),
    ({"net_port": 70000}, "net_port"),
])
def test_a_bad_entry_says_why(changes: dict, why: str) -> None:
    with pytest.raises(ValueError, match=why):
        StoredRobot.from_dict(_lefty().to_dict() | changes)


def test_a_bad_calibration_id_falls_back_to_the_robot_id() -> None:
    assert StoredRobot.from_dict(_lefty().to_dict() | {"calibration_id": "../x"}).calibration_id == "usb-5B3D050214"


def test_the_store_lives_in_the_engine_home() -> None:
    assert robots_path() == monorobot_home() / "robots.json"
    assert RobotStore().path == robots_path()


def test_round_trip_through_the_file(tmp_path: Path) -> None:
    store = RobotStore()
    store.put(_lefty())
    store.put(_sim(1))
    store.put(_lefty(name="Lefty 2"))

    path = robots_path()
    raw = json.loads(path.read_text())
    assert raw["schema"] == SCHEMA
    assert [r["id"] for r in raw["robots"]] == ["usb-5B3D050214", "sim-follower-1"]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not [p for p in path.parent.iterdir() if p.name.endswith(".tmp")]

    again = RobotStore()
    assert [r.to_dict() for r in again.list()] == [_lefty(name="Lefty 2").to_dict(), _sim(1).to_dict()]
    assert "usb-5B3D050214" in again and len(again) == 2


def test_robots_handed_out_are_copies() -> None:
    store = RobotStore()
    store.put(_lefty())
    robot = store.get("usb-5B3D050214")
    assert robot is not None
    robot.name = "Changed"
    robot.cameras.append({"name": "top", "index": 2, "unique_id": None, "label": ""})
    assert store.get("usb-5B3D050214") == _lefty()


def test_update_and_remove() -> None:
    store = RobotStore()
    store.put(_lefty())
    updated = store.update("usb-5B3D050214", name="Righty", state="holding", kept=True)
    assert (updated.name, updated.state, updated.kept) == ("Righty", "holding", True)
    assert RobotStore().get("usb-5B3D050214") == updated
    with pytest.raises(KeyError):
        store.update("usb-nope", name="x")
    with pytest.raises(ValueError, match="never changes"):
        store.update("usb-5B3D050214", id="usb-other")
    with pytest.raises(ValueError):
        store.update("usb-5B3D050214", via="bluetooth")
    assert store.get("usb-5B3D050214") == updated

    assert store.remove("usb-5B3D050214") == updated
    assert store.remove("usb-5B3D050214") is None
    assert RobotStore().list() == []


def test_sim_ids_are_reused_after_a_removal() -> None:
    store = RobotStore()
    assert store.next_sim_id("follower") == "sim-follower-1"
    store.put(_sim(1))
    store.put(_sim(2))
    assert store.next_sim_id("follower") == "sim-follower-3"
    assert store.next_sim_id("leader") == "sim-leader-1"
    store.remove("sim-follower-1")
    assert store.next_sim_id("follower") == "sim-follower-1"


def test_find_a_board_by_serial_or_by_location() -> None:
    store = RobotStore()
    store.put(_lefty())
    no_serial = StoredRobot(id="usb-loc-20-1-3", type="hf_so101_leader", name="SO-101 leader", via="usb",
                            usb={"serial_number": None, "vid": "1a86", "pid": "7523", "location": "20-1.3"})
    store.put(no_serial)
    assert store.find_usb("5B3D050214").id == "usb-5B3D050214"
    assert store.find_usb("5B3D050214", "9-9").id == "usb-5B3D050214"
    assert store.find_usb(None, "20-1.3").id == "usb-loc-20-1-3"
    assert store.find_usb("OTHER", "20-1.3") is None
    assert store.find_usb(None, None) is None


@pytest.mark.parametrize("content, why", [
    ("{not json", "not JSON"),
    ("[]", "not a JSON object"),
    (json.dumps({"schema": "monorobot-robots/2", "robots": []}), "schema"),
    (json.dumps({"robots": []}), "schema"),
    (json.dumps({"schema": SCHEMA, "robots": {}}), "not a list"),
    (b"\xff\xfe", "can't be read"),
])
def test_an_unreadable_file_is_set_aside(content: str | bytes, why: str, caplog: pytest.LogCaptureFixture) -> None:
    path = robots_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content)
    with caplog.at_level(logging.WARNING, logger="monorobot.detect"):
        store = RobotStore()
    assert store.list() == []
    bad = path.with_name("robots.json.bad")
    assert bad.exists() and not path.exists()
    assert why in caplog.text and "robots.json.bad" in caplog.text

    store.put(_sim(1))
    assert json.loads(path.read_text())["robots"][0]["id"] == "sim-follower-1"
    assert bad.exists()


def test_a_bad_entry_is_skipped_and_the_others_kept(caplog: pytest.LogCaptureFixture) -> None:
    path = robots_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    good = _lefty().to_dict()
    path.write_text(json.dumps({"schema": SCHEMA, "robots": [
        {"id": "usb-a/b", "type": "x", "name": "x", "via": "usb"}, good, dict(good), "nope", _sim(1).to_dict(),
    ]}))
    with caplog.at_level(logging.WARNING, logger="monorobot.detect"):
        store = RobotStore()
    assert store.ids() == ["usb-5B3D050214", "sim-follower-1"]
    assert "skipping robot 1" in caplog.text and "second robot with the id usb-5B3D050214" in caplog.text
    assert not path.with_name("robots.json.bad").exists()


def test_the_file_never_holds_a_token() -> None:
    store = RobotStore()
    store.put(_lefty())
    text = robots_path().read_text()
    assert "token" not in text and "gho_" not in text


def test_the_module_lists_what_it_exports() -> None:
    assert set(robot_store.__all__) <= set(dir(robot_store))


LEFT_USB = {"serial_number": "5B3D050214", "vid": "1a86", "pid": "55d3", "location": "20-1.2"}
RIGHT_USB = {"serial_number": "5A7A017927", "vid": "1a86", "pid": "55d3", "location": "20-1.3"}


def _arms() -> list[dict]:
    return [
        {"setting": "left_port", "port": "/dev/cu.usbmodem5B3D0502141", "usb": dict(LEFT_USB),
         "calibration_id": "usb-5B3D050214"},
        {"setting": "right_port", "port": "/dev/cu.usbmodem5A7A0179271", "usb": dict(RIGHT_USB),
         "calibration_id": "usb-5A7A017927"},
    ]


def _pair(**changes) -> StoredRobot:
    fields = dict(id="usb-set-5B3D050214", type="hf_so101_bimanual", name="SO-101 bimanual", via="usb",
                  devices=_arms(), state_since=1_791_800_000_000, added_at=1_791_800_000_000)
    fields.update(changes)
    return StoredRobot(**fields)


def test_set_ids_follow_the_left_board_and_never_exceed_64() -> None:
    assert set_robot_id("5B3D050214") == "usb-set-5B3D050214"
    assert set_robot_id(None, "20-1.2") == "usb-set-loc-20-1-2"
    assert len(set_robot_id("x" * 100)) == 64
    with pytest.raises(ValueError):
        set_robot_id(None, None)


def test_a_set_round_trips_through_the_file() -> None:
    store = RobotStore()
    store.put(_pair())
    raw = json.loads(robots_path().read_text())["robots"][0]
    assert list(raw) == [*ENTRY_FIELDS, "devices"]
    assert (raw["port"], raw["usb"], raw["devices"]) == (None, None, _arms())
    again = RobotStore().get("usb-set-5B3D050214")
    assert again is not None and again == _pair() and again.is_set
    assert again.device("right_port")["calibration_id"] == "usb-5A7A017927"
    assert again.device("middle_port") is None


def test_an_older_file_loads_and_saves_unchanged() -> None:
    """A robot with one board writes no devices key: the file stays as an older engine wrote it."""
    path = robots_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lefty = _lefty(rest_pose_deg=[0.0, -100.0, 95.0, 70.0, 0.0])
    text = json.dumps({"schema": SCHEMA, "robots": [lefty.to_dict(), _sim(1).to_dict()]}, indent=1) + "\n"
    path.write_text(text)
    store = RobotStore()
    assert [r.devices for r in store.list()] == [None, None]
    store.save()
    assert path.read_text() == text


def test_an_unknown_key_of_an_arm_is_kept() -> None:
    arms = _arms()
    arms[0]["future"] = {"x": 1}
    again = StoredRobot.from_dict(_pair(devices=arms).to_dict()).to_dict()
    assert again["devices"][0]["future"] == {"x": 1}
    assert list(again["devices"][0])[:4] == ["setting", "port", "usb", "calibration_id"]


def _bad(change) -> list[dict]:
    arms = _arms()
    change(arms)
    return arms


@pytest.mark.parametrize("data, why", [
    ({"via": "sim", "type": "hf_so101_bimanual"}, "only a robot added by USB"),
    ({"via": "address"}, "only a robot added by USB"),
    ({"port": "/dev/cu.x"}, "not in port and usb"),
    ({"usb": dict(LEFT_USB)}, "not in port and usb"),
    ({"type": "hf_so101_follower"}, "one device"),
    ({"type": "no_such_type"}, "one device"),
    ({"devices": "left"}, "a list of objects"),
    ({"devices": _bad(lambda a: a.reverse())}, "in that order"),
    ({"devices": _bad(lambda a: a.pop())}, "in that order"),
    ({"devices": _bad(lambda a: a.append(dict(a[0])))}, "in that order"),
    ({"devices": _bad(lambda a: a[1].update(setting="left_port"))}, "in that order"),
    ({"devices": _bad(lambda a: a[1].update(usb=dict(LEFT_USB)))}, "one board"),
    ({"devices": _bad(lambda a: a[1].update(usb={"serial_number": None, "location": None}))}, "no serial"),
    ({"devices": _bad(lambda a: a[1].pop("usb"))}, "needs its board"),
    ({"devices": _bad(lambda a: a[0].update(calibration_id="../x"))}, "robot id"),
    ({"devices": _bad(lambda a: a[0].update(port=7))}, "port must be a string"),
])
def test_a_bad_set_is_refused(data: dict, why: str) -> None:
    with pytest.raises(ValueError, match=why):
        StoredRobot.from_dict(_pair().to_dict() | data)


def test_a_bad_set_in_the_file_is_skipped_and_the_others_kept(caplog: pytest.LogCaptureFixture) -> None:
    path = robots_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    bad = _pair().to_dict() | {"devices": _bad(lambda a: a[1].update(usb=dict(LEFT_USB)))}
    path.write_text(json.dumps({"schema": SCHEMA, "robots": [bad, _lefty().to_dict()]}))
    with caplog.at_level(logging.WARNING, logger="monorobot.detect"):
        store = RobotStore()
    assert store.ids() == ["usb-5B3D050214"]
    assert "skipping robot 1" in caplog.text and "two arms name one board" in caplog.text


def test_either_board_of_a_set_finds_the_set_before_a_single_still_listed() -> None:
    store = RobotStore()
    store.put(_lefty())                      # left behind by an older engine that found the arm again
    store.put(_pair())
    assert store.find_usb("5B3D050214").id == "usb-set-5B3D050214"
    assert store.find_usb("5A7A017927", "9-9").id == "usb-set-5B3D050214"
    assert store.board_of("usb-set-5B3D050214", "5A7A017927") == "right_port"
    assert store.board_of("usb-set-5B3D050214", "5B3D050214") == "left_port"
    assert store.board_of("usb-set-5B3D050214", "OTHER") is None
    assert store.board_of("usb-5B3D050214", "5B3D050214") is None          # a single has no arms
    assert store.set_claiming(store.get("usb-5B3D050214")).id == "usb-set-5B3D050214"
    assert store.set_claiming(store.get("usb-set-5B3D050214")) is None
    store.remove("usb-set-5B3D050214")
    assert store.find_usb("5B3D050214").id == "usb-5B3D050214"
    assert store.set_claiming(store.get("usb-5B3D050214")) is None


def test_a_set_board_with_no_serial_is_found_by_its_place() -> None:
    arms = _arms()
    arms[1]["usb"] = {"serial_number": None, "vid": "1a86", "pid": "7523", "location": "20-1.4"}
    store = RobotStore()
    store.put(_pair(devices=arms))
    assert store.find_usb(None, "20-1.4").id == "usb-set-5B3D050214"
    assert store.board_of("usb-set-5B3D050214", None, "20-1.4") == "right_port"
    assert store.find_usb(None, "20-1.2") is None          # the left board is known by its serial number
