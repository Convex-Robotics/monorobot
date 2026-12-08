"""Serve offers a Lower only to a holding row that has one (its row's ``lower``). Any other holding row gets a clean
``409 no_park`` that says what to do, and no job. The helper's command line has a shape per kind of arm, and the
job's words follow the row's ``lower``."""

from __future__ import annotations

import inspect
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from monorobot.detect.store import StoredRobot
from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal import registry
from monorobot.serve import park
from monorobot.serve.api import ApiError
from monorobot.serve.driver_python import DriverMissing
from monorobot.serve.park import FOLD_TIMEOUT_S, ParkService, helper_argv, most_s_wait, offers_lower_and_release
from tests.unit.test_lower_rows import LOWERED_ONE_ARM_AT_A_TIME

pytestmark = pytest.mark.unit

TOY = "toy_holding_arm"


class _ToyArm:
    def __init__(self, port: str, robot_id: str = TOY) -> None:
        self.port = port


class _ToyArmThatTakesOver:
    def __init__(self, port: str, robot_id: str = TOY, connect_mode: str = "configure") -> None:
        self.port = port


class _Robots:
    def __init__(self, robot: StoredRobot) -> None:
        self.robot = robot
        self.claims = threading.Lock()
        self.store = types.SimpleNamespace(list=lambda: [robot], get=lambda _id: robot)
        self.refreshed: list[str] = []

    def get(self, robot_id: str) -> StoredRobot | None:
        return self.robot if robot_id == self.robot.id else None

    def payload(self, robot_id: str) -> dict[str, Any] | None:
        return {"state": "holding", "connected": True} if robot_id == self.robot.id else None

    def unknown(self, robot_id: str) -> ApiError:
        return ApiError(404, "robot_unknown", "unknown", robot_id)

    def refuse_sim_only(self, robot_id: str) -> None:
        return None

    def serve_use(self, robot_id: str) -> None:
        return None

    def refresh(self, robot_id: str) -> None:
        self.refreshed.append(robot_id)


class _Jobs:
    def __init__(self) -> None:
        self.started: list[tuple[str, str]] = []

    def start(self, kind: str, target: str, work: Any, **kwargs: Any) -> Any:
        self.started.append((kind, target))
        return types.SimpleNamespace(id="job-1")


def _toy_row(**changes: Any) -> types.SimpleNamespace:
    return types.SimpleNamespace(**{"slug": TOY, "name": "Toy arm", "family": "toy", "stop_effect": "holds",
                                    "lower": None, **changes})


@pytest.fixture
def toy(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    world: dict[str, Any] = {"cls": _ToyArm}
    real = registry.get_adapter_class

    def get_adapter_class(slug: str) -> type:
        return world["cls"] if slug == TOY else real(slug)

    monkeypatch.setattr(registry, "get_adapter_class", get_adapter_class)
    monkeypatch.setattr(park, "robot_type", lambda slug: _toy_row() if slug == TOY else None)
    return world


def _service(holds: Any = None) -> tuple[ParkService, _Robots, _Jobs]:
    robot = StoredRobot(id="usb-TOY1", type=TOY, name="Bench arm", via="usb", port="/dev/cu.toy")
    robots, jobs = _Robots(robot), _Jobs()
    service = ParkService(robots, jobs, holds=(lambda: holds) if holds is not None else None)  # type: ignore[arg-type]
    service.helper_python = lambda robot, family: None  # type: ignore[method-assign]
    return service, robots, jobs


def test_a_holding_row_with_no_lower_gets_a_clean_no_park(toy: dict[str, Any]) -> None:
    toy["cls"] = _ToyArmThatTakesOver
    service, _robots, jobs = _service()
    with pytest.raises(ApiError) as refused:
        service.start("usb-TOY1")
    err = refused.value
    assert (err.status, err.code, err.info) == (409, "no_park", {"robot_id": "usb-TOY1"})
    assert err.message == ("Toy arm has no lower-and-release yet: stop the app, support the arm, then switch it "
                           "off.")
    assert "has no lower" in err.detail
    assert jobs.started == []


@pytest.mark.parametrize("kind", ["release", "hold"])
def test_a_holding_row_with_a_lower_goes_on_to_the_helper(toy: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
                                                         kind: str) -> None:
    monkeypatch.setattr(park, "robot_type", lambda slug: _toy_row(lower=kind) if slug == TOY else None)
    service, _robots, jobs = _service()
    # DriverMissing means the check passed and the helper's Python was looked for.
    with pytest.raises(DriverMissing):
        service.start("usb-TOY1")
    assert jobs.started == []


def test_a_driver_that_holds_the_arm_itself_is_lowered_by_it(toy: dict[str, Any],
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    held = types.SimpleNamespace(ending=False)
    keeper = types.SimpleNamespace(held=lambda robot_id: held)
    monkeypatch.setattr(ParkService, "_held_work", lambda self, robot, h, k: (lambda ctx: {}))
    service, _robots, jobs = _service(holds=keeper)
    assert service.start("usb-TOY1").id == "job-1"
    assert jobs.started == [("park", "usb-TOY1")]


def test_a_row_that_does_not_hold_still_has_nothing_to_lower(toy: dict[str, Any],
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(park, "robot_type", lambda slug: _toy_row(stop_effect="released") if slug == TOY else None)
    with pytest.raises(ApiError, match="has nothing to lower"):
        _service()[0].start("usb-TOY1")


def test_the_offer_follows_the_row_not_the_driver(toy: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    toy["cls"] = _ToyArmThatTakesOver
    assert offers_lower_and_release(TOY) is False
    for kind in ("release", "hold"):
        monkeypatch.setattr(park, "robot_type", lambda slug, kind=kind: _toy_row(lower=kind) if slug == TOY else None)
        toy["cls"] = _ToyArm
        assert offers_lower_and_release(TOY) is True
    assert offers_lower_and_release("no_such_type") is False


def test_a_driver_serve_cannot_import_is_offered(toy: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(slug: str) -> type:
        raise AssertionError("serve reads the table only")

    monkeypatch.setattr(registry, "get_adapter_class", broken)
    monkeypatch.setattr(park, "robot_type", lambda slug: _toy_row(lower="release") if slug == TOY else None)
    assert offers_lower_and_release(TOY) is True


@pytest.mark.parametrize("slug", sorted(slug for slug, row in ROBOT_TYPES.items() if row.stop_effect == "holds"))
def test_every_built_in_holding_row_is_offered_only_when_its_row_has_a_lower(slug: str) -> None:
    assert offers_lower_and_release(slug) is (ROBOT_TYPES[slug].lower is not None)


@pytest.mark.parametrize("slug", sorted(slug for slug, row in ROBOT_TYPES.items() if row.stop_effect == "holds"))
def test_a_holding_row_whose_class_has_no_lower_keeps_the_offer_it_had(slug: str) -> None:
    try:
        cls = registry.get_adapter_class(slug)
    except ImportError as error:
        pytest.skip(f"this Python can't import {slug}'s driver: {error}")
    if getattr(cls, "LOWER", None) is not None or slug in LOWERED_ONE_ARM_AT_A_TIME:
        return
    assert offers_lower_and_release(slug) is ("connect_mode" in inspect.signature(cls).parameters)


def test_the_arms_of_today_that_take_over_are_still_offered() -> None:
    for slug in ("hf_so101_follower", "hf_so100_follower", "sim_so101_follower"):
        assert offers_lower_and_release(slug) is True, slug


PYTHON = Path("/opt/env/bin/python")
HEAD = [str(PYTHON), "-P", "-m", "monorobot", "robot", "park"]


@pytest.fixture
def toys(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.robots import lower_toys

    lower_toys.install(monkeypatch)


def _so101(**changes: Any) -> StoredRobot:
    fields: dict[str, Any] = dict(id="usb-5B3D050214", type="hf_so101_follower", name="Lefty", via="usb",
                                  port="/dev/cu.usbmodem5B3D0502141", calibration_id="my_arm",
                                  rest_pose_deg=[0.5, -96.0, 95.0, -90.0, 1.0])
    fields.update(changes)
    return StoredRobot(**fields)


def test_an_so101_gets_todays_command_line_to_the_byte(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    arm = _so101()
    assert helper_argv(PYTHON, arm, [arm]) == [
        *HEAD, "hf_so101_follower", "--port", "/dev/cu.usbmodem5B3D0502141", "--robot-id", "my_arm", "--json",
        "--rest-pose=0.5,-96.0,95.0,-90.0,1.0", "--kwarg=use_default_calibration=true",
    ]
    bare = _so101(rest_pose_deg=None, type="hf_so100_follower")
    assert helper_argv(PYTHON, bare, [bare]) == [
        *HEAD, "hf_so100_follower", "--port", "/dev/cu.usbmodem5B3D0502141", "--robot-id", "my_arm", "--json",
        "--kwarg=use_default_calibration=true",
    ]


def test_another_usb_arm_gets_its_port_and_id_only(toys: None) -> None:
    from tests.robots.lower_toys import RELEASE

    arm = StoredRobot(id="usb-TOY1", type=RELEASE, name="Bench arm", via="usb", port="/dev/cu.toy",
                      calibration_id="not_sent", rest_pose_deg=[1.0, 2.0, 3.0])
    assert helper_argv(PYTHON, arm, [arm]) == [*HEAD, RELEASE, "--port", "/dev/cu.toy", "--robot-id", "usb-TOY1",
                                               "--json"]


@pytest.mark.parametrize("host", ["192.168.1.2", "kinova.local"])
def test_an_arm_added_by_its_address_gets_its_host_and_no_port(toys: None, host: str) -> None:
    from monorobot.cli.robot import _parse_kwargs
    from tests.robots.lower_toys import HOLD

    arm = StoredRobot(id="net-toy", type=HOLD, name="Desk arm", via="address", host=host, role_source="type")
    argv = helper_argv(PYTHON, arm, [arm])
    assert argv[:-1] == [*HEAD, HOLD, "--robot-id", "net-toy", "--json"]
    assert "--port" not in argv
    assert _parse_kwargs([argv[-1].removeprefix("--kwarg=")]) == {"host": host}
    assert _parse_kwargs([f"host={host}"]) == {"host": host}


def test_an_arm_added_by_its_address_is_not_offline_for_want_of_a_port(
    toys: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.robots.lower_toys import HOLD

    robot = StoredRobot(id="net-toy", type=HOLD, name="Desk arm", via="address", host="192.168.1.2",
                        role_source="type")
    robots, jobs = _Robots(robot), _Jobs()
    service = ParkService(robots, jobs)  # type: ignore[arg-type]
    asked: list[str] = []
    service.helper_python = lambda robot, family: asked.append(family)  # type: ignore[method-assign,func-returns-value]
    # DriverMissing means the offline check passed and the helper's Python was looked for.
    with pytest.raises(DriverMissing):
        service.start("net-toy")
    assert asked == ["lower_toys"]
    hostless = StoredRobot(id="net-toy", type=HOLD, name="Desk arm", via="address", host=None, role_source="type")
    robots.robot = hostless
    with pytest.raises(ApiError) as refused:
        service.start("net-toy")
    assert refused.value.code == "robot_offline"


def test_a_usb_arm_with_no_port_is_still_offline(toys: None) -> None:
    from tests.robots.lower_toys import RELEASE

    robot = StoredRobot(id="usb-TOY1", type=RELEASE, name="Bench arm", via="usb", port=None)
    service = ParkService(_Robots(robot), _Jobs())  # type: ignore[arg-type]
    with pytest.raises(ApiError) as refused:
        service.start("usb-TOY1")
    assert refused.value.code == "robot_offline"


@pytest.mark.parametrize(("event", "wait"), [
    ({"event": "lowering"}, FOLD_TIMEOUT_S),
    ({"event": "lowering", "most_s": 5.0}, FOLD_TIMEOUT_S),
    ({"event": "lowering", "most_s": 50}, 60.0),
    ({"event": "lowering", "most_s": 300}, 310.0),
    ({"event": "lowering", "most_s": 301}, FOLD_TIMEOUT_S),
    ({"event": "lowering", "most_s": 0.5}, FOLD_TIMEOUT_S),
    ({"event": "lowering", "most_s": True}, FOLD_TIMEOUT_S),
    ({"event": "lowering", "most_s": "120"}, FOLD_TIMEOUT_S),
    ({"event": "lowering", "most_s": float("nan")}, FOLD_TIMEOUT_S),
])
def test_most_s_lengthens_the_wait_only_within_its_range(event: dict[str, Any], wait: float) -> None:
    assert most_s_wait(event) == wait


class _Ctx:
    id = "job-1"

    def __init__(self) -> None:
        self.steps: list[tuple[str, str]] = []
        self.lines: list[str] = []

    def step(self, name: str, message: str = "") -> None:
        self.steps.append((name, message))

    def log(self, line: str) -> None:
        self.lines.append(line)

    def check(self) -> None:
        return None


class _Store:
    def __init__(self, robot: StoredRobot) -> None:
        self.robot = robot

    def get(self, robot_id: str) -> StoredRobot | None:
        return self.robot if robot_id == self.robot.id else None

    def list(self) -> list[StoredRobot]:
        return [self.robot]

    def update(self, robot_id: str, **changes: Any) -> StoredRobot:
        data = self.robot.to_dict()
        if "state" in changes and "at_rest" not in changes:
            data["at_rest"] = False
        data.update(changes)
        self.robot = StoredRobot.from_dict(data)
        return self.robot


_HELPER_ERROR = park._Helper._error


def _scripted(events: list[dict[str, Any]], waits: list[float]) -> type:
    class Helper:
        stopped_limp = False

        def __init__(self, argv: list[str], ctx: Any, robot: StoredRobot, *, on_connected: Any) -> None:
            self._events = list(events)
            self._on_connected = on_connected

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def expect(self, *names: str, timeout: float) -> dict[str, Any]:
            waits.append(timeout)
            event = self._events.pop(0)
            if event["event"] == "error":
                raise _HELPER_ERROR(types.SimpleNamespace(_robot=types.SimpleNamespace(
                    id="usb-TOY1", name="Bench arm"), _motors_were_silent=lambda: False), event)
            assert event["event"] in names, (event, names)
            if event["event"] == "connected":
                self._on_connected()
            return event

        def wait_exit(self, said: str = "released") -> None:
            return None

    return Helper


def _job(monkeypatch: pytest.MonkeyPatch, robot: StoredRobot, events: list[dict[str, Any]]) -> tuple[
    Any, _Ctx, _Store, list[float],
]:
    waits: list[float] = []
    monkeypatch.setattr(park, "_Helper", _scripted(events, waits))
    store = _Store(robot)
    robots = types.SimpleNamespace(store=store)
    service = ParkService(robots, _Jobs())  # type: ignore[arg-type]
    ctx = _Ctx()
    return service._helper_work(robot, ["python"])(ctx), ctx, store, waits


def _toy_arm(slug: str) -> StoredRobot:
    from tests.robots.lower_toys import HOLD

    if slug == HOLD:
        return StoredRobot(id="usb-TOY1", type=slug, name="Bench arm", via="address", host="192.168.1.2",
                           role_source="type", state="rest", kept=True)
    return StoredRobot(id="usb-TOY1", type=slug, name="Bench arm", via="usb", port="/dev/cu.toy", state="rest",
                       kept=True)


def test_the_words_of_a_release_lower_outside_the_so101_family(toys: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.robots.lower_toys import RELEASE

    result, ctx, store, waits = _job(monkeypatch, _toy_arm(RELEASE), [
        {"event": "connected"}, {"event": "lowering", "most_s": 50.0}, {"event": "released"},
    ])
    assert ctx.steps == [("connect", "Taking over the arm as it holds"),
                         ("lower", "Lowering the arm to its rest pose"),
                         ("release", "At rest, torque off. It may settle a little.")]
    assert result == {"robot_id": "usb-TOY1"}
    assert (store.robot.state, store.robot.at_rest, store.robot.kept) == ("rest", False, False)
    assert waits[-1] == 60.0


def test_the_words_of_a_hold_lower(toys: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.robots.lower_toys import HOLD

    result, ctx, store, _waits = _job(monkeypatch, _toy_arm(HOLD), [
        {"event": "connected"}, {"event": "lowering", "most_s": 5.0}, {"event": "lowered"},
    ])
    assert ctx.steps == [("connect", "Reaching the arm's controller"),
                         ("lower", "Lowering the arm to its rest pose"),
                         ("release", "Lowered. Its controller holds it while it has power.")]
    assert result == {"robot_id": "usb-TOY1", "held_by": "controller"}
    assert (store.robot.state, store.robot.at_rest, store.robot.kept) == ("holding", True, False)


def test_the_words_of_an_so101_lower_are_todays(monkeypatch: pytest.MonkeyPatch) -> None:
    result, ctx, store, waits = _job(monkeypatch, _so101(state="rest"), [
        {"event": "connected"}, {"event": "lowering"}, {"event": "released"},
    ])
    assert ctx.steps == [("connect", "Taking over the arm as it holds"),
                         ("lower", "Lowering the arm to its rest pose"),
                         ("release", "At rest, torque off")]
    assert result == {"robot_id": "usb-5B3D050214"}
    assert store.robot.state == "rest"
    assert waits[-1] == FOLD_TIMEOUT_S


def test_a_partly_released_arm_is_stored_hold_unknown(toys: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.robots.lower_toys import RELEASE

    waits: list[float] = []
    monkeypatch.setattr(park, "_Helper", _scripted([
        {"event": "connected"}, {"event": "lowering", "most_s": 5.0},
        {"event": "error", "code": "partly_released", "message": "some of its motors stayed on"},
    ], waits))
    store = _Store(_toy_arm(RELEASE))
    service = ParkService(types.SimpleNamespace(store=store), _Jobs())  # type: ignore[arg-type]
    with pytest.raises(ApiError) as failed:
        service._helper_work(store.robot, ["python"])(_Ctx())
    assert store.robot.state == "hold_unknown"
    assert store.robot.hold_unknown == {"reason": "partly_released", "run_id": None, "job_id": "job-1"}
    err = failed.value
    assert (err.status, err.code, err.info) == (409, "partly_released", {"robot_id": "usb-TOY1"})
    assert err.message == "Some of Bench arm's servos may still hold. Support the arm, then switch its power off."
    assert err.detail == "some of its motors stayed on"


def test_motors_that_stop_answering_mid_lower_are_stored_hold_unknown(
    toys: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.robots.lower_toys import RELEASE

    waits: list[float] = []
    monkeypatch.setattr(park, "_Helper", _scripted([
        {"event": "connected"}, {"event": "lowering", "most_s": 5.0},
        {"event": "error", "code": "motors_unreachable", "message": "its motors stopped answering"},
    ], waits))
    store = _Store(_toy_arm(RELEASE))
    service = ParkService(types.SimpleNamespace(store=store), _Jobs())  # type: ignore[arg-type]
    with pytest.raises(ApiError, match="motors"):
        service._helper_work(store.robot, ["python"])(_Ctx())
    assert store.robot.state == "hold_unknown"
    assert store.robot.hold_unknown == {"reason": "motors_unreachable", "run_id": None, "job_id": "job-1"}


BLOCKED = "The way to its sleep pose passes too close to the table, so it holds where it is."
REFUSED = "Another program is connected to the arm. Close it, then try again."


def _failed(monkeypatch: pytest.MonkeyPatch, robot: StoredRobot, events: list[dict[str, Any]]) -> tuple[
    BaseException, _Store,
]:
    monkeypatch.setattr(park, "_Helper", _scripted(events, []))
    store = _Store(robot)
    service = ParkService(types.SimpleNamespace(store=store), _Jobs())  # type: ignore[arg-type]
    with pytest.raises(Exception) as failed:
        service._helper_work(store.robot, ["python"])(_Ctx())
    return failed.value, store


def test_a_drivers_reason_for_not_lowering_reaches_the_jobs_error_in_info(toys: None,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.serve.errors import INTERNAL_MESSAGE, api_error_for
    from tests.robots.lower_toys import RELEASE

    err, store = _failed(monkeypatch, _toy_arm(RELEASE), [
        {"event": "connected"}, {"event": "lowering", "most_s": 5.0},
        {"event": "error", "code": "holding", "message": BLOCKED, "lower_words": BLOCKED},
    ])
    assert isinstance(err, ApiError)
    before = api_error_for(park.ParkFailed(BLOCKED))
    assert (err.status, err.code, err.message, err.detail) == (before.status, before.code, before.message,
                                                               before.detail)
    assert (err.status, err.code, err.message, err.detail) == (500, "internal", INTERNAL_MESSAGE,
                                                               f"ParkFailed: {BLOCKED}")
    assert err.info == {"robot_id": "usb-TOY1", "lower_words": BLOCKED}
    assert store.robot.state == "holding"


def test_a_lower_that_failed_with_the_helpers_own_words_has_no_such_field(toys: None,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.hal.park import HOLDING_WORDS
    from monorobot.serve.errors import api_error_for
    from tests.robots.lower_toys import RELEASE

    err, _store = _failed(monkeypatch, _toy_arm(RELEASE), [
        {"event": "connected"}, {"event": "lowering", "most_s": 5.0},
        {"event": "error", "code": "holding", "message": HOLDING_WORDS},
    ])
    assert isinstance(err, park.ParkFailed) and _said(err) is None
    mapped = api_error_for(err)
    assert (mapped.code, mapped.detail, mapped.info) == ("internal", f"ParkFailed: {HOLDING_WORDS}", None)


def test_a_driver_that_said_why_it_could_not_connect_is_still_offline_with_its_reason_in_info(
    toys: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.robots.lower_toys import HOLD

    err, store = _failed(monkeypatch, _toy_arm(HOLD), [
        {"event": "error", "code": "connect_failed", "message": REFUSED, "lower_words": REFUSED},
    ])
    assert isinstance(err, ApiError)
    assert (err.status, err.code, err.message, err.detail) == (
        409, "robot_offline", "Bench arm is offline. Plug it in and switch on its power.", REFUSED)
    assert err.info == {"robot_id": "usb-TOY1", "lower_words": REFUSED}
    assert store.robot.state == "rest"


def _helper_error(event: dict[str, Any], *, silent: bool = False) -> Exception:
    robot = StoredRobot(id="usb-TOY1", type="hf_so101_follower", name="Bench arm", via="usb", port="/dev/cu.toy")
    return _HELPER_ERROR(types.SimpleNamespace(_robot=robot, _motors_were_silent=lambda: silent), event)


def _said(error: Exception) -> Any:
    if isinstance(error, ApiError):
        return (error.info or {}).get("lower_words")
    assert isinstance(error, park.ParkFailed)
    return getattr(error, "lower_words", None)


@pytest.mark.parametrize("event", [
    {"code": "holding", "message": BLOCKED},
    {"code": "holding", "message": BLOCKED, "lower_words": ""},
    {"code": "holding", "message": BLOCKED, "lower_words": "   "},
    {"code": "holding", "message": BLOCKED, "lower_words": None},
    {"code": "holding", "message": BLOCKED, "lower_words": 7},
    {"code": "holding", "message": BLOCKED, "lower_words": [BLOCKED]},
    {"code": "connect_failed", "message": "could not take over toy toy-1; the log says why"},
    {"code": "connect_failed", "message": "RuntimeError: the link broke"},
    {"code": "motors_unreachable", "message": "its motors stopped answering"},
    {"code": "failed", "message": "RuntimeError: the toy broke", "lower_words": "RuntimeError: the toy broke"},
    {"code": "partly_released", "message": "some of its motors stayed on", "lower_words": BLOCKED},
    {"code": "port_busy", "message": "Another program is using the port.", "lower_words": BLOCKED},
    {"code": "port_denied", "message": "permission denied", "lower_words": BLOCKED},
    {"code": "port_gone", "message": "It is not there.", "lower_words": BLOCKED},
    {"code": "sim_only", "message": "only simulated arms are parked", "lower_words": BLOCKED},
    {"code": "bad_request", "message": "unknown robot type", "lower_words": BLOCKED},
    {"code": "made_up", "message": "something else", "lower_words": BLOCKED},
    {"message": "no code at all", "lower_words": BLOCKED},
], ids=lambda event: f"{event.get('code')}-{event.get('lower_words', 'absent')!r:.12}")
def test_nothing_but_a_drivers_reason_is_ever_put_in_lower_words(event: dict[str, Any]) -> None:
    assert _said(_helper_error({"event": "error", **event})) is None


PARTLY_ON = "Some servos have torque on and some do not: support the arm, then switch its power off and on."


def test_a_connect_refused_for_its_motors_carries_the_drivers_reason_and_stores_hold_unknown(
    toys: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.robots.lower_toys import RELEASE

    held = StoredRobot(id="usb-TOY1", type=RELEASE, name="Bench arm", via="usb", port="/dev/cu.toy",
                       state="holding", kept=True)
    err, store = _failed(monkeypatch, held, [
        {"event": "error", "code": "motors_unreachable", "message": PARTLY_ON, "lower_words": PARTLY_ON},
    ])
    assert isinstance(err, ApiError)
    assert (err.status, err.code, err.message, err.detail) == (
        409, "motors_unreachable", "Robot App Store can't reach Bench arm's motors. Check its power supply and its "
                                   "cable.", PARTLY_ON)
    assert err.info == {"robot_id": "usb-TOY1", "lower_words": PARTLY_ON}
    assert store.robot.state == "hold_unknown"
    assert store.robot.hold_unknown == {"reason": "motors_unreachable", "run_id": None, "job_id": "job-1"}


def test_a_connect_failure_read_as_silent_motors_carries_no_reason() -> None:
    """An older environment's helper says only ``connect_failed``; its log names the silent motors."""
    error = _helper_error({"event": "error", "code": "connect_failed", "message": REFUSED, "lower_words": REFUSED},
                          silent=True)
    assert isinstance(error, ApiError) and error.code == "motors_unreachable"
    assert _said(error) is None


def test_a_reason_is_passed_on_as_it_was_said_with_secrets_blanked() -> None:
    assert _said(_helper_error({"event": "error", "code": "holding", "message": BLOCKED,
                                "lower_words": BLOCKED})) == BLOCKED
    token = "ghp_" + "a" * 36
    said = _said(_helper_error({"event": "error", "code": "connect_failed", "message": "x",
                                "lower_words": f"It answered {token}."}))
    assert said == "It answered [token]."


NOT_A_SENTENCE = {
    "two lines": "It holds.\nThe log says why.",
    "a tab": "It holds\twhere it is.",
    "a carriage return": "It holds\rwhere it is.",
    "an escape": "It holds \x1b[31mwhere it is\x1b[0m.",
    "a direction mark": "It holds where it is ‮.",
    "301 characters": "x" * 300 + ".",
    "a log": ("line one\nline two\t<b>bold</b> \x1b[31m... /Users/someone/.ssh/id_ed25519 " + "a" * 200000),
}


@pytest.mark.parametrize("code", ["holding", "connect_failed", "motors_unreachable"])
@pytest.mark.parametrize("words", list(NOT_A_SENTENCE.values()), ids=list(NOT_A_SENTENCE))
def test_words_that_cant_be_one_short_sentence_are_no_reason(code: str, words: str) -> None:
    assert _said(_helper_error({"event": "error", "code": code, "message": BLOCKED, "lower_words": words})) is None


@pytest.mark.parametrize("words", [
    "x" * 299 + ".",
    "It rests 90° past its limit, so it holds where it is.",
    "  " + BLOCKED + "\n",
])
def test_one_short_printable_sentence_is_passed_on(words: str) -> None:
    said = _said(_helper_error({"event": "error", "code": "holding", "message": BLOCKED, "lower_words": words}))
    assert said == words.strip() and len(said) <= park.LOWER_WORDS_MOST == 300


def test_a_job_whose_helper_sent_no_sentence_has_no_such_field(toys: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.serve.errors import api_error_for
    from tests.robots.lower_toys import RELEASE

    words = NOT_A_SENTENCE["a log"]
    err, _store = _failed(monkeypatch, _toy_arm(RELEASE), [
        {"event": "connected"}, {"event": "lowering", "most_s": 5.0},
        {"event": "error", "code": "holding", "message": BLOCKED, "lower_words": words},
    ])
    assert isinstance(err, park.ParkFailed) and _said(err) is None
    assert api_error_for(err).info is None
