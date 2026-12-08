"""Serve stops holding a robot only after the store says it rests: no reader sees it unheld and still ``holding``.

The store's write waits on an event here, so each test reads the keeper in the middle of that write.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import pytest

from monorobot.hal.hold import HoldRecord
from monorobot.serve.hold import Held, HoldKeeper

pytestmark = pytest.mark.timeout(30)

ROBOT_ID = "addr-fake-arm-1"
WAIT_S = 10.0


class Store:
    def __init__(self) -> None:
        self.robot = SimpleNamespace(state="holding", kept=False, name="Lefty")
        self.writing = threading.Event()
        self.go = threading.Event()

    def get(self, robot_id: str) -> Any:
        return self.robot if robot_id == ROBOT_ID else None

    def update(self, robot_id: str, **changes: Any) -> None:
        self.writing.set()
        assert self.go.wait(WAIT_S)
        for key, value in changes.items():
            setattr(self.robot, key, value)


class Robots:
    def __init__(self) -> None:
        self.store = Store()

    def get(self, robot_id: str) -> Any:
        return self.store.get(robot_id)

    def refresh(self, robot_id: str) -> None:
        pass

    def payload(self, robot_id: str) -> dict[str, Any]:
        return {"id": robot_id}


class Bus:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def publish(self, topic: str, data: dict[str, Any]) -> None:
        self.events.append(data)


class Client:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _keeper() -> tuple[HoldKeeper, Robots, Held]:
    robots = Robots()
    keeper = HoldKeeper(robots, None, Bus(), clock_ms=lambda: 1)  # type: ignore[arg-type]
    record = HoldRecord(pid=999_999, robot="fake_process_hold", cmd="tcp://127.0.0.1:5797", tel=None,
                        run_id="r_00c0ffee0001", since_ms=0)
    item = Held(robot_id=ROBOT_ID, record=record, client=Client(), adopted_ms=0)  # type: ignore[arg-type]
    keeper._held[ROBOT_ID] = item
    return keeper, robots, item


@pytest.mark.parametrize("end", ["_ended_elsewhere", "_lost"])
def test_the_robot_is_stored_at_rest_before_serve_stops_holding_it(end: str) -> None:
    keeper, robots, item = _keeper()
    args = (item, "lowered") if end == "_ended_elsewhere" else (item,)
    thread = threading.Thread(target=getattr(keeper, end), args=args, daemon=True)
    thread.start()
    assert robots.store.writing.wait(WAIT_S)
    assert keeper.held(ROBOT_ID) is item
    assert item.ending
    robots.store.go.set()
    thread.join(WAIT_S)
    assert not thread.is_alive()
    assert keeper.held(ROBOT_ID) is None and robots.store.robot.state == "rest"
    assert item.client.closed


def test_a_hold_already_ending_is_not_dropped_twice() -> None:
    keeper, robots, item = _keeper()
    item.ending = True
    robots.store.go.set()
    keeper._ended_elsewhere(item, "lowered")
    keeper._lost(item)
    assert keeper.held(ROBOT_ID) is item and robots.store.robot.state == "holding"
    assert not robots.store.writing.is_set()
