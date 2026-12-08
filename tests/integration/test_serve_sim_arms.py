"""Kinematic twins in serve: added by hand as simulated arms, at their real driver's home, and unplugged and plugged
like the simulated SO-101.

The injected serial and TCP hooks fail the test if they are ever called.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import pytest

from monorobot import switches
from monorobot.detect.store import StoredRobot
from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.sim_arms import ADAPTERS_BY_SLUG
from monorobot.hal.adapters.sim_so101 import _state
from monorobot.serve.server import EngineServer
from tests.integration.test_serve_sim_robots import (
    World,
    _add,
    _error,
    _file,
    _ok,
    _robots,
    _serve,
    _simulate,
)

pytestmark = [pytest.mark.integration, pytest.mark.timeout(60)]


@pytest.fixture
def engine() -> Iterator[EngineServer]:
    assert switches.sim_only()
    yield from _serve(World().deps())


def test_each_twin_is_added_as_an_arm_at_its_real_driver_s_home(engine: EngineServer) -> None:
    for n, (slug, cls) in enumerate(sorted(ADAPTERS_BY_SLUG.items()), start=1):
        robot = _add(engine, {"via": "sim", "type": slug})
        real = cls.DESCRIPTION.stands_in_for
        assert (robot["id"], robot["type"], robot["via"], robot["state"], robot["runnable"]) == (
            f"sim-arm-{n}", slug, "sim", "ready", True)
        assert robot["name"] == ROBOT_TYPES[real].name      # the window adds "Simulated" itself
        state = _file(robot["id"])
        assert state["type"] == slug and state["torque"] == "off"
        assert state["joints_deg"] == pytest.approx([math.degrees(v) for v in cls.DESCRIPTION.home_rad], abs=1e-3)
    assert list(_robots(engine)) == [f"sim-arm-{n}" for n in range(1, len(ADAPTERS_BY_SLUG) + 1)]
    assert _ok(engine, "GET", "/v0/ports") == {"ports": []}


def test_a_twin_is_named_after_its_real_arm_and_can_be_unplugged(engine: EngineServer) -> None:
    robot = _add(engine, {"via": "sim", "type": "sim_universal_robots_ur5e"})
    assert robot["name"] == "UR5e"
    assert _simulate(engine, robot["id"], "unplug")["connected"] is False
    assert _file(robot["id"])["connected"] is False
    assert _simulate(engine, robot["id"], "plug")["connected"] is True


def test_a_twin_of_an_arm_with_no_calibration_has_none_and_is_not_calibrated(engine: EngineServer) -> None:
    for slug in sorted(ADAPTERS_BY_SLUG):
        robot = _add(engine, {"via": "sim", "type": slug})
        assert robot["calibration"]["state"] == "none", slug
        status, error = _error(engine, "POST", f"/v0/robots/{robot['id']}/calibrate", {})
        assert (status, error["code"]) == (409, "no_calibration"), slug
        assert _file(robot["id"])["calibrated_at"] is None
    sim_follower = _add(engine, {"via": "sim", "type": "sim_so101_follower"})
    assert sim_follower["calibration"]["state"] == "default"      # the SO-101's twin still calibrates


def test_a_sim_robot_of_a_type_that_is_not_simulated_is_refused_without_a_state_file(engine: EngineServer) -> None:
    for robot_type in ("sim_made_up_arm", "ufactory_xarm6"):
        robot_id = f"sim-arm-{robot_type}".replace("_", "-")
        engine.robots.store.put(StoredRobot(id=robot_id, type=robot_type, name="Odd", via="sim"))
        assert not _state.state_path(robot_id).exists()
        for event in ("unplug", "plug", "power_off", "power_on"):
            status, error = _error(engine, "POST", f"/v0/robots/{robot_id}/simulate", {"event": event})
            assert (status, error["code"]) == (409, "not_simulated"), (robot_type, event)
        assert not _state.state_path(robot_id).exists()
