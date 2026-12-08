"""The SO-101 leader and its simulated stand-in behave as in engine 0.4.0 (d85a1ec): they declare no limits.

Leaders are exempt from the arm joint-count rule, so neither declares ``CAPABILITIES``, and the SafetyMonitor
refuses none of their moves. A ``move_joints`` past the follower's limits goes through to the bus (the real
leader) or to the simulated arm, which clamps it to its limits as it always has. The SO-100 leader is new and
declares its own limits; its tests are in test_so100_adapter.py.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from monorobot.hal.adapters.hf_so101.follower import JOINT_LIMITS_RAD
from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter
from monorobot.hal.adapters.hf_so101.so100 import SO100LeaderAdapter
from monorobot.hal.adapters.sim_so101.leader import SimSO101LeaderAdapter
from monorobot.hal.base import TorqueMode
from monorobot.hal.safety import SafetyMonitor, SafetyViolation

from .test_so101_follower_adapter import fake_bus, instant_moves, no_hf_cache_variables  # noqa: F401 (fixtures)
from .test_so101_leader_adapter import _fake_action, _follow_goals, fake_leader  # noqa: F401 (fixtures)

pytestmark = pytest.mark.timeout(60)

TEN_DEG = math.radians(10.0)
# shoulder_lift 10 degrees past the follower's upper limit, the rest in the middle.
PAST_THE_LIMIT = [0.0, JOINT_LIMITS_RAD[1][1] + TEN_DEG, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("cls", [SO101LeaderAdapter, SimSO101LeaderAdapter])
def test_the_class_declares_no_capabilities_as_on_0_4_0(cls) -> None:
    assert getattr(cls, "CAPABILITIES", None) is None
    assert not any("CAPABILITIES" in vars(base) for base in cls.__mro__)


@pytest.mark.parametrize("cls", [SO101LeaderAdapter, SimSO101LeaderAdapter])
def test_the_safety_monitor_refuses_no_move_past_the_followers_limits(cls) -> None:
    monitor = SafetyMonitor.for_adapter(cls)
    monitor.validate_call("move_joints", [], {"joints": PAST_THE_LIMIT, "speed": 0.5})
    monitor.validate_call("move_joints", [[5.0, -5.0, 5.0, -5.0, 5.0]], {})


@pytest.mark.usefixtures("instant_moves")
def test_the_real_leader_sends_a_move_past_the_followers_limits_to_the_bus(fake_leader) -> None:  # noqa: F811
    _, instance = fake_leader
    _follow_goals(instance, _fake_action([0.0] * 5, gripper=75.0))
    leader = SO101LeaderAdapter(port="/dev/null", calibrate_on_connect=False, initial_torque_mode=TorqueMode.HOLD)
    leader.connect()
    SafetyMonitor.for_adapter(leader).validate_call("move_joints", [PAST_THE_LIMIT], {})
    assert leader.move_joints(PAST_THE_LIMIT) is True
    sent = instance.send_feedback.call_args.args[0]
    assert sent["shoulder_lift.pos"] == pytest.approx(math.degrees(PAST_THE_LIMIT[1]))


def test_the_simulated_leader_takes_a_move_past_the_followers_limits(tmp_path) -> None:
    leader = SimSO101LeaderAdapter("sim-leader-1", state_dir=tmp_path, time_scale=20.0, on_exit="hold")
    try:
        assert leader.connect()
        assert leader.set_torque_mode("hold")
        SafetyMonitor.for_adapter(leader).validate_call("move_joints", [PAST_THE_LIMIT], {})
        assert leader.move_joints(PAST_THE_LIMIT) is True
        # The simulated arm clamps to its limits, as it did before.
        assert np.degrees(leader.get_joint_positions()[1]) == pytest.approx(math.degrees(JOINT_LIMITS_RAD[1][1]),
                                                                            abs=1.0)
    finally:
        leader.disconnect()


def test_the_so100_leader_still_declares_its_own_limits_and_drops_them_without_degrees() -> None:
    assert "CAPABILITIES" in vars(SO100LeaderAdapter)
    assert SO100LeaderAdapter.CAPABILITIES["joint_limits_lo"]
    with pytest.raises(SafetyViolation):
        SafetyMonitor.for_adapter(SO100LeaderAdapter).validate_call("move_joints", [[0.0, 10.0, 0.0, 0.0, 0.0]], {})
    raw = SO100LeaderAdapter(port="/dev/null", use_degrees=False)
    assert raw.CAPABILITIES == {"dof": 5}
    SafetyMonitor.for_adapter(raw).validate_call("move_joints", [[50.0, -90.0, 90.0, 0.0, 0.0]], {})
    assert SO100LeaderAdapter.CAPABILITIES["joint_limits_lo"]       # the class keeps them
