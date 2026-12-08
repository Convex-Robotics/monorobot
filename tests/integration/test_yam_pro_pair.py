"""Exercise the real YAM role adapters and RPC bridge without CAN or motors."""

from __future__ import annotations

import importlib
import json
import os
import sys
import textwrap
from contextlib import ExitStack
from pathlib import Path

import pytest

from monorobot.hal.adapters.i2rt_yam_pro import (
    YAMProFollowerAdapter,
    YAMProLeaderAdapter,
)
from monorobot.hal.proxy import AdapterProxy
from monorobot.hal.registry import load_adapter
from monorobot.sdk.teleop import TeleopBridge

pytestmark = [pytest.mark.integration, pytest.mark.timeout(30)]

LEADER_JOINTS = [0.02, 0.03, 0.04, -0.02, 0.01, -0.03]

@pytest.fixture
def legacy_sdk(tmp_path, monkeypatch, switch_env):
    """Importable fake SDK for fresh child interpreters, with per-arm command audits.

    The YAM Pro is not simulated, so its types load only with the sim-only interlock off. The fake's factory has the
    pinned cbe48976 signature and encoder layout, and it opens no CAN bus.
    """
    sdk_root = tmp_path / "sdk"
    robots = sdk_root / "i2rt" / "robots"
    robots.mkdir(parents=True)
    # An asset-free six-joint model keeps optional FK usable when MuJoCo is
    # installed, without importing models or code from the real SDK.
    (robots / "fake_arm.xml").write_text(
        '<mujoco><worldbody>'
        + '<body pos="0 0 0.05"><joint type="hinge" axis="0 0 1"/>'
        '<geom type="sphere" size="0.01" mass="0.1"/>' * 6
        + '<site name="tcp_site"/><site name="grasp_site"/>'
        + '</body>' * 6 + '</worldbody></mujoco>'
    )
    (robots.parent / "__init__.py").write_text("")
    (robots / "__init__.py").write_text("")
    (robots / "utils.py").write_text(textwrap.dedent("""\
        from enum import Enum

        class GripperType(Enum):
            CRANK_4310 = "crank_4310"
            LINEAR_4310 = "linear_4310"
            LINEAR_3507 = "linear_3507"
            YAM_TEACHING_HANDLE = "yam_teaching_handle"

            @classmethod
            def from_string_name(cls, name):
                return cls(name)
    """))
    (robots / "get_robot.py").write_text(textwrap.dedent("""\
        import json
        import os
        from pathlib import Path
        from types import SimpleNamespace
        import numpy as np
        from i2rt.robots.utils import GripperType

        class FakeMotorChain:
            running = True

            def get_same_bus_device_states(self):
                return [SimpleNamespace(position=0.25, io_inputs=[False, False])]

        class FakeRobot:
            def __init__(self, channel, gripper_type, zero_gravity_mode):
                assert channel in {"fake-yam-leader", "fake-yam-follower"}
                self.channel = channel
                self.motor_chain = FakeMotorChain()
                self.is_leader = gripper_type == GripperType.YAM_TEACHING_HANDLE
                self.position = np.array(
                    [0.02, 0.03, 0.04, -0.02, 0.01, -0.03]
                    if self.is_leader else [0.0] * 6 + [0.1]
                )
                self._joint_limits = np.array([
                    [-2.617, 3.13], [0.0, 3.65], [0.0, 3.13],
                    [-1.57, 1.57], [-1.57, 1.57], [-2.09, 2.09],
                ]) + np.array([-0.15, 0.15])
                self.xml_path = str(Path(__file__).with_name("fake_arm.xml"))
                self.log("factory", gripper_type=gripper_type.value,
                         zero_gravity_mode=zero_gravity_mode, sdk_source=__file__)

            def log(self, event, **fields):
                path = Path(os.environ["YAM_TEST_AUDIT_DIR"]) / (self.channel + ".jsonl")
                with path.open("a") as stream:
                    stream.write(json.dumps({"event": event, "pid": os.getpid(), **fields}) + "\\n")

            def get_joint_pos(self):
                return self.position.copy()

            def get_observations(self):
                return {"joint_pos": self.position[:6].copy(),
                        "gripper_pos": self.position[6:].copy(),
                        "joint_vel": np.zeros_like(self.position),
                        "joint_eff": np.zeros_like(self.position)}

            def command_joint_pos(self, target):
                target = np.asarray(target, dtype=float)
                assert self.motor_chain.running
                assert target.shape == self.position.shape
                self.position = target.copy()
                self.log("position", target=target.tolist())

            def command_joint_state(self, state):
                assert self.motor_chain.running
                for name in ("pos", "vel", "kp", "kd"):
                    assert np.asarray(state[name]).shape == self.position.shape
                assert np.all(state["kp"] == 0) and np.all(state["kd"] == 0)
                # Zero PD gains do not drive the encoder toward the pos field.
                self.log("gravity_comp")

            def close(self):
                self.motor_chain.running = False
                self.log("close", running=self.motor_chain.running)

        def get_yam_robot(channel="can0", gripper_type=GripperType.CRANK_4310,
                          zero_gravity_mode=True):
            return FakeRobot(channel, gripper_type, zero_gravity_mode)
    """))

    # A fresh child cannot inherit a sys.modules monkeypatch. Place the package
    # first in both import paths, and restore any preexisting SDK after this test.
    previous_sdk = {
        name: module for name, module in sys.modules.items()
        if name == "i2rt" or name.startswith("i2rt.")
    }
    for name in previous_sdk:
        del sys.modules[name]
    monkeypatch.syspath_prepend(str(sdk_root))
    repo_root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(sdk_root), str(repo_root))))
    monkeypatch.setenv("YAM_TEST_AUDIT_DIR", str(tmp_path))
    switch_env(MONOROBOT_SIM_ONLY=None)

    def events(channel):
        path = tmp_path / (channel + ".jsonl")
        return [json.loads(line) for line in path.read_text().splitlines()]

    try:
        imported_sdk = importlib.import_module("i2rt.robots.get_robot")
        assert Path(imported_sdk.__file__).resolve() == robots / "get_robot.py"
        yield events
    finally:
        for name in list(sys.modules):
            if name == "i2rt" or name.startswith("i2rt."):
                del sys.modules[name]
        sys.modules.update(previous_sdk)

@pytest.mark.parametrize("isolate", [False, True], ids=["direct", "subprocess"])
def test_yam_pair_mirror_stop_and_cleanup(legacy_sdk, isolate):
    with ExitStack() as cleanup:
        leader = load_adapter(
            "i2rt_yam_pro_leader", isolate=isolate, channel="fake-yam-leader",
        )
        cleanup.callback(leader.close if isolate else leader.disconnect)
        follower = load_adapter(
            "i2rt_yam_pro_follower", isolate=isolate, channel="fake-yam-follower",
            gripper_type="linear_3507", allow_gripper_calibration=True,
        )
        cleanup.callback(follower.close if isolate else follower.disconnect)
        if isolate:
            assert isinstance(leader, AdapterProxy)
            assert isinstance(follower, AdapterProxy)
        else:
            assert isinstance(leader, YAMProLeaderAdapter)
            assert isinstance(follower, YAMProFollowerAdapter)
            assert leader.connect() is True
            assert follower.connect() is True

        assert leader.is_connected() and follower.is_connected()
        assert leader.get_supported_torque_modes() == ["gravity_comp", "hold", "track"]
        assert leader.get_torque_mode() == "gravity_comp"
        assert leader.set_torque_mode("hold") is True
        assert leader.get_torque_mode() == "hold"
        assert leader.set_torque_mode("gravity_comp") is True
        assert leader.gripper_get_width() == pytest.approx(0.75)

        startup_commands = [
            e for e in legacy_sdk("fake-yam-follower") if e["event"] == "position"
        ]
        assert len(startup_commands) == 1
        assert startup_commands[0]["target"] == pytest.approx([0.0] * 6 + [0.1])

        # The follower's gripper starts at 0.1 and the leader's at 0.75: the bridge glides onto the
        # leader (at least a second, at 60 Hz 60 frames), never snapping the gripper open.
        samples = []
        bridge = TeleopBridge(leader, follower)
        bridge.mirror(
            rate_hz=60, duration_s=3.0,
            on_step=lambda source, result: samples.append((source, result)),
        )
        assert samples, "bridge did not send a teleop frame"
        assert not bridge.gliding, f"the glide did not end in {len(samples)} frames"
        for source, _result in samples:
            assert source == pytest.approx(LEADER_JOINTS)
        assert samples[-1][1] == pytest.approx(LEADER_JOINTS)
        assert follower.get_joint_positions() == pytest.approx(LEADER_JOINTS)
        assert follower.gripper_get_width() == pytest.approx(0.75)
        commands = [
            e for e in legacy_sdk("fake-yam-follower") if e["event"] == "position"
        ][len(startup_commands):]
        assert len(commands) == len(samples), "mirror must send one combined target per frame"
        grips = [startup_commands[0]["target"][-1], *(e["target"][-1] for e in commands)]
        assert max(abs(b - a) for a, b in zip(grips, grips[1:])) <= 0.1 + 1e-9, "the gripper must never snap"
        assert commands[-1]["target"] == pytest.approx(LEADER_JOINTS + [0.75])

        telemetry = follower.get_telemetry()
        if not isolate:
            telemetry = telemetry.model_dump()
        assert telemetry["robot"] == "i2rt_yam_pro_follower"
        assert telemetry["joints"] == pytest.approx(LEADER_JOINTS)
        assert telemetry["gripper"] == pytest.approx(0.25)
        assert telemetry["is_moving"] is False

        follower.emergency_stop()
        leader.emergency_stop()
        assert follower.is_stopped() and leader.is_stopped()
        assert leader.get_torque_mode() == "hold"
        count_after_stop = len(legacy_sdk("fake-yam-follower"))
        with pytest.raises(RuntimeError, match="stopped"):
            follower.send_teleop_action(LEADER_JOINTS, 0.2)
        with pytest.raises(RuntimeError, match="stopped"):
            leader.set_torque_mode("gravity_comp")
        assert len(legacy_sdk("fake-yam-follower")) == count_after_stop
        assert follower.gripper_get_width() == pytest.approx(0.75)
        assert follower.reset_emergency_stop() is True
        assert leader.reset_emergency_stop() is True
        assert not follower.is_stopped() and not leader.is_stopped()
        assert leader.get_torque_mode() == "hold"
        assert follower.send_teleop_action(LEADER_JOINTS, 0.4) is True
        assert follower.gripper_get_width() == pytest.approx(0.4)

    for arm, channel, gripper, gravity in (
        (leader, "fake-yam-leader", "yam_teaching_handle", True),
        (follower, "fake-yam-follower", "linear_3507", True),
    ):
        assert not (arm.is_connected_proxy() if isolate else arm.is_connected())
        events = legacy_sdk(channel)
        assert events[0]["event"] == "factory"
        assert events[0]["gripper_type"] == gripper
        assert events[0]["zero_gravity_mode"] is gravity
        expected_sdk = Path(os.environ["YAM_TEST_AUDIT_DIR"]) / "sdk/i2rt/robots/get_robot.py"
        assert Path(events[0]["sdk_source"]).resolve() == expected_sdk
        assert (events[0]["pid"] != os.getpid()) is isolate
        closes = [event for event in events if event["event"] == "close"]
        assert len(closes) == 1, "SDK must close exactly once during adapter teardown"
        assert closes[0]["running"] is False
