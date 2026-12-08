"""YAM leader with gravity compensation and a teaching-handle encoder."""

from __future__ import annotations

from monorobot.hal.adapters.i2rt_yam_pro.common import YAMCommon
from monorobot.hal.base import LeaderArm, TorqueMode, UnsupportedTorqueModeError


class YAMProLeaderAdapter(YAMCommon, LeaderArm):
    ROBOT_NAME = "i2rt_yam_pro_leader"
    IS_LEADER = True
    SUPPORTED_TORQUE_MODES = {TorqueMode.GRAVITY_COMP, TorqueMode.HOLD, TorqueMode.TRACK}
    CAPABILITIES = {
        **YAMCommon.CAPABILITIES, "kind": "leader_arm", "has_gripper": False,
    }

    # Not **kwargs: initial_torque_mode sets the startup mode, so zero_gravity_mode would do nothing here.
    def __init__(
        self, channel: str, gripper_type: str = "yam_teaching_handle",
        initial_torque_mode: TorqueMode | str = TorqueMode.GRAVITY_COMP.value,
        *, allow_gripper_calibration: bool = False, max_relative_target: float = 0.1,
        home_joints: list[float] | None = None, sim: bool = False, arm_type: str | None = None,
    ) -> None:
        if gripper_type != "yam_teaching_handle":
            raise ValueError("This YAM leader supports only yam_teaching_handle")
        self._torque_mode = self._coerce_mode(initial_torque_mode)
        self._initial_torque_mode = self._torque_mode
        super().__init__(
            channel=channel, gripper_type=gripper_type,
            allow_gripper_calibration=allow_gripper_calibration, max_relative_target=max_relative_target,
            home_joints=home_joints, sim=sim, arm_type=arm_type,
        )

    @classmethod
    def _coerce_mode(cls, mode: TorqueMode | str) -> TorqueMode:
        try:
            mode = TorqueMode(mode)
        except ValueError as exc:
            raise UnsupportedTorqueModeError(f"Unsupported YAM leader mode: {mode}") from exc
        if mode not in cls.SUPPORTED_TORQUE_MODES:
            raise UnsupportedTorqueModeError(
                f"YAM leader does not implement {mode.value}; use gravity_comp, hold or track"
            )
        return mode

    @property
    def torque_mode(self) -> TorqueMode:
        return self._torque_mode

    def get_torque_mode(self) -> str:
        """The mode as a string, for RPC: the proxy does not forward properties."""
        return self._torque_mode.value

    def get_supported_torque_modes(self) -> list[str]:
        return sorted(mode.value for mode in self.SUPPORTED_TORQUE_MODES)

    def _after_connect(self) -> None:
        self.set_torque_mode(self._initial_torque_mode)

    def _on_gravity_idle(self) -> None:
        self._torque_mode = TorqueMode.GRAVITY_COMP

    def _require_motion_allowed(self) -> None:
        super()._require_motion_allowed()
        self._require_position_control_mode()

    def set_torque_mode(self, mode: TorqueMode | str) -> bool:
        mode = self._coerce_mode(mode)
        with self._lock:
            self._ensure_connected()
            if self._stopped.is_set():
                raise RuntimeError("YAM is stopped; reset_emergency_stop() before changing mode")
            # A mode change cancels any trajectory in progress.
            self._motion_generation += 1
            if mode == TorqueMode.GRAVITY_COMP:
                self._enter_gravity_idle()
            else:
                self._command_guarded_hold()
            self._torque_mode = mode
        return True

    def emergency_stop(self) -> None:
        super().emergency_stop()
        if self.is_connected():
            self._torque_mode = TorqueMode.HOLD

    def reset_emergency_stop(self) -> bool:
        result = super().reset_emergency_stop()
        self._torque_mode = TorqueMode.HOLD
        return result
