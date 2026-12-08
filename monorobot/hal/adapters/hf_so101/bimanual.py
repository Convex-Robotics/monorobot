"""Two SO-101 followers, or two SO-101 leaders, driven as one robot: each arm on its own board, port and bus.

The joints are ten, the left arm's five then the right's. Each arm is calibrated first as a single SO-101, or with
LeRobot's ``bi_so_follower``, whose files are ``<id>_left`` and ``<id>_right``.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from monorobot.hal.adapters.hf_so101.follower import (
    _MOVE_DEFAULT_SPEED_MPS,
    ARM_DOFS,
    HOME_JOINT_POSITIONS_RAD,
    JOINT_LIMITS_RAD,
    SO101,
    ArmModel,
    OnExit,
    SO101FollowerAdapter,
    require_finite,
)
from monorobot.hal.adapters.hf_so101.leader import SO101LeaderAdapter
from monorobot.hal.base import BimanualArmRobot, LeaderArm, ManipulatorMixin, TorqueMode
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.limits import capability_limits
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

SIDES: tuple[str, str] = ("left", "right")
PAIR_DOFS = 2 * ARM_DOFS
FOLLOWER_TYPE = "hf_so101_bimanual"
LEADER_TYPE = "hf_so101_bimanual_leader"
FREEZE_WAIT_S = 1.0
# Worst first; the pair's exit_effect is the worst of its arms'. None is a failed torque-off write.
_EXIT_ORDER: tuple[str | None, ...] = ("unreachable", None, "hold", "release", "rest")


def _arm_capabilities() -> dict[str, list[float]]:
    return capability_limits(JOINT_LIMITS_RAD)


def pair_capabilities() -> dict[str, Any]:
    arms = {side: _arm_capabilities() for side in SIDES}
    return {
        "dof": PAIR_DOFS,
        "joint_limits_lo": arms["left"]["joint_limits_lo"] + arms["right"]["joint_limits_lo"],
        "joint_limits_hi": arms["left"]["joint_limits_hi"] + arms["right"]["joint_limits_hi"],
        "arms": arms,
    }


def _side_model(side: str, robot_type: str) -> ArmModel:
    return dataclasses.replace(
        SO101, name=f"SO-101 {side}", label=f"SO101 {side}", follower_type=robot_type, leader_type=robot_type,
    )


def _ports(left_port: Any, right_port: Any, robot: str) -> tuple[str, str]:
    for name, value in (("left_port", left_port), ("right_port", right_port)):
        if not (isinstance(value, str) and value.strip()):
            raise ValueError(
                f"{robot} has no {name} set. Give each arm its serial port (`left_port` and `right_port`); none is "
                "ever guessed, since the first serial port may be another device."
            )
    if os.path.realpath(left_port) == os.path.realpath(right_port):
        raise ValueError(
            f"{robot}: left_port and right_port both name {os.path.realpath(left_port)}: each arm needs its own board"
        )
    return left_port, right_port


def _split(values: Any, what: str) -> dict[str, list[float]]:
    values = list(values)
    if len(values) != PAIR_DOFS:
        raise ValueError(
            f"{what} expects {PAIR_DOFS} values (the left arm's {ARM_DOFS}, then the right's), got {len(values)}"
        )
    require_finite(values, f"{what}: joints")
    return {"left": [float(v) for v in values[:ARM_DOFS]], "right": [float(v) for v in values[ARM_DOFS:]]}


def _grips(gripper_width: Any) -> dict[str, float]:
    if isinstance(gripper_width, (list, tuple, np.ndarray)):
        grips = [float(g) for g in gripper_width]
        if len(grips) != 2:
            raise ValueError(f"gripper_width is {gripper_width!r}: give one number, or two (left, right)")
        return {"left": grips[0], "right": grips[1]}
    return dict.fromkeys(SIDES, float(gripper_width))


def together(calls: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    """Run each call on its own thread and return the results by side; the first exception is raised once all end."""
    results: dict[str, Any] = {}
    errors: list[BaseException] = []

    def run(side: str, call: Callable[[], Any]) -> None:
        try:
            results[side] = call()
        except BaseException as exc:  # noqa: BLE001 - raised again below, once both calls ended
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(side, call), daemon=True, name=f"so101-pair-{side}")
               for side, call in calls.items()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    return results


def pair_exit_effect(effects: Sequence[str | None]) -> str | None:
    for effect in _EXIT_ORDER:
        if effect in effects:
            return effect
    return None


class SharedStops:
    """One arm's view of its owner's stop count and latch.

    ``since(count, call)`` makes ``count`` the call's first read, so a stop that lands before the arm reads still ends
    the call.
    """

    def __init__(self, count: Callable[[], int], latched: Callable[[], bool]) -> None:
        self.count = count
        self.latched = latched
        self._first = threading.local()

    def read(self) -> int:
        pinned = getattr(self._first, "count", None)
        if pinned is not None:
            self._first.count = None
            return pinned
        return self.count()

    def since(self, count: int, call: Callable[..., Any], *args: Any) -> Any:
        self._first.count = count
        try:
            return call(*args)
        finally:
            self._first.count = None


class SharedStopFollower(SO101FollowerAdapter):
    """One SO-101 follower whose stop count and latch are its owner's; the setters ignore writes."""

    def __init__(self, *, shared: SharedStops, arm: ArmModel, **settings: Any) -> None:
        self._shared = shared
        self.ARM = arm  # type: ignore[misc]
        super().__init__(**settings)

    @property  # type: ignore[override]
    def _stop_count(self) -> int:
        return self._shared.read()

    @_stop_count.setter
    def _stop_count(self, value: int) -> None:
        pass

    @property  # type: ignore[override]
    def _latched(self) -> bool:
        return self._shared.latched()

    @_latched.setter
    def _latched(self, value: bool) -> None:
        pass

    def since(self, count: int, call: Callable[..., Any], *args: Any) -> Any:
        return self._shared.since(count, call, *args)


class _SharedStopLeader(SO101LeaderAdapter):
    def __init__(self, *, shared: SharedStops, arm: ArmModel, **settings: Any) -> None:
        self._shared = shared
        self.ARM = arm  # type: ignore[misc]
        super().__init__(**settings)

    @property  # type: ignore[override]
    def _stop_count(self) -> int:
        return self._shared.read()

    @_stop_count.setter
    def _stop_count(self, value: int) -> None:
        pass

    def since(self, count: int, call: Callable[..., Any], *args: Any) -> Any:
        return self._shared.since(count, call, *args)


class _Counter:
    def __init__(self) -> None:
        self.count = 0
        self.latched = False
        self._lock = threading.Lock()

    def add(self) -> None:
        with self._lock:
            self.count += 1


class SO101ArmView(ManipulatorMixin):
    """One arm of ``SO101BimanualAdapter``; ``move_to_pose`` is in that arm's own base frame.

    With ``isolate: true`` it reaches the app as ``{"side": side, "joint_positions": [...]}``, read when asked.
    """

    def __init__(self, pair: SO101BimanualAdapter, side: str) -> None:
        self._pair = pair
        self.side = side

    def _arm(self) -> SharedStopFollower:
        return self._pair._arms[self.side]

    def get_joint_positions(self) -> list[float]:
        return self._arm().get_joint_positions()

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        return self._arm().move_joints(joints, speed)

    def move_to_home(self) -> bool:
        return self._arm().move_to_home()

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None,
                     speed: float = _MOVE_DEFAULT_SPEED_MPS) -> bool:
        return self._arm().move_to_pose(position, orientation, speed)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self._arm().get_end_effector_pose()

    def gripper_open(self, width: float | None = None) -> bool:
        return self._arm().gripper_open(width)

    def gripper_close(self, force: float = 10.0) -> bool:
        return self._arm().gripper_close(force)

    def gripper_get_width(self) -> float:
        return self._arm().gripper_get_width()

    def send_teleop_action(self, arm_joints_rad: list[float], gripper_width: float) -> bool:
        return self._arm().send_teleop_action(arm_joints_rad, gripper_width)

    def model_dump(self) -> dict[str, Any]:
        return {"side": self.side, "joint_positions": self.get_joint_positions()}

    def __repr__(self) -> str:
        return f"SO101ArmView({self.side!r})"


def _telemetry(robot: str, frames: Mapping[str, TelemetryFrame]) -> TelemetryFrame:
    extras = [frames[side].extra for side in SIDES]
    extra = None
    if all(extras):
        extra = {"supply_v": min(e["supply_v"] for e in extras), "max_temp_c": max(e["max_temp_c"] for e in extras)}
    return TelemetryFrame(
        ts=time.time(),
        robot=robot,
        joints=[q for side in SIDES for q in frames[side].joints],
        pose=list(frames["right"].pose),
        gripper=sum(frames[side].gripper for side in SIDES) / 2,
        is_moving=False,
        extra=extra,
    )


class SO101BimanualAdapter(BimanualArmRobot, HoldsAtStop):
    """Two SO-101 followers as one robot, each on its own port. Preview: not yet run on a real robot.

    ``left_port`` and ``right_port`` must name different devices. ``left_robot_id`` and ``right_robot_id`` are
    LeRobot calibration ids (``robots/so_follower/<id>.json``); the other settings are as on ``SO101FollowerAdapter``.
    ``move_joints`` takes ten joints, left then right, and moves both arms together. The gripper calls act on both
    grippers. ``move_to_pose`` is one arm's, through ``get_left_arm()`` or ``get_right_arm()``.
    """

    HOLD_NEEDS_THE_PROCESS: ClassVar[bool] = False
    CAPABILITIES: ClassVar[dict[str, Any]] = pair_capabilities()
    DISCONNECT_TIMEOUT_S: float = SO101FollowerAdapter.DISCONNECT_TIMEOUT_S
    READY_TIMEOUT_S: float = 40.0
    RPC_TIMEOUT_S: float = SO101FollowerAdapter.RPC_TIMEOUT_S

    def __init__(
        self,
        left_port: str,
        right_port: str,
        left_robot_id: str = "hf_so101_bimanual_left",
        right_robot_id: str = "hf_so101_bimanual_right",
        *,
        left_calibration_path: str | Path | None = None,
        right_calibration_path: str | Path | None = None,
        calibrate_on_connect: bool = True,
        require_calibration: bool = True,
        use_default_calibration: bool = False,
        max_relative_target: float | dict[str, float] | None = None,
        on_exit: OnExit = "rest",
    ) -> None:
        super().__init__()
        ports = dict(zip(SIDES, _ports(left_port, right_port, FOLLOWER_TYPE), strict=True))
        ids = {"left": left_robot_id, "right": right_robot_id}
        paths = {"left": left_calibration_path, "right": right_calibration_path}
        self._stops = _Counter()
        shared = SharedStops(lambda: self._stops.count, lambda: self._stops.latched)
        self._on_exit = on_exit
        self._arms: dict[str, SharedStopFollower] = {
            side: SharedStopFollower(
                shared=shared, arm=_side_model(side, FOLLOWER_TYPE), port=ports[side], robot_id=ids[side],
                calibrate_on_connect=calibrate_on_connect, require_calibration=require_calibration,
                calibration_path=paths[side], use_default_calibration=use_default_calibration,
                max_relative_target=max_relative_target, on_exit=on_exit,
            )
            for side in SIDES
        }
        self._views = {side: SO101ArmView(self, side) for side in SIDES}
        self.exit_effect: str | None = None


    def _do_connect(self) -> bool:
        self.exit_effect = None
        left, right = self._arms["left"], self._arms["right"]
        if not left._do_connect():
            return False
        if right._do_connect():
            return True
        logger.error("SO-101 pair: the right arm did not connect, so the left arm is let go holding where it is.")
        left._on_exit = "hold"
        try:
            left._do_disconnect()
        finally:
            left._on_exit = self._on_exit
            left.exit_effect = None
        return False

    def _do_disconnect(self) -> None:
        connected = [side for side in SIDES if self._arms[side]._follower is not None]
        together({side: self._arms[side]._do_disconnect for side in connected})
        if connected:
            self.exit_effect = pair_exit_effect([self._arms[side].exit_effect for side in connected])

    def is_connected(self) -> bool:
        return all(arm.is_connected() for arm in self._arms.values())

    def _require_connected(self) -> None:
        if not self.is_connected():
            raise RuntimeError("SO-101 pair is not connected. Call connect() first.")


    def emergency_stop(self) -> None:
        """Count one stop for both arms, then freeze each where it is with torque on. Safe at any time.

        The right arm's freeze does not wait for the left arm's bus.
        """
        self._stops.add()
        left = threading.Thread(target=self._arms["left"].emergency_stop, daemon=True, name="so101-pair-left-stop")
        left.start()
        try:
            self._arms["right"].emergency_stop()
        finally:
            left.join(FREEZE_WAIT_S)

    def _stop_and_latch(self) -> None:
        """Latch both arms, then stop them: no goal is sent after and disconnect holds. Nothing unlatches."""
        self._stops.latched = True
        self.emergency_stop()


    def get_left_arm(self) -> SO101ArmView:
        return self._views["left"]

    def get_right_arm(self) -> SO101ArmView:
        return self._views["right"]

    def get_joint_positions(self) -> list[float]:
        """The left arm's five joints, then the right's, in radians."""
        return [q for side in SIDES for q in self._arms[side].get_joint_positions()]

    def get_telemetry(self) -> TelemetryFrame:
        return _telemetry(FOLLOWER_TYPE, {side: self._arms[side].get_telemetry() for side in SIDES})

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """The right arm's tip in its own base frame; ``get_left_arm().get_end_effector_pose()`` for the left."""
        return self._arms["right"].get_end_effector_pose()

    def _both(self, count: int, calls: Mapping[str, Callable[[SharedStopFollower], Any]]) -> bool:
        results = together({
            side: (lambda side=side, call=call: self._arms[side].since(count, call, self._arms[side]))
            for side, call in calls.items()
        })
        return all(results[side] is True for side in calls)

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move both arms together: ten joints in radians, left then right. False if either move is cut short."""
        # Read the stop count first, so a stop that comes while this starts ends both moves.
        count = self._stops.count
        halves = _split(joints, "move_joints")
        self._require_connected()
        return self._both(count, {side: (lambda arm, half=halves[side]: arm.move_joints(half, speed))
                                  for side in SIDES})

    def move_to_home(self) -> bool:
        return self.move_joints(list(HOME_JOINT_POSITIONS_RAD) * 2)

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None,
                     speed: float = _MOVE_DEFAULT_SPEED_MPS) -> bool:
        """Raises ``ValueError``: a pose is one arm's."""
        raise ValueError("move_to_pose moves one arm: use get_left_arm() or get_right_arm(), in the driver's own "
                         "process only (with isolate: true, the default, those two give an app each arm's side and "
                         "joint positions, so it has no call for one arm alone)")

    def gripper_open(self, width: float | None = None) -> bool:
        """Open both grippers fully. ``width`` is ignored, as on one SO-101."""
        count = self._stops.count
        return self._both(count, dict.fromkeys(SIDES, lambda arm: arm.gripper_open(width)))

    def gripper_close(self, force: float = 10.0) -> bool:
        """Close both grippers. ``force`` is ignored, as on one SO-101."""
        count = self._stops.count
        return self._both(count, dict.fromkeys(SIDES, lambda arm: arm.gripper_close(force)))

    def gripper_get_width(self) -> float:
        """The two grippers' mean opening, 0.0 closed to 1.0 fully open."""
        return sum(self.gripper_get_widths()) / 2

    def gripper_get_widths(self) -> tuple[float, float]:
        """Each gripper's opening, left then right, 0.0 closed to 1.0 fully open."""
        return self._arms["left"].gripper_get_width(), self._arms["right"].gripper_get_width()

    def send_teleop_action(self, arm_joints_rad: list[float], gripper_width: float | Sequence[float]) -> bool:
        """Send each arm its half of ten joints (radians, left then right) and its grip, one opening for both or two
        (left, right), 0.0 closed to 1.0 open. False once a stop came."""
        count = self._stops.count
        halves = _split(arm_joints_rad, "send_teleop_action")
        grips = _grips(gripper_width)
        require_finite(list(grips.values()), "send_teleop_action: gripper_width")
        self._require_connected()
        sent = True
        for side in SIDES:
            arm = self._arms[side]
            sent = arm.since(count, arm.send_teleop_action, halves[side], grips[side]) is True and sent
        return sent

    @property
    def cut_goals(self) -> int:
        return sum(arm.cut_goals for arm in self._arms.values())


class SO101BimanualLeaderAdapter(LeaderArm):
    """Two SO-101 leaders as one robot, each on its own port. Preview: not yet run on a real robot.

    ``left_port`` and ``right_port`` must name different devices. ``left_robot_id`` and ``right_robot_id`` are
    LeRobot calibration ids (``teleoperators/so_leader/<id>.json``); the other settings are as on
    ``SO101LeaderAdapter``. Reads give ten joints, left then right. A stop turns torque off on both arms.
    """

    SUPPORTED_TORQUE_MODES = set(SO101LeaderAdapter.SUPPORTED_TORQUE_MODES)
    CAPABILITIES: ClassVar[dict[str, Any]] = {k: v for k, v in pair_capabilities().items() if k != "arms"}
    DISCONNECT_TIMEOUT_S: float = SO101LeaderAdapter.DISCONNECT_TIMEOUT_S
    READY_TIMEOUT_S: float = SO101BimanualAdapter.READY_TIMEOUT_S
    RPC_TIMEOUT_S: float = SO101LeaderAdapter.RPC_TIMEOUT_S

    def __init__(
        self,
        left_port: str,
        right_port: str,
        left_robot_id: str = "hf_so101_bimanual_leader_left",
        right_robot_id: str = "hf_so101_bimanual_leader_right",
        *,
        left_calibration_path: str | Path | None = None,
        right_calibration_path: str | Path | None = None,
        calibrate_on_connect: bool = True,
        require_calibration: bool = True,
        use_default_calibration: bool = False,
        initial_torque_mode: TorqueMode | str = TorqueMode.OFF,
        on_exit: OnExit = "rest",
    ) -> None:
        super().__init__()
        ports = dict(zip(SIDES, _ports(left_port, right_port, LEADER_TYPE), strict=True))
        ids = {"left": left_robot_id, "right": right_robot_id}
        paths = {"left": left_calibration_path, "right": right_calibration_path}
        self._stops = _Counter()
        shared = SharedStops(lambda: self._stops.count, lambda: False)
        self._on_exit = on_exit
        self._arms: dict[str, _SharedStopLeader] = {
            side: _SharedStopLeader(
                shared=shared, arm=_side_model(side, LEADER_TYPE), port=ports[side], robot_id=ids[side],
                calibrate_on_connect=calibrate_on_connect, require_calibration=require_calibration,
                calibration_path=paths[side], use_default_calibration=use_default_calibration,
                initial_torque_mode=initial_torque_mode, on_exit=on_exit,
            )
            for side in SIDES
        }
        self.exit_effect: str | None = None

    def _do_connect(self) -> bool:
        self.exit_effect = None
        left, right = self._arms["left"], self._arms["right"]
        if not left._do_connect():
            return False
        if right._do_connect():
            return True
        logger.error("SO-101 leader pair: the right arm did not connect, so the left arm is let go as it is.")
        left._on_exit = "hold"
        try:
            left._do_disconnect()
        finally:
            left._on_exit = self._on_exit
            left.exit_effect = None
        return False

    def _do_disconnect(self) -> None:
        connected = [side for side in SIDES if self._arms[side]._leader is not None]
        together({side: self._arms[side]._do_disconnect for side in connected})
        if connected:
            self.exit_effect = pair_exit_effect([self._arms[side].exit_effect for side in connected])

    def is_connected(self) -> bool:
        return all(arm.is_connected() for arm in self._arms.values())

    def _require_connected(self) -> None:
        if not self.is_connected():
            raise RuntimeError("SO-101 leader pair is not connected. Call connect() first.")

    def emergency_stop(self) -> None:
        """Count one stop, then turn torque off on both arms. Safe at any time.

        The right arm's does not wait for the left arm's bus.
        """
        self._stops.add()
        left = threading.Thread(target=self._arms["left"].emergency_stop, daemon=True, name="so101-pair-left-stop")
        left.start()
        try:
            self._arms["right"].emergency_stop()
        finally:
            left.join(FREEZE_WAIT_S)

    @property
    def torque_mode(self) -> TorqueMode:
        """Both arms' mode when they share it, else OFF, so no move is sent until ``set_torque_mode`` sets both."""
        modes = {arm.torque_mode for arm in self._arms.values()}
        return modes.pop() if len(modes) == 1 else TorqueMode.OFF

    def set_torque_mode(self, mode: TorqueMode | str) -> bool:
        """Switch both arms; True only if both switched."""
        mode = SO101LeaderAdapter._supported_torque_mode(mode)
        results = [self._arms[side].set_torque_mode(mode) for side in SIDES]
        return all(results)

    def get_joint_positions(self) -> list[float]:
        return [q for side in SIDES for q in self._arms[side].get_joint_positions()]

    def get_telemetry(self) -> TelemetryFrame:
        return _telemetry(LEADER_TYPE, {side: self._arms[side].get_telemetry() for side in SIDES})

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self._arms["right"].get_end_effector_pose()

    def gripper_get_width(self) -> float:
        return sum(self.gripper_get_widths()) / 2

    def gripper_get_widths(self) -> tuple[float, float]:
        return self._arms["left"].gripper_get_width(), self._arms["right"].gripper_get_width()

    def move_joints(self, joints: list[float], speed: float = 0.5) -> bool:
        """Move both arms together (ten joints, left then right), in HOLD or TRACK only."""
        count = self._stops.count
        self._require_connected()
        self._require_position_control_mode()
        halves = _split(joints, "move_joints")
        results = together({
            side: (lambda side=side: self._arms[side].since(count, self._arms[side].move_joints, halves[side], speed))
            for side in SIDES
        })
        return all(results[side] is True for side in SIDES)

    def move_to_home(self) -> bool:
        return self.move_joints(list(HOME_JOINT_POSITIONS_RAD) * 2)

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None,
                     speed: float = _MOVE_DEFAULT_SPEED_MPS) -> bool:
        raise ValueError("move_to_pose moves one arm of a pair: drive each leader on its own")

    def gripper_open(self, width: float | None = None) -> bool:
        self._require_position_control_mode()
        return all(arm.gripper_open(width) for arm in self._arms.values())

    def gripper_close(self, force: float = 10.0) -> bool:
        self._require_position_control_mode()
        return all(arm.gripper_close(force) for arm in self._arms.values())


__all__ = [
    "FOLLOWER_TYPE", "LEADER_TYPE", "PAIR_DOFS", "SIDES", "SO101ArmView", "SO101BimanualAdapter",
    "SO101BimanualLeaderAdapter", "SharedStopFollower", "SharedStops", "pair_capabilities", "pair_exit_effect",
    "together",
]
