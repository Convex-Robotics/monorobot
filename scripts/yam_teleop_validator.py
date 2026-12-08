"""Bounded single-joint relative teleop check for a YAM Pro pair, run through TeleopBridge.

It observes host readback times, not motor-feedback timestamps, so it cannot prove feedback freshness. It is not a
physical power stop. The caller owns connection, startup and stop/disconnect cleanup of both arms.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any, NoReturn


class _LeaderProxy:
    """Leader as TeleopBridge sees it: checked relative targets, gripper frozen at its start."""

    def __init__(self, session: SmallTeleopSession) -> None:
        self._session = session

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session._leader, name)

    def get_joint_positions(self) -> list[float]:
        return self._session._leader_target()

    def gripper_get_width(self) -> float:
        self._session._check_live()
        return self._session._gripper_start

class _FollowerProxy:
    """Follower as TeleopBridge sees it: every command goes through the session's guards."""

    def __init__(self, session: SmallTeleopSession) -> None:
        self._session = session

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session._follower, name)

    def send_teleop_action(self, joints: list[float], gripper: float) -> bool:
        return self._session._send(joints, gripper)

class SmallTeleopSession:
    """Validate one relative joint and its return while freezing gripper targets."""

    # Units: rad (MAX_SPEED in rad/s), seconds on the host monotonic clock, gripper as normalized opening.
    MAX_EXCURSION = 0.01
    MAX_SPEED = 0.005
    MAX_STEP = 0.0005
    MAX_SEND_GAP = 0.2
    MAX_TRACKING_ERROR = 0.003
    MAX_GRIPPER_DRIFT = 0.02
    REQUIRED_EXCURSION = 0.003
    EVIDENCE_TOLERANCE = 0.001
    EVIDENCE_DURATION = 0.5

    def __init__(
        self, leader: Any, follower: Any, leader_start: list[float],
        follower_start: list[float], gripper_start: float, joint: int = 1,
    ) -> None:
        self._failed = False
        if type(joint) is not int or joint not in range(1, 7):
            self._fail("Relative teleop joint must be between 1 and 6")
        self._index = joint - 1
        self._leader, self._follower = leader, follower
        self._leader_start = self._joints(leader_start, "Captured leader pose")
        self._follower_start = self._joints(follower_start, "Captured follower pose")
        self._gripper_start = self._width(gripper_start)
        try:
            self._lo = self._joints(follower.CAPABILITIES["joint_limits_lo"], "Lower limits")
            self._hi = self._joints(follower.CAPABILITIES["joint_limits_hi"], "Upper limits")
        except (AttributeError, KeyError, TypeError):
            self._fail("Follower nominal limits are missing or invalid")
        if any(lo >= hi for lo, hi in zip(self._lo, self._hi, strict=True)):
            self._fail("Follower nominal limits must be ordered")
        self._nominal(self._follower_start, "Captured follower pose")
        self._command = self._follower_start.copy()
        self._pending: list[float] | None = None
        self._leader_delta = 0.0
        self._sent_leader_delta = 0.0
        self._sent_desired = self._follower_start.copy()
        self._last_send: float | None = None
        self._sent_count = self._observed_count = 0
        self._outward_since: float | None = None
        self._return_since: float | None = None
        self._outward_verified = self._return_verified = False
        self._last_status = -math.inf
        self.leader_proxy = _LeaderProxy(self)
        self.follower_proxy = _FollowerProxy(self)

    def _fail(self, message: str) -> NoReturn:
        self._failed = True
        raise RuntimeError(message)

    def _invoke(self, action: Callable[..., Any], *args: Any) -> Any:
        try:
            return action(*args)
        except BaseException:
            self._failed = True
            raise

    def _check_live(self) -> None:
        if self._failed:
            raise RuntimeError("Relative teleop session has failed; start a new session")
        for role, arm in (("Leader", self._leader), ("Follower", self._follower)):
            if not self._invoke(arm.is_connected):
                self._fail(f"{role} disconnected during relative teleop")
            if self._invoke(arm.is_stopped):
                self._fail(f"{role} stopped during relative teleop")

    def _joints(self, values: Any, label: str) -> list[float]:
        try:
            pose = [float(value) for value in values]
        except (TypeError, ValueError, OverflowError):
            self._fail(f"{label} must contain six finite joint readings")
        if len(pose) != 6 or not all(math.isfinite(value) for value in pose):
            self._fail(f"{label} must contain six finite joint readings")
        return pose

    def _width(self, value: Any) -> float:
        try:
            width = float(value)
        except (TypeError, ValueError, OverflowError):
            self._fail("Gripper opening must be finite and normalized to [0, 1]")
        if not math.isfinite(width) or not 0.0 <= width <= 1.0:
            self._fail("Gripper opening must be finite and normalized to [0, 1]")
        return width

    def _nominal(self, pose: list[float], label: str) -> None:
        for index, (value, lo, hi) in enumerate(zip(pose, self._lo, self._hi, strict=True), 1):
            if not lo <= value <= hi:
                self._fail(f"{label} J{index}={value:.9f} is outside nominal limits")

    def _excursion(self, pose: list[float], baseline: list[float], label: str) -> None:
        for index, (value, start) in enumerate(zip(pose, baseline, strict=True), 1):
            if abs(value - start) > self.MAX_EXCURSION + 1e-12:
                self._fail(f"{label} J{index} excursion exceeds 0.01 rad")

    def _leader_target(self) -> list[float]:
        self._check_live()
        pose = self._joints(self._invoke(self._leader.get_joint_positions), "Leader readback")
        self._excursion(pose, self._leader_start, "Leader")
        self._leader_delta = pose[self._index] - self._leader_start[self._index]
        target = self._follower_start.copy()
        target[self._index] += self._leader_delta
        self._nominal(target, "Relative follower target")
        self._pending = target.copy()
        return target

    def _follower_feedback(self, values: Any) -> list[float]:
        pose = self._joints(values, "Follower readback")
        self._nominal(pose, "Follower readback")
        self._excursion(pose, self._follower_start, "Follower")
        if any(abs(value - target) > self.MAX_TRACKING_ERROR + 1e-12
               for value, target in zip(pose, self._command, strict=True)):
            self._fail("Follower tracking error exceeds 0.003 rad")
        opening = self._width(self._invoke(self._follower.gripper_get_width))
        if abs(opening - self._gripper_start) > self.MAX_GRIPPER_DRIFT + 1e-12:
            self._fail("Follower gripper drift exceeds 0.02 normalized opening")
        return pose

    def _check_gap(self, now: float) -> None:
        if self._last_send is not None and now - self._last_send > self.MAX_SEND_GAP + 1e-12:
            self._fail("Relative teleop send gap exceeds 0.2 seconds (host clock)")

    def _send(self, joints: list[float], gripper: float) -> bool:
        self._check_live()
        desired = self._joints(joints, "Relative follower target")
        self._nominal(desired, "Relative follower target")
        self._excursion(desired, self._follower_start, "Target")
        if self._pending is None or desired != self._pending:
            self._fail("Relative target requires a matching fresh leader-proxy reading")
        if self._width(gripper) != self._gripper_start:
            self._fail("Relative teleop must preserve the captured follower gripper opening")
        if self._sent_count != self._observed_count:
            self._fail("Previous relative teleop command has no readback observation")
        self._follower_feedback(self._invoke(self._follower.get_joint_positions))
        self._check_live()
        now = time.monotonic()
        self._check_gap(now)
        command = self._follower_start.copy()
        if self._last_send is not None:
            maximum = min(self.MAX_STEP, self.MAX_SPEED * max(0.0, now - self._last_send))
            difference = desired[self._index] - self._command[self._index]
            change = math.copysign(min(abs(difference), maximum), difference)
            command[self._index] = self._command[self._index] + change
        self._nominal(command, "Slew-limited follower target")
        result = self._invoke(
            self._follower.send_teleop_action, command.copy(), self._gripper_start,
        )
        if result is not True:
            self._fail("Follower rejected relative teleop command")
        self._command = command
        self._pending = None
        self._sent_desired = desired
        self._sent_leader_delta = self._leader_delta
        self._last_send = now
        self._sent_count += 1
        return True

    def on_step(self, leader_targets: list[float], follower_readback: list[float]) -> None:
        self._check_live()
        if self._sent_count != self._observed_count + 1:
            self._fail("Relative teleop observation requires one new successful command")
        if self._joints(leader_targets, "Bridge target") != self._sent_desired:
            self._fail("Bridge observation does not match the submitted relative target")
        follower_pose = self._follower_feedback(follower_readback)
        now = time.monotonic()
        self._check_gap(now)
        self._observed_count = self._sent_count
        leader_delta = self._sent_leader_delta
        follower_delta = follower_pose[self._index] - self._follower_start[self._index]
        outward = (
            abs(leader_delta) >= self.REQUIRED_EXCURSION
            and leader_delta * follower_delta > 0
            and abs(follower_delta - leader_delta) <= self.EVIDENCE_TOLERANCE
        )
        if not self._outward_verified:
            if outward:
                if self._outward_since is None:
                    self._outward_since = now
                if now - self._outward_since >= self.EVIDENCE_DURATION:
                    self._outward_verified = True
            else:
                self._outward_since = None
        returned = (
            abs(leader_delta) <= self.EVIDENCE_TOLERANCE
            and abs(follower_delta) <= self.EVIDENCE_TOLERANCE
        )
        if self._outward_verified and returned:
            if self._return_since is None:
                self._return_since = now
            self._return_verified = now - self._return_since >= self.EVIDENCE_DURATION
        else:
            self._return_since = None
            self._return_verified = False
        if now - self._last_status >= 0.5:
            command_delta = self._command[self._index] - self._follower_start[self._index]
            print(
                f"Relative J{self._index + 1}: raw leader={leader_delta:+.6f} rad, "
                f"follower={follower_delta:+.6f} rad, command={command_delta:+.6f} rad",
                flush=True,
            )
            self._last_status = now

    def finish(self) -> None:
        """Require observed outward tracking and a sustained final return; send nothing."""
        self._check_live()
        self._check_gap(time.monotonic())
        if self._sent_count == 0 or self._sent_count != self._observed_count:
            self._fail("Relative teleop has no complete command/readback evidence")
        final = self._follower_feedback(self._invoke(self._follower.get_joint_positions))
        if abs(final[self._index] - self._follower_start[self._index]) > self.EVIDENCE_TOLERANCE:
            self._fail("Follower has not remained at the captured pose")
        raw = self._joints(self._invoke(self._leader.get_joint_positions), "Final leader readback")
        self._excursion(raw, self._leader_start, "Leader")
        if abs(raw[self._index] - self._leader_start[self._index]) > self.EVIDENCE_TOLERANCE:
            self._fail("Leader has not remained at the captured pose")
        if not self._outward_verified or not self._return_verified:
            self._fail("Relative teleop lacks sustained outward tracking and return evidence")
        self._check_live()
        self._check_gap(time.monotonic())
        print(
            f"PASS: relative J{self._index + 1} outward tracking and return observed for "
            "at least 0.5s each; follower gripper target stayed fixed. "
            "This does not validate absolute-pose or gripper teleoperation.", flush=True,
        )
