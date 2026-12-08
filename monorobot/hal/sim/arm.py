"""The simulated arm behind each simulated adapter: joints in degrees, motors, a 60 Hz motion thread and the
state file.

Any simulated arm uses it: the adapter gives the joint limits and what a read says when the motors' power is off.
Serve fakes an unplug (``connected: false``) or a power cut (``powered: false``) by writing the state file.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from monorobot.hal.sim.state import read_state, state_path, update_state

logger = logging.getLogger(__name__)

TICK_S = 1.0 / 60.0
MAX_TICK_S = 0.25
MAX_SPEED_DEG_S = 180.0
GRIPPER_OPENING_PER_S = 2.0
WRITE_INTERVAL_S = 1.0
POLL_INTERVAL_S = 0.1

JointsDegAndOpeningAt = Callable[[float], tuple[np.ndarray, float]]


class SimStateError(ValueError):
    """The state file holds a pose the arm can't start from (a number that isn't finite)."""


def unanswered(label: str) -> str:
    """What a read says when no motor answers, for a simulated arm whose power is off."""
    return f"{label}: no motor answered (simulated: its motors' power is off)"


def limits_arrays(limits_deg: Sequence[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """``(lo, hi)`` arrays from ``[(lo, hi), ...]`` in degrees, one pair per joint."""
    lo = np.array([float(low) for low, _ in limits_deg])
    hi = np.array([float(high) for _, high in limits_deg])
    if lo.size == 0 or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo <= hi)):
        raise ValueError(f"joint limits must be finite (lo, hi) pairs with lo <= hi, got {list(limits_deg)!r}")
    return lo, hi


def positive_scale(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value > 0):
        raise ValueError(f"time_scale must be a positive number, got {value!r}")
    return float(value)


class SimArm:
    """One simulated arm. The adapter owns the rules (stops, ``on_exit``); this owns the physics.

    ``limits_deg`` is one ``(lo, hi)`` pair per joint, in degrees: every pose and goal is clamped to it.
    ``unanswered`` is what a read raises (as ``ConnectionError``) while the motors' power is off.
    ``start_words`` says how the arm starts with no state file, for the message about a file it can't start from.
    """

    def __init__(
        self,
        *,
        slug: str,
        label: str,
        robot_id: str,
        state_dir: Path | str | None,
        time_scale: float,
        start_pose_deg: np.ndarray,
        limits_deg: Sequence[tuple[float, float]],
        unanswered: Callable[[str], str] = unanswered,
        start_words: str = "from its starting pose",
    ) -> None:
        self._lo, self._hi = limits_arrays(limits_deg)
        self._unanswered = unanswered
        self.start_words = start_words
        self.slug = slug
        self.label = label
        self.robot_id = robot_id
        self.path = state_path(robot_id, state_dir)
        self.time_scale = positive_scale(time_scale)
        self.lock = threading.RLock()
        self.q = self.clamp(start_pose_deg)
        self.goal = self.q.copy()
        self.gripper = 1.0                 # opening: 0.0 closed, 1.0 open
        self.gripper_goal = 1.0
        self.torque_on = False
        self.held = False
        self.moving = False
        self.cap_deg_s = MAX_SPEED_DEG_S
        self.script: JointsDegAndOpeningAt | None = None
        self.sim_time = 0.0
        self.session = False
        self.unplugged = False
        self.unpowered = False
        self._thread: threading.Thread | None = None
        self._halt = threading.Event()
        self._write_soon = False
        self._last_write = 0.0
        self._last_poll = 0.0
        self._seen_mtime: int | None = None
        self._stepped_at: float | None = None

    def clamp(self, joints_deg: Any) -> np.ndarray:
        """``joints_deg`` clamped to this arm's joint limits."""
        return np.clip(np.asarray(joints_deg, dtype=float), self._lo, self._hi)

    def load(self) -> dict[str, Any] | None:
        """Take the pose and motors from the state file, if there is one, and return its fields."""
        state = read_state(self.path)
        if state is None:
            return None
        joints = state.get("joints_deg")
        pose: list[float] | None = None
        if isinstance(joints, list) and len(joints) == len(self.q):
            try:
                pose = [float(v) for v in joints]
            except (TypeError, ValueError):
                logger.warning("sim: %s has bad joints_deg; starting from the default pose", self.path)
        gripper = state.get("gripper")
        opening = float(gripper) if isinstance(gripper, (int, float)) and not isinstance(gripper, bool) else None
        if (pose is not None and not all(math.isfinite(v) for v in pose)) or (
            opening is not None and not math.isfinite(opening)
        ):
            raise SimStateError(
                f"{self.label} {self.robot_id}: {self.path} holds a pose that is not a finite number "
                f"(joints_deg {joints}, gripper {gripper}), so the arm won't start from it. Delete the "
                f"file to start the arm {self.start_words}."
            )
        with self.lock:
            if pose is not None:
                self.q = self.clamp(pose)
            if opening is not None:
                self.gripper = min(1.0, max(0.0, opening))
            self.torque_on = state.get("torque") == "on"
            self.held = state.get("held") is True
            self.goal = self.q.copy()
            self.gripper_goal = self.gripper
        return state

    def write(self) -> dict[str, Any]:
        """Write this arm's fields into the state file and take in serve's (``connected``)."""
        with self.lock:
            fields = {
                "type": self.slug,
                "joints_deg": [round(float(v), 3) for v in self.q],
                "gripper": round(self.gripper, 4),
                "torque": "on" if self.torque_on else "off",
                "held": bool(self.held),
            }
            self._write_soon = False
        state = update_state(self.path, fields)
        self._last_write = time.monotonic()
        self._note_connected(state)
        return state

    def write_soon(self) -> None:
        """Have the thread write the file at its next tick (for callers that must not wait on it)."""
        self._write_soon = True

    def _poll(self) -> None:
        self._last_poll = time.monotonic()
        try:
            mtime = os.stat(self.path).st_mtime_ns
        except OSError:
            return
        if mtime == self._seen_mtime:
            return
        self._seen_mtime = mtime
        state = read_state(self.path)
        if state is not None:
            self._note_connected(state)

    def _note_connected(self, state: dict[str, Any]) -> None:
        if state.get("connected") is False and self.session and not self.unplugged:
            with self.lock:
                self.unplugged = True
                self.script = None
            logger.warning("sim: %s %s was unplugged.", self.label, self.robot_id)
        if state.get("powered") is False and self.session and not self.unpowered:
            with self.lock:
                self.unpowered = True
                self.script = None
                self.moving = False
            logger.warning("sim: %s %s lost its motors' power.", self.label, self.robot_id)

    def start(self) -> None:
        self.session = True
        self.unplugged = False
        self.unpowered = False
        self._halt.clear()
        self._stepped_at = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"sim-{self.robot_id}")
        self._thread.start()

    def stop(self) -> None:
        self._halt.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None
        with self.lock:
            self.script = None
            self.moving = False
        try:
            self.write()
        except OSError as exc:
            logger.warning("sim: could not write %s: %s", self.path, exc)
        self.session = False

    def _run(self) -> None:
        while not self._halt.wait(TICK_S):
            self.advance()
            now = time.monotonic()
            try:
                if self._write_soon or now - self._last_write >= WRITE_INTERVAL_S:
                    self.write()
                elif now - self._last_poll >= POLL_INTERVAL_S:
                    self._poll()
            except OSError as exc:
                logger.warning("sim: could not update %s: %s", self.path, exc)
                self._last_write = now   # try again in a second, not every tick

    def advance(self) -> None:
        """Bring the simulated clock up to now; an adapter calls it before it reads the pose."""
        with self.lock:
            now = time.monotonic()
            if self._stepped_at is not None:
                self.step(min(max(0.0, now - self._stepped_at), MAX_TICK_S) * self.time_scale)
            self._stepped_at = now

    def step(self, sim_dt: float) -> None:
        with self.lock:
            self.sim_time += sim_dt
            if self.script is not None:
                q, opening = self.script(self.sim_time)
                self.moving = bool(np.any(np.abs(q - self.q) > 1e-9))
                self.q = self.clamp(q)
                self.goal = self.q.copy()
                self.gripper = self.gripper_goal = min(1.0, max(0.0, opening))
                return
            if not self.torque_on or self.unpowered:
                self.moving = False
                return
            delta = self.goal - self.q
            farthest = float(np.max(np.abs(delta)))
            max_step = self.cap_deg_s * sim_dt
            if farthest <= max_step:
                self.q = self.goal.copy()
            else:
                self.q = self.q + delta * (max_step / farthest)
            gripper_step = GRIPPER_OPENING_PER_S * sim_dt
            gripper_delta = self.gripper_goal - self.gripper
            if abs(gripper_delta) <= gripper_step:
                self.gripper = self.gripper_goal
            else:
                self.gripper += math.copysign(gripper_step, gripper_delta)
            self.moving = farthest > 0 or gripper_delta != 0

    def check(self) -> None:
        """Raise what the real arm raises when its link is closed or gone, or its motors don't answer."""
        if not self.session or self.unplugged:
            raise RuntimeError(f"{self.label} is not connected. Call connect() first.")
        if self.unpowered:
            raise ConnectionError(self._unanswered(self.label))

    def set_goal(self, joints_deg: Any, gripper: float | None = None, *, cap_deg_s: float = MAX_SPEED_DEG_S) -> None:
        """Move toward ``joints_deg``, clamped to the joint limits. Raises ``ValueError`` for a non-finite value."""
        goal = np.asarray(joints_deg, dtype=float)
        if not np.all(np.isfinite(goal)) or (gripper is not None and not math.isfinite(gripper)):
            raise ValueError(
                f"{self.label}: a goal of {goal.tolist()} (gripper {gripper}) holds a value that is not a "
                "finite number; nothing was set"
            )
        with self.lock:
            self.goal = self.clamp(goal)
            if gripper is not None:
                self.gripper_goal = min(1.0, max(0.0, float(gripper)))
            self.cap_deg_s = cap_deg_s

    def freeze(self) -> None:
        with self.lock:
            self.goal = self.q.copy()
            self.gripper_goal = self.gripper
            self.cap_deg_s = MAX_SPEED_DEG_S

    def joints_rad(self) -> list[float]:
        with self.lock:
            return [math.radians(v) for v in self.q]

    def reached(self) -> bool:
        with self.lock:
            return bool(np.all(self.q == self.goal)) and self.gripper == self.gripper_goal

    def wait_until_reached(self, stopped: Callable[[], bool], timeout_s: float) -> bool:
        """Wait (real time) until the arm is at its goal: True, or False on ``stopped()`` or the timeout."""
        deadline = time.monotonic() + timeout_s
        while True:
            if stopped() or self.unplugged or self.unpowered:
                return False
            if self.reached():
                return True
            if time.monotonic() >= deadline or not self.session:
                return False
            time.sleep(0.005)

    def travel_time_s(self, target_deg: np.ndarray, cap_deg_s: float) -> float:
        """Real seconds to reach ``target_deg`` at ``cap_deg_s``."""
        with self.lock:
            farthest = float(np.max(np.abs(self.clamp(target_deg) - self.q)))
        return farthest / cap_deg_s / self.time_scale


__all__ = ["MAX_SPEED_DEG_S", "SimArm", "SimStateError", "limits_arrays", "positive_scale", "unanswered"]
