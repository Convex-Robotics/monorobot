"""SafetyMonitor: refuses motion commands past an adapter's ``CAPABILITIES`` limits, before the adapter runs them.

A robot with several arms declares each arm's joint limits under ``arms``; each arm view is checked against its own.
"""

from __future__ import annotations

import functools
import inspect
import logging
import math
import numbers
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class SafetyViolation(RuntimeError):
    """Raised when a command would violate a safety constraint; the message names the limit."""

@dataclass
class RobotCapabilities:
    """Physical limits SafetyMonitor checks against, built from an adapter's ``CAPABILITIES``.

    Not the same class as ``hal.capabilities.RobotCapabilities`` (the descriptive spec sheet). Distances in metres,
    angles in radians, force in Newtons. ``min_z_m`` keeps the arm off the table. Empty joint limits mean no joint
    check; ``max_base_speed_m_s`` 0 means not a mobile robot; ``max_vyaw_rad_s`` 0 means no yaw-rate check.
    """

    max_reach_m: float = 1.0
    min_z_m: float = -0.05
    joint_limits_lo: list[float] = field(default_factory=list)
    joint_limits_hi: list[float] = field(default_factory=list)
    max_base_speed_m_s: float = 0.0
    max_vyaw_rad_s: float = 0.0
    max_gripper_force_n: float = 50.0
    extras: dict = field(default_factory=dict)
    arms: dict[str, tuple[list[float], list[float]]] = field(default_factory=dict)
    main_arm: str | None = None

    @classmethod
    def from_dict(cls, d: dict) -> RobotCapabilities:
        """Build from a ``CAPABILITIES`` dict; missing or None keys use the defaults.

        A missing ``max_vyaw_rad_s`` is read from ``max_yaw_rate_rad_s``, its name in ``hal.capabilities``.
        Raises ``ValueError`` for an ``arms`` or ``main_arm`` the check could not read, so no arm goes unchecked.
        """
        defaults = cls()

        def get(key: str, default: Any) -> Any:
            value = d.get(key)
            return default if value is None else value

        return cls(
            max_reach_m=get("max_reach_m", defaults.max_reach_m),
            min_z_m=get("min_z_m", defaults.min_z_m),
            joint_limits_lo=get("joint_limits_lo", []),
            joint_limits_hi=get("joint_limits_hi", []),
            max_base_speed_m_s=get("max_base_speed_m_s", defaults.max_base_speed_m_s),
            max_vyaw_rad_s=get("max_vyaw_rad_s", get("max_yaw_rate_rad_s", defaults.max_vyaw_rad_s)),
            max_gripper_force_n=get("max_gripper_force_n", defaults.max_gripper_force_n),
            extras=get("extras", {}),
            arms=_arm_limits(get("arms", {})),
            main_arm=_main_arm(d.get("main_arm"), d.get("arms") or {}),
        )

    @classmethod
    def of(cls, adapter: Any) -> RobotCapabilities:
        """The limits an adapter class or instance declares in ``CAPABILITIES``; the defaults if unreadable."""
        from monorobot.hal.capabilities import normalize_capabilities

        try:
            declared = normalize_capabilities(getattr(adapter, "CAPABILITIES", None))
        except TypeError as exc:
            logger.warning("%s; checking the default limits instead", exc)
            declared = {}
        return cls.from_dict(declared)

def _arm_limits(declared: Any) -> dict[str, tuple[list[float], list[float]]]:
    if not isinstance(declared, Mapping):
        raise ValueError(f"CAPABILITIES['arms'] must map each arm's name to its limits, not {declared!r}")
    out: dict[str, tuple[list[float], list[float]]] = {}
    for name, arm in declared.items():
        lo = arm.get("joint_limits_lo") if isinstance(arm, Mapping) else None
        hi = arm.get("joint_limits_hi") if isinstance(arm, Mapping) else None
        if not isinstance(lo, Sequence) or not isinstance(hi, Sequence) or not lo or len(lo) != len(hi):
            raise ValueError(
                f"CAPABILITIES['arms'][{name!r}] needs joint_limits_lo and joint_limits_hi, one per joint of the arm"
            )
        out[str(name)] = ([float(v) for v in lo], [float(v) for v in hi])
    return out


def _endless(extras: Any) -> frozenset[int]:
    declared = extras.get("continuous_joints", ()) if isinstance(extras, Mapping) else ()
    if not isinstance(declared, Sequence) or isinstance(declared, str) or \
            not all(isinstance(i, int) and not isinstance(i, bool) for i in declared):
        raise ValueError(f"CAPABILITIES['extras']['continuous_joints'] must list joint indexes, not {declared!r}")
    return frozenset(declared)


def _main_arm(name: Any, arms: Any) -> str | None:
    if name is None:
        return None
    if name not in arms:
        raise ValueError(f"CAPABILITIES['main_arm'] is {name!r}, which is not one of its arms")
    return str(name)


class SafetyMonitor:
    """Pre-dispatch validator: a violating command never reaches the adapter.

    ``arm`` names the arm whose joint limits ``move_joints`` is checked against; by default the robot's
    ``main_arm``, else the robot's own ``joint_limits_lo`` and ``joint_limits_hi``.
    """

    def __init__(self, capabilities: RobotCapabilities, arm: str | None = None) -> None:
        self.caps = capabilities
        self.arm = arm if arm is not None else capabilities.main_arm
        # Joints that turn without end (``extras["continuous_joints"]``) take any finite angle: the driver normalises.
        self._endless: frozenset[int] = frozenset()
        if self.arm is None:
            self._joint_lo, self._joint_hi = capabilities.joint_limits_lo, capabilities.joint_limits_hi
            self._endless = _endless(capabilities.extras)
        elif self.arm in capabilities.arms:
            self._joint_lo, self._joint_hi = capabilities.arms[self.arm]
        else:
            raise ValueError(f"this robot declares no {self.arm} arm")

    @classmethod
    def for_adapter(cls, adapter: Any) -> SafetyMonitor:
        return cls(RobotCapabilities.of(adapter))

    def for_arm(self, arm: str) -> SafetyMonitor:
        """The monitor of one of the robot's ``arms``: its joint limits, the robot's other limits."""
        return SafetyMonitor(self.caps, arm)

    def validate(self, method: str, params: dict) -> None:
        """Raise ``SafetyViolation`` if ``method(**params)`` would exceed a limit or carries a non-finite number.

        A method with no limit check passes.
        """
        refuse_non_finite(method, (), params)
        self._check_limits(method, params)

    def _check_limits(self, method: str, params: dict) -> None:
        handler = self._VALIDATORS.get(method)
        if handler is not None:
            handler(self, params)

    def validate_call(
        self,
        method: str,
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
        adapter_method: Callable[..., Any] | None = None,
    ) -> None:
        """``validate`` a call ``adapter.<method>(*args, **kwargs)`` as an app makes it.

        Positional arguments are named after the mixin's signature, not the adapter's. Given ``adapter_method``, a
        checked value passed under the adapter's own parameter name is refused rather than let through unchecked.
        """
        refuse_non_finite(method, args, kwargs)
        names = _PARAMETERS.get(method)
        if names is None:
            return
        params = dict(zip(names, args))
        params.update(kwargs)
        if adapter_method is not None:
            _refuse_unreadable(method, params, kwargs, adapter_method)
        self._check_limits(method, params)

    def _validate_move_to_pose(self, params: dict) -> None:
        position = params.get("position")
        if position is None:
            return
        pos = np.asarray(position, dtype=float)
        dist = float(np.linalg.norm(pos))
        if dist > self.caps.max_reach_m:
            raise SafetyViolation(
                f"Position distance {dist:.3f}m exceeds max reach {self.caps.max_reach_m}m"
            )
        if pos[2] < self.caps.min_z_m:
            raise SafetyViolation(
                f"Z={pos[2]:.3f}m is below floor limit {self.caps.min_z_m}m"
            )

    def _validate_move_joints(self, params: dict) -> None:
        joints = params.get("joints")
        if joints is None:
            return
        lo = self._joint_lo
        hi = self._joint_hi
        if not lo or not hi:
            return
        arm = f"{self.arm.capitalize()} arm: " if self.arm else ""
        if self.arm and len(joints) > len(lo):
            raise SafetyViolation(
                f"{arm}{len(joints)} joint values for an arm of {len(lo)} joints; refused, nothing was sent"
            )
        for i, j in enumerate(joints):
            if i in self._endless:
                continue
            if i < len(lo) and j < lo[i]:
                raise SafetyViolation(
                    f"{arm}Joint {i} angle {j:.3f} rad below lower limit {lo[i]:.3f} rad"
                )
            if i < len(hi) and j > hi[i]:
                raise SafetyViolation(
                    f"{arm}Joint {i} angle {j:.3f} rad above upper limit {hi[i]:.3f} rad"
                )

    def _validate_move_base(self, params: dict) -> None:
        if self.caps.max_base_speed_m_s <= 0:
            return
        vx = params.get("vx", 0.0)
        vy = params.get("vy", 0.0)
        speed = float(np.hypot(vx, vy))
        if speed > self.caps.max_base_speed_m_s:
            raise SafetyViolation(
                f"Base speed {speed:.2f} m/s exceeds limit {self.caps.max_base_speed_m_s} m/s"
            )
        vyaw = abs(params.get("vyaw", 0.0))
        if self.caps.max_vyaw_rad_s > 0 and vyaw > self.caps.max_vyaw_rad_s:
            raise SafetyViolation(
                f"Yaw rate {vyaw:.2f} rad/s exceeds limit {self.caps.max_vyaw_rad_s} rad/s"
            )

    def _validate_gripper_close(self, params: dict) -> None:
        """Checks the commanded force, not the measured one."""
        force = params.get("force")
        if force is None:
            force = self.caps.extras.get("default_gripper_force_n", 10.0)
        if force > self.caps.max_gripper_force_n:
            raise SafetyViolation(
                f"Gripper force {force}N exceeds limit {self.caps.max_gripper_force_n}N"
            )

    _VALIDATORS: dict = {
        "move_to_pose": _validate_move_to_pose,
        "move_joints": _validate_move_joints,
        "move_base": _validate_move_base,
        "gripper_close": _validate_gripper_close,
    }

#: Motion calls: every number in them must be finite (``refuse_non_finite``).
MOTION_METHODS: frozenset[str] = frozenset({
    "move_to_pose", "move_joints", "send_teleop_action", "gripper_open", "gripper_close",
    "move_base", "navigate_to", "body_pose",
})

CHECKED_METHODS: frozenset[str] = frozenset(SafetyMonitor._VALIDATORS) | MOTION_METHODS

# Parameter order of each checked method, as the mixins of ``hal.base`` declare it. The two must stay in step.
_PARAMETERS: dict[str, tuple[str, ...]] = {
    "move_to_pose": ("position", "orientation", "speed"),
    "move_joints": ("joints", "speed"),
    "move_base": ("vx", "vy", "vyaw"),
    "gripper_close": ("force",),
}

_MOTION_PARAMETERS: dict[str, tuple[str, ...]] = {
    **_PARAMETERS,
    "send_teleop_action": ("arm_joints_rad", "gripper_width"),
    "gripper_open": ("width",),
    "navigate_to": ("x", "y", "theta"),
    "body_pose": ("roll", "pitch", "yaw"),
}

# How deep ``refuse_non_finite`` looks into nested lists. A number nested deeper is not checked.
_MAX_DEPTH = 4


def _non_finite(value: Any, where: str, depth: int = 0) -> tuple[str, Any] | None:
    if isinstance(value, bool) or value is None or isinstance(value, (str, bytes)):
        return None
    if isinstance(value, numbers.Real):
        return None if math.isfinite(value) else (where, value)
    if depth >= _MAX_DEPTH:
        return None
    if isinstance(value, np.ndarray):
        if value.ndim == 0:                        # np.array(nan): one number, not a list of them
            return _non_finite(value.item(), where, depth)
        if value.dtype.kind == "f":
            bad = np.argwhere(~np.isfinite(value))
            if bad.size:
                index = tuple(int(i) for i in bad[0])
                return f"{where}[{', '.join(map(str, index))}]", value[index]
            return None
        if value.dtype.kind != "O":
            return None
        value = value.tolist()
    if isinstance(value, Mapping):
        items: Any = ((f"{where}[{key!r}]", item) for key, item in value.items())
    elif isinstance(value, (list, tuple)):
        items = ((f"{where}[{i}]", item) for i, item in enumerate(value))
    else:
        return None
    for label, item in items:
        found = _non_finite(item, label, depth + 1)
        if found is not None:
            return found
    return None


def refuse_non_finite(method: str, args: Sequence[Any], kwargs: Mapping[str, Any]) -> None:
    """Raise ``SafetyViolation`` if a motion call (``MOTION_METHODS``) carries a NaN or an infinite number.

    A NaN passes every limit check, as no comparison with it is true, so it is refused before anything else.
    ``send_teleop_action``'s grip is one number, or two (left, right) for a pair of arms; anything else is refused.
    """
    if method not in MOTION_METHODS:
        return
    names = _MOTION_PARAMETERS.get(method, ())
    labelled = [(names[i] if i < len(names) else f"argument {i + 1}", value) for i, value in enumerate(args)]
    labelled += list(kwargs.items())
    for label, value in labelled:
        found = _non_finite(value, label)
        if found is not None:
            where, number = found
            raise SafetyViolation(
                f"{method}: {where} is {number}, not a finite number; refused, nothing was sent"
            )
    if method == "send_teleop_action":
        grip = args[1] if len(args) > 1 else kwargs.get("gripper_width", _NO_GRIP)
        if grip is not _NO_GRIP and not _one_grip_or_a_pair(grip):
            raise SafetyViolation(
                f"send_teleop_action: gripper_width is {grip!r}: give one number, or two (left, right) for a pair "
                "of arms; refused, nothing was sent"
            )


# A send_teleop_action whose grip is passed under another name, which the check leaves to the driver.
_NO_GRIP = object()


def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _one_grip_or_a_pair(grip: Any) -> bool:
    if isinstance(grip, np.ndarray):
        grip = grip.item() if grip.ndim == 0 else grip.tolist()
    if _is_number(grip):
        return True
    return isinstance(grip, (list, tuple)) and len(grip) == 2 and all(_is_number(g) for g in grip)

_CHECKED_VALUES: dict[str, tuple[str, ...]] = {
    "move_to_pose": ("position",),
    "move_joints": ("joints",),
    "move_base": ("vx", "vy", "vyaw"),
    "gripper_close": ("force",),
}

def _refuse_unreadable(
    method: str, params: Mapping[str, Any], kwargs: Mapping[str, Any], adapter_method: Callable[..., Any],
) -> None:
    """Raise ``SafetyViolation`` if a value the check reads may hide under a keyword the mixin does not name."""
    unknown = sorted(set(kwargs) - set(_PARAMETERS[method]))
    if not unknown:
        return
    try:
        accepted = inspect.signature(adapter_method).parameters
    except (TypeError, ValueError):
        accepted = {}
    unreadable = [name for name in _CHECKED_VALUES[method] if name not in params and name not in accepted]
    if unreadable:
        raise SafetyViolation(
            f"{method}({', '.join(f'{name}=...' for name in unknown)}) can't be checked against the "
            f"robot's limits: pass {' and '.join(unreadable)} by position or by that name"
        )

def check_calls(adapter: Any) -> Any:
    """Wrap the adapter's ``CHECKED_METHODS``, on this instance, so a call past its limits raises ``SafetyViolation``.

    A checked method called by another checked one is checked once, at the outer call. For each of the robot's
    ``arms``, ``get_<arm>_arm()`` returns its view checked against that arm's limits. Returns ``adapter``.
    """
    monitor = SafetyMonitor.for_adapter(adapter)
    inside = threading.local()
    _check_methods(adapter, monitor, inside)
    for arm in monitor.caps.arms:
        getter = getattr(adapter, f"get_{arm}_arm", None)
        if callable(getter):
            setattr(adapter, f"get_{arm}_arm", _checked_view(getter, monitor.for_arm(arm), inside))
    return adapter


def _check_methods(target: Any, monitor: SafetyMonitor, inside: threading.local) -> None:
    def wrap(method: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def checked(*args: Any, **kwargs: Any) -> Any:
            if getattr(inside, "active", False):
                return fn(*args, **kwargs)
            monitor.validate_call(method, args, kwargs, fn)
            inside.active = True
            try:
                return fn(*args, **kwargs)
            finally:
                inside.active = False
        return checked

    for method in CHECKED_METHODS:
        fn = getattr(target, method, None)
        if callable(fn):
            setattr(target, method, wrap(method, fn))


def _checked_view(getter: Callable[..., Any], monitor: SafetyMonitor, inside: threading.local) -> Callable[..., Any]:
    @functools.wraps(getter)
    def checked_getter(*args: Any, **kwargs: Any) -> Any:
        view = getter(*args, **kwargs)
        if view is not None and getattr(view, "_checked_by", None) is not monitor:
            _check_methods(view, monitor, inside)
            view._checked_by = monitor          # a getter that hands out the same view again is not wrapped twice
        return view
    return checked_getter
