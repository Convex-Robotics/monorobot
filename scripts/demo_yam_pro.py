#!/usr/bin/env python3
"""Inspect a YAM Pro pair configuration, then optionally connect or mirror.

Default: print configuration without importing the SDK or connecting hardware.
``--connect`` starts powered SDK control and samples joint positions for 10 seconds. It needs
``--leader-channel`` and ``--follower-channel``: no CAN channel is guessed, as can0 may be the other arm.
``--connect --mirror`` mirrors an already aligned leader/follower pair.
Add ``--align-before-mirror`` to slowly move the follower to a captured leader pose first.
``--connect --small-motion`` moves one follower joint slowly, then returns it.
``--connect --small-teleop`` follows one leader joint relative to the starting poses.
Linear-gripper calibration does not position-hold the arm: joints can sag during
startup. Physical arm support is required as well as clear gripper travel.
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import time
from collections.abc import Callable
from typing import Any

MAX_SMALL_MOTION_RAD = 0.01
OTHER_JOINT_DRIFT_LIMIT_RAD = 0.01
STARTUP_OBSERVATION_S = 2.0
STARTUP_STABLE_WINDOW_S = 0.5
STARTUP_STABILITY_RAD = 0.001
STARTUP_SAMPLE_PERIOD_S = 1.0 / 30.0
ALIGNMENT_SPEED_RAD_S = 0.02
MAX_ALIGNMENT_DURATION_S = 120.0
LEADER_STARTUP_DRIFT_RAD = 0.01

def _positive_finite(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive finite number") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number

def _small_delta(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a nonzero offset within +/-0.01 rad") from exc
    if not math.isfinite(number) or not 0 < abs(number) <= MAX_SMALL_MOTION_RAD:
        raise argparse.ArgumentTypeError("must be a nonzero offset within +/-0.01 rad")
    return number

def _slow_duration(value: str) -> float:
    number = _positive_finite(value)
    if number < 2.0:
        raise argparse.ArgumentTypeError("must be at least 2 seconds for each motion")
    return number

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    # No defaults: can0 may be the other arm of the pair, which would get this arm's commands.
    parser.add_argument("--leader-channel", help="The leader's CAN interface (required with --connect)")
    parser.add_argument("--follower-channel", help="The follower's CAN interface (required with --connect)")
    parser.add_argument(
        "--leader-gripper", choices=["yam_teaching_handle"], default="yam_teaching_handle",
    )
    parser.add_argument(
        "--follower-gripper", choices=["linear_3507", "linear_4310", "crank_4310"],
        default="linear_3507",
    )
    parser.add_argument("--duration", type=_positive_finite, default=10.0, metavar="SECONDS")
    parser.add_argument("--rate-hz", type=_positive_finite, default=30.0)
    parser.add_argument(
        "--max-relative-target", type=_positive_finite, default=0.1, metavar="RADIANS",
    )
    parser.add_argument(
        "--allow-gripper-calibration", action="store_true",
        help="Allow SDK startup to move a gripper through its calibration procedure",
    )
    parser.add_argument(
        "--connect", action="store_true",
        help="Start the powered SDK controllers and run the bounded sampling loop",
    )
    parser.add_argument(
        "--non-interactive", action="store_true",
        help="Arms are externally supported for automatic disconnect; skip the terminal handoff",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--mirror", action="store_true",
        help="With --connect, send leader targets to an already aligned follower",
    )
    modes.add_argument(
        "--small-motion", action="store_true",
        help="With --connect, move one follower joint by at most 0.01 rad, then return slowly",
    )
    modes.add_argument(
        "--small-teleop", action="store_true",
        help="With --connect, validate bounded relative leader/follower motion on one joint",
    )
    parser.add_argument(
        "--align-before-mirror", action="store_true",
        help="With --mirror, move the follower slowly to a captured valid leader pose first",
    )
    parser.add_argument("--joint", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--delta-rad", type=_small_delta, default=0.005, metavar="RADIANS")
    parser.add_argument(
        "--move-duration", type=_slow_duration, default=3.0, metavar="SECONDS",
        help="Duration of each small-motion leg (minimum 2 seconds; independent of --duration)",
    )
    args = parser.parse_args(argv)
    given = [channel for channel in (args.leader_channel, args.follower_channel) if channel is not None]
    if any(not channel.strip() for channel in given):
        parser.error("leader and follower channels must be non-empty")
    args.leader_channel = args.leader_channel.strip() if args.leader_channel is not None else None
    args.follower_channel = args.follower_channel.strip() if args.follower_channel is not None else None
    if args.connect and (args.leader_channel is None or args.follower_channel is None):
        parser.error("--connect needs --leader-channel and --follower-channel: no CAN channel is guessed, "
                     "as can0 may be the other arm of the pair")
    if args.leader_channel is not None and args.leader_channel == args.follower_channel:
        parser.error("leader and follower must use distinct CAN channels")
    if args.mirror and not args.connect:
        parser.error("--mirror requires --connect; omit both flags to inspect configuration")
    if args.small_motion and not args.connect:
        parser.error("--small-motion requires --connect; omit both flags to inspect configuration")
    if args.align_before_mirror and not args.mirror:
        parser.error("--align-before-mirror requires --mirror")
    if args.small_teleop and not args.connect:
        parser.error("--small-teleop requires --connect; omit both flags to inspect configuration")
    if args.small_teleop and not 5 <= args.duration <= 30:
        parser.error("--small-teleop requires --duration between 5 and 30 seconds")
    if args.small_teleop and args.rate_hz != 30:
        parser.error("--small-teleop requires --rate-hz 30")
    if (args.connect and args.follower_gripper.startswith("linear_")
            and not args.allow_gripper_calibration):
        parser.error(
            "The selected linear follower gripper moves through calibration during SDK startup. "
            "Clear its travel and pass --allow-gripper-calibration to permit connection; "
            "no adapters have been constructed or connected."
        )
    return args

def _load_runtime() -> tuple[type, type, type]:
    # Imported here so the configuration preview needs no optional robot dependency.
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter, YAMProLeaderAdapter
    from monorobot.sdk.teleop import TeleopBridge

    return YAMProLeaderAdapter, YAMProFollowerAdapter, TeleopBridge

def _load_small_teleop_session() -> type:
    from scripts.yam_teleop_validator import SmallTeleopSession

    return SmallTeleopSession

class _CheckedFollower:
    """Turn an adapter's rejected command into a session-ending exception."""

    def __init__(self, follower: Any) -> None:
        self._follower = follower

    def __getattr__(self, name: str) -> Any:
        return getattr(self._follower, name)

    def send_teleop_action(self, joints: list[float], gripper: float) -> bool:
        result = self._follower.send_teleop_action(joints, gripper)
        if result is False:
            raise RuntimeError("Follower rejected a teleop command; ending the mirror session.")
        return result

def require_initial_alignment(leader: Any, follower: Any, maximum: float) -> None:
    leader_joints = list(leader.get_joint_positions())
    follower_joints = list(follower.get_joint_positions())
    if len(leader_joints) != 6 or len(follower_joints) != 6:
        raise RuntimeError("Expected six arm joint readings from each YAM Pro before mirroring.")
    if not all(math.isfinite(value) for value in leader_joints + follower_joints):
        raise RuntimeError("Initial joint readings must all be finite; mirroring refused.")
    differences = [abs(a - b) for a, b in zip(leader_joints, follower_joints, strict=True)]
    if max(differences) > maximum:
        joint = max(range(6), key=differences.__getitem__)
        raise RuntimeError(
            f"Initial joint mismatch is {max(differences):.4f} rad, above "
            f"max_relative_target={maximum:.4f} rad. Mirroring refused. "
            f"Largest gap: J{joint + 1}, leader={leader_joints[joint]:.6f} rad, "
            f"follower={follower_joints[joint]:.6f} rad "
            f"({math.degrees(differences[joint]):.2f} deg apart). "
            "Align the arms deliberately using your hardware procedures, then rerun; "
            "this demo does not move them into alignment."
        )

def _status_printer(*, leader: Any = None, follower: Any = None):
    next_print = 0.0

    def show(leader_joints: list[float], follower_joints: list[float]) -> None:
        nonlocal next_print
        now = time.monotonic()
        if now >= next_print:
            print(f"leader rad: {[round(v, 3) for v in leader_joints]} | "
                  f"follower rad: {[round(v, 3) for v in follower_joints]}", flush=True)
            if leader is not None and follower is not None:
                gaps = [a - b for a, b in zip(leader_joints, follower_joints, strict=True)]
                print(
                    f"J1..J6 leader-minus-follower rad: {[round(v, 4) for v in gaps]} | "
                    "gripper opening (0=closed, 1=open): "
                    f"leader={leader.gripper_get_width():.4f}, "
                    f"follower={follower.gripper_get_width():.4f}", flush=True,
                )
            next_print = now + 0.5

    return show

def sample_pair(leader: Any, follower: Any, duration_s: float, rate_hz: float) -> None:
    show = _status_printer(leader=leader, follower=follower)
    deadline = time.monotonic() + duration_s
    next_tick = time.monotonic()
    while time.monotonic() < deadline:
        show(leader.get_joint_positions(), follower.get_joint_positions())
        next_tick += 1.0 / rate_hz
        time.sleep(max(0.0, min(next_tick, deadline) - time.monotonic()))

def _finite_joint_positions(values: Any, label: str) -> list[float]:
    try:
        pose = [float(v) for v in values]
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"{label} must contain six finite joint readings.") from exc
    if len(pose) != 6 or not all(math.isfinite(v) for v in pose):
        raise RuntimeError(f"{label} must contain six finite joint readings.")
    return pose

def _nominal_pose(values: Any, lo: list[float], hi: list[float], label: str) -> list[float]:
    pose = _finite_joint_positions(values, label)
    for index, (value, lower, upper) in enumerate(zip(pose, lo, hi, strict=True), 1):
        if not lower <= value <= upper:
            raise RuntimeError(
                f"{label} J{index}={value:.6f} rad is outside nominal "
                f"[{lower:.6f}, {upper:.6f}] rad; motion refused. "
                "No target sent; joint limits are unchanged."
            )
    return pose

def _settled_follower_pose(
    follower: Any, lo: list[float], hi: list[float], *,
    check_leader: Callable[[], Any] | None = None,
) -> list[float]:
    """Observe the powered hold without sending targets; require a stable, in-range final window.

    The times are host readback times, not SDK feedback timestamps, so they do not prove feedback freshness.
    """
    print(
        f"Observing follower for {STARTUP_OBSERVATION_S:g}s before motion; "
        "existing powered SDK hold remains active. No test targets during observation. "
        f"The final {STARTUP_STABLE_WINDOW_S:g}s must stay within nominal limits "
        f"with joint ranges <= {STARTUP_STABILITY_RAD:g} rad.", flush=True,
    )
    deadline = time.monotonic() + STARTUP_OBSERVATION_S
    samples: list[tuple[float, list[float]]] = []

    def require_live_follower() -> None:
        if follower.is_stopped():
            raise RuntimeError("Follower stopped during startup observation; no test target sent.")
        if not follower.is_connected():
            raise RuntimeError(
                "Follower disconnected during startup observation; no test target sent."
            )

    while True:
        require_live_follower()
        pose = _finite_joint_positions(follower.get_joint_positions(), "Startup observation")
        require_live_follower()
        if check_leader is not None:
            check_leader()
        now = time.monotonic()
        if samples:
            if now - samples[-1][0] > 3 * STARTUP_SAMPLE_PERIOD_S + 1e-9:
                raise RuntimeError(
                    "Follower startup observation had a readback gap; no test target sent."
                )
            for index, (initial, current) in enumerate(zip(samples[0][1], pose, strict=True), 1):
                if abs(current - initial) > OTHER_JOINT_DRIFT_LIMIT_RAD + 1e-12:
                    raise RuntimeError(
                        f"Follower startup observation J{index} displacement "
                        f"{current - initial:+.6f} rad exceeds "
                        f"{OTHER_JOINT_DRIFT_LIMIT_RAD:g} rad; no test target sent."
                    )
        samples.append((now, pose))
        if now >= deadline:
            break
        time.sleep(min(STARTUP_SAMPLE_PERIOD_S, deadline - now))

    boundary = samples[-1][0] - STARTUP_STABLE_WINDOW_S
    preceding = [index for index, (stamp, _) in enumerate(samples) if stamp <= boundary]
    if not preceding:
        raise RuntimeError("Insufficient follower startup observation; no test target sent.")
    # Start one sample before the boundary so the checked samples span at least the full window.
    tail = samples[preceding[-1]:]
    minima = [min(pose[index] for _, pose in tail) for index in range(6)]
    maxima = [max(pose[index] for _, pose in tail) for index in range(6)]
    print(f"Startup final-window minimum rad: {[round(value, 9) for value in minima]}", flush=True)
    print(f"Startup final-window maximum rad: {[round(value, 9) for value in maxima]}", flush=True)
    for _, pose in tail:
        _nominal_pose(pose, lo, hi, "Settled follower pose")
    for index in range(6):
        span = maxima[index] - minima[index]
        if span > STARTUP_STABILITY_RAD:
            raise RuntimeError(
                f"Follower startup observation J{index + 1} is not stable: "
                f"range {span:.6f} rad exceeds {STARTUP_STABILITY_RAD:g} rad; "
                "no test target sent."
            )
    final_pose = tail[-1][1]
    print(f"Settled follower rad: {[round(value, 6) for value in final_pose]}", flush=True)
    return final_pose

def _follower_nominal_limits(follower: Any) -> tuple[list[float], list[float]]:
    try:
        lo = [float(v) for v in follower.CAPABILITIES["joint_limits_lo"]]
        hi = [float(v) for v in follower.CAPABILITIES["joint_limits_hi"]]
        if len(lo) != 6 or len(hi) != 6 or not all(
            math.isfinite(a) and math.isfinite(b) and a < b for a, b in zip(lo, hi)
        ):
            raise ValueError("expected six finite ordered limits")
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "Follower nominal joint limits are invalid; small motion refused."
        ) from exc
    return lo, hi

def small_follower_motion(follower: Any, joint: int, delta_rad: float, duration_s: float) -> None:
    if joint not in range(1, 7):
        raise ValueError("small-motion joint must be between 1 and 6")
    _small_delta(str(delta_rad))
    _slow_duration(str(duration_s))
    lo, hi = _follower_nominal_limits(follower)

    def validate_pose(values: Any, label: str) -> list[float]:
        return _nominal_pose(values, lo, hi, label)

    initial = _settled_follower_pose(follower, lo, hi)
    index = joint - 1
    target = initial.copy()
    target[index] += delta_rad
    validate_pose(target, "Requested follower target")
    if target[index] == initial[index]:
        raise RuntimeError(
            "Requested follower offset is below the resolution of the captured pose; "
            "small motion refused."
        )
    tracking_tolerance = min(0.001, abs(delta_rad) / 2)
    print(
        f"Software observation guards after each leg: J{joint} displacement from the "
        f"captured pose <= {MAX_SMALL_MOTION_RAD:g} rad; target tracking error "
        f"<= {tracking_tolerance:g} rad. These checks do not establish hardware accuracy.",
        flush=True,
    )

    def move(pose: list[float], origin: list[float], label: str) -> list[float]:
        if follower.is_stopped():
            raise RuntimeError("Follower is stopped; no small-motion target sent.")
        offset = pose[index] - origin[index]
        print(
            f"{label}: follower J{joint} {'positive' if offset >= 0 else 'negative'} direction, "
            f"{offset:+.6f} rad ({math.degrees(offset):+.4f} deg), "
            f"from {origin[index]:.6f} to {pose[index]:.6f} rad over {duration_s:g}s. "
            "Other joint targets and gripper opening stay unchanged.", flush=True,
        )
        if follower.move_joints(pose, speed=0.05, duration_s=duration_s) is not True:
            raise RuntimeError(
                "Follower rejected or stopped the small motion; no recovery target sent."
            )
        if follower.is_stopped():
            raise RuntimeError("Follower stopped during small motion; no recovery target sent.")
        measured = validate_pose(follower.get_joint_positions(), "Follower readback")
        print(f"Follower readback rad: {[round(value, 6) for value in measured]}", flush=True)
        displacement = abs(measured[index] - initial[index])
        if displacement > MAX_SMALL_MOTION_RAD + 1e-12:
            raise RuntimeError(
                f"Follower J{joint} displacement from the captured pose is "
                f"{displacement:.6f} rad, above the {MAX_SMALL_MOTION_RAD:g} rad "
                "software observation guard; no recovery target sent."
            )
        tracking_error = abs(measured[index] - pose[index])
        if tracking_error > tracking_tolerance:
            raise RuntimeError(
                f"Follower J{joint} target tracking error is {tracking_error:.6f} rad, "
                f"above the {tracking_tolerance:g} rad software observation guard; "
                "no recovery target sent."
            )
        for other, (before, after) in enumerate(zip(initial, measured, strict=True)):
            if other != index and abs(after - before) > OTHER_JOINT_DRIFT_LIMIT_RAD:
                raise RuntimeError(
                    f"Uncommanded J{other + 1} changed by {after - before:+.6f} rad, "
                    f"above the {OTHER_JOINT_DRIFT_LIMIT_RAD:g} rad observation guard; "
                    "no recovery target sent."
                )
        return measured

    measured = move(target, initial, "Small outward motion")
    move(initial, measured, "Slow return to captured pose")

def small_pair_teleop(
    leader: Any, follower: Any, bridge_class: type, joint: int, duration_s: float,
) -> None:
    session_class = _load_small_teleop_session()
    lo, hi = _follower_nominal_limits(follower)
    follower_start = _settled_follower_pose(follower, lo, hi)
    leader_start = _finite_joint_positions(leader.get_joint_positions(), "Initial leader pose")
    session = session_class(
        leader=leader, follower=follower,
        leader_start=leader_start, follower_start=follower_start,
        gripper_start=follower.gripper_get_width(), joint=joint,
    )
    print(
        f"SMALL TELEOP READY: gently move leader J{joint} by 0.003 to 0.005 rad "
        "(0.17 to 0.29 degrees), hold for about 2s, then gently return to "
        "its starting position and hold for about 2s. Stay within +/-0.01 rad (0.57 degrees). "
        "Only that joint's relative movement is forwarded; other follower joint "
        "targets and gripper opening remain at their captured values.", flush=True,
    )
    bridge = bridge_class(leader=session.leader_proxy, follower=session.follower_proxy)
    interrupted = False

    def mark_interrupted(_signum: int, _frame: Any) -> None:
        nonlocal interrupted
        interrupted = True
        raise KeyboardInterrupt

    previous_sigint = signal.signal(signal.SIGINT, mark_interrupted)
    previous_sigterm = signal.signal(signal.SIGTERM, mark_interrupted)
    try:
        bridge.mirror(rate_hz=30, duration_s=duration_s, on_step=session.on_step)
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)
    # TeleopBridge swallows KeyboardInterrupt; an interrupted session must not reach the PASS summary.
    if interrupted:
        raise KeyboardInterrupt
    session.finish()

def _require_leader_still(leader: Any, reference: list[float]) -> list[float]:
    """Reject observed startup drift; this cannot prevent SDK startup movement."""
    if not leader.is_connected() or leader.is_stopped():
        raise RuntimeError("Leader disconnected or stopped before mirroring; no target sent.")
    pose = _finite_joint_positions(leader.get_joint_positions(), "Leader startup pose")
    if not leader.is_connected() or leader.is_stopped():
        raise RuntimeError("Leader disconnected or stopped before mirroring; no target sent.")
    for index, (before, after) in enumerate(zip(reference, pose, strict=True), 1):
        if abs(after - before) > LEADER_STARTUP_DRIFT_RAD:
            raise RuntimeError(
                f"Leader J{index} moved {after - before:+.6f} rad during startup "
                f"(above {LEADER_STARTUP_DRIFT_RAD:g} rad); alignment/mirroring refused. "
                "Keep the leader still until mirroring starts. If this was uncommanded, "
                "investigate startup control before another powered attempt."
            )
    return pose

def align_follower_before_mirror(
    leader: Any, follower: Any, maximum: float, *, leader_start: list[float] | None = None,
) -> None:
    """Move the follower to one captured leader pose; the leader is not chased.

    Joint-space interpolation is not collision-free: the operator must clear the path.
    """
    def require_live() -> None:
        for role, arm in (("Leader", leader), ("Follower", follower)):
            if not arm.is_connected() or arm.is_stopped():
                raise RuntimeError(f"{role} disconnected or stopped; alignment refused.")

    def opening(arm: Any) -> float:
        try:
            value = float(arm.gripper_get_width())
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError("Alignment requires finite normalized gripper openings.") from exc
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise RuntimeError("Alignment requires finite normalized gripper openings.")
        return value

    def require_gripper_match() -> float:
        leader_opening, follower_opening = opening(leader), opening(follower)
        if abs(leader_opening - follower_opening) > 0.05:
            raise RuntimeError(
                f"Gripper openings differ: leader={leader_opening:.4f}, "
                f"follower={follower_opening:.4f}; match within 0.05 before alignment."
            )
        return follower_opening

    require_live()
    if leader_start is None:
        leader_start = _finite_joint_positions(leader.get_joint_positions(), "Leader startup pose")

    def check_leader() -> list[float]:
        return _require_leader_still(leader, leader_start)

    lo, hi = _follower_nominal_limits(follower)
    start = _settled_follower_pose(follower, lo, hi, check_leader=check_leader)
    target = _nominal_pose(check_leader(), lo, hi, "Leader alignment target")
    captured_opening = require_gripper_match()
    differences = [b - a for a, b in zip(start, target, strict=True)]
    # The margin covers encoder quantization between this plan and move_joints()'s own start read.
    duration = max(3.0, max(abs(value) for value in differences) / ALIGNMENT_SPEED_RAD_S + 0.5)
    if duration > MAX_ALIGNMENT_DURATION_S:
        raise RuntimeError(
            f"Alignment would take {duration:.1f}s, above {MAX_ALIGNMENT_DURATION_S:g}s; "
            "no alignment target sent. Bring the starting poses closer "
            "using your supported procedure."
        )
    print(f"Alignment captured leader rad: {[round(value, 6) for value in target]}", flush=True)
    print(
        f"Alignment follower changes rad: {[round(value, 6) for value in differences]}",
        flush=True,
    )
    print(
        f"Slow follower alignment: {duration:.1f}s, joint target speed at most "
        f"{ALIGNMENT_SPEED_RAD_S:g} rad/s. Keep the leader still and the entire path clear. "
        "The existing gripper target is preserved; live mirroring has not started.", flush=True,
    )
    require_live()
    check_leader()
    # The adapter caps joint target speed at 0.5 * speed rad/s.
    if follower.move_joints(
        target, speed=ALIGNMENT_SPEED_RAD_S / 0.5, duration_s=duration,
    ) is not True:
        raise RuntimeError("Follower alignment failed or stopped; mirroring has not started.")
    require_live()
    current_leader = _nominal_pose(leader.get_joint_positions(), lo, hi, "Leader after alignment")
    if max(abs(a - b) for a, b in zip(current_leader, target, strict=True)) > 0.01:
        raise RuntimeError(
            "Leader moved during alignment; mirroring refused. No chase target sent."
        )
    _nominal_pose(follower.get_joint_positions(), lo, hi, "Follower after alignment")
    final_opening = require_gripper_match()
    if abs(final_opening - captured_opening) > 0.02:
        raise RuntimeError("Follower gripper drifted during alignment; mirroring refused.")
    require_live()
    require_initial_alignment(leader, follower, maximum)
    print("Alignment readback accepted; starting normal six-joint/gripper mirroring.", flush=True)

def _shutdown_notice(message: str, *, error: bool = False) -> None:
    """A closed log pipe must not interrupt holds or authorize SDK closure."""
    try:
        print(message, file=sys.stderr if error else sys.stdout, flush=True)
    except (OSError, ValueError):
        # Ctrl-C may also stop tee; fall back to the terminal for the handoff.
        try:
            with open("/dev/tty", "w") as terminal:
                print(message, file=terminal, flush=True)
        except (OSError, ValueError):
            pass

def _wait_for_supported_disconnect() -> None:
    _shutdown_notice(
        "Shutdown paused: powered holds were requested; SDK controllers remain open. "
        "This does not guarantee pose retention. Support BOTH arms for loss of torque, "
        "then type 'disconnect' and press Enter. Ctrl-C does not authorize disconnect.",
    )
    input_failed = False
    while True:
        try:
            # input() flushes stdout before reading, which fails if tee has exited.
            reply = sys.stdin.readline()
            if not reply:
                raise EOFError
            if reply.strip() == "disconnect":
                return
            _shutdown_notice("Support both arms, then type 'disconnect' to close the controllers.")
        except KeyboardInterrupt:
            _cleanup_interrupt(signal.SIGINT, None)
        except (EOFError, OSError):
            if not input_failed:
                _shutdown_notice(
                    "Terminal input unavailable; SDK controllers remain open. "
                    "Restore terminal input to type 'disconnect'. If input cannot be restored, "
                    "support both arms and use the physical stop before terminating the process.",
                    error=True,
                )
                input_failed = True
            # EOF is not consent to remove control. Avoid spinning on a lost terminal.
            time.sleep(1.0)

def _cleanup_interrupt(_signum: int, _frame: Any) -> None:
    _shutdown_notice(
        "Shutdown in progress. Support both arms; type 'disconnect' when prompted. "
        "The physical stop remains the means to remove power.",
    )

def _cleanup_pair(
    constructed: list[tuple[str, Any]], connected: list[Any], *, interactive: bool = True,
) -> list[str]:
    """Request every live hold, hand control to the operator, then disconnect."""
    errors: list[str] = []
    had_live_arm = False

    def report(error: str) -> None:
        errors.append(error)
        _shutdown_notice(f"ERROR: {error}", error=True)

    for role, arm in reversed(constructed):
        live = any(arm is known for known in connected)
        if not live:
            try:
                live = arm.is_connected()
            except (Exception, KeyboardInterrupt) as exc:
                # A failed state query must not prevent the best-effort hold attempt.
                report(f"{role} connection state unavailable during cleanup: {exc}")
                live = True
        if live:
            had_live_arm = True
            try:
                arm.emergency_stop()
            except (Exception, KeyboardInterrupt) as exc:
                report(f"{role} powered hold failed: {exc}")
    if had_live_arm and interactive:
        _wait_for_supported_disconnect()
    for role, arm in reversed(constructed):
        try:
            arm.disconnect()
        except (Exception, KeyboardInterrupt) as exc:
            report(f"{role} disconnect failed: {exc}")
    return errors

def _interrupt(_signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt

def run_connected(args: argparse.Namespace) -> int:
    if not args.non_interactive and not sys.stdin.isatty():
        print(
            "ERROR: --connect requires terminal input for the supported-arm shutdown handoff. "
            "Only use --non-interactive with arms externally supported for automatic disconnect. "
            "No adapters were constructed or connected.", file=sys.stderr,
        )
        return 1
    constructed: list[tuple[str, Any]] = []
    connected: list[Any] = []
    leader_start: list[float] | None = None
    result = 0
    prior_sigterm = signal.signal(signal.SIGTERM, _interrupt)
    try:
        leader_class, follower_class, bridge_class = _load_runtime()
        common = {
            "allow_gripper_calibration": args.allow_gripper_calibration,
            "max_relative_target": args.max_relative_target,
        }
        leader = leader_class(
            channel=args.leader_channel, gripper_type=args.leader_gripper, **common,
        )
        constructed.append(("leader", leader))
        follower = follower_class(
            channel=args.follower_channel, gripper_type=args.follower_gripper, **common,
        )
        constructed.append(("follower", follower))
        for role, arm in constructed:
            print(f"Connecting {role} with powered SDK startup...", flush=True)
            if not arm.connect():
                raise RuntimeError(f"{role} connect() returned False")
            connected.append(arm)
            if args.mirror and role == "leader":
                leader_start = _finite_joint_positions(
                    leader.get_joint_positions(), "Leader after connection",
                )
                print(f"Leader after connection rad: {leader_start}", flush=True)
                print(
                    "Keep the leader still through follower startup and alignment; "
                    "wait for the mirroring-start message before guiding it.", flush=True,
                )
        if args.small_teleop:
            small_pair_teleop(leader, follower, bridge_class, args.joint, args.duration)
        elif args.mirror:
            assert leader_start is not None
            _require_leader_still(leader, leader_start)
            if args.align_before_mirror:
                align_follower_before_mirror(
                    leader, follower, args.max_relative_target, leader_start=leader_start,
                )
            else:
                require_initial_alignment(leader, follower, args.max_relative_target)
                print("Starting normal six-joint/gripper mirroring.", flush=True)
            bridge = bridge_class(leader=leader, follower=_CheckedFollower(follower))
            bridge.mirror(
                rate_hz=args.rate_hz, duration_s=args.duration, on_step=_status_printer(),
            )
        elif args.small_motion:
            small_follower_motion(follower, args.joint, args.delta_rad, args.move_duration)
        else:
            sample_pair(leader, follower, args.duration, args.rate_hz)
    except KeyboardInterrupt:
        print("\nInterrupted; ending the session.")
        result = 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        result = 1
    finally:
        prior_sigint = signal.signal(signal.SIGINT, _cleanup_interrupt)
        signal.signal(signal.SIGTERM, _cleanup_interrupt)
        try:
            errors = _cleanup_pair(constructed, connected, interactive=not args.non_interactive)
            if errors:
                result = 1
        finally:
            signal.signal(signal.SIGINT, prior_sigint)
            signal.signal(signal.SIGTERM, prior_sigterm)
    return result

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mirror:
        mode = "mirror"
    elif args.small_teleop:
        mode = "small relative teleop"
    elif args.small_motion:
        mode = "small follower motion"
    else:
        mode = "joint sampling"
    print("YAM Pro pair configuration")
    print(f"  Leader:   {args.leader_channel or '(set --leader-channel)'}, gripper={args.leader_gripper}")
    print(f"  Follower: {args.follower_channel or '(set --follower-channel)'}, gripper={args.follower_gripper}")
    if args.small_teleop:
        print(f"  Mode: {mode}; J{args.joint}; duration={args.duration:g}s; rate=30Hz")
        print("  Follower follows the selected leader joint's change from its starting pose.")
        print("  Joint excursion guard: +/-0.01 rad; target speed <=0.005 rad/s; "
              "target step <=0.0005 rad. Gripper target is held at its captured opening.")
        print("  Wait for SMALL TELEOP READY before moving the leader.")
    elif args.small_motion:
        print(f"  Mode: {mode}; J{args.joint} offset={args.delta_rad:+g} rad "
              f"({math.degrees(args.delta_rad):+.4f} deg); each leg={args.move_duration:g}s")
        print("  Leader remains in gravity compensation; "
              "follower must begin within nominal limits.")
        print(f"  Pre-motion observation: {STARTUP_OBSERVATION_S:g}s; "
              f"final {STARTUP_STABLE_WINDOW_S:g}s must be stable and within nominal limits.")
    else:
        print(f"  Mode: {mode}; duration={args.duration:g}s; rate={args.rate_hz:g}Hz")
    print(f"  Relative joint-target bound: {args.max_relative_target:g} rad")
    if args.align_before_mirror:
        print(f"  Follower alignment before mirror: enabled, <= {ALIGNMENT_SPEED_RAD_S:g} rad/s; "
              f"planned duration up to {MAX_ALIGNMENT_DURATION_S:g}s before mirroring.")
    print(f"  Gripper calibration allowed: {args.allow_gripper_calibration}")
    print("Channel defaults are provisional; verify the USB identities and physical arm roles.")
    print("SDK connection is POWERED startup: motors may energize; permitted gripper "
          "calibration can move the gripper. Joint sampling only reads after startup.")
    if args.follower_gripper.startswith("linear_"):
        print("ARM SUPPORT REQUIRED: the pinned SDK does not position-hold the arm "
              "during linear-gripper calibration. Arm joints can sag or move; "
              "support the forearm/wrist as well as clearing the gripper's travel.", flush=True)
    if args.non_interactive:
        print("Non-interactive shutdown: arms must be externally supported. "
              "Cleanup requests holds and automatically closes the SDK.")
    else:
        print("Cleanup requests powered measured-position holds, then waits for you to support "
              "both arms and type 'disconnect' before closing the SDK.")
    print("A powered hold is not a physical power stop; loss of control can leave the arms limp.")
    if not args.connect:
        print("\nConfiguration preview only. Live sampling requires --connect; linear grippers "
              "also require --allow-gripper-calibration. Add --mirror for an already aligned pair "
              "or --small-motion for a bounded follower joint movement; --small-teleop "
              "validates relative leader/follower motion on one joint.")
        return 0
    return run_connected(args)

if __name__ == "__main__":
    raise SystemExit(main())
