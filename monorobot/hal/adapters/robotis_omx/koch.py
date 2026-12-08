"""Koch v1.1 follower and leader (https://github.com/jess-moss/koch-v1-1), on Dynamixel servos over protocol 2.0.

Preview: not yet run on a real robot. The OMX code, with each arm's limits and frame from its owner's LeRobot
calibration file. The maker publishes no URDF and no joint limits, so there are joint moves only and no tip pose.

The follower's two servo models take different voltages on one bus: power it as the maker's build guide says;
nothing here checks the wiring.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

import numpy as np

from monorobot.hal.adapters.dynamixel_bus import registers as reg
from monorobot.hal.adapters.dynamixel_bus.bus import BusError, DynamixelBus, ticks_to_rad
from monorobot.hal.adapters.interbotix_xsarm.adapter import (
    FAULT_WORDS,
    LEADER_ON_WORDS,
    LIMIT_MARGIN_RAD,
    SETUP_WORDS,
    TELEMETRY_BUS_SHARE,
    ArmTable,
    Gripper,
    Servo,
    _XSArmBase,
    _XSLeaderBase,
    check_models,
    differences,
    joint_speeds,
    margined,
    read_setup,
    register_arm,
)
from monorobot.hal.adapters.robotis_omx.adapter import GRIP_CURRENT, OMX_F
from monorobot.hal.base import required_port
from monorobot.hal.limits import capability_limits
from monorobot.hal.protocol import TelemetryFrame

logger = logging.getLogger(__name__)

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
FOLLOWER_ID = "koch_v11_follower"
LEADER_ID = "koch_v11_leader"
FOLLOWER_FOLDER = ("robots", "koch_follower")
LEADER_FOLDER = ("teleoperators", "koch_leader")
TICKS_PER_RAD = reg.TICKS_PER_TURN / (2 * math.pi)
ONE_TURN = (ticks_to_rad(0), ticks_to_rad(reg.TICKS_PER_TURN - 1))
# LeRobot gives these joints a full turn, 0 to 4095, without recording a range (koch_follower.py 134-143).
FULL_TURN = ("shoulder_pan", "wrist_roll")
QUARTER_TURN = (-math.pi / 2, math.pi / 2)
OUR_LIMITS_RAD = (QUARTER_TURN, ONE_TURN, ONE_TURN, ONE_TURN, QUARTER_TURN)
# In position mode a servo ignores a Homing Offset outside -1024 to 1024 (the e-Manual's Homing Offset section).
POSITION_MODE_OFFSET = 1024
# A joint that crosses an end of its ``reading_turn`` reads a whole turn away, and a servo holding it drives it the
# wrong way round to its goal. Every joint's range stays this far (20 degrees) from those ends.
TURN_GUARD_RAD = 0.35
# How far a joint's reading may move as it goes into position mode: a limp arm settles a little, more is its frame.
MODE_SWITCH_TICKS = 20
# How far past its recorded range the gripper or a leader's servo may read. A servo whose travel crosses its
# encoder's turn can read a whole turn away after some power-ups.
FRAME_SLACK_TICKS = 100
# LeRobot's mode. The servos ignore their Min and Max Position Limit in it (XL430-W250 and XL330-M288 e-Manuals).
# Read on a leader, never written: the engine writes only ``registers.WRITABLE_MODES``.
EXTENDED_POSITION_MODE = 4
# The Koch's servos are the OMX-F's models, so it takes the OMX-F's joint speeds.
JOINT_SPEEDS = tuple(joint_speeds(OMX_F))
# The telemetry pose of an arm with no URDF, the placeholder the leaders send.
NO_POSE = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
CALIBRATION_READ_MAX = 64 * 1024
ROBOT_ID_MAX = 128

CALIBRATE_WORDS = ("Calibrate it once with LeRobot's own tools: {command} (it turns torque off on every motor "
                   "first: support the arm)")
NOT_THIS_CALIBRATION_WORDS = ("servo {servo} ({name}) does not carry the calibration in {path} (its {what} is "
                              "{found}, the file's {wanted}): calibrate it again with LeRobot's own tools, or give the "
                              "robot_id of this arm's calibration")
OFFSET_WORDS = ("servo {servo} ({name}) has a Homing Offset of {offset} from its LeRobot calibration, outside the "
                "-1024 to 1024 that position mode keeps (the servo ignores any other there), so this driver can't "
                "run it with its limits in the servo")
TURN_WORDS = ("{name}'s recorded range, {lo} to {hi}, comes within {guard} rad of an end of the one turn position "
              "mode reads its servo in ({start} to {end}, from its Homing Offset {offset}): forced past that end, the "
              "joint would read a whole turn away and its servo would drive it the wrong way round, so this driver "
              "does not run this arm. Where that end lies is set by how the servo was assembled, so calibrating "
              "again does not move it")
DIRECTION_WORDS = ("servo {servo} ({name}) {how}, which LeRobot's calibration of a {model} does not leave: "
                   "calibrate it with LeRobot's own tools")
LEADER_MODE_WORDS = ("servo {servo} ({name}) is in Operating Mode {found}, not {wanted} as LeRobot leaves it, so its "
                     "readings may not be in its calibration's frame: calibrate it with LeRobot's own tools")
OUTSIDE_WORDS = ("{name} reads {value:.3f} rad, outside its range here, {lo:.3f} to {hi:.3f} rad (its LeRobot "
                 "calibration within our own limits), so nothing was moved: support the arm, move that joint back "
                 "inside by hand (switch the arm's power off first if it holds), then connect again")
# LeRobot's calibration puts every joint back in extended position mode (koch_follower.py 165-167) and, with Enter,
# writes the file's Homing Offsets and limits back into the servos (koch_follower.py 123-126).
AGAIN_WORDS = ("run LeRobot's calibration again ({command}, then press Enter to use the calibration file it finds), "
               "which puts the joints back in extended position mode, and connect again")
MOVED_WORDS = ("servo {servo} ({name}) read {before} before position mode and {after} after: its readings moved, so "
               "its limits were not written and nothing was moved. Support the arm so it rests still, then "
               + AGAIN_WORDS)
UNCHECKED_WORDS = ("servo {servo} ({name}) is in position mode already, with Min and Max Position Limit {found}, not "
                   "the {wanted} this driver writes once a joint's reading was checked going into position mode, so "
                   "its readings may not be in its calibration's frame and nothing was written: " + AGAIN_WORDS)
FRAME_WORDS = ("servo {servo} ({name}) reads {found}, far outside its recorded range {lo} to {hi}, so its readings "
               "are not in its calibration's frame and nothing was moved: calibrate it again with LeRobot's own tools")
TOO_SMALL_WORDS = ("{name}'s recorded range leaves nothing inside our margin: calibrate it again with LeRobot's own "
                   "tools, moving each joint through its whole range")
NO_POSE_WORDS = ("the Koch v1.1 has no maker URDF, so there is no tip pose to move to: move it by its joints "
                 "(move_joints)")


class Calibration(NamedTuple):
    """One motor's entry of a LeRobot calibration file (LeRobot's ``MotorCalibration``)."""

    id: int
    drive_mode: int
    homing_offset: int
    range_min: int
    range_max: int


_FIELDS = Calibration._fields


def lerobot_calibration_root() -> Path:
    """LeRobot 0.6.1's calibration folder, found as ``lerobot/utils/constants.py`` does: ``$HF_LEROBOT_CALIBRATION``,
    else ``$HF_LEROBOT_HOME/calibration``, else ``$HF_HOME/lerobot/calibration``."""
    cache = os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache"))
    hf_home = os.path.expandvars(os.path.expanduser(os.getenv("HF_HOME", os.path.join(cache, "huggingface"))))
    lerobot_home = Path(os.getenv("HF_LEROBOT_HOME", Path(hf_home) / "lerobot")).expanduser()
    return Path(os.getenv("HF_LEROBOT_CALIBRATION", lerobot_home / "calibration")).expanduser()


def _robot_id(value: Any) -> str:
    if (not isinstance(value, str) or not value.strip() or len(value) > ROBOT_ID_MAX or value in (".", "..")
            or any(c in value for c in "/\\\0")):
        raise ValueError(f"robot_id must be the id of a LeRobot calibration (its file name without .json, no "
                         f"folders), not {value!r}")
    return value


def read_calibration(path: Path, table: ArmTable) -> tuple[dict[str, Calibration] | None, str]:
    """The LeRobot calibration at ``path`` for each servo of ``table`` (by its name), or None and why not."""
    try:
        with path.open("rb") as handle:
            data = handle.read(CALIBRATION_READ_MAX + 1)
    except FileNotFoundError:
        return None, f"no calibration file at {path}"
    except OSError as exc:
        return None, f"the calibration file at {path} can't be read ({exc})"
    try:
        if len(data) > CALIBRATION_READ_MAX:
            raise ValueError("it is too large")
        entries = json.loads(data)
        if not isinstance(entries, dict):
            raise ValueError("it is not one entry per motor")
        out = {}
        for servo in table.servos:
            entry = entries.get(servo.name)
            if not isinstance(entry, dict) or not all(
                    isinstance(entry.get(key), int) and not isinstance(entry.get(key), bool) for key in _FIELDS):
                raise ValueError(f"its entry for {servo.name} is not five whole numbers ({', '.join(_FIELDS)})")
            found = Calibration(**{key: entry[key] for key in _FIELDS})
            if found.id != servo.id:
                raise ValueError(f"it gives {servo.name} the ID {found.id}, not {servo.id}")
            if found.drive_mode not in (0, 1):
                raise ValueError(f"its drive_mode for {servo.name} is {found.drive_mode}, not 0 or 1")
            if not 0 < found.range_max - found.range_min < reg.TICKS_PER_TURN:
                raise ValueError(f"its range for {servo.name}, {found.range_min} to {found.range_max}, is not one "
                                 f"turn or less")
            out[servo.name] = found
    except (ValueError, TypeError) as exc:
        return None, f"the calibration file at {path} is not a {table.model} calibration: {exc}"
    return out, ""


def reading_turn(homing_offset: int) -> tuple[int, int]:
    """The one turn position mode reads a servo in: its encoder's 0 to 4095 plus the Homing Offset (the e-Manual's
    Present Position section)."""
    return homing_offset, reg.TICKS_PER_TURN - 1 + homing_offset


def mode_window(homing_offset: int) -> tuple[int, int]:
    start, end = reading_turn(homing_offset)
    return max(0, start), min(reg.TICKS_PER_TURN - 1, end)


def _ticks(radians: float) -> float:
    return radians * TICKS_PER_RAD + reg.ZERO_TICK


def joint_ranges(calibration: Mapping[str, Calibration], ours: Sequence[tuple[float, float]] = OUR_LIMITS_RAD
                 ) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[int, int], ...]]:
    """Each joint's range in ticks, the tighter of ``ours``, its recorded range and ``mode_window``, and its servo
    limits, ``LIMIT_MARGIN_RAD`` inside that range. Raises ValueError for a Homing Offset position mode ignores, a
    recorded range within ``TURN_GUARD_RAD`` of an end of its turn, or a range with nothing left."""
    margin = LIMIT_MARGIN_RAD * TICKS_PER_RAD
    guard = TURN_GUARD_RAD * TICKS_PER_RAD
    ranges, cuts = [], []
    for name, (low, high) in zip(JOINT_NAMES, ours, strict=True):
        entry = calibration[name]
        if not -POSITION_MODE_OFFSET <= entry.homing_offset <= POSITION_MODE_OFFSET:
            raise ValueError(OFFSET_WORDS.format(servo=entry.id, name=name, offset=entry.homing_offset))
        start, end = reading_turn(entry.homing_offset)
        window = mode_window(entry.homing_offset)
        lo = max(_ticks(low), entry.range_min, window[0])
        hi = min(_ticks(high), entry.range_max, window[1])
        if name in FULL_TURN:
            lo, hi = max(lo, start + guard), min(hi, end - guard)
        elif entry.range_min - guard < start or entry.range_max + guard > end:
            raise ValueError(TURN_WORDS.format(name=name, lo=entry.range_min, hi=entry.range_max, guard=TURN_GUARD_RAD,
                                               start=start, end=end, offset=entry.homing_offset))
        cut = (math.ceil(lo + margin), math.floor(hi - margin))
        if cut[0] >= cut[1]:
            raise ValueError(TOO_SMALL_WORDS.format(name=name))
        ranges.append((lo, hi))
        cuts.append(cut)
    return tuple(ranges), tuple(cuts)


def follower_table(calibration: Mapping[str, Calibration]) -> ArmTable:
    """``KOCH_FOLLOWER`` with this arm's limits. The maker's files don't say which gripper end is open: the top of the
    recorded range (LeRobot's 100) is, on follower and leader alike."""
    _, cuts = joint_ranges(calibration)
    limits = dict(zip(KOCH_FOLLOWER.joint_ids, cuts, strict=True))
    servos = tuple(dataclasses.replace(s, limits=limits.get(s.id)) for s in KOCH_FOLLOWER.servos)
    grip = calibration["gripper"]
    margin = LIMIT_MARGIN_RAD * TICKS_PER_RAD
    closed, opened = math.ceil(grip.range_min + margin), math.floor(grip.range_max - margin)
    if closed >= opened:
        raise ValueError(TOO_SMALL_WORDS.format(name="gripper"))
    gripper = Gripper(closed_rad=ticks_to_rad(closed), open_rad=ticks_to_rad(opened), current=GRIP_CURRENT)
    return dataclasses.replace(KOCH_FOLLOWER, servos=servos, gripper=gripper)


def leader_table(calibration: Mapping[str, Calibration]) -> ArmTable:
    grip = calibration["gripper"]
    return dataclasses.replace(KOCH_LEADER, gripper=Gripper(closed_rad=ticks_to_rad(grip.range_min),
                                                           open_rad=ticks_to_rad(grip.range_max)))


def koch_capabilities(*, gripper: bool) -> dict[str, Any]:
    """The class's limits are our own; the calibration cuts them further at connect (``get_joint_limits``)."""
    return {
        "kind": "arm", "dof": len(JOINT_NAMES), "has_gripper": gripper, "position_feedback": True,
        **capability_limits(margined(OUR_LIMITS_RAD)),
        "extras": {"bus": "Dynamixel protocol 2.0, 1 Mbit/s", "joint_speed_rad_s": list(JOINT_SPEEDS)},
    }


# A path to no file: there is no URDF, and nothing reads this.
NO_URDF = Path(__file__).resolve().parent / "description" / "koch_v1_1_has_no_urdf.urdf"
# LeRobot's koch_follower.py 54-59. Each arm's limits come from its calibration at connect.
KOCH_FOLLOWER = register_arm(ArmTable(
    model="Koch v1.1 follower", slug="koch_v11_follower", urdf=NO_URDF, tip="",
    servos=(
        Servo(1, "shoulder_pan", reg.XL430_W250, False, reg.POSITION_MODE, None),
        Servo(2, "shoulder_lift", reg.XL430_W250, False, reg.POSITION_MODE, None),
        Servo(3, "elbow_flex", reg.XL330_M288, False, reg.POSITION_MODE, None),
        Servo(4, "wrist_flex", reg.XL330_M288, False, reg.POSITION_MODE, None),
        Servo(5, "wrist_roll", reg.XL330_M288, False, reg.POSITION_MODE, None),
        Servo(6, "gripper", reg.XL330_M288, False, reg.CURRENT_BASED_POSITION_MODE, None),
    ),
    joint_ids=(1, 2, 3, 4, 5), gripper_id=6,
    gripper=Gripper(closed_rad=ONE_TURN[0], open_rad=ONE_TURN[1], current=GRIP_CURRENT),
    sleep=None, home=(0.0,) * 5, velocity_limit=None, joints=JOINT_NAMES, urdf_joints=JOINT_NAMES,
))
# LeRobot's koch_leader.py 50-55, the elbow reversed as its calibration leaves it (103). Never written, so the modes
# here are placeholders.
KOCH_LEADER = register_arm(ArmTable(
    model="Koch v1.1 leader", slug="koch_v11_leader", urdf=NO_URDF, tip="",
    servos=tuple(Servo(i, name, reg.XL330_M077, name == "elbow_flex", reg.POSITION_MODE, None)
                 for i, name in enumerate(JOINT_NAMES, start=1))
    + (Servo(6, "gripper", reg.XL330_M077, False, reg.CURRENT_BASED_POSITION_MODE, None),),
    joint_ids=(1, 2, 3, 4, 5), gripper_id=6, gripper=Gripper(closed_rad=ONE_TURN[0], open_rad=ONE_TURN[1]),
    sleep=None, home=(0.0,) * 5, velocity_limit=None, joints=JOINT_NAMES, urdf_joints=JOINT_NAMES,
))
# The modes LeRobot leaves a leader's servos in: extended position on the joints (koch_leader.py 100-101, 143); on
# the handle, extended position after lerobot-calibrate or current-based position after a session (150). Both read
# past one turn with the same Homing Offset.
LEADER_MODES: dict[int, tuple[int, ...]] = {
    **{i: (EXTENDED_POSITION_MODE,) for i in KOCH_LEADER.joint_ids},
    6: (EXTENDED_POSITION_MODE, reg.CURRENT_BASED_POSITION_MODE),
}


class _Calibrated:
    TABLE: ClassVar[ArmTable]
    FOLDER: ClassVar[tuple[str, ...]]
    LEROBOT_TYPE: ClassVar[str]
    port: str
    robot_id: str

    def calibration_path(self) -> Path:
        return lerobot_calibration_root().joinpath(*self.FOLDER, f"{self.robot_id}.json")

    def _calibrate_command(self) -> str:
        kind = "robot" if self.FOLDER[0] == "robots" else "teleop"
        return (f"lerobot-calibrate --{kind}.type={self.LEROBOT_TYPE} --{kind}.port={self.port} "
                f"--{kind}.id={self.robot_id}")

    def _read_calibration(self, model: str) -> dict[str, Calibration] | None:
        calibration, why = read_calibration(self.calibration_path(), type(self).TABLE)
        if calibration is None:
            logger.error("%s: %s. %s.", model, why, CALIBRATE_WORDS.format(command=self._calibrate_command()))
        return calibration

    def _check_servos_match_calibration(self, table: ArmTable, calibration: Mapping[str, Calibration],
                                        offsets: Mapping[int, int | None],
                                        drives: Mapping[int, int | None]) -> None:
        for servo in table.servos:
            entry = calibration[servo.name]
            found = offsets[servo.id]
            if found != entry.homing_offset:
                raise RuntimeError(NOT_THIS_CALIBRATION_WORDS.format(
                    servo=servo.id, name=servo.name, path=self.calibration_path(), what="Homing Offset", found=found,
                    wanted=entry.homing_offset))
            reverse = reg.bit(int(drives[servo.id] or 0), reg.DRIVE_REVERSE_BIT)
            if reverse != bool(entry.drive_mode):
                raise RuntimeError(NOT_THIS_CALIBRATION_WORDS.format(
                    servo=servo.id, name=servo.name, path=self.calibration_path(), what="direction",
                    found=int(reverse), wanted=entry.drive_mode))
            if reverse != servo.reverse:
                how = "turns the other way (Drive Mode bit 0)" if reverse else "is not reversed (Drive Mode bit 0)"
                raise RuntimeError(DIRECTION_WORDS.format(servo=servo.id, name=servo.name, how=how,
                                                          model=table.model))

    @staticmethod
    def _in_frame(table: ArmTable, calibration: Mapping[str, Calibration], present: Mapping[int, int],
                  servos: Sequence[int]) -> None:
        for servo_id in servos:
            name = table.joint_of(servo_id)
            if name in FULL_TURN:
                continue
            entry = calibration[name]
            if not entry.range_min - FRAME_SLACK_TICKS <= present[servo_id] <= entry.range_max + FRAME_SLACK_TICKS:
                raise RuntimeError(FRAME_WORDS.format(servo=servo_id, name=name, found=present[servo_id],
                                                      lo=entry.range_min, hi=entry.range_max))


class KochFollowerAdapter(_Calibrated, _XSArmBase):
    """Koch v1.1 follower: joint moves and the gripper, limited by the owner's LeRobot calibration. Holds where it is
    at the end of an app; no Lower. Preview: not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = KOCH_FOLLOWER
    CAPABILITIES: ClassVar[dict[str, Any]] = koch_capabilities(gripper=True)
    EXTRA = "robotis_omx"
    FOLDER: ClassVar[tuple[str, ...]] = FOLLOWER_FOLDER
    LEROBOT_TYPE: ClassVar[str] = "koch_follower"
    LOWER: ClassVar[str | None] = None

    def __init__(self, port: str, robot_id: str = FOLLOWER_ID, baudrate: int = 1_000_000) -> None:
        """``robot_id`` names the calibration ``robots/koch_follower/<robot_id>.json`` in LeRobot's calibration
        folder, made with ``lerobot-calibrate --robot.type=koch_follower``."""
        super().__init__(port, baudrate)
        self.robot_id = _robot_id(robot_id)
        self._calibration: dict[str, Calibration] | None = None
        self._ranges_ticks: tuple[tuple[float, float], ...] | None = None
        self._limits = margined(OUR_LIMITS_RAD)

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        calibration = self._read_calibration(self._model())
        if calibration is None:
            return False
        try:
            table = follower_table(calibration)
            ranges, cuts = joint_ranges(calibration)
        except ValueError as exc:
            logger.error("%s: %s", self._model(), exc)
            return False
        # Shadows the class's table: every shared method reads ``self.TABLE``.
        self.TABLE = table
        self._calibration, self._ranges_ticks = calibration, ranges
        self._limits = tuple((ticks_to_rad(lo), ticks_to_rad(hi)) for lo, hi in cuts)
        return super()._do_connect()

    def _check_setup(self, setup: Mapping[int, Mapping[str, int | None]]) -> None:
        assert self._calibration is not None
        self._check_servos_match_calibration(self.TABLE, self._calibration,
                                             {i: v[reg.HOMING_OFFSET.name] for i, v in setup.items()},
                                             {i: v[reg.DRIVE_MODE.name] for i, v in setup.items()})

    def _first_outside_range_words(self, present: Mapping[int, int]) -> str | None:
        assert self._ranges_ticks is not None
        table = self.TABLE
        for servo_id, (lo, hi) in zip(table.joint_ids, self._ranges_ticks, strict=True):
            if not lo <= present[servo_id] <= hi:
                return OUTSIDE_WORDS.format(name=table.joint_of(servo_id), value=ticks_to_rad(present[servo_id]),
                                            lo=ticks_to_rad(lo), hi=ticks_to_rad(hi))
        return None

    def _check_inside(self, bus: DynamixelBus) -> dict[int, int]:
        assert self._calibration is not None
        table = self.TABLE
        present = bus.sync_read(reg.PRESENT_POSITION, table.ids)
        words = self._first_outside_range_words(present)
        if words is not None:
            raise RuntimeError(words)
        self._in_frame(table, self._calibration, present, [table.gripper_id] if table.gripper_id else [])
        return present

    def _checked_in_position_mode(self, setup: Mapping[int, Mapping[str, int | None]]) -> None:
        """This driver writes limits only into a joint whose reading it checked going into position mode, so a joint
        found in position mode with other limits was never checked and is refused."""
        table = self.TABLE
        for servo_id in table.joint_ids:
            values = setup[servo_id]
            if values[reg.OPERATING_MODE.name] != reg.POSITION_MODE:
                continue
            wanted = table.servo(servo_id).limits
            assert wanted is not None, "each joint's limits come from the calibration"
            found = (values[reg.MIN_POSITION_LIMIT.name], values[reg.MAX_POSITION_LIMIT.name])
            if found != wanted:
                raise RuntimeError(UNCHECKED_WORDS.format(
                    servo=servo_id, name=table.joint_of(servo_id), found=f"{found[0]} to {found[1]}",
                    wanted=f"{wanted[0]} to {wanted[1]}", command=self._calibrate_command()))

    def _configure(self, bus: DynamixelBus, setup: dict[int, dict[str, int | None]]) -> dict[
            int, dict[str, int | None]]:
        """Torque off on every servo. Nothing is written until every check passes, and no joint's limits are written
        when a reading moved going into position mode."""
        table = self.TABLE
        self._check_setup(setup)
        self._checked_in_position_mode(setup)
        before = self._check_inside(bus)
        fixed = [d for d in differences(table, setup) if not d.writable]
        if fixed:
            raise RuntimeError(f"{fixed[0].words}: {SETUP_WORDS}")
        for servo_id in table.joint_ids:
            found = setup[servo_id][reg.OPERATING_MODE.name]
            if found != reg.POSITION_MODE:
                bus.write_eeprom(servo_id, reg.OPERATING_MODE, reg.POSITION_MODE)
                logger.info("%s: servo %d Operating Mode is %s, not %d; written", self._model(), servo_id, found,
                            reg.POSITION_MODE)
        after = bus.sync_read(reg.PRESENT_POSITION, table.joint_ids)
        for servo_id in table.joint_ids:
            if abs(after[servo_id] - before[servo_id]) > MODE_SWITCH_TICKS:
                raise RuntimeError(MOVED_WORDS.format(servo=servo_id, name=table.joint_of(servo_id),
                                                      before=before[servo_id], after=after[servo_id],
                                                      command=self._calibrate_command()))
        written = super()._configure(bus, read_setup(bus, table))
        self._check_inside(bus)
        return written

    def _attach(self, bus: DynamixelBus, setup: Mapping[int, Mapping[str, int | None]]) -> None:
        self._check_setup(setup)
        super()._attach(bus, setup)
        self._check_inside(bus)

    def _engage(self, stops: int) -> bool:
        """On an arm found with torque off, under one hold of the bus lock: a joint now outside its range is a fault,
        and a joint just past its limit gets a goal at the limit before torque on. A servo does not take a goal past
        its limits, and torque on would then drive the joint to an older goal."""
        if self._engaged:
            return super()._engage(stops)
        bus = self._ready()
        try:
            with bus.lock:
                if self._stopped(stops):
                    return False
                present = bus.sync_read(reg.PRESENT_POSITION, self.TABLE.joint_ids)
                words = self._first_outside_range_words(present)
                if words is not None:
                    self._fault(words)
                    return False
                self._goals_at_limits(bus, present)
                return super()._engage(stops)
        except BusError as exc:
            self._fault(f"{exc}: {FAULT_WORDS}")
            return False

    def _goals_at_limits(self, bus: DynamixelBus, present: Mapping[int, int]) -> None:
        """A goal at its limit for each joint that reads past it. Torque on then moves it there, at most
        ``LIMIT_MARGIN_RAD``; a Stop does not stop that move."""
        goals = {}
        for servo_id in self.TABLE.joint_ids:
            limits = self.TABLE.servo(servo_id).limits
            assert limits is not None, "only after connect"
            inside = min(max(present[servo_id], limits[0]), limits[1])
            if inside != present[servo_id]:
                goals[servo_id] = inside
        if goals:
            bus.sync_write(reg.GOAL_POSITION, goals)
            for servo_id, goal in goals.items():
                logger.info("%s: %s lies %d ticks past its limit; torque on moves it to the limit first",
                            self._model(), self.TABLE.joint_of(servo_id), abs(goal - present[servo_id]))

    def _profile(self, share: float = 1.0) -> dict[int, int]:
        top = max(JOINT_SPEEDS)
        out = {}
        for servo in self.TABLE.servos:
            joint = self._joint_index(servo.id)
            speed = JOINT_SPEEDS[joint] if joint is not None else top
            out[servo.id] = max(1, math.ceil(share * speed / reg.VELOCITY_UNIT_RAD_S))
        return out

    def joint_seconds(self, start: Sequence[float], end: Sequence[float], speed: float) -> float:
        """Seconds for a straight joint-space move with each joint at most ``speed`` (0..1) of its top speed."""
        share = min(speed, 1.0)
        return max(abs(b - a) / (v * share) for a, b, v in zip(start, end, JOINT_SPEEDS, strict=True))

    def _check(self, target: Sequence[float]) -> None:
        for name, value, (lo, hi) in zip(self.TABLE.joints, target, self._limits, strict=True):
            if not lo <= value <= hi:
                raise ValueError(f"{name} at {value:.4f} rad is outside {lo:.4f}..{hi:.4f}")

    def move_to_home(self) -> bool:
        """``move_joints`` to every joint 0, the pose the owner held as the middle when calibrating, at
        ``REST_SPEED``; torque stays on."""
        return super().move_to_home()

    def move_to_pose(self, position: tuple[float, float, float],
                     orientation: tuple[float, float, float, float] | None = None, speed: float = 0.1) -> bool:
        """Not offered: the maker publishes no URDF. Raises ``NotImplementedError``."""
        raise NotImplementedError(NO_POSE_WORDS)

    def get_joint_limits(self) -> list[list[float]]:
        """Each joint's limits in radians, cut to the calibration once connected."""
        return [[lo, hi] for lo, hi in self._limits]

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """All NaN: the maker publishes no URDF, so there is no tip pose."""
        self._ready()
        return np.full(3, math.nan), np.full(4, math.nan)

    def get_telemetry(self) -> TelemetryFrame:
        """The joints and the gripper, read now, with ``NO_POSE``. Waits first to keep telemetry within
        ``TELEMETRY_BUS_SHARE`` of the bus's time."""
        if self._frame_began is not None:
            wait = self._frame_began + self._frame_s / TELEMETRY_BUS_SHARE - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        began = time.monotonic()
        try:
            joints = self.get_joint_positions()
            gripper = 1.0 - self.gripper_get_width()
        finally:
            self._frame_began, self._frame_s = began, time.monotonic() - began
        return TelemetryFrame(ts=time.time(), robot=self.TABLE.slug, joints=joints, pose=list(NO_POSE),
                              gripper=gripper, is_moving=self._moving)


class KochLeaderAdapter(_Calibrated, _XSLeaderBase):
    """Koch v1.1 leader: moved by hand and read; it never writes a register, so torque is never turned on. Preview:
    not yet run on a real robot."""

    TABLE: ClassVar[ArmTable] = KOCH_LEADER
    ROBOT: ClassVar[str] = "koch_v11_leader"
    CAPABILITIES: ClassVar[dict[str, Any]] = koch_capabilities(gripper=False)
    EXTRA = "robotis_omx"
    FOLDER: ClassVar[tuple[str, ...]] = LEADER_FOLDER
    LEROBOT_TYPE: ClassVar[str] = "koch_leader"

    def __init__(self, port: str, robot_id: str = LEADER_ID, baudrate: int = 1_000_000) -> None:
        """``robot_id`` names the calibration ``teleoperators/koch_leader/<robot_id>.json`` in LeRobot's calibration
        folder, made with ``lerobot-calibrate --teleop.type=koch_leader``."""
        required_port(port, self.TABLE.model)
        super().__init__(port, baudrate)
        self.robot_id = _robot_id(robot_id)

    def _model(self) -> str:
        return self.TABLE.model

    def _do_connect(self) -> bool:
        if self.is_connected():
            return True
        self._do_disconnect()
        calibration = self._read_calibration(self._model())
        if calibration is None:
            return False
        self.TABLE = leader_table(calibration)
        try:
            import dynamixel_sdk
        except ImportError:
            logger.error("%s needs dynamixel-sdk: install the %s extra", self._model(), self.EXTRA)
            return False
        table = self.TABLE
        bus = DynamixelBus(dynamixel_sdk, self.port, self.baudrate, self._model())
        try:
            bus.open()
            check_models(bus, table, self.port, one_past=False)
            torque = bus.sync_read(reg.TORQUE_ENABLE, table.ids)
            on = [i for i, v in torque.items() if v]
            if on:
                raise RuntimeError(f"servo {on[0]} of this leader has torque on: {LEADER_ON_WORDS}")
            self._check_servos_match_calibration(table, calibration, bus.sync_read(reg.HOMING_OFFSET, table.ids),
                                                 bus.sync_read(reg.DRIVE_MODE, table.ids))
            modes = bus.sync_read(reg.OPERATING_MODE, table.ids)
            for servo in table.servos:
                if modes[servo.id] not in LEADER_MODES[servo.id]:
                    raise RuntimeError(LEADER_MODE_WORDS.format(
                        servo=servo.id, name=servo.name, found=modes[servo.id],
                        wanted=" or ".join(str(mode) for mode in LEADER_MODES[servo.id])))
            self._in_frame(table, calibration, bus.sync_read(reg.PRESENT_POSITION, table.ids), table.ids)
        except (BusError, RuntimeError) as exc:
            logger.error("%s: %s", self._model(), exc)
            bus.close()
            return False
        self._bus = bus
        return True

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """All NaN: the maker publishes no URDF, so there is no tip pose."""
        self._ready()
        return np.full(3, math.nan), np.full(4, math.nan)


ADAPTERS: dict[str, type] = {"koch_v11_follower": KochFollowerAdapter, "koch_v11_leader": KochLeaderAdapter}

__all__ = [
    "ADAPTERS", "FOLLOWER_ID", "FULL_TURN", "JOINT_NAMES", "JOINT_SPEEDS", "KOCH_FOLLOWER", "KOCH_LEADER", "LEADER_ID",
    "LEADER_MODES", "NO_POSE", "OUR_LIMITS_RAD", "TURN_GUARD_RAD", "Calibration", "KochFollowerAdapter",
    "KochLeaderAdapter", "follower_table", "joint_ranges", "leader_table", "lerobot_calibration_root", "mode_window",
    "read_calibration", "reading_turn",
]
