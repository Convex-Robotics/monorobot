"""One set of checks every built-in driver must pass, on its class and against its rig in ``tests/robots/rigs``.

A part of a check that a driver of today fails is listed in ``KNOWN_GAPS``, with the error it must keep raising.
"""

from __future__ import annotations

import ast
import functools
import importlib
import inspect
import math
import os
import re
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import pytest
import serial

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal import registry
from monorobot.hal.base import (
    HEAD_POSE_KEYS,
    HEAD_RANGES,
    WALK_RANGES,
    BimanualArmRobot,
    HeadRobot,
    LeaderArm,
    LeggedHumanoidRobot,
    LeggedMixin,
    LocomotionMixin,
    ManipulatorMixin,
    MobileArmRobot,
    MobileBimanualRobot,
    RobotBase,
    WheeledHumanoidRobot,
)
from monorobot.hal.capabilities import normalize_capabilities
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.limits import LimitsError, declared_range
from monorobot.hal.rpc_protocol import Response, encode_response
from monorobot.hal.safety import RobotCapabilities, SafetyViolation, check_calls
from monorobot.hal.supervisor import serialize_adapter_kwargs
from tests.robots import lower_toys
from tests.robots.fake_head import TinyHead
from tests.robots.fake_humanoid import TinyPair, TinyWalker
from tests.robots.fake_humanoid import limp as tiny_limp
from tests.robots.fake_mobile_arm import TinyMobileArm, turns_off
from tests.robots.fake_mobile_pair import TinyMobilePair
from tests.robots.record import Recorder
from tests.robots.rigs import Rig, all_rigs, slow_head_move
from tests.unit.test_lower_rows import LOWERED_ONE_ARM_AT_A_TIME

pytestmark = pytest.mark.unit

# The robot types that existed when this suite was written. Only they may have known gaps or lack a rig.
TODAY = frozenset({
    "hf_so101_follower", "hf_so101_leader", "sim_so101_follower", "sim_so101_leader", "lynxmotion_al5d",
    "irobot_create2", "i2rt_yam_pro_follower", "i2rt_yam_pro_leader", "unitree_go2", "softbank_pepper",
})

# Types with no rig yet. This set may only shrink.
NO_RIG_YET = frozenset({"i2rt_yam_pro_follower", "i2rt_yam_pro_leader"})

ADAPTERS = "monorobot/hal/adapters"


@dataclass(frozen=True)
class Gap:
    """One part of one check a driver of today fails: it must raise ``raises`` with a message matching ``match``."""

    part: str
    why: str
    raises: type[BaseException] = AssertionError
    match: str = ""


_NOT_CONNECTED_AL5D = "AL5DAdapter is not connected"
_NOT_CONNECTED_PEPPER = "PepperAdapter is not connected"

# (slug, check): the parts that fail, with what the driver does. Remove an entry when the driver is fixed.
KNOWN_GAPS: dict[tuple[str, str], tuple[Gap, ...]] = {
    ("lynxmotion_al5d", "settings_are_named"): (
        Gap("no **kwargs", f"AL5DAdapter.__init__ takes **kwargs and drops them ({ADAPTERS}/lynxmotion_al5d/"
            f"adapter.py:233)", match=r"takes \*\*kwargs"),
    ),
    ("softbank_pepper", "settings_are_named"): (
        Gap("no **kwargs", f"PepperAdapter.__init__ takes **kwargs and drops them ({ADAPTERS}/softbank_pepper/"
            f"adapter.py:168-177)", match=r"takes \*\*kwargs"),
    ),
    ("i2rt_yam_pro_follower", "settings_are_named"): (
        Gap("no **kwargs", f"YAMProFollowerAdapter.__init__ takes **kwargs and hands them to YAMCommon, which "
            f"names them ({ADAPTERS}/i2rt_yam_pro/follower.py:23-29)", match=r"takes \*\*kwargs"),
    ),
    ("lynxmotion_al5d", "stops_are_always_safe"): (
        Gap("before connect", f"emergency_stop() raises before connect() ({ADAPTERS}/lynxmotion_al5d/"
            f"adapter.py:275, _ensure_connected)", RuntimeError, _NOT_CONNECTED_AL5D),
        Gap("after disconnect", f"emergency_stop() raises after disconnect() ({ADAPTERS}/lynxmotion_al5d/"
            f"adapter.py:275, _ensure_connected)", RuntimeError, _NOT_CONNECTED_AL5D),
    ),
    ("softbank_pepper", "stops_are_always_safe"): (
        Gap("before connect", f"emergency_stop() raises before connect() ({ADAPTERS}/softbank_pepper/"
            f"adapter.py:318, _require_connected)", RuntimeError, _NOT_CONNECTED_PEPPER),
        Gap("after disconnect", f"emergency_stop() raises after disconnect() ({ADAPTERS}/softbank_pepper/"
            f"adapter.py:318, _require_connected)", RuntimeError, _NOT_CONNECTED_PEPPER),
    ),
    ("lynxmotion_al5d", "stop_ends_a_move"): (
        Gap("slow move", f"a move returns once it is sent; the board runs it alone ({ADAPTERS}/lynxmotion_al5d/"
            f"adapter.py:346-380)", match="has no move that runs until a stop"),
    ),
    ("lynxmotion_al5d", "latch_holds"): (
        Gap("moves after the latch", f"emergency_stop() latches nothing: every move after it is sent "
            f"({ADAPTERS}/lynxmotion_al5d/adapter.py:268)", match="motion command"),
    ),
    ("irobot_create2", "latch_holds"): (
        Gap("moves after the latch", f"emergency_stop() latches nothing: move_base() and navigate_to() after it "
            f"drive the wheels ({ADAPTERS}/irobot_create2/adapter.py:408, 452)", match="motion command"),
    ),
    ("softbank_pepper", "answers_cross_the_process_line"): (
        Gap("get_left_arm", f"get_left_arm() returns an arm view, which cannot cross the process line "
            f"({ADAPTERS}/softbank_pepper/adapter.py:606-607)", TypeError, "_PepperArmView"),
        Gap("get_right_arm", f"get_right_arm() returns an arm view, which cannot cross the process line "
            f"({ADAPTERS}/softbank_pepper/adapter.py:609-610)", TypeError, "_PepperArmView"),
    ),
}

# The parts each check has. A gap names one of these.
PARTS: dict[str, tuple[str, ...]] = {
    "capabilities_are_sound": ("accepted", "limit lists", "arm joint count", "each arm's limits", "two arms"),
    "settings_are_named": ("no **kwargs", "defaults cross the process line", "usb port", "address names"),
    "stop_ends_a_move": ("slow move",),
    "stops_are_always_safe": ("before connect", "twice in a row", "after disconnect"),
    "latch_holds": ("moves after the latch", "disconnect after the latch"),
}

STATIC_CHECKS = (
    "imports_without_its_sdk", "capabilities_are_sound", "keeps_the_mixin_names", "settings_are_named",
    "timeouts_are_numbers", "holds_only_with_the_hold_contract", "no_main_block",
)
DYNAMIC_CHECKS = (
    "build_opens_nothing", "connect_and_fail_cleanly", "refuses_non_finite", "stop_ends_a_move",
    "stops_are_always_safe", "latch_holds", "reads_move_nothing", "telemetry_matches_the_row",
    "answers_cross_the_process_line", "each_arm_is_checked",
)
TIMEOUTS = ("READY_TIMEOUT_S", "DISCONNECT_TIMEOUT_S", "RPC_TIMEOUT_S", "TELEMETRY_HZ")

RIGS = all_rigs()
SLUGS = sorted(ROBOT_TYPES)
RIGGED = sorted(set(RIGS) & set(ROBOT_TYPES))


class _Parts:
    """The parts of one check for one slug. A part with a known gap must fail just as the gap says."""

    def __init__(self, slug: str, check: str) -> None:
        self.slug, self.check = slug, check
        self.gaps = {gap.part: gap for gap in KNOWN_GAPS.get((slug, check), ())}
        self.seen: set[str] = set()

    @contextmanager
    def __call__(self, part: str) -> Iterator[None]:
        self.seen.add(part)
        gap = self.gaps.get(part)
        if gap is None:
            yield
            return
        try:
            yield
        except gap.raises as exc:
            if not re.search(gap.match, str(exc)):
                raise
            return
        pytest.fail(f"{self.slug} now passes {self.check} ({part}): remove its KNOWN_GAPS entry ({gap.why})")

    def done(self) -> None:
        missed = sorted(set(self.gaps) - self.seen)
        assert not missed, f"{self.slug} {self.check}: known gaps never reached: {missed}"


def _class(slug: str) -> type:
    return registry.get_adapter_class(slug)


def test_known_gaps_are_robots_of_today_and_named_checks() -> None:
    for slug, check in KNOWN_GAPS:
        assert slug in TODAY, f"{slug} is new: a new driver passes every check, with no known gap"
        assert check in STATIC_CHECKS + DYNAMIC_CHECKS, f"{check} is not a check"


def test_every_known_gap_names_a_part_of_its_check() -> None:
    for (slug, check), gaps in KNOWN_GAPS.items():
        assert gaps, f"{slug} {check}: an entry with no gap"
        for gap in gaps:
            a_read = check == "answers_cross_the_process_line" and gap.part.startswith(("get_", "is_"))
            assert gap.part in PARTS.get(check, ()) or a_read, f"{slug} {check}: {gap.part!r} is not a part of it"
            assert gap.match, f"{slug} {check} ({gap.part}): pin the message the gap fails with"


_TRIAL_GAP = {("trial_bot", "stops_are_always_safe"): (Gap("before connect", "a trial", RuntimeError, "not up"),)}


def test_a_known_gap_excuses_only_its_own_part_and_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "KNOWN_GAPS", _TRIAL_GAP)
    part = _Parts("trial_bot", "stops_are_always_safe")
    with part("before connect"):
        raise RuntimeError("the arm is not up")
    with pytest.raises(RuntimeError, match="something else"), part("before connect"):
        raise RuntimeError("something else")
    with pytest.raises(ValueError), part("before connect"):
        raise ValueError("not up, but the wrong kind of failure")
    with pytest.raises(RuntimeError, match="not up"), part("after disconnect"):
        raise RuntimeError("the arm is not up")
    part.done()


def test_a_known_gap_that_passes_asks_for_its_entry_to_go(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "KNOWN_GAPS", _TRIAL_GAP)
    part = _Parts("trial_bot", "stops_are_always_safe")
    with pytest.raises(pytest.fail.Exception, match="remove its KNOWN_GAPS entry"), part("before connect"):
        pass


def test_a_known_gap_the_check_never_reaches_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "KNOWN_GAPS", _TRIAL_GAP)
    part = _Parts("trial_bot", "stops_are_always_safe")
    with part("twice in a row"):
        pass
    with pytest.raises(AssertionError, match="never reached"):
        part.done()


def test_a_read_that_raises_is_not_a_pass() -> None:
    good = {"is_connected": True, "get_telemetry": object()}
    _assert_every_read_answered(good)
    with pytest.raises(AssertionError, match="get_people"):
        _assert_every_read_answered({**good, "get_people": TypeError("'float' object is not iterable")})
    with pytest.raises(AssertionError, match="is_connected"):
        _assert_every_read_answered({**good, "is_connected": False})
    with pytest.raises(AssertionError, match="get_telemetry"):
        _assert_every_read_answered({**good, "get_telemetry": None})


def test_no_rig_yet_holds_only_robots_of_today() -> None:
    assert NO_RIG_YET <= TODAY
    assert not NO_RIG_YET & set(RIGS), "a robot with a rig must leave NO_RIG_YET"


def test_every_rig_is_a_built_in_type() -> None:
    assert set(RIGS) <= set(ROBOT_TYPES)


@pytest.mark.parametrize("slug", SLUGS)
def test_every_type_has_a_rig(slug: str) -> None:
    assert slug in RIGS or slug in NO_RIG_YET, f"{slug} has no rig in tests/robots/rigs"


@pytest.mark.parametrize("slug", SLUGS)
def test_imports_without_its_sdk(slug: str) -> None:
    cls = _class(slug)
    assert inspect.isclass(cls) and issubclass(cls, RobotBase)


@pytest.mark.parametrize("slug", SLUGS)
def test_capabilities_are_sound(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    part = _Parts(slug, "capabilities_are_sound")
    with part("accepted"):
        caps = normalize_capabilities(getattr(_class(slug), "CAPABILITIES", None))
    dof = caps.get("dof", 0)
    lo, hi = caps.get("joint_limits_lo"), caps.get("joint_limits_hi")
    with part("limit lists"):
        assert (lo is None) == (hi is None), "give both limit lists or neither"
        if lo is not None:
            assert len(lo) == len(hi) == dof, f"{len(lo)} lower and {len(hi)} upper limits for dof {dof}"
            for i, (low, high) in enumerate(zip(lo, hi, strict=True)):
                assert math.isfinite(low) and math.isfinite(high), f"joint {i} has a limit that is not finite"
                assert low < high, f"joint {i}: lower {low} is not below upper {high}"
    # Not leaders: a leader is exempt, so its joint count, and whether it declares limits at all, is not held to
    # the row. A humanoid names both arms' joints in its row; the rule further down counts them arm by arm. A base
    # with one arm or two on it is of kind base, and its arms are held to the rule all the same.
    if (row.kind == "arm" or issubclass(_class(slug), (MobileArmRobot, MobileBimanualRobot))) and row.role != "leader":
        with part("arm joint count"):
            assert dof == len(row.joints), f"dof {dof}, but the table names {len(row.joints)} joints"
    if row.kind == "humanoid":
        with part("each arm's limits"):
            _assert_each_arm_is_declared(_class(slug), caps, row.joints)
    if issubclass(_class(slug), BimanualArmRobot):
        with part("two arms"):
            _assert_two_arms_are_declared(_class(slug), caps, row.joints, row.kind)
    part.done()


def test_leaders_need_no_known_gap_for_their_capabilities() -> None:
    leaders = {slug for slug, row in ROBOT_TYPES.items() if row.role == "leader"}
    assert leaders, "the table has no leaders"
    assert not {slug for slug, check in KNOWN_GAPS if slug in leaders and check == "capabilities_are_sound"}


HUMANOID_ARMS = ("left", "right")


def _assert_each_arm_is_declared(cls: type, caps: dict[str, Any], joints: tuple[str, ...]) -> None:
    arms = caps.get("arms")
    assert isinstance(arms, dict) and tuple(arms) == HUMANOID_ARMS, \
        f"declare CAPABILITIES['arms'] with {' and '.join(HUMANOID_ARMS)}, so each arm is checked against its limits"
    for side, arm in arms.items():
        lo, hi = arm.get("joint_limits_lo"), arm.get("joint_limits_hi")
        assert lo and hi and len(lo) == len(hi), f"the {side} arm needs one lower and one upper limit per joint"
        for i, (low, high) in enumerate(zip(lo, hi, strict=True)):
            assert math.isfinite(low) and math.isfinite(high), f"{side} arm joint {i} has a limit that is not finite"
            assert low < high, f"{side} arm joint {i}: lower {low} is not below upper {high}"
        assert callable(getattr(cls, f"get_{side}_arm", None)), f"{cls.__name__} has no get_{side}_arm()"
    counted = sum(len(arm["joint_limits_lo"]) for arm in arms.values())
    assert counted == caps.get("dof", 0) == len(joints), \
        f"the arms have {counted} joints, dof is {caps.get('dof', 0)} and the table names {len(joints)}"
    for key in ("joint_limits_lo", "joint_limits_hi"):
        if caps.get(key) is not None:
            together = [v for arm in arms.values() for v in arm[key]]
            assert list(caps[key]) == together, f"{key} is not the arms' limits, left then right"
    if issubclass(cls, LeggedHumanoidRobot):
        assert "main_arm" not in caps, "a walking humanoid has no arm call of its own: declare no main_arm"
        for side in arms:
            getter = getattr(cls, f"get_{side}_arm")
            assert getter is getattr(LeggedHumanoidRobot, f"get_{side}_arm"), \
                f"get_{side}_arm() of a walking humanoid is the class's own, a view with no move"
    else:
        assert caps.get("main_arm") in arms, \
            "name the arm the robot's own arm methods drive in CAPABILITIES['main_arm']"
    RobotCapabilities.from_dict(caps)


def _assert_two_arms_are_declared(cls: type, caps: dict[str, Any], joints: tuple[str, ...], kind: str) -> None:
    assert kind == "arm", f"a pair of arms is of kind 'arm', not {kind!r}"
    _assert_both_arms_are_declared(cls, caps, joints)


def _assert_both_arms_are_declared(cls: type, caps: dict[str, Any], joints: tuple[str, ...]) -> None:
    arms = caps.get("arms")
    assert isinstance(arms, dict) and tuple(arms) == HUMANOID_ARMS, \
        f"declare CAPABILITIES['arms'] with {' and '.join(HUMANOID_ARMS)}, so each arm is checked against its limits"
    for side, arm in arms.items():
        lo, hi = arm.get("joint_limits_lo"), arm.get("joint_limits_hi")
        assert lo and hi and len(lo) == len(hi), f"the {side} arm needs one lower and one upper limit per joint"
        for i, (low, high) in enumerate(zip(lo, hi, strict=True)):
            assert math.isfinite(low) and math.isfinite(high), f"{side} arm joint {i} has a limit that is not finite"
            assert low < high, f"{side} arm joint {i}: lower {low} is not below upper {high}"
        assert callable(getattr(cls, f"get_{side}_arm", None)), f"{cls.__name__} has no get_{side}_arm()"
    counted = sum(len(arm["joint_limits_lo"]) for arm in arms.values())
    assert counted == caps.get("dof", 0) == len(joints), \
        f"the arms have {counted} joints, dof is {caps.get('dof', 0)} and the table names {len(joints)}"
    for key in ("joint_limits_lo", "joint_limits_hi"):
        together = [v for arm in arms.values() for v in arm[key]]
        assert caps.get(key) is not None and list(caps[key]) == together, \
            f"{key} is not the arms' limits, left then right"
    assert "main_arm" not in caps, "the robot's own move_joints moves both arms: declare no main_arm"
    RobotCapabilities.from_dict(caps)


def test_the_arm_rule_refuses_a_humanoid_that_leaves_an_arm_unchecked() -> None:
    class _Two:
        def get_left_arm(self) -> None: ...

        def get_right_arm(self) -> None: ...

    arm = {"joint_limits_lo": [-1.0, -1.0], "joint_limits_hi": [1.0, 1.0]}
    good = {"dof": 4, "arms": {"left": arm, "right": arm}, "main_arm": "left",
            "joint_limits_lo": [-1.0] * 4, "joint_limits_hi": [1.0] * 4}
    joints = ("a", "b", "c", "d")
    _assert_each_arm_is_declared(_Two, good, joints)
    for bad, message in (
        ({**good, "arms": None}, "declare CAPABILITIES"),
        ({**good, "arms": {"left": arm}}, "declare CAPABILITIES"),
        ({**good, "arms": {"left": arm, "right": {**arm, "joint_limits_hi": [1.0, -2.0]}}}, "right arm joint 1"),
        ({**good, "dof": 10}, "dof is 10"),
        ({**good, "joint_limits_hi": [1.0, 1.0, 2.0, 1.0]}, "joint_limits_hi is not the arms' limits"),
        ({**good, "main_arm": None}, "main_arm"),
    ):
        with pytest.raises(AssertionError, match=message):
            _assert_each_arm_is_declared(_Two, bad, joints)
    with pytest.raises(AssertionError, match="no get_right_arm"):
        _assert_each_arm_is_declared(type("_One", (), {"get_left_arm": _Two.get_left_arm}), good, joints)


@pytest.mark.parametrize("slug", SLUGS)
def test_keeps_the_mixin_names(slug: str) -> None:
    cls = _class(slug)
    for mixin in (ManipulatorMixin, LocomotionMixin, LeggedMixin):
        if not issubclass(cls, mixin):
            continue
        for name, declared in vars(mixin).items():
            if name.startswith("_") or not inspect.isfunction(declared):
                continue
            want = list(inspect.signature(declared).parameters)[1:]
            have = list(inspect.signature(getattr(cls, name)).parameters)[1:]
            assert have[: len(want)] == want, f"{name}{tuple(have)} renames {mixin.__name__}'s {tuple(want)}"


@pytest.mark.parametrize("slug", SLUGS)
def test_settings_are_named(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    part = _Parts(slug, "settings_are_named")
    params = dict(inspect.signature(_class(slug).__init__).parameters)
    params.pop("self", None)
    with part("no **kwargs"):
        assert not [p for p in params.values() if p.kind is inspect.Parameter.VAR_KEYWORD], \
            "the constructor takes **kwargs, so a misspelt setting is dropped without a word"
    with part("defaults cross the process line"):
        for name, param in params.items():
            if param.default is not inspect.Parameter.empty:
                serialize_adapter_kwargs({name: param.default})
    if row.connect == "usb":
        with part("usb port"):
            # Each device the row names (``port``, or a two-arm set's ``left_port`` and ``right_port``).
            for name in row.device_kwargs:
                assert name in params and params[name].default is inspect.Parameter.empty, \
                    f"a usb robot needs a port: {name!r}, with no default"
    for name in row.address_kwargs or ():
        with part("address names"):
            assert name in params, f"the table sends {name!r} for the address, and the constructor has no such setting"
    for name in row.address_clears:
        with part("address clears"):
            assert name in params and params[name].default is None, \
                f"a run by the address sends {name!r} as None, but the constructor has no such None default"
    part.done()


@pytest.mark.parametrize("slug", SLUGS)
def test_timeouts_are_numbers(slug: str) -> None:
    cls = _class(slug)
    for name in TIMEOUTS:
        value = getattr(cls, name, None)
        if value is None:
            continue
        assert isinstance(value, (int, float)) and not isinstance(value, bool), f"{name} is {value!r}"
        assert math.isfinite(value) and value > 0, f"{name} is {value!r}"


@pytest.mark.parametrize("slug", SLUGS)
def test_holds_only_with_the_hold_contract(slug: str) -> None:
    holds = ROBOT_TYPES[slug].stop_effect == "holds"
    marked = issubclass(_class(slug), HoldsAtStop)
    assert holds == marked, (
        f"{slug} says it holds at a stop with no hold contract" if holds
        else f"{slug} carries the hold contract but does not say it holds at a stop"
    )


@pytest.mark.parametrize("slug", SLUGS)
def test_a_hold_that_needs_the_process_can_lower_and_release(slug: str) -> None:
    cls = _class(slug)
    flag = getattr(cls, "HOLD_NEEDS_THE_PROCESS", False)
    assert isinstance(flag, bool), f"HOLD_NEEDS_THE_PROCESS is {flag!r}"
    if flag:
        for name in ("lower_to_rest", "release"):
            assert callable(getattr(cls, name, None)), f"{slug} holds through its process but has no {name}()"


@pytest.mark.parametrize("slug", ["hf_so101_follower", "hf_so100_follower", "sim_so101_follower",
                                  "i2rt_yam_pro_follower"])
def test_holds_of_today_need_no_process(slug: str) -> None:
    assert _class(slug).HOLD_NEEDS_THE_PROCESS is False


def _is_main_block(node: ast.AST) -> bool:
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    sides = [node.test.left, *node.test.comparators]
    names = [s for s in sides if isinstance(s, ast.Name) and s.id == "__name__"]
    mains = [s for s in sides if isinstance(s, ast.Constant) and s.value == "__main__"]
    return bool(names and mains)


@pytest.mark.parametrize("slug", SLUGS)
def test_no_main_block(slug: str) -> None:
    package = importlib.import_module(_class(slug).__module__).__package__
    assert package, f"{slug}'s adapter is not in a package"
    folder = Path(importlib.import_module(package).__file__).parent
    found = []
    for path in sorted(folder.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        found += [f"{path.name}:{node.lineno}" for node in ast.walk(tree) if _is_main_block(node)]
    assert not found, f"a driver package runs nothing on its own: {found}"


class _Bench:
    def __init__(self, rig: Rig) -> None:
        self.rig = rig
        self.row = ROBOT_TYPES[rig.slug]
        self.built: list[RobotBase] = []

    def make(self) -> RobotBase:
        adapter = self.rig.build()
        self.built.append(adapter)
        return adapter

    def connected(self) -> RobotBase:
        adapter = self.make()
        assert adapter.connect() is True, f"{self.rig.slug} did not connect to its fake"
        return adapter

    def arm_size(self) -> int:
        return len(self.rig.target) if self.rig.target is not None else max(1, len(self.row.joints))


@pytest.fixture
def bench(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[_Bench]:
    rig = RIGS[request.param](monkeypatch, tmp_path)
    found = _Bench(rig)
    try:
        yield found
    finally:
        for adapter in found.built:
            try:
                adapter.disconnect()
            except Exception:  # noqa: BLE001 - the check has spoken; this is tidying up
                pass
        rig.close()


_dynamic = pytest.mark.parametrize("bench", RIGGED, indirect=True)


def _open_fds() -> dict[int, tuple[int, int, int]]:
    for folder in ("/dev/fd", "/proc/self/fd"):
        try:
            numbers = [int(name) for name in os.listdir(folder)]
        except OSError:
            continue
        found = {}
        for number in numbers:
            try:
                st = os.fstat(number)
            except OSError:
                continue  # the listing's own handle, or one another thread closed meanwhile
            found[number] = (st.st_mode, st.st_dev, st.st_ino)
        return found
    pytest.skip("no way to list open files here")


def _opened_since(before: dict[int, tuple[int, int, int]], settle_s: float = 2.0) -> list[str]:
    """Other tests' threads open and close files meanwhile, so a new file gets a moment to close before it counts."""
    deadline = time.monotonic() + settle_s
    while True:
        new = [f"fd {number} mode {oct(what[0])}" for number, what in _open_fds().items() if before.get(number) != what]
        if not new or time.monotonic() >= deadline:
            return new
        time.sleep(0.05)


def _in_time(call: Callable[[], Any], seconds: float, what: str) -> Any:
    """Run ``call`` on a thread; fail if it is still running after ``seconds``. Returns its result or exception."""
    out: dict[str, Any] = {}

    def run() -> None:
        try:
            out["result"] = call()
        except BaseException as exc:  # noqa: BLE001 - handed back to the check
            out["error"] = exc

    thread = threading.Thread(target=run, daemon=True, name=f"conformance-{what}")
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), f"{what} still runs after {seconds} s"
    return out.get("error", out.get("result"))


NAN, INF = float("nan"), float("inf")


def _bad_calls(n: int) -> dict[str, list[tuple]]:
    zeros = [0.0] * n
    return {
        "move_joints": [([NAN, *zeros[1:]],), ([*zeros[:-1], INF],), (zeros, NAN)],
        "move_to_pose": [((NAN, 0.0, 0.1),), ((0.1, 0.0, 0.1), (0.0, 0.0, 0.0, NAN)), ((0.1, 0.0, 0.1), None, INF)],
        "move_base": [(NAN, 0.0, 0.0), (0.0, 0.0, -INF)],
        "navigate_to": [(NAN, 0.0), (0.0, 0.0, INF)],
        "body_pose": [(NAN, 0.0, 0.0)],
        "gripper_open": [(NAN,)],
        "gripper_close": [(INF,)],
        "send_teleop_action": [([NAN, *zeros[1:]], 0.5), (zeros, NAN)],
    }


# Head moves with one number that is not finite. Only a head class is tried with them: Pepper has a move_head of
# its own, with other arguments.
HEAD_BAD_CALLS: dict[str, list[tuple]] = {
    "move_head": [(NAN, 0.0, 0.0), (0.0, 0.0, INF), (0.0, 0.0, 0.0, NAN)],
    "look_at": [(NAN, 0.0, 0.0), (1.0, 0.0, -INF), (1.0, 0.0, 0.0, INF)],
    "set_antennas": [(NAN, 0.0), (0.0, INF), (0.0, 0.0, NAN)],
    "turn_body": [(NAN,), (0.0, INF)],
}


def _middle_of(head: dict[str, Any], key: str) -> float:
    return sum(declared_range(head, key)) / 2


def _head_calls(adapter: HeadRobot) -> list[tuple[str, Callable[[], Any]]]:
    head = normalize_capabilities(type(adapter).CAPABILITIES)["head"]
    quick = declared_range(head, "duration_s")[0]
    mid = functools.partial(_middle_of, head)
    distance = mid("look_at_m")
    return [
        ("move_head", lambda: adapter.move_head(mid("roll"), mid("pitch"), mid("yaw"), duration=quick)),
        ("look_at", lambda: adapter.look_at(distance, 0.0, 0.0, duration=quick)),
        ("set_antennas", lambda: adapter.set_antennas(mid("antenna"), mid("antenna"), duration=quick)),
        ("turn_body", lambda: adapter.turn_body(mid("body_yaw"), duration=quick)),
        ("wake_up", adapter.wake_up),
        ("sleep", adapter.sleep),
    ]


def _motion_calls(adapter: RobotBase, rig: Rig) -> list[tuple[str, Callable[[], Any]]]:
    calls: list[tuple[str, Callable[[], Any]]] = []

    def add(name: str, *args: Any) -> None:
        method = getattr(adapter, name, None)
        if callable(method):
            calls.append((name, lambda: method(*args)))

    if rig.target is not None:
        add("move_joints", list(rig.target))
        add("send_teleop_action", list(rig.target), 0.5)
    add("move_to_home")
    if isinstance(adapter, ManipulatorMixin):
        add("move_to_pose", (0.1, 0.0, 0.1))
        add("gripper_open")
        add("gripper_close")
    if isinstance(adapter, LocomotionMixin):
        add("move_base", 0.1, 0.0, 0.0)
        add("navigate_to", 0.3, 0.0)
    if isinstance(adapter, LeggedMixin):
        add("body_pose", 0.0, 0.0, 0.0)
        add("stand")
        add("sit")
    if isinstance(adapter, LeggedHumanoidRobot):
        add("gesture", _gestures(adapter)[0])
    if isinstance(adapter, HeadRobot):
        calls += _head_calls(adapter)
    return calls


def _reads(adapter: RobotBase) -> list[str]:
    names = []
    for name in dir(type(adapter)):
        if not (name.startswith("get_") or name.startswith("is_")):
            continue
        if not inspect.isfunction(inspect.getattr_static(type(adapter), name)):
            continue
        params = list(inspect.signature(getattr(adapter, name)).parameters.values())
        if all(p.default is not inspect.Parameter.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
               for p in params):
            names.append(name)
    return names


def _assert_every_read_answered(answers: dict[str, Any]) -> None:
    raised = {name: f"{type(a).__name__}: {a}" for name, a in answers.items() if isinstance(a, BaseException)}
    assert not raised, f"these reads raised on the rig, so nothing was checked: {raised}"
    assert answers["is_connected"] is True, f"is_connected() said {answers['is_connected']!r} while connected"
    assert answers["get_telemetry"] is not None, "get_telemetry() gave nothing while connected"


@_dynamic
def test_build_opens_nothing(bench: _Bench) -> None:
    opened: list[str] = []
    real_open = os.open

    def no_connect(self: socket.socket, address: Any, *args: Any) -> None:
        opened.append(f"socket to {address!r}")
        raise OSError("the conformance suite refuses connections while building")

    def no_serial(*args: Any, **kwargs: Any) -> None:
        opened.append(f"serial port {args[:1]!r}")
        raise serial.SerialException("the conformance suite refuses serial ports while building")

    def guarded_open(path: Any, *args: Any, **kwargs: Any) -> int:
        if str(path).startswith("/dev/"):
            opened.append(f"device {path}")
            raise OSError("the conformance suite refuses devices while building")
        return real_open(path, *args, **kwargs)

    cls = _class(bench.rig.slug)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", no_connect)
        patch.setattr(serial, "Serial", no_serial)
        patch.setattr(os, "open", guarded_open)
        bench.make()
        for bad in bench.rig.bad_settings:
            with pytest.raises(ValueError):
                cls(**{**bench.rig.settings, **bad})
    assert not opened, f"building opened {opened}"


@_dynamic
def test_connect_and_fail_cleanly(bench: _Bench) -> None:
    rig = bench.rig
    first = bench.connected()
    first.disconnect()
    if rig.break_connect is None:
        pytest.skip(f"{rig.slug}'s rig cannot make a connect fail")
    rig.break_connect()
    before = _open_fds()
    second = bench.make()
    assert second.connect() is False
    assert second.is_connected() is False
    left = _opened_since(before)
    assert not left, f"a failed connect left a file or socket open: {left}"
    second.disconnect()


@_dynamic
def test_refuses_non_finite(bench: _Bench) -> None:
    adapter = check_calls(bench.connected())
    recorder = bench.rig.recorder
    mark = recorder.mark()
    tried = 0
    bad_calls = _bad_calls(bench.arm_size())
    if isinstance(adapter, HeadRobot):
        bad_calls.update(HEAD_BAD_CALLS)
    for name, calls in bad_calls.items():
        method = getattr(adapter, name, None)
        if not callable(method):
            continue
        for args in calls:
            tried += 1
            with pytest.raises(SafetyViolation, match="not a finite number"):
                method(*args)
    assert tried, "the adapter has no motion call"
    recorder.assert_still_since(mark)


def _takes_no_move(slug: str) -> bool:
    cls = _class(slug)
    if not issubclass(cls, LeaderArm):
        return False
    return not set(cls.SUPPORTED_TORQUE_MODES) & LeaderArm._MODES_ALLOWING_POSITION_WRITES


# Before the stop, a slow move runs at least the first and at most the second, in seconds: until its first motion
# command reaches the fake, or until the longer wait for a move that sends nothing its fake classes as motion.
MOVE_UNDER_WAY_S = (0.1, 0.3)


def _move_under_way(recorder: Recorder, started: float) -> None:
    shortest, longest = MOVE_UNDER_WAY_S
    try:
        recorder.wait_for(lambda sent: sent.moves and sent.at >= started, timeout=longest)
    except AssertionError:
        pass                    # nothing classed as motion yet: the longer wait has passed
    time.sleep(max(0.0, started + shortest - time.monotonic()))


@_dynamic
def test_stop_ends_a_move(bench: _Bench) -> None:
    rig = bench.rig
    part = _Parts(rig.slug, "stop_ends_a_move")
    with part("slow move"):
        assert rig.slow_move is not None or _takes_no_move(rig.slug), f"{rig.slug} has no move that runs until a stop"
    part.done()
    if rig.slow_move is None:
        return
    adapter = bench.connected()
    out: dict[str, Any] = {}
    started = time.monotonic()
    thread = threading.Thread(target=lambda: out.setdefault("result", rig.slow_move(adapter)), daemon=True)
    thread.start()
    _move_under_way(rig.recorder, started)
    assert thread.is_alive(), "the rig's slow move ended on its own"
    adapter.emergency_stop()
    mark = rig.recorder.mark()
    thread.join(2.0)
    assert not thread.is_alive(), "the move still runs 2 s after the stop"
    assert out.get("result") is False, f"a stopped move returned {out.get('result')!r}"
    time.sleep(0.1)
    rig.recorder.assert_still_since(mark)


@_dynamic
def test_stops_are_always_safe(bench: _Bench) -> None:
    part = _Parts(bench.rig.slug, "stops_are_always_safe")
    adapter = bench.make()
    with part("before connect"):
        adapter.emergency_stop()
    assert adapter.connect() is True
    with part("twice in a row"):
        adapter.emergency_stop()
        adapter.emergency_stop()
    adapter.disconnect()
    with part("after disconnect"):
        adapter.emergency_stop()
    part.done()


@_dynamic
def test_latch_holds(bench: _Bench) -> None:
    adapter = bench.connected()
    recorder = bench.rig.recorder
    part = _Parts(bench.rig.slug, "latch_holds")
    latch = getattr(adapter, "_stop_and_latch", None)
    (latch if callable(latch) else adapter.emergency_stop)()
    calls = _motion_calls(adapter, bench.rig)
    assert calls, "the adapter has no motion call"
    mark = recorder.mark()
    for name, call in calls:
        _in_time(call, 5.0, name)            # refusing is fine; sending motion is not
    with part("moves after the latch"):
        recorder.assert_still_since(mark)
    mark = recorder.mark()
    _in_time(adapter.disconnect, 15.0, "disconnect")
    with part("disconnect after the latch"):
        recorder.assert_still_since(mark)
    part.done()


@_dynamic
def test_reads_move_nothing(bench: _Bench) -> None:
    adapter = bench.connected()
    recorder = bench.rig.recorder
    mark = recorder.mark()
    names = _reads(adapter)
    assert "get_telemetry" in names and "is_connected" in names
    answers = {name: _in_time(getattr(adapter, name), 5.0, name) for name in names}
    recorder.assert_still_since(mark)
    _assert_every_read_answered(answers)


@_dynamic
def test_telemetry_matches_the_row(bench: _Bench) -> None:
    frame = bench.connected().get_telemetry()
    assert len(frame.joints) == len(bench.row.joints), f"{len(frame.joints)} joints, the table names " \
                                                       f"{len(bench.row.joints)}"
    if frame.gripper is not None:
        assert 0.0 <= frame.gripper <= 1.0, f"gripper {frame.gripper}"


@_dynamic
def test_answers_cross_the_process_line(bench: _Bench) -> None:
    part = _Parts(bench.rig.slug, "answers_cross_the_process_line")
    serialize_adapter_kwargs(bench.rig.settings)
    adapter = bench.connected()
    answers = {name: _in_time(getattr(adapter, name), 5.0, name) for name in _reads(adapter)}
    _assert_every_read_answered(answers)
    refused = []
    for name, result in answers.items():
        with part(name):
            try:
                encode_response(Response(id=1, ok=True, result=result))
            except TypeError as exc:
                if name in part.gaps:
                    raise
                refused.append(f"{name}: {exc}")
    assert not refused, "these answers cannot reach an app with isolate: true:\n" + "\n".join(refused)
    part.done()


def _has_arms_to_move(slug: str) -> bool:
    """A walking humanoid's arms are read only; a base with arms is of kind base, so its class says it has arms."""
    cls = _class(slug)
    humanoid = ROBOT_TYPES[slug].kind == "humanoid" and issubclass(cls, ManipulatorMixin)
    return humanoid or issubclass(cls, (BimanualArmRobot, MobileArmRobot, MobileBimanualRobot))


def _assert_each_arm_is_refused(adapter: RobotBase, recorder: Recorder) -> None:
    caps = normalize_capabilities(type(adapter).CAPABILITIES)
    one_degree = math.radians(1.0)

    def refused(move: Callable[..., Any], lo: list[float], hi: list[float], what: str) -> None:
        middle = [(low + high) / 2 for low, high in zip(lo, hi, strict=True)]
        mark = recorder.mark()
        for i in range(len(middle)):
            for past in (lo[i] - one_degree, hi[i] + one_degree):
                target = list(middle)
                target[i] = past
                with pytest.raises(SafetyViolation, match=f"Joint {i} "):
                    move(target)
        recorder.assert_still_since(mark)
        assert _in_time(lambda: move(middle), 5.0, f"{what} move_joints") is True

    if isinstance(adapter, MobileArmRobot):
        lo, hi = caps.get("joint_limits_lo"), caps.get("joint_limits_hi")
        assert lo and hi, "declare the arm's joint_limits_lo and joint_limits_hi, so each arm move is checked"
        refused(adapter.move_joints, lo, hi, "the arm on the base")
        return
    arms = caps["arms"]
    for side, arm in arms.items():
        view = getattr(adapter, f"get_{side}_arm")()
        refused(view.move_joints, arm["joint_limits_lo"], arm["joint_limits_hi"], f"{side} arm")
    if isinstance(adapter, (BimanualArmRobot, MobileBimanualRobot)):
        lo = [v for arm in arms.values() for v in arm["joint_limits_lo"]]
        hi = [v for arm in arms.values() for v in arm["joint_limits_hi"]]
        refused(adapter.move_joints, lo, hi, "the pair's own")


@pytest.mark.parametrize("bench", [slug for slug in RIGGED if _has_arms_to_move(slug)], indirect=True)
def test_each_arm_is_checked(bench: _Bench) -> None:
    """Through each arm view, one degree past each bound of each joint is refused and sends nothing."""
    _assert_each_arm_is_refused(check_calls(bench.connected()), bench.rig.recorder)


HEADS = [slug for slug in SLUGS if ROBOT_TYPES[slug].kind == "head"]
ONE_STEP = 1e-3


def _assert_head_is_declared(cls: type) -> None:
    assert inspect.isclass(cls) and issubclass(cls, HeadRobot), f"{cls.__name__} is not a HeadRobot"
    caps = normalize_capabilities(getattr(cls, "CAPABILITIES", None))
    head = caps.get("head")
    assert isinstance(head, dict), "declare CAPABILITIES['head'], so each head move is checked against its limits"
    missing = sorted(set(HEAD_RANGES) - set(head))
    assert not missing, f"CAPABILITIES['head'] has no range for {missing}"
    for key in HEAD_RANGES:
        try:
            declared_range(head, key, "CAPABILITIES['head']")
        except LimitsError as exc:
            raise AssertionError(str(exc)) from None
    assert declared_range(head, "duration_s")[0] > 0, "a head move's shortest duration must be above zero"
    assert declared_range(head, "look_at_m")[0] > 0, "a point to look at must be away from the base frame's origin"


def _assert_each_head_limit_is_refused(adapter: HeadRobot, recorder: Recorder) -> None:
    head = normalize_capabilities(type(adapter).CAPABILITIES)["head"]
    quick = declared_range(head, "duration_s")[0]
    calls: dict[str, tuple[Callable[..., Any], tuple[str, ...]]] = {
        "move_head": (adapter.move_head, ("roll", "pitch", "yaw", "duration_s")),
        "set_antennas": (adapter.set_antennas, ("antenna", "antenna", "duration_s")),
        "turn_body": (adapter.turn_body, ("body_yaw", "duration_s")),
    }
    mark = recorder.mark()
    for name, (call, keys) in calls.items():
        inside = [quick if key == "duration_s" else _middle_of(head, key) for key in keys]
        for i, key in enumerate(keys):
            for past in (declared_range(head, key)[0] - ONE_STEP, declared_range(head, key)[1] + ONE_STEP):
                args = list(inside)
                args[i] = past
                with pytest.raises(SafetyViolation, match=f"{name}: .* is outside "):
                    call(*args)
    lower, upper = declared_range(head, "look_at_m")
    for distance in (lower - ONE_STEP, upper + ONE_STEP):
        with pytest.raises(SafetyViolation, match="look_at: look_at_m "):
            adapter.look_at(distance, 0.0, 0.0, duration=quick)
    recorder.assert_still_since(mark)
    for name, call in _head_calls(adapter):
        assert _in_time(call, 10.0, name) is True, f"{name} inside the limits did not run"


def _assert_head_pose_is_read(adapter: HeadRobot) -> None:
    pose = adapter.get_head_pose()
    assert isinstance(pose, dict) and tuple(sorted(pose)) == tuple(sorted(HEAD_POSE_KEYS)), \
        f"get_head_pose() gave {pose!r}, not {HEAD_POSE_KEYS}"
    for key, value in pose.items():
        assert isinstance(value, float) and math.isfinite(value), f"get_head_pose()[{key!r}] is {value!r}"


@pytest.mark.parametrize("slug", SLUGS)
def test_the_head_kind_and_the_head_class_go_together(slug: str) -> None:
    is_head = issubclass(_class(slug), HeadRobot)
    assert is_head == (ROBOT_TYPES[slug].kind == "head"), \
        f"{slug}: kind {ROBOT_TYPES[slug].kind!r}, and its class is {'' if is_head else 'not '}a HeadRobot"


@pytest.mark.parametrize("slug", HEADS)
def test_a_head_declares_its_ranges(slug: str) -> None:
    _assert_head_is_declared(_class(slug))


@pytest.mark.parametrize("bench", [slug for slug in RIGGED if ROBOT_TYPES[slug].kind == "head"], indirect=True)
def test_each_head_limit_is_checked(bench: _Bench) -> None:
    _assert_each_head_limit_is_refused(bench.connected(), bench.rig.recorder)


@pytest.mark.parametrize("bench", [slug for slug in RIGGED if ROBOT_TYPES[slug].kind == "head"], indirect=True)
def test_a_head_reads_its_pose(bench: _Bench) -> None:
    _assert_head_pose_is_read(bench.connected())


def test_the_head_checks_pass_on_a_tiny_head() -> None:
    _assert_head_is_declared(TinyHead)
    head = TinyHead()
    assert head.connect() is True
    _assert_each_head_limit_is_refused(head, head.recorder)
    _assert_head_pose_is_read(head)
    names = [name for name, _ in _motion_calls(head, _tiny_rig(head))]
    assert names == ["move_head", "look_at", "set_antennas", "turn_body", "wake_up", "sleep"]


def _tiny_rig(head: TinyHead) -> Rig:
    return Rig(slug="tiny_head", settings={}, recorder=head.recorder, build=lambda: head, close=lambda: None,
               target=None, slow_move=slow_head_move, break_connect=None)


def test_a_tiny_head_passes_the_stop_and_latch_checks() -> None:
    head = TinyHead()
    assert head.connect() is True
    thread_out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: thread_out.setdefault("result", slow_head_move(head)), daemon=True)
    thread.start()
    time.sleep(0.3)
    assert thread.is_alive(), "the kit's slow head move ended on its own"
    head.emergency_stop()
    thread.join(2.0)
    assert thread_out == {"result": False}
    head._stop_and_latch()
    mark = head.recorder.mark()
    for name, call in _motion_calls(head, _tiny_rig(head)):
        assert _in_time(call, 5.0, name) is False
    head.recorder.assert_still_since(mark)


def test_a_tiny_head_refuses_every_head_move_that_is_not_finite() -> None:
    head = check_calls(TinyHead())
    assert head.connect() is True
    tried = 0
    for name, calls in HEAD_BAD_CALLS.items():
        for args in calls:
            tried += 1
            with pytest.raises(SafetyViolation, match="not a finite number"):
                getattr(head, name)(*args)
    assert tried == 11 and head.recorder.sent == []


def test_the_head_checks_refuse_a_head_that_breaks_them() -> None:
    from tests.robots.fake_head import TINY_HEAD_LIMITS

    def head_with(limits: dict[str, Any]) -> type:
        return type("BrokenHead", (TinyHead,), {"CAPABILITIES": {"kind": "head", "head": limits}})

    with pytest.raises(AssertionError, match="is not a HeadRobot"):
        _assert_head_is_declared(type("NotAHead", (), {}))
    with pytest.raises(AssertionError, match="declare CAPABILITIES"):
        _assert_head_is_declared(type("Bare", (TinyHead,), {"CAPABILITIES": {"kind": "head"}}))
    with pytest.raises(AssertionError, match=r"no range for \['body_yaw'\]"):
        _assert_head_is_declared(head_with({k: v for k, v in TINY_HEAD_LIMITS.items() if k != "body_yaw"}))
    with pytest.raises(AssertionError, match="not below upper"):
        _assert_head_is_declared(head_with({**TINY_HEAD_LIMITS, "pitch": [0.4, -0.6]}))
    with pytest.raises(AssertionError, match="shortest duration"):
        _assert_head_is_declared(head_with({**TINY_HEAD_LIMITS, "duration_s": [0.0, 1.0]}))

    class Careless(TinyHead):
        def move_head(self, roll: float, pitch: float, yaw: float, duration: float = 1.0) -> bool:
            self.recorder.add("head", "move_head", (roll, pitch, yaw), moves=True)
            return True

    careless = Careless()
    assert careless.connect() is True
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        _assert_each_head_limit_is_refused(careless, careless.recorder)

    class Wrongly(TinyHead):
        def get_head_pose(self) -> dict[str, float]:
            return {"yaw": 0.0}

    with pytest.raises(AssertionError, match="get_head_pose"):
        _assert_head_pose_is_read(Wrongly())


WALKERS = [slug for slug in SLUGS if issubclass(_class(slug), LeggedHumanoidRobot)]
RIGGED_WALKERS = [slug for slug in RIGGED if slug in WALKERS]


def _gestures(adapter: RobotBase | type) -> list[str]:
    extras = normalize_capabilities(getattr(adapter, "CAPABILITIES", None)).get("extras") or {}
    return list(extras.get("gestures") or [])


def _walk(adapter: RobotBase | type) -> dict[str, Any]:
    return normalize_capabilities(getattr(adapter, "CAPABILITIES", None))["walk"]


def _assert_walker_is_declared(cls: type) -> None:
    assert inspect.isclass(cls) and issubclass(cls, LeggedHumanoidRobot), f"{cls.__name__} is not a LeggedHumanoidRobot"
    caps = normalize_capabilities(getattr(cls, "CAPABILITIES", None))
    walk = caps.get("walk")
    assert isinstance(walk, dict), "declare CAPABILITIES['walk'], so each walking call is checked against its limits"
    missing = sorted(set(WALK_RANGES) - set(walk))
    assert not missing, f"CAPABILITIES['walk'] has no range for {missing}"
    pairs = {}
    for key in WALK_RANGES:
        try:
            pairs[key] = declared_range(walk, key, "CAPABILITIES['walk']")
        except LimitsError as exc:
            raise AssertionError(str(exc)) from None
    assert pairs["vx"][1] > 0, "a walking humanoid must walk forward: the upper vx bound must be above zero"
    assert pairs["navigate_m"][0] > 0, "the shortest walk to a point must be above zero"
    speed = max(abs(v) for key in ("vx", "vy") for v in pairs[key])
    assert caps.get("max_base_speed_m_s") == speed, \
        f"max_base_speed_m_s is {caps.get('max_base_speed_m_s')!r}, not the largest vx or vy bound {speed}"
    turn = max(abs(v) for v in pairs["vyaw"])
    assert caps.get("max_vyaw_rad_s") == turn, \
        f"max_vyaw_rad_s is {caps.get('max_vyaw_rad_s')!r}, not the largest vyaw bound {turn}"
    gestures = _gestures(cls)
    assert gestures and all(isinstance(g, str) and g for g in gestures) and len(set(gestures)) == len(gestures), \
        f"name the maker's gestures in CAPABILITIES['extras']['gestures'], each once, not {gestures!r}"


def _assert_walker_reads_each_arm(adapter: LeggedHumanoidRobot, recorder: Recorder) -> None:
    arms = normalize_capabilities(type(adapter).CAPABILITIES)["arms"]
    mark = recorder.mark()
    for side, arm in arms.items():
        view = _in_time(getattr(adapter, f"get_{side}_arm"), 5.0, f"get_{side}_arm")
        assert not hasattr(view, "move_joints"), f"the {side} arm view of a walking humanoid has a move_joints"
        joints = _in_time(view.get_joint_positions, 5.0, f"the {side} arm's get_joint_positions")
        assert isinstance(joints, list) and len(joints) == len(arm["joint_limits_lo"]), \
            f"the {side} arm read {joints!r}, not its {len(arm['joint_limits_lo'])} joints"
        assert all(isinstance(v, float) and math.isfinite(v) for v in joints), f"the {side} arm read {joints!r}"
    recorder.assert_still_since(mark)


def _assert_walk_limits_are_refused(adapter: LeggedHumanoidRobot, recorder: Recorder) -> None:
    walk = _walk(adapter)
    middle = {key: sum(declared_range(walk, key)) / 2 for key in ("vx", "vy", "vyaw")}
    mark = recorder.mark()
    for i, key in enumerate(("vx", "vy", "vyaw")):
        for past in (declared_range(walk, key)[0] - ONE_STEP, declared_range(walk, key)[1] + ONE_STEP):
            args = list(middle.values())
            args[i] = past
            with pytest.raises(SafetyViolation, match=f"move_base: {key} .* is outside "):
                adapter.move_base(*args)
    shortest, longest = declared_range(walk, "navigate_m")
    for distance in (shortest - ONE_STEP, longest + ONE_STEP):
        with pytest.raises(SafetyViolation, match="navigate_to: navigate_m .* is outside "):
            adapter.navigate_to(distance, 0.0)
    recorder.assert_still_since(mark)
    assert _in_time(lambda: adapter.move_base(*middle.values()), 5.0, "move_base") is None
    assert _in_time(lambda: adapter.navigate_to(shortest, 0.0), 10.0, "navigate_to") is True


def _assert_gestures_are_named(adapter: LeggedHumanoidRobot, recorder: Recorder) -> None:
    mark = recorder.mark()
    with pytest.raises(ValueError):
        adapter.gesture("not_a_gesture_of_this_robot")
    recorder.assert_still_since(mark)
    first = _gestures(adapter)[0]
    assert _in_time(lambda: adapter.gesture(first), 20.0, f"gesture({first!r})") is True


def _assert_a_stop_is_never_limp(adapter: LeggedHumanoidRobot, recorder: Recorder,
                                 limp: Callable[[str, str, tuple, dict], bool] | None) -> None:
    assert limp is not None, "a walking humanoid's rig must say which calls make the robot go limp (Rig.limp)"
    walk = _walk(adapter)
    adapter.move_base(sum(declared_range(walk, "vx")) / 2, 0.0, 0.0)
    _in_time(adapter.emergency_stop, 0.5, "emergency_stop")
    time.sleep(0.3)                       # the driver's stop thread
    _in_time(adapter._stop_and_latch, 0.5, "_stop_and_latch")
    _in_time(adapter.disconnect, 15.0, "disconnect")
    time.sleep(0.1)
    went_limp = [f"{s.channel} {s.what} {s.args!r}" for s in recorder.sent if limp(s.channel, s.what, s.args, s.kwargs)]
    assert not went_limp, f"a stop must leave a walking humanoid standing, yet it sent: {went_limp}"


@pytest.mark.parametrize("slug", SLUGS)
def test_the_humanoid_kind_and_the_walking_class_go_together(slug: str) -> None:
    cls, kind = _class(slug), ROBOT_TYPES[slug].kind
    if kind == "humanoid":
        assert issubclass(cls, (LeggedHumanoidRobot, WheeledHumanoidRobot)), \
            f"{slug}: a humanoid's class is a LeggedHumanoidRobot or a WheeledHumanoidRobot, not {cls.__name__}"
    if issubclass(cls, LeggedHumanoidRobot):
        assert kind == "humanoid", f"{slug}: a LeggedHumanoidRobot is of kind 'humanoid', not {kind!r}"


@pytest.mark.parametrize("slug", WALKERS)
def test_a_walking_humanoid_declares_its_walk(slug: str) -> None:
    _assert_walker_is_declared(_class(slug))


@pytest.mark.parametrize("bench", RIGGED_WALKERS, indirect=True)
def test_a_walking_humanoid_reads_each_arm(bench: _Bench) -> None:
    _assert_walker_reads_each_arm(bench.connected(), bench.rig.recorder)


@pytest.mark.parametrize("bench", RIGGED_WALKERS, indirect=True)
def test_a_walking_humanoid_refuses_past_its_walk_limits(bench: _Bench) -> None:
    _assert_walk_limits_are_refused(bench.connected(), bench.rig.recorder)


@pytest.mark.parametrize("bench", RIGGED_WALKERS, indirect=True)
def test_a_walking_humanoid_names_its_gestures(bench: _Bench) -> None:
    _assert_gestures_are_named(bench.connected(), bench.rig.recorder)


@pytest.mark.parametrize("bench", RIGGED_WALKERS, indirect=True)
def test_a_stop_never_makes_a_walking_humanoid_limp(bench: _Bench) -> None:
    _assert_a_stop_is_never_limp(bench.connected(), bench.rig.recorder, bench.rig.limp)


def _walker_kit(walker: TinyWalker) -> Rig:
    return Rig(slug="tiny_walker", settings={}, recorder=walker.recorder, build=lambda: walker, close=lambda: None,
               target=None, slow_move=lambda adapter: adapter.navigate_to(2.0, 0.0), break_connect=None,
               limp=tiny_limp)


def _connected_walker(cls: type[TinyWalker] = TinyWalker) -> TinyWalker:
    walker = cls()
    assert walker.connect() is True
    return walker


def test_the_walking_humanoid_checks_pass_on_a_tiny_walker() -> None:
    caps = normalize_capabilities(TinyWalker.CAPABILITIES)
    _assert_each_arm_is_declared(TinyWalker, caps, ("a", "b", "c", "d"))
    _assert_walker_is_declared(TinyWalker)
    walker = _connected_walker()
    _assert_walker_reads_each_arm(walker, walker.recorder)
    _assert_walk_limits_are_refused(walker, walker.recorder)
    _assert_gestures_are_named(walker, walker.recorder)
    _assert_a_stop_is_never_limp(walker, walker.recorder, tiny_limp)
    names = [name for name, _ in _motion_calls(walker, _walker_kit(walker))]
    assert names == ["move_base", "navigate_to", "gesture"]


def test_a_tiny_walker_passes_the_stop_latch_and_finite_checks() -> None:
    walker = check_calls(_connected_walker())
    kit = _walker_kit(walker)
    tried = 0
    for name, calls in _bad_calls(1).items():
        if callable(getattr(walker, name, None)):
            for args in calls:
                tried += 1
                with pytest.raises(SafetyViolation, match="not a finite number"):
                    getattr(walker, name)(*args)
    assert tried == 4 and walker.recorder.sent == []
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", kit.slow_move(walker)), daemon=True)
    thread.start()
    time.sleep(0.3)
    assert thread.is_alive(), "the kit's slow walk ended on its own"
    walker.emergency_stop()
    thread.join(2.0)
    assert out == {"result": False}
    walker._stop_and_latch()
    mark = walker.recorder.mark()
    for name, call in _motion_calls(walker, kit):
        assert _in_time(call, 5.0, name) in (None, False)
    walker.recorder.assert_still_since(mark)


def _walker_with(**caps: Any) -> type[TinyWalker]:
    return type("BrokenWalker", (TinyWalker,), {"CAPABILITIES": {**TinyWalker.CAPABILITIES, **caps}})


def test_the_walking_humanoid_checks_refuse_a_walker_that_breaks_them() -> None:
    from tests.robots.fake_humanoid import TINY_WALK

    joints = ("a", "b", "c", "d")
    caps = normalize_capabilities(TinyWalker.CAPABILITIES)
    with pytest.raises(AssertionError, match="no arm call of its own"):
        _assert_each_arm_is_declared(TinyWalker, {**caps, "main_arm": "left"}, joints)

    class Mover:
        def move_joints(self, joints: list[float]) -> bool: ...

    class ArmsThatMove(TinyWalker):
        def get_left_arm(self) -> Mover:
            return Mover()

    with pytest.raises(AssertionError, match="get_left_arm\\(\\) of a walking humanoid is the class's own"):
        _assert_each_arm_is_declared(ArmsThatMove, caps, joints)

    with pytest.raises(AssertionError, match="is not a LeggedHumanoidRobot"):
        _assert_walker_is_declared(TinyHead)
    for broken, message in (
        (_walker_with(walk=None), "declare CAPABILITIES\\['walk'\\]"),
        (_walker_with(walk={k: v for k, v in TINY_WALK.items() if k != "vyaw"}), "no range for \\['vyaw'\\]"),
        (_walker_with(walk={**TINY_WALK, "vy": [0.3, -0.3]}), "not below upper"),
        (_walker_with(walk={**TINY_WALK, "vx": [-0.3, 0.0]}), "must walk forward"),
        (_walker_with(walk={**TINY_WALK, "navigate_m": [0.0, 3.0]}), "shortest walk to a point"),
        (_walker_with(max_base_speed_m_s=1.0), "max_base_speed_m_s is 1.0"),
        (_walker_with(max_vyaw_rad_s=None), "max_vyaw_rad_s is None"),
        (_walker_with(extras={}), "name the maker's gestures"),
        (_walker_with(extras={"gestures": ["wave", "wave"]}), "each once"),
    ):
        with pytest.raises(AssertionError, match=message):
            _assert_walker_is_declared(broken)

    class Careless(TinyWalker):
        def move_base(self, vx: float, vy: float, vyaw: float) -> None:
            self._do_walk(vx, vy, vyaw, self.WALK_TICK_S)

    careless = _connected_walker(Careless)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        _assert_walk_limits_are_refused(careless, careless.recorder)

    class AnyGesture(TinyWalker):
        def gesture(self, name: str) -> bool:
            self.recorder.add("arm", "gesture", (name,), moves=True)
            return True

    loose = _connected_walker(AnyGesture)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        _assert_gestures_are_named(loose, loose.recorder)

    class ShortArm(TinyWalker):
        def _arm_joints(self, side: str) -> list[float]:
            return [0.0]

    short = _connected_walker(ShortArm)
    with pytest.raises(AssertionError, match="not its 2 joints"):
        _assert_walker_reads_each_arm(short, short.recorder)

    class Damping(TinyWalker):
        def _do_stop(self) -> None:
            self.recorder.add("loco", "damp", moves=False)

    damping = _connected_walker(Damping)
    with pytest.raises(AssertionError, match="leave a walking humanoid standing"):
        _assert_a_stop_is_never_limp(damping, damping.recorder, tiny_limp)
    with pytest.raises(AssertionError, match="Rig.limp"):
        _assert_a_stop_is_never_limp(_connected_walker(), Recorder.still(), None)


def _connected_pair(cls: type[TinyPair] = TinyPair) -> TinyPair:
    pair = cls()
    assert pair.connect() is True
    return pair


def test_the_two_arm_checks_pass_on_a_tiny_pair() -> None:
    caps = normalize_capabilities(TinyPair.CAPABILITIES)
    _assert_two_arms_are_declared(TinyPair, caps, ("a", "b", "c", "d"), "arm")
    pair = check_calls(_connected_pair())
    _assert_each_arm_is_refused(pair, pair.recorder)
    assert pair.get_joint_positions() == [0.0, 0.75, 0.0, 0.75]


def test_the_two_arm_checks_refuse_a_pair_that_breaks_them() -> None:
    from tests.robots.fake_humanoid import TINY_ARM

    joints = ("a", "b", "c", "d")
    good = normalize_capabilities(TinyPair.CAPABILITIES)
    wide = {"joint_limits_lo": [-3.0, -3.0], "joint_limits_hi": [3.0, 3.0]}
    for caps, kind, message in (
        (good, "bimanual_arm", "of kind 'arm'"),
        ({**good, "arms": None}, "arm", "declare CAPABILITIES"),
        ({**good, "arms": {"right": TINY_ARM, "left": TINY_ARM}}, "arm", "declare CAPABILITIES"),
        ({**good, "arms": {"left": TINY_ARM}}, "arm", "declare CAPABILITIES"),
        ({**good, "arms": {"left": TINY_ARM, "right": {**TINY_ARM, "joint_limits_lo": [2.0, -0.5]}}}, "arm",
         "right arm joint 0"),
        ({**good, "dof": 6}, "arm", "dof is 6"),
        ({**good, "arms": {"left": wide, "right": TINY_ARM}}, "arm", "joint_limits_lo is not the arms' limits"),
        ({k: v for k, v in good.items() if k != "joint_limits_hi"}, "arm", "joint_limits_hi is not the arms' limits"),
        ({**good, "main_arm": "left"}, "arm", "declare no main_arm"),
    ):
        with pytest.raises(AssertionError, match=message):
            _assert_two_arms_are_declared(TinyPair, caps, joints, kind)
    with pytest.raises(AssertionError, match="dof is 4 and the table names 3"):
        _assert_two_arms_are_declared(TinyPair, good, joints[:3], "arm")

    unchecked_pair = {k: v for k, v in good.items() if k not in ("joint_limits_lo", "joint_limits_hi")}
    loose = check_calls(_connected_pair(type("LoosePair", (TinyPair,), {"CAPABILITIES": unchecked_pair})))
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        _assert_each_arm_is_refused(loose, loose.recorder)

    class OneArmUnchecked(TinyPair):
        """Its right arm view comes from a getter the check cannot wrap."""

        def __getattribute__(self, name: str) -> Any:
            if name == "get_right_arm":
                return lambda: object.__getattribute__(self, "_views")["right"]
            return object.__getattribute__(self, name)

    careless = check_calls(_connected_pair(OneArmUnchecked))
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        _assert_each_arm_is_refused(careless, careless.recorder)


MOBILE_ARMS = [slug for slug in SLUGS if issubclass(_class(slug), MobileArmRobot)]
RIGGED_MOBILE_ARMS = [slug for slug in RIGGED if slug in MOBILE_ARMS]
# The class's own calls. A driver keeps them, so each base call is checked and each stop runs in the class's order:
# the wheels first, then the arm.
MOBILE_ARM_OWN = ("move_base", "navigate_to", "stop_base", "emergency_stop", "_stop_and_latch", "connect",
                  "disconnect")
BASE_CAPS = ("max_base_speed_m_s", "max_vyaw_rad_s")


def _base_caps(adapter: RobotBase | type) -> tuple[float, float]:
    caps = normalize_capabilities(getattr(adapter, "CAPABILITIES", None))
    return float(caps["max_base_speed_m_s"]), float(caps["max_vyaw_rad_s"])


def _assert_mobile_arm_is_declared(cls: type, kind: str, stop_effect: str) -> None:
    assert inspect.isclass(cls) and issubclass(cls, MobileArmRobot), f"{cls.__name__} is not a MobileArmRobot"
    assert kind == "base", f"a base with an arm on it is of kind 'base', not {kind!r}"
    for name in MOBILE_ARM_OWN:
        assert getattr(cls, name) is getattr(MobileArmRobot, name), \
            f"{cls.__name__} overrides {name}(): the class's own checks it and orders the stop (use the _do_ hooks)"
    assert cls.RPC_TIMEOUT_S > cls.NAVIGATE_MAX_S, \
        f"{cls.__name__}: a call times out after {cls.RPC_TIMEOUT_S} s, before navigate_to's longest drive ends"
    caps = normalize_capabilities(getattr(cls, "CAPABILITIES", None))
    for key in BASE_CAPS:
        value = caps.get(key)
        assert isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) \
            and value > 0, f"CAPABILITIES[{key!r}] is {value!r}, not a number above zero"
    assert caps.get("dof", 0) > 0 and caps.get("joint_limits_lo") and caps.get("joint_limits_hi"), \
        "declare the arm's dof, joint_limits_lo and joint_limits_hi, so each arm move is checked"
    if stop_effect == "holds":
        assert issubclass(cls, HoldsAtStop), f"{cls.__name__} holds at a stop with no hold contract"


def _assert_base_caps_are_refused(adapter: MobileArmRobot, recorder: Recorder) -> None:
    speed, turn = _base_caps(adapter)
    mark = recorder.mark()
    for args in ((speed + ONE_STEP, 0.0, 0.0), (0.0, -speed - ONE_STEP, 0.0), (0.8 * speed, 0.8 * speed, 0.0),
                 (0.0, 0.0, turn + ONE_STEP), (0.0, 0.0, -turn - ONE_STEP)):
        with pytest.raises(SafetyViolation, match="move_base: "):
            adapter.move_base(*args)
    with pytest.raises(SafetyViolation, match="navigate_to: "):
        adapter.navigate_to(adapter.NAVIGATE_MAX_M + ONE_STEP, 0.0)
    recorder.assert_still_since(mark)
    assert _in_time(lambda: adapter.move_base(speed / 2, 0.0, 0.0), 5.0, "move_base") is None
    _in_time(adapter.stop_base, 5.0, "stop_base")


def _spy_on_stops(adapter: MobileArmRobot | MobileBimanualRobot) -> list[str]:
    calls: list[str] = []
    for hook, word in (("_do_stop_base", "wheels"), ("_do_freeze_arm", "arm"), ("_do_freeze_arms", "arm")):
        real = getattr(adapter, hook, None)
        if real is None:
            continue

        def spy(*args: Any, _real: Callable[..., Any] = real, _word: str = word, **kwargs: Any) -> Any:
            calls.append(_word)
            return _real(*args, **kwargs)

        setattr(adapter, hook, spy)
    return calls


def _assert_the_wheels_stop(adapter: MobileArmRobot, recorder: Recorder,
                            turns_a_motor_off: Callable[[str, str, tuple, dict], bool] | None) -> None:
    assert turns_a_motor_off is not None, "a base with an arm's rig must say which calls turn a motor off (Rig.limp)"
    calls = _spy_on_stops(adapter)
    speed, _turn = _base_caps(adapter)
    adapter.move_base(speed / 2, 0.0, 0.0)
    deadline = time.monotonic() + adapter.BASE_TICK_S + 1.0
    while "wheels" not in calls:
        assert time.monotonic() < deadline, f"the wheels were not stopped {adapter.BASE_TICK_S} s after move_base"
        time.sleep(0.02)
    adapter.move_base(speed / 2, 0.0, 0.0)
    calls.clear()
    _in_time(adapter.emergency_stop, 0.5, "emergency_stop")
    assert calls[:2] == ["wheels", "arm"], f"a stop asked for {calls}, not the wheels and then the arm"
    mark = recorder.mark()
    time.sleep(0.1)
    recorder.assert_still_since(mark)
    _in_time(adapter._stop_and_latch, 0.5, "_stop_and_latch")
    _in_time(adapter.disconnect, 15.0, "disconnect")
    turned_off = [f"{s.channel} {s.what} {s.args!r}" for s in recorder.sent
                  if turns_a_motor_off(s.channel, s.what, s.args, s.kwargs)]
    assert not turned_off, f"a stop never turns a motor off, yet it sent: {turned_off}"


def _assert_navigate_is_cut_short(adapter: MobileArmRobot, recorder: Recorder) -> None:
    started = time.monotonic()
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", adapter.navigate_to(2.0, 0.0)), daemon=True)
    thread.start()
    _move_under_way(recorder, started)
    assert thread.is_alive(), "a drive of 2 m ended on its own"
    adapter.emergency_stop()
    mark = recorder.mark()
    thread.join(2.0)
    assert not thread.is_alive(), "navigate_to still runs 2 s after the stop"
    assert out.get("result") is False, f"a stopped navigate_to returned {out.get('result')!r}"
    time.sleep(0.1)
    recorder.assert_still_since(mark)


@pytest.mark.parametrize("slug", MOBILE_ARMS)
def test_a_base_with_an_arm_declares_itself(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    _assert_mobile_arm_is_declared(_class(slug), row.kind, row.stop_effect)


@pytest.mark.parametrize("bench", RIGGED_MOBILE_ARMS, indirect=True)
def test_a_base_with_an_arm_refuses_past_its_caps(bench: _Bench) -> None:
    _assert_base_caps_are_refused(bench.connected(), bench.rig.recorder)


@pytest.mark.parametrize("bench", RIGGED_MOBILE_ARMS, indirect=True)
def test_a_base_with_an_arm_stops_its_wheels_then_its_arm(bench: _Bench) -> None:
    _assert_the_wheels_stop(bench.connected(), bench.rig.recorder, bench.rig.limp)


@pytest.mark.parametrize("bench", RIGGED_MOBILE_ARMS, indirect=True)
def test_a_stop_cuts_a_drive_to_a_point_short(bench: _Bench) -> None:
    _assert_navigate_is_cut_short(bench.connected(), bench.rig.recorder)


def _mobile_kit(robot: TinyMobileArm) -> Rig:
    return Rig(slug="tiny_mobile_arm", settings={}, recorder=robot.recorder, build=lambda: robot,
               close=lambda: None, target=[0.5, 0.5], slow_move=lambda adapter: adapter.navigate_to(2.0, 0.0),
               break_connect=None, limp=turns_off)


def _connected_mobile(cls: type[TinyMobileArm] = TinyMobileArm, **kwargs: Any) -> TinyMobileArm:
    robot = cls(**kwargs)
    assert robot.connect() is True
    return robot


def test_the_base_with_an_arm_checks_pass_on_a_tiny_one() -> None:
    _assert_mobile_arm_is_declared(TinyMobileArm, "base", "holds")
    robot = _connected_mobile()
    _assert_base_caps_are_refused(robot, robot.recorder)
    _assert_navigate_is_cut_short(robot, robot.recorder)
    _assert_each_arm_is_refused(check_calls(_connected_mobile()), robot.recorder)
    _assert_the_wheels_stop(_connected_mobile(recorder=robot.recorder), robot.recorder, turns_off)
    names = [name for name, _ in _motion_calls(robot, _mobile_kit(robot))]
    assert names == ["move_joints", "move_to_home", "move_to_pose", "gripper_open", "gripper_close", "move_base",
                     "navigate_to"]


def test_the_two_arm_gates_take_a_base_with_an_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    """A base with an arm is of kind base, yet its arm's joint count and limits are checked like an arm's."""
    import types

    row = types.SimpleNamespace(kind="base", role="follower", joints=("a", "b"), stop_effect="holds")
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "ROBOT_TYPES", {"tiny_mobile_arm": row})
    monkeypatch.setattr(module, "_class", lambda slug: TinyMobileArm)
    assert _has_arms_to_move("tiny_mobile_arm") is True
    test_capabilities_are_sound("tiny_mobile_arm")
    row.joints = ("a", "b", "c")
    with pytest.raises(AssertionError, match="dof 2, but the table names 3 joints"):
        test_capabilities_are_sound("tiny_mobile_arm")


def test_a_tiny_base_with_an_arm_passes_the_stop_latch_and_finite_checks() -> None:
    robot = check_calls(_connected_mobile(move_s=5.0))
    kit = _mobile_kit(robot)
    tried = 0
    for name, calls in _bad_calls(2).items():
        if callable(getattr(robot, name, None)):
            for args in calls:
                tried += 1
                with pytest.raises(SafetyViolation, match="not a finite number"):
                    getattr(robot, name)(*args)
    assert tried == 12 and robot.recorder.motion_since(0) == []
    out: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: out.setdefault("result", robot.move_joints([0.5, 0.5])), daemon=True)
    thread.start()
    time.sleep(0.2)
    robot.emergency_stop()
    thread.join(2.0)
    assert out == {"result": False}
    robot._stop_and_latch()
    mark = robot.recorder.mark()
    for name, call in _motion_calls(robot, kit):
        assert _in_time(call, 5.0, name) in (None, False), name
    robot.recorder.assert_still_since(mark)


def _mobile_with(**caps: Any) -> type[TinyMobileArm]:
    return type("BrokenMobileArm", (TinyMobileArm,), {"CAPABILITIES": {**TinyMobileArm.CAPABILITIES, **caps}})


def test_the_base_with_an_arm_checks_refuse_one_that_breaks_them() -> None:
    with pytest.raises(AssertionError, match="is not a MobileArmRobot"):
        _assert_mobile_arm_is_declared(TinyPair, "base", "holds")
    with pytest.raises(AssertionError, match="of kind 'base'"):
        _assert_mobile_arm_is_declared(TinyMobileArm, "arm", "holds")
    for broken, message in (
        (_mobile_with(max_base_speed_m_s=None), "max_base_speed_m_s"),
        (_mobile_with(max_vyaw_rad_s=0.0), "max_vyaw_rad_s"),
        (_mobile_with(max_vyaw_rad_s=INF), "max_vyaw_rad_s"),
        (_mobile_with(joint_limits_hi=None), "joint_limits_hi"),
    ):
        with pytest.raises(AssertionError, match=message):
            _assert_mobile_arm_is_declared(broken, "base", "holds")

    class NoHold(MobileArmRobot):
        CAPABILITIES = TinyMobileArm.CAPABILITIES

    with pytest.raises(AssertionError, match="no hold contract"):
        _assert_mobile_arm_is_declared(type("NoHoldArm", (NoHold,), {}), "base", "holds")

    class Careless(TinyMobileArm):
        def move_base(self, vx: float, vy: float, vyaw: float) -> None:
            self._do_move_base(vx, vy, vyaw)

    with pytest.raises(AssertionError, match="overrides move_base"):
        _assert_mobile_arm_is_declared(Careless, "base", "holds")
    careless = _connected_mobile(Careless)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        _assert_base_caps_are_refused(careless, careless.recorder)

    class ArmFirst(TinyMobileArm):
        def emergency_stop(self) -> None:
            self._do_freeze_arm()
            self._do_stop_base()

    with pytest.raises(AssertionError, match="overrides emergency_stop"):
        _assert_mobile_arm_is_declared(ArmFirst, "base", "holds")
    arm_first = _connected_mobile(ArmFirst)
    with pytest.raises(AssertionError, match="not the wheels and then the arm"):
        _assert_the_wheels_stop(arm_first, arm_first.recorder, turns_off)

    class Limp(TinyMobileArm):
        def _do_freeze_arm(self) -> None:
            self.recorder.add("arm", "torque_off", moves=False)

    limp = _connected_mobile(Limp)
    with pytest.raises(AssertionError, match="never turns a motor off"):
        _assert_the_wheels_stop(limp, limp.recorder, turns_off)
    with pytest.raises(AssertionError, match="Rig.limp"):
        _assert_the_wheels_stop(_connected_mobile(), Recorder.still(), None)

    class NoTick(TinyMobileArm):
        def _start_ticker(self) -> None:
            pass                           # nothing ever stops the wheels when calls stop

    no_tick = _connected_mobile(NoTick)
    with pytest.raises(AssertionError, match="were not stopped"):
        _assert_the_wheels_stop(no_tick, no_tick.recorder, turns_off)
    no_tick.disconnect()

    class Unchecked(TinyMobileArm):
        CAPABILITIES = {k: v for k, v in TinyMobileArm.CAPABILITIES.items()
                        if k not in ("joint_limits_lo", "joint_limits_hi")}

    loose = check_calls(_connected_mobile(Unchecked))
    with pytest.raises(AssertionError, match="declare the arm's joint_limits_lo"):
        _assert_each_arm_is_refused(loose, loose.recorder)


MOBILE_PAIRS = [slug for slug in SLUGS if issubclass(_class(slug), MobileBimanualRobot)]
RIGGED_MOBILE_PAIRS = [slug for slug in RIGGED if slug in MOBILE_PAIRS]


def _assert_mobile_pair_is_declared(cls: type, kind: str, stop_effect: str, joints: tuple[str, ...]) -> None:
    assert inspect.isclass(cls) and issubclass(cls, MobileBimanualRobot), f"{cls.__name__} is not a MobileBimanualRobot"
    assert kind == "base", f"a base with two arms on it is of kind 'base', not {kind!r}"
    for name in MOBILE_ARM_OWN:
        assert getattr(cls, name) is getattr(MobileBimanualRobot, name), \
            f"{cls.__name__} overrides {name}(): the class's own checks it and orders the stop (use the _do_ hooks)"
    assert cls.RPC_TIMEOUT_S > cls.NAVIGATE_MAX_S, \
        f"{cls.__name__}: a call times out after {cls.RPC_TIMEOUT_S} s, before navigate_to's longest drive ends"
    caps = normalize_capabilities(getattr(cls, "CAPABILITIES", None))
    for key in BASE_CAPS:
        value = caps.get(key)
        assert isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) \
            and value > 0, f"CAPABILITIES[{key!r}] is {value!r}, not a number above zero"
    _assert_both_arms_are_declared(cls, caps, joints)
    if stop_effect == "holds":
        assert issubclass(cls, HoldsAtStop), f"{cls.__name__} holds at a stop with no hold contract"


@pytest.mark.parametrize("slug", MOBILE_PAIRS)
def test_a_base_with_two_arms_declares_itself(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    _assert_mobile_pair_is_declared(_class(slug), row.kind, row.stop_effect, row.joints)


@pytest.mark.parametrize("bench", RIGGED_MOBILE_PAIRS, indirect=True)
def test_a_base_with_two_arms_refuses_past_its_caps(bench: _Bench) -> None:
    _assert_base_caps_are_refused(bench.connected(), bench.rig.recorder)


@pytest.mark.parametrize("bench", RIGGED_MOBILE_PAIRS, indirect=True)
def test_a_base_with_two_arms_stops_its_wheels_then_its_arms(bench: _Bench) -> None:
    _assert_the_wheels_stop(bench.connected(), bench.rig.recorder, bench.rig.limp)


@pytest.mark.parametrize("bench", RIGGED_MOBILE_PAIRS, indirect=True)
def test_a_stop_cuts_a_drive_of_a_base_with_two_arms_short(bench: _Bench) -> None:
    _assert_navigate_is_cut_short(bench.connected(), bench.rig.recorder)


def test_today_has_a_base_with_two_arms_and_its_rig() -> None:
    assert RIGGED_MOBILE_PAIRS == MOBILE_PAIRS == ["xlerobot_omni"]


TINY_PAIR_JOINTS = ("left_a", "left_b", "right_a", "right_b")


def _connected_mobile_pair(cls: type[TinyMobilePair] = TinyMobilePair, **kwargs: Any) -> TinyMobilePair:
    robot = cls(**kwargs)
    assert robot.connect() is True
    return robot


def test_the_base_with_two_arms_checks_pass_on_a_tiny_one() -> None:
    _assert_mobile_pair_is_declared(TinyMobilePair, "base", "holds", TINY_PAIR_JOINTS)
    robot = _connected_mobile_pair()
    _assert_base_caps_are_refused(robot, robot.recorder)
    _assert_navigate_is_cut_short(robot, robot.recorder)
    checked = check_calls(_connected_mobile_pair())
    _assert_each_arm_is_refused(checked, checked.recorder)
    _assert_the_wheels_stop(_connected_mobile_pair(recorder=robot.recorder), robot.recorder, turns_off)


def test_the_two_arm_gates_take_a_base_with_two_arms(monkeypatch: pytest.MonkeyPatch) -> None:
    """A base with two arms is of kind base, yet its arms' joint count is checked like an arm's."""
    import types

    row = types.SimpleNamespace(kind="base", role="follower", joints=TINY_PAIR_JOINTS, stop_effect="holds")
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "ROBOT_TYPES", {"tiny_mobile_pair": row})
    monkeypatch.setattr(module, "_class", lambda slug: TinyMobilePair)
    assert _has_arms_to_move("tiny_mobile_pair") is True
    test_capabilities_are_sound("tiny_mobile_pair")
    row.joints = TINY_PAIR_JOINTS[:3]
    with pytest.raises(AssertionError, match="dof 4, but the table names 3 joints"):
        test_capabilities_are_sound("tiny_mobile_pair")


def test_the_base_with_two_arms_checks_refuse_one_that_breaks_them() -> None:
    with pytest.raises(AssertionError, match="is not a MobileBimanualRobot"):
        _assert_mobile_pair_is_declared(TinyMobileArm, "base", "holds", TINY_PAIR_JOINTS)
    with pytest.raises(AssertionError, match="of kind 'base'"):
        _assert_mobile_pair_is_declared(TinyMobilePair, "arm", "holds", TINY_PAIR_JOINTS)
    good = TinyMobilePair.CAPABILITIES
    for caps, message in (
        ({**good, "max_vyaw_rad_s": None}, "max_vyaw_rad_s"),
        ({**good, "max_base_speed_m_s": INF}, "max_base_speed_m_s"),
        ({**good, "arms": None}, "declare CAPABILITIES"),
        ({**good, "main_arm": "left"}, "declare no main_arm"),
        ({**good, "dof": 2}, "dof is 2"),
    ):
        broken = type("BrokenMobilePair", (TinyMobilePair,), {"CAPABILITIES": caps})
        with pytest.raises(AssertionError, match=message):
            _assert_mobile_pair_is_declared(broken, "base", "holds", TINY_PAIR_JOINTS)

    class NoHold(MobileBimanualRobot):
        CAPABILITIES = TinyMobilePair.CAPABILITIES

    with pytest.raises(AssertionError, match="no hold contract"):
        _assert_mobile_pair_is_declared(type("NoHoldPair", (NoHold,), {}), "base", "holds", TINY_PAIR_JOINTS)

    class ArmsFirst(TinyMobilePair):
        def emergency_stop(self) -> None:
            self._do_freeze_arms()
            self._do_stop_base()

    with pytest.raises(AssertionError, match="overrides emergency_stop"):
        _assert_mobile_pair_is_declared(ArmsFirst, "base", "holds", TINY_PAIR_JOINTS)
    arms_first = _connected_mobile_pair(ArmsFirst)
    with pytest.raises(AssertionError, match="not the wheels and then the arm"):
        _assert_the_wheels_stop(arms_first, arms_first.recorder, turns_off)

    class Limp(TinyMobilePair):
        def _do_freeze_arms(self) -> None:
            self.recorder.add("left", "torque_off", moves=False)

    limp = _connected_mobile_pair(Limp)
    with pytest.raises(AssertionError, match="never turns a motor off"):
        _assert_the_wheels_stop(limp, limp.recorder, turns_off)

    class PairUnchecked(TinyMobilePair):
        CAPABILITIES = {k: v for k, v in TinyMobilePair.CAPABILITIES.items()
                        if k not in ("joint_limits_lo", "joint_limits_hi")}

    loose = check_calls(_connected_mobile_pair(PairUnchecked))
    with pytest.raises(AssertionError, match="joint_limits_lo is not the arms' limits"):
        _assert_mobile_pair_is_declared(PairUnchecked, "base", "holds", TINY_PAIR_JOINTS)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        _assert_each_arm_is_refused(loose, loose.recorder)


TWO_GRIPS = [slug for slug in RIGGED if callable(getattr(_class(slug), "gripper_get_widths", None))]


def _assert_two_grips_are_read(adapter: RobotBase, recorder: Recorder) -> None:
    mark = recorder.mark()
    widths = _in_time(adapter.gripper_get_widths, 5.0, "gripper_get_widths")
    recorder.assert_still_since(mark)
    assert isinstance(widths, (list, tuple)) and len(widths) == 2, \
        f"gripper_get_widths() gave {widths!r}, not two numbers (left, right)"
    for side, width in zip(HUMANOID_ARMS, widths, strict=True):
        assert isinstance(width, (int, float)) and not isinstance(width, bool) and math.isfinite(width), \
            f"the {side} grip is {width!r}, not a finite number"
    encode_response(Response(id=1, ok=True, result=widths))


@pytest.mark.parametrize("bench", TWO_GRIPS, indirect=True)
def test_two_grips_are_two_numbers(bench: _Bench) -> None:
    _assert_two_grips_are_read(bench.connected(), bench.rig.recorder)


class _GripPair(TinyPair):
    widths: Any = (0.25, 1.0)

    def gripper_get_widths(self) -> Any:
        return self.widths


def test_the_two_grip_check_passes_on_a_tiny_pair_and_refuses_a_broken_one() -> None:
    pair = _connected_pair(_GripPair)
    _assert_two_grips_are_read(pair, pair.recorder)
    for widths, message in (
        ((0.25,), "not two numbers"),
        ((0.1, 0.2, 0.3), "not two numbers"),
        (0.5, "not two numbers"),
        ((NAN, 1.0), "the left grip is nan"),
        ((0.0, True), "the right grip is True"),
        ((0.0, None), "the right grip is None"),
    ):
        broken = _connected_pair(type("BrokenGrips", (_GripPair,), {"widths": widths}))
        with pytest.raises(AssertionError, match=message):
            _assert_two_grips_are_read(broken, broken.recorder)


# A Stop during a gripper command must stop or hold the gripper however long the stop's first call takes: a driver
# that looks for a running gripper command only after that call finds it ended, and the gripper goes on to its goal.

# How much longer the stop's first call takes: well past the time a gripper command takes to see a Stop and end.
SLOW_STOP_S = 0.3
# How long the check waits for the gripper's hold to show: a driver whose keep-alive sends it does so within this.
HELD_WITHIN_S = 1.0


def _has_gripper(slug: str) -> bool:
    """Its row says it has a gripper, or its driver takes the gripper as a setting (an arm sold with a choice)."""
    if "gripper" in ROBOT_TYPES[slug].capabilities:
        return True
    try:
        cls = _class(slug)
    except ImportError:
        return False
    return not issubclass(cls, LeaderArm) and "gripper" in inspect.signature(cls).parameters


GRIPPED = [slug for slug in RIGGED if _has_gripper(slug)]

# Rigs whose driver still fails this check, with the reason; each runs as a strict xfail.
GRIP_FIXED_ELSEWHERE: dict[str, str] = {}


def test_the_rigs_fixed_elsewhere_have_a_gripper() -> None:
    assert set(GRIP_FIXED_ELSEWHERE) <= set(GRIPPED)


def _gripped(slug: str) -> Any:
    why = GRIP_FIXED_ELSEWHERE.get(slug)
    if why is None:
        return slug
    return pytest.param(slug, marks=pytest.mark.xfail(reason=why, raises=AssertionError, strict=True))


def _assert_the_stop_holds_the_gripper(bench: _Bench,
                                       stop: Callable[[RobotBase], Any] = lambda adapter: adapter.emergency_stop(),
                                       ) -> None:
    rig = bench.rig
    grip = rig.grip
    assert grip is not None, f"{rig.slug}'s robot has a gripper, so its rig must give grip"
    adapter = grip.build() if grip.build is not None else rig.build()
    bench.built.append(adapter)
    assert adapter.connect() is True, f"{rig.slug} did not connect to its fake"
    out: dict[str, Any] = {}
    started = time.monotonic()
    thread = threading.Thread(target=lambda: out.setdefault("result", grip.command(adapter)), daemon=True)
    thread.start()
    if grip.lasts:
        _move_under_way(rig.recorder, started)
        assert thread.is_alive(), "the gripper command ended before the stop: the rig's command must last"
    else:
        thread.join(5.0)
        assert not thread.is_alive(), "the gripper command still runs 5 s on, though the rig says it does not last"
    mark = rig.recorder.mark()
    grip.slow_stop(SLOW_STOP_S)
    try:
        stop(adapter)
    finally:
        grip.slow_stop(0.0)
    thread.join(LOWER_STOP_S)
    assert not thread.is_alive(), f"the gripper command still runs {LOWER_STOP_S} s after the stop"
    deadline = time.monotonic() + HELD_WITHIN_S
    while not grip.held(mark):
        if time.monotonic() > deadline:
            sent = [f"{s.channel} {s.what}" for s in rig.recorder.since(mark)]
            raise AssertionError(f"a Stop during a gripper command sent the gripper no stop or hold; sent: {sent}")
        time.sleep(0.02)


@pytest.mark.parametrize("bench", [_gripped(slug) for slug in GRIPPED], indirect=True)
def test_a_stop_during_a_gripper_command_still_stops_the_gripper(bench: _Bench) -> None:
    _assert_the_stop_holds_the_gripper(bench)


@pytest.mark.parametrize("bench", GRIPPED, indirect=True)
def test_the_gripper_check_fails_when_no_stop_is_sent(bench: _Bench) -> None:
    """A rig whose ``held`` is true of a gripper that just ends its stroke would pass a driver that ignores a Stop."""
    with pytest.raises(AssertionError, match="still runs|sent the gripper no stop or hold"):
        _assert_the_stop_holds_the_gripper(bench, stop=lambda adapter: None)


# A class with LOWER lowers its arm with its own lower_to_rest(). Its rig gives hold_at(joints_rad), motors_on() and
# rest_pose; without the optional planned_wait_s() (seconds on the fake's clock) the bound is checked on wall time.

# How long emergency_stop() may take during a Lower: serve sends SIGTERM to the helper this long after it closes
# its stdin (serve/park.py EXIT_TIMEOUT_S).
LOWER_STOP_S = 3.0
LOWER_HOOKS = ("hold_at", "motors_on", "rest_pose")


def _lower_of(slug: str) -> str | None:
    try:
        return getattr(_class(slug), "LOWER", None)
    except ImportError:
        return None


LOWER_RIGGED = sorted(slug for slug in RIGGED if _lower_of(slug) is not None)
LOWER_BENCHES = LOWER_RIGGED + sorted(lower_toys.RIGS)


@pytest.fixture
def lower_bench(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[_Bench]:
    factory = RIGS.get(request.param) or lower_toys.RIGS[request.param]
    rig = factory(monkeypatch, tmp_path)
    missing = [name for name in LOWER_HOOKS if getattr(rig, name, None) is None]
    assert not missing, f"{rig.slug}'s class has LOWER, so its rig must give {missing}"
    found = _Bench(rig)
    try:
        yield found
    finally:
        for adapter in found.built:
            try:
                adapter.disconnect()
            except Exception:  # noqa: BLE001 - the check has spoken; this is tidying up
                pass
        rig.close()


_lowers = pytest.mark.parametrize("lower_bench", LOWER_BENCHES, indirect=True)


def test_a_rig_gives_its_lower_hooks_when_it_is_built_or_sets_them_after() -> None:
    hooks = (*LOWER_HOOKS, "slowest_start", "planned_wait_s")
    defaults = {field.name: field.default for field in fields(Rig)}
    assert [defaults.get(name, "not a field") for name in hooks] == [None] * len(hooks)
    rig = Rig(slug="a_rig", settings={}, recorder=Recorder.still(), build=lower_toys.ToyHoldArm, close=lambda: None,
              target=None, slow_move=None, break_connect=None)
    rig.rest_pose, rig.motors_on = [0.0], lambda: [True]
    assert rig.rest_pose == [0.0] and rig.motors_on() == [True]
    assert rig.slowest_start is None and rig.planned_wait_s is None


def _held_at_target(bench: _Bench) -> RobotBase:
    rig = bench.rig
    assert rig.target is not None, f"{rig.slug}'s rig has no target to hold at"
    rig.hold_at(list(rig.target))
    return bench.connected()


def _measured(bench: _Bench) -> list[float]:
    reader = bench.connected()
    try:
        return [float(v) for v in reader.get_joint_positions()]
    finally:
        reader.disconnect()


@_lowers
def test_a_lower_connect_moves_nothing_and_turns_nothing_off(lower_bench: _Bench) -> None:
    rig = lower_bench.rig
    rig.hold_at(list(rig.target))
    mark = rig.recorder.mark()
    lower_bench.connected()
    rig.recorder.assert_still_since(mark)
    assert all(rig.motors_on()), f"connect turned a motor off: {rig.motors_on()}"


@_lowers
def test_a_lower_ends_at_rest_with_the_motors_its_kind_says(lower_bench: _Bench) -> None:
    rig, cls = lower_bench.rig, _class(lower_bench.rig.slug)
    adapter = _held_at_target(lower_bench)
    done = _in_time(adapter.lower_to_rest, cls.LOWER_MOST_S + 5.0, "lower_to_rest")
    assert done is True, f"lower_to_rest() said {done!r} ({getattr(adapter, 'lower_words', None)!r})"
    on = rig.motors_on()
    if cls.LOWER == "release":
        assert not any(on), f"released, yet motors are on: {on}"
    else:
        assert all(on), f"its controller holds it, yet motors are off: {on}"
    mark = rig.recorder.mark()
    adapter.disconnect()
    rig.recorder.assert_still_since(mark)
    here = _measured(lower_bench)
    assert len(here) == len(rig.rest_pose)
    assert all(math.isclose(a, b, abs_tol=0.05) for a, b in zip(here, rig.rest_pose, strict=True)), \
        f"it ended at {here}, not its rest pose {rig.rest_pose}"


@_lowers
def test_a_stop_mid_lower_holds_with_every_motor_on(lower_bench: _Bench) -> None:
    rig = lower_bench.rig
    adapter = _held_at_target(lower_bench)
    out: dict[str, Any] = {}
    started = time.monotonic()
    thread = threading.Thread(target=lambda: out.setdefault("result", adapter.lower_to_rest()), daemon=True)
    thread.start()
    _move_under_way(rig.recorder, started)
    assert thread.is_alive(), "the Lower ended before the stop: the rig's target is too near the rest pose"
    stopped = _in_time(adapter.emergency_stop, LOWER_STOP_S, "emergency_stop during lower_to_rest")
    assert not isinstance(stopped, BaseException), f"emergency_stop() raised {stopped!r}"
    thread.join(LOWER_STOP_S)
    assert not thread.is_alive(), f"lower_to_rest() still runs {LOWER_STOP_S} s after the stop"
    assert out.get("result") is False, f"a stopped Lower returned {out.get('result')!r}"
    assert all(rig.motors_on()), f"a stop turned a motor off: {rig.motors_on()}"
    mark = rig.recorder.mark()
    adapter.disconnect()
    time.sleep(0.1)
    rig.recorder.assert_still_since(mark)


@_lowers
def test_a_stop_before_the_lower_moves_nothing(lower_bench: _Bench) -> None:
    """The park helper cannot close this gap itself: a Stop may land just as it calls lower_to_rest()."""
    rig, cls = lower_bench.rig, _class(lower_bench.rig.slug)
    adapter = _held_at_target(lower_bench)
    stopped = _in_time(adapter.emergency_stop, LOWER_STOP_S, "emergency_stop before lower_to_rest")
    assert not isinstance(stopped, BaseException), f"emergency_stop() raised {stopped!r}"
    mark = rig.recorder.mark()
    done = _in_time(adapter.lower_to_rest, cls.LOWER_MOST_S + 5.0, "lower_to_rest")
    assert done is False, f"a Lower after a stop returned {done!r}"
    rig.recorder.assert_still_since(mark)
    assert all(rig.motors_on()), f"a Lower after a stop turned a motor off: {rig.motors_on()}"
    words = getattr(adapter, "lower_words", None)
    assert isinstance(words, str) and words.strip(), f"a Lower after a stop gave no words: {words!r}"
    adapter.disconnect()
    rig.recorder.assert_still_since(mark)


@_lowers
def test_a_blocked_path_moves_nothing(lower_bench: _Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.hal import rest_path

    def blocked(*args: Any, **kwargs: Any) -> Any:
        raise rest_path.RestPathBlocked(rest_path.WORDS_SURFACE, "the conformance suite blocks every path")

    cls = _class(lower_bench.rig.slug)
    planner = rest_path.plan_rest_path
    modules = [sys.modules[c.__module__] for c in cls.__mro__ if c.__module__ in sys.modules]
    patched = 0
    for module in {*modules, rest_path}:
        if getattr(module, "plan_rest_path", None) is planner:
            monkeypatch.setattr(module, "plan_rest_path", blocked)
            patched += 1
    assert patched >= 2, f"{cls.__name__} does not plan its path with plan_rest_path"
    rig = lower_bench.rig
    adapter = _held_at_target(lower_bench)
    mark = rig.recorder.mark()
    done = _in_time(adapter.lower_to_rest, cls.LOWER_MOST_S + 5.0, "lower_to_rest")
    assert done is False, f"a blocked Lower said {done!r}"
    rig.recorder.assert_still_since(mark)
    assert all(rig.motors_on()), f"a blocked Lower turned a motor off: {rig.motors_on()}"
    words = getattr(adapter, "lower_words", None)
    assert isinstance(words, str) and words.strip(), f"a blocked Lower gave no words: {words!r}"


@_lowers
def test_lower_most_s_covers_the_slowest_lower_the_rig_plans(lower_bench: _Bench) -> None:
    """A fake that answers at once finishes in milliseconds, so the waits the moves asked for are what is checked."""
    rig, cls = lower_bench.rig, _class(lower_bench.rig.slug)
    most = cls.LOWER_MOST_S
    assert isinstance(most, (int, float)) and not isinstance(most, bool), f"LOWER_MOST_S is {most!r}"
    assert 1.0 <= most <= 300.0, f"LOWER_MOST_S {most} is outside the 1 to 300 s serve reads"
    start = rig.slowest_start if rig.slowest_start is not None else rig.target
    assert start is not None, f"{rig.slug}'s rig has no start to lower from"
    rig.hold_at(list(start))
    adapter = lower_bench.connected()
    planned_from = rig.planned_wait_s() if rig.planned_wait_s is not None else None
    started = time.monotonic()
    done = _in_time(adapter.lower_to_rest, most + 5.0, "lower_to_rest")
    took = time.monotonic() - started
    assert done is True, f"lower_to_rest() from {start} said {done!r} ({getattr(adapter, 'lower_words', None)!r})"
    if planned_from is not None:
        planned = rig.planned_wait_s() - planned_from
        assert planned > 0.0, f"{rig.slug}'s rig saw no planned wait in a Lower from {start}"
        assert planned <= most, f"LOWER_MOST_S {most} is below the {planned:.2f} s its moves planned from {start}"
    assert took <= most, f"the Lower took {took:.1f} s, past LOWER_MOST_S {most}"


def _lower_classes() -> list[tuple[str, type, Any]]:
    found = []
    for slug in SLUGS:
        try:
            found.append((slug, _class(slug), ROBOT_TYPES[slug]))
        except ImportError:
            continue
    rows = lower_toys.rows()
    found += [(slug, cls, rows[slug]) for slug, cls in lower_toys.CLASSES.items()]
    return found


def test_a_class_lower_is_its_rows_lower() -> None:
    for slug, cls, row in _lower_classes():
        lower = getattr(cls, "LOWER", None)
        if lower is None:
            continue
        assert lower in ("release", "hold"), f"{slug}: LOWER is {lower!r}"
        assert row.lower == lower, f"{slug}: the class says {lower!r}, its row {row.lower!r}"
        assert issubclass(cls, HoldsAtStop) and callable(getattr(cls, "lower_to_rest", None)), slug


def test_no_class_sets_both_lower_and_a_hold_that_needs_the_process() -> None:
    """Serve's lower of a process hold reads True as released: it must never reach a class whose Lower holds."""
    for slug, cls, _row in _lower_classes():
        if getattr(cls, "LOWER", None) is not None:
            assert getattr(cls, "HOLD_NEEDS_THE_PROCESS", False) is False, f"{slug} sets both"


@pytest.mark.parametrize("slug", sorted(slug for slug, row in ROBOT_TYPES.items()
                                        if row.stop_effect == "holds" and row.lower == "release"))
def test_a_release_row_that_takes_over_is_lowered_by_the_fold_path(slug: str) -> None:
    from monorobot.hal import park

    if slug in LOWERED_ONE_ARM_AT_A_TIME:
        pytest.skip("lowered by serve one arm at a time, each arm as hf_so101_follower")
    try:
        cls = _class(slug)
    except ImportError as error:
        pytest.skip(f"this Python can't import {slug}'s driver: {error}")
    if "connect_mode" not in inspect.signature(cls).parameters:
        # It takes nothing over at connect: its driver lowers it itself, and the park helper must take that path.
        assert park._adapter_class(slug) == (cls, True), f"{slug} takes no connect_mode: its own Lower lowers it"
        return
    assert park._adapter_class(slug) == (cls, False), f"{slug} takes connect_mode: the fold path lowers it"
    assert getattr(cls, "LOWER", None) is None, f"{slug} takes connect_mode and sets LOWER"


def test_the_lower_checks_refuse_a_toy_that_breaks_them(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tests.robots.lower_toys import RELEASE, ToyReleaseArm

    def no_stop(self: Any) -> None:
        self._bench.recorder.add("toy", "hold_here")

    def limp_stop(self: Any) -> None:
        with self._bench.lock:
            self._stopped = True
        self._bench.motors = [False] * len(self._bench.motors)

    for broken, message in ((no_stop, "returned True|still runs"), (limp_stop, "turned a motor off")):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ToyReleaseArm, "emergency_stop", broken)
            rig = lower_toys.RIGS[RELEASE](patch, tmp_path)
            bench = _Bench(rig)
            try:
                with pytest.raises(AssertionError, match=message):
                    test_a_stop_mid_lower_holds_with_every_motor_on(bench)
            finally:
                for adapter in bench.built:
                    adapter.disconnect()


def test_the_lower_checks_refuse_a_stop_that_does_not_latch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tests.robots.lower_toys import RELEASE, ToyReleaseArm

    lower = ToyReleaseArm.lower_to_rest

    def forgetful(self: Any) -> bool:
        self._stopped = False
        return lower(self)

    monkeypatch.setattr(ToyReleaseArm, "lower_to_rest", forgetful)
    bench = _Bench(lower_toys.RIGS[RELEASE](monkeypatch, tmp_path))
    try:
        with pytest.raises(AssertionError, match="a Lower after a stop returned True"):
            test_a_stop_before_the_lower_moves_nothing(bench)
    finally:
        for adapter in bench.built:
            adapter.disconnect()


def test_the_lower_checks_refuse_a_bound_below_the_planned_waits(monkeypatch: pytest.MonkeyPatch,
                                                                 tmp_path: Path) -> None:
    """The toy's slowest Lower plans about 1.2 s of waits: a bound of 1 s fails, though a Lower from the rig's
    target would end well inside it."""
    from tests.robots.lower_toys import RELEASE, ToyReleaseArm

    monkeypatch.setattr(ToyReleaseArm, "LOWER_MOST_S", 1.0)
    bench = _Bench(lower_toys.RIGS[RELEASE](monkeypatch, tmp_path))
    try:
        with pytest.raises(AssertionError, match="is below the"):
            test_lower_most_s_covers_the_slowest_lower_the_rig_plans(bench)
    finally:
        for adapter in bench.built:
            adapter.disconnect()
