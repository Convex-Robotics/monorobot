"""Which rows have a Lower from the window, and how their drivers say so.

A driver that takes ``connect_mode`` (the SO-101 family) folds inside ``disconnect()``, so its row says
``lower = "release"``. Every other row with ``lower`` has a class whose ``LOWER`` says the same.
"""

from __future__ import annotations

import inspect

import pytest

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.hold import HoldsAtStop
from monorobot.hal.registry import get_adapter_class

pytestmark = pytest.mark.unit

# Its arms are single SO-101 followers, each lowered by serve with its own fold; its class has no Lower of its own.
LOWERED_ONE_ARM_AT_A_TIME = frozenset({"hf_so101_bimanual"})


def _class(slug: str) -> type:
    try:
        return get_adapter_class(slug)
    except ImportError as error:
        pytest.skip(f"{slug}: this Python can't import its driver: {error}")


def _takes_connect_mode(cls: type) -> bool:
    return "connect_mode" in inspect.signature(cls.__init__).parameters


def _holding() -> list[str]:
    return [slug for slug, rt in ROBOT_TYPES.items() if rt.stop_effect == "holds"]


def _lowered() -> list[str]:
    return [slug for slug, rt in ROBOT_TYPES.items() if rt.lower is not None]


def test_only_a_row_that_holds_has_a_lower() -> None:
    assert _lowered(), "no row has a Lower"
    for slug in _lowered():
        assert ROBOT_TYPES[slug].stop_effect == "holds", slug
        assert ROBOT_TYPES[slug].lower in ("release", "hold"), slug


@pytest.mark.parametrize("slug", _holding())
def test_a_holding_row_whose_driver_takes_connect_mode_lowers_and_releases(slug: str) -> None:
    if not _takes_connect_mode(_class(slug)):
        return
    assert ROBOT_TYPES[slug].lower == "release", f"{slug}: its driver folds at disconnect, so its row says release"


@pytest.mark.parametrize("slug", _lowered())
def test_a_lowered_row_whose_driver_takes_no_connect_mode_has_the_class_hook(slug: str) -> None:
    cls = _class(slug)
    if _takes_connect_mode(cls):
        return
    row = ROBOT_TYPES[slug]
    if slug in LOWERED_ONE_ARM_AT_A_TIME:
        assert row.lower == "release", slug
        return
    assert issubclass(cls, HoldsAtStop), slug
    assert cls.LOWER == row.lower, f"{slug}: the row says {row.lower!r}, its class {cls.LOWER!r}"
    assert cls.HOLD_NEEDS_THE_PROCESS is False, slug
    assert callable(getattr(cls, "lower_to_rest", None)), slug


def _with_a_lower_of_their_own() -> list[str]:
    found = []
    for slug, row in ROBOT_TYPES.items():
        try:
            own = getattr(get_adapter_class(slug), "LOWER", None) is not None
        except ImportError:
            own = row.lower is not None
        if own:
            found.append(slug)
    return found


@pytest.mark.parametrize("slug", _with_a_lower_of_their_own())
def test_a_class_s_lower_bound_is_one_serve_waits_for(slug: str) -> None:
    """Serve ignores a ``most_s`` outside its range and would cut a longer Lower off at the standard fold time."""
    from monorobot.serve.park import MOST_S_MARGIN_S, MOST_S_RANGE, most_s_wait

    most = _class(slug).LOWER_MOST_S
    assert isinstance(most, (int, float)) and not isinstance(most, bool), f"{slug}: LOWER_MOST_S is {most!r}"
    assert MOST_S_RANGE[0] <= most <= MOST_S_RANGE[1], f"{slug}: LOWER_MOST_S {most} is outside serve's {MOST_S_RANGE}"
    wait = most_s_wait({"event": "lowering", "most_s": float(most)})
    assert wait >= most + MOST_S_MARGIN_S, f"{slug}: serve would wait {wait} s for a Lower of up to {most} s"


def test_the_bound_check_runs_on_every_class_with_a_lower_and_the_reactorx_200_s_is_110_s() -> None:
    from monorobot.serve.park import most_s_wait

    checked = set(_with_a_lower_of_their_own())
    assert checked == {slug for slug in _lowered() if not _takes_connect_mode(_class(slug))} \
        - LOWERED_ONE_ARM_AT_A_TIME
    # The longest of the Dynamixel arms: its shoulder is the slowest joint of them all.
    assert "interbotix_rx200" in checked and _class("interbotix_rx200").LOWER_MOST_S == 110.0
    assert most_s_wait({"event": "lowering", "most_s": 110.0}) == 120.0


def test_todays_arms_keep_the_fold_path() -> None:
    for slug in ("hf_so101_follower", "hf_so100_follower", "sim_so101_follower"):
        cls = _class(slug)
        assert ROBOT_TYPES[slug].lower == "release" and _takes_connect_mode(cls), slug
        assert cls.LOWER is None, slug


def test_the_hold_class_has_no_lower_by_default() -> None:
    assert HoldsAtStop.LOWER is None and HoldsAtStop.HOLD_NEEDS_THE_PROCESS is False
    assert HoldsAtStop.LOWER_MOST_S == 30.0
    assert HoldsAtStop.LOWER_CLEARANCE_M == 0.01
    assert not hasattr(HoldsAtStop, "lower_to_rest")


def test_no_app_can_call_lower_to_rest() -> None:
    from monorobot.hal.subprocess_entry import _FORBIDDEN_METHODS

    assert "lower_to_rest" in _FORBIDDEN_METHODS and "release" in _FORBIDDEN_METHODS
