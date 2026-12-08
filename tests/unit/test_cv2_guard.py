"""The suite's cv2 guard (``tests/cv2_guard.py``, run by ``tests/conftest.py`` after each test)."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest

from tests.cv2_guard import ABSENT, Guard, is_real

REAL = ModuleType("cv2")
REAL.__file__ = "/site-packages/cv2/__init__.py"
REAL.__spec__ = type("Spec", (), {"origin": REAL.__file__})()   # type: ignore[assignment]
FAKE = ModuleType("cv2")
OTHER = ModuleType("cv2")


def test_what_counts_as_the_real_opencv() -> None:
    assert is_real(REAL)
    assert not is_real(FAKE) and not is_real(None) and not is_real(ABSENT) and not is_real(object())
    cv2 = pytest.importorskip("cv2")
    assert is_real(cv2)


def test_a_fake_left_where_the_test_found_no_cv2_is_caught() -> None:
    assert Guard().verdict(found=ABSENT, left=FAKE) is not None
    assert Guard().verdict(found=ABSENT, left=None) is not None
    assert Guard().verdict(found=ABSENT, left=REAL) is None


def test_a_fake_left_or_the_real_one_taken_out_is_caught() -> None:
    assert Guard().verdict(found=REAL, left=FAKE) is not None
    assert "took cv2 out" in (Guard().verdict(found=REAL, left=ABSENT) or "")
    assert Guard().verdict(found=REAL, left=REAL) is None and Guard().verdict(found=FAKE, left=FAKE) is None


def test_a_module_fixture_that_swaps_cv2_is_fine_from_its_first_test_to_its_last() -> None:
    guard = Guard()
    entry = guard.fixture_set(before=REAL, after=FAKE, scope="module")
    assert entry is not None
    assert guard.verdict(found=REAL, left=FAKE) is None
    assert guard.verdict(found=FAKE, left=FAKE) is None
    guard.release(entry)
    assert guard.verdict(found=FAKE, left=REAL) is None
    assert guard.verdict(found=FAKE, left=ABSENT) is not None


def test_an_empty_slot_is_fine_while_no_real_opencv_was_ever_loaded() -> None:
    guard = Guard()
    guard.fixture_set(before=ABSENT, after=FAKE, scope="session")
    assert guard.verdict(found=FAKE, left=ABSENT) is None
    guard.see(REAL)
    assert guard.verdict(found=FAKE, left=ABSENT) is not None


def test_a_wider_fixture_that_imports_the_real_cv2_does_not_blind_the_guard() -> None:
    guard = Guard()
    assert guard.fixture_set(before=ABSENT, after=REAL, scope="module") is None
    assert "took cv2 out" in (guard.verdict(found=REAL, left=ABSENT) or "")


def test_a_finalized_fixture_leaves_no_exception_behind() -> None:
    guard = Guard()
    entry = guard.fixture_set(before=REAL, after=None, scope="module")
    assert entry is not None and guard.verdict(found=REAL, left=None) is None
    guard.release(entry)
    assert guard.verdict(found=REAL, left=None) is not None


def test_the_suite_knows_the_real_opencv_from_its_start() -> None:
    cv2 = pytest.importorskip("cv2")
    root = sys.modules["tests.conftest"]
    assert root._CV2_GUARD.real is cv2


def test_a_function_fixture_that_leaves_a_fake_is_caught() -> None:
    guard = Guard()
    guard.fixture_set(before=REAL, after=FAKE, scope="function")
    assert guard.verdict(found=REAL, left=FAKE) is not None


def test_restore_only_goes_toward_the_real_module(monkeypatch: pytest.MonkeyPatch) -> None:
    guard = Guard()
    monkeypatch.setitem(sys.modules, "cv2", FAKE)
    guard.restore()
    assert "cv2" not in sys.modules
    monkeypatch.setitem(sys.modules, "cv2", OTHER)
    guard.see(REAL)
    guard.restore()
    assert sys.modules["cv2"] is REAL
