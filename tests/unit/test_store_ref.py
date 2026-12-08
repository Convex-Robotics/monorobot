"""Unit tests for ``monorobot.store.ref.AppRef``."""

from __future__ import annotations

import pytest

from monorobot.store.errors import StoreError
from monorobot.store.ref import AppRef


@pytest.mark.parametrize(
    ("text", "handle", "app", "version"),
    [
        ("acme/pick-and-place", "acme", "pick-and-place", None),
        ("acme/pick-and-place@0.3.1", "acme", "pick-and-place", "0.3.1"),
        ("acme/pick-and-place@v0.3.1", "acme", "pick-and-place", "0.3.1"),
        ("acme/pick-and-place@latest", "acme", "pick-and-place", None),
        ("Acme-Co/robo_app@1.0.0rc1", "Acme-Co", "robo_app", "1.0.0rc1"),
        ("https://github.com/acme/pick-and-place", "acme", "pick-and-place", None),
        ("https://github.com/acme/pick-and-place.git", "acme", "pick-and-place", None),
        ("github.com/acme/pick-and-place/", "acme", "pick-and-place", None),
        ("  acme/pick-and-place@2.0  ", "acme", "pick-and-place", "2.0"),
    ],
)
def test_parse_accepts_valid_forms(text: str, handle: str, app: str, version: str | None) -> None:
    ref = AppRef.parse(text)
    assert (ref.handle, ref.app, ref.version) == (handle, app, version)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "noslash",
        "acme/",
        "/pick",
        "acme/Pick",              # app names are lowercase
        "acme/pick/extra",
        "-acme/pick",             # handle can't start with a hyphen
        "acme-/pick",             # ...or end with one
        "ac--me/pick",            # ...or contain a double hyphen
        "a" * 40 + "/pick",       # handle too long
        "acme/../pick",
        "acme/pick@",
        "acme/pick@1.0 beta",
        "acme/pick@.1",
    ],
)
def test_parse_rejects_invalid_forms(text: str) -> None:
    with pytest.raises(StoreError, match="invalid app reference"):
        AppRef.parse(text)


def test_key_tag_and_str() -> None:
    ref = AppRef.parse("acme/pick@0.3.1")
    assert ref.key == "acme/pick"
    assert ref.tag == "v0.3.1"
    assert str(ref) == "acme/pick@0.3.1"

    latest = AppRef.parse("acme/pick")
    assert latest.tag is None
    assert str(latest) == "acme/pick"


def test_refs_are_hashable_and_comparable() -> None:
    assert AppRef.parse("a/b@1") == AppRef("a", "b", "1")
    assert len({AppRef.parse("a/b"), AppRef.parse("a/b"), AppRef.parse("a/b@1")}) == 2
