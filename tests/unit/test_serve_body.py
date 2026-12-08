from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from monorobot.fileio import write_private_atomic
from monorobot.paths import is_within
from monorobot.serve.api import ApiError
from monorobot.serve.body import (
    body_bool,
    body_dict,
    body_enum,
    body_id,
    body_int,
    body_list,
    body_path,
    body_str,
    query_flag,
    query_text,
)
from monorobot.serve.request import Route, methods_of


def _refused(fn, *args, **kwargs) -> ApiError:
    with pytest.raises(ApiError) as caught:
        fn(*args, **kwargs)
    assert caught.value.status == 400
    return caught.value


def test_body_str_accepts_a_string_and_names_the_field_when_it_refuses() -> None:
    assert body_str({"ref": "acme/pick"}, "ref") == "acme/pick"
    assert body_str({"ref": ""}, "ref") == ""
    for body in ({}, {"ref": None}, {"ref": 3}, {"ref": ["a"]}):
        err = _refused(body_str, body, "ref")
        assert err.code == "bad_request"
        assert err.detail == "$.ref: expected a string"
    err = _refused(body_str, {"ref": "x" * 201}, "ref")
    assert err.detail == "$.ref: at most 200 characters"
    assert body_str({"ref": "x" * 300}, "ref", max_len=300) == "x" * 300


def test_optional_fields_read_null_as_absent() -> None:
    assert body_str({}, "note", required=False) is None
    assert body_str({"note": None}, "note", required=False, default="") == ""
    assert body_bool({"accept": None}, "accept", required=False, default=True) is True
    assert body_int({}, "n", required=False, default=5) == 5
    assert body_enum({"v": None}, "v", ("a", "b"), required=False) is None
    assert body_dict({}, "kw", required=False, default={}) == {}
    assert body_list({}, "ids", required=False) is None
    assert body_id({"robot_id": None}, "robot_id", required=False) is None
    assert body_path({}, "folder", required=False) is None


def test_body_bool_takes_only_true_or_false() -> None:
    assert body_bool({"a": True}, "a") is True
    assert body_bool({"a": False}, "a") is False
    for value in (1, 0, "true", "", [], None):
        assert _refused(body_bool, {"a": value}, "a").detail == "$.a: expected true or false"


def test_body_int_checks_type_and_range() -> None:
    assert body_int({"n": 3}, "n", min=1, max=5) == 3
    assert body_int({"n": -7}, "n") == -7
    for value in (True, 1.5, "3", None):
        assert _refused(body_int, {"n": value}, "n").detail == "$.n: expected an integer"
    assert _refused(body_int, {"n": 0}, "n", min=1, max=5).detail == "$.n: expected an integer from 1 to 5"
    assert _refused(body_int, {"n": 6}, "n", max=5).detail == "$.n: expected an integer to 5"


def test_body_enum_lists_the_choices() -> None:
    assert body_enum({"visibility": "private"}, "visibility", ("public", "private")) == "private"
    for value in ("Private", "", 1):
        err = _refused(body_enum, {"visibility": value}, "visibility", ("public", "private"))
        assert err.detail == "$.visibility: expected one of public, private"


def test_body_dict_and_body_list() -> None:
    assert body_dict({"kw": {"a": 1}}, "kw") == {"a": 1}
    assert _refused(body_dict, {"kw": [1]}, "kw").detail == "$.kw: expected an object"
    assert body_list({"ids": [1, 2]}, "ids") == [1, 2]
    assert _refused(body_list, {"ids": {"a": 1}}, "ids").detail == "$.ids: expected a list"
    assert _refused(body_list, {"ids": [1, 2, 3]}, "ids", max_items=2).detail == "$.ids: at most 2 items"


@pytest.mark.parametrize("value", ["usb-5A7C1234", "sim-follower-1", "j_Ab3dEf9hJk2L", "r_" + "a" * 62])
def test_body_id_accepts_engine_ids(value: str) -> None:
    assert body_id({"id": value}, "id") == value


@pytest.mark.parametrize("value", ["", "a b", "../x", "a/b", "a" * 65, "café", 7])
def test_body_id_refuses_anything_else(value) -> None:
    assert _refused(body_id, {"id": value}, "id").detail.startswith("$.id: expected an id")


@pytest.fixture
def home(tmp_path: Path, monkeypatch) -> Path:
    home = (tmp_path / "home").resolve()
    (home / "projects").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MONOROBOT_HOME", str(home / ".monorobot"))
    return home


def test_body_path_takes_an_absolute_path_in_the_home_and_resolves_it(home: Path) -> None:
    assert body_path({"folder": str(home / "projects")}, "folder") == home / "projects"
    assert body_path({"folder": str(home / "projects" / ".." / "new")}, "folder") == home / "new"
    # It need not exist yet (a remix writes a new folder).
    assert body_path({"folder": str(home / "not" / "yet")}, "folder") == home / "not" / "yet"


def test_body_path_refuses_the_engine_folder(home: Path) -> None:
    (home / ".monorobot" / "apps").mkdir(parents=True)
    for target in (home / ".monorobot", home / ".monorobot" / "x", home / ".monorobot" / "apps" / "pick"):
        err = _refused(body_path, {"folder": str(target)}, "folder")
        assert err.detail == "$.folder: must not be inside the engine's own folder"


def test_body_path_refuses_the_engine_folder_spelled_in_another_case(home: Path) -> None:
    (home / ".monorobot" / "apps" / "pick").mkdir(parents=True)
    if not (home / ".MONOROBOT").exists():
        pytest.skip("this disk is case-sensitive: another spelling is another folder")
    # A Mac's disk is not case-sensitive: each of these names the engine's own folder.
    for value in ("~/.MONOROBOT", "~/.MONOROBOT/apps", "~/.Monorobot/apps/pick", "~/.MONOROBOT/apps/new/folder",
                  str(home / ".MONOROBOT" / "APPS")):
        err = _refused(body_path, {"folder": value}, "folder", code="bad_folder")
        assert (err.code, err.detail) == ("bad_folder", "$.folder: must not be inside the engine's own folder"), value
    assert not (home / ".monorobot" / "apps" / "new").exists()


def test_is_within_judges_by_name_when_the_folder_does_not_exist(tmp_path: Path) -> None:
    gone = tmp_path / "gone"
    assert is_within(gone / "x", gone) and is_within(gone, gone)
    assert not is_within(tmp_path / "other", gone) and not is_within(tmp_path, gone)


def test_body_path_refuses_places_outside_the_home(home: Path) -> None:
    for value in ("/etc", "/", "/tmp/x", str(home)):
        assert _refused(body_path, {"folder": value}, "folder").detail == "$.folder: must be inside your home folder"


def test_body_path_refuses_a_relative_path(home: Path) -> None:
    for value in ("projects", "./projects", "~", "~other/x", "~projects", "$HOME/projects"):
        assert _refused(body_path, {"folder": value}, "folder").detail == "$.folder: expected an absolute path"


def test_body_path_reads_a_tilde_slash_against_the_home(home: Path) -> None:
    assert body_path({"folder": "~/robots/x"}, "folder") == home / "robots" / "x"
    assert body_path({"folder": "~/projects"}, "folder") == home / "projects"
    assert body_path({"folder": "~/projects/../new"}, "folder") == home / "new"


def test_body_path_judges_a_tilde_path_like_any_other(home: Path) -> None:
    (home / ".monorobot" / "apps").mkdir(parents=True)
    for value in ("~/.monorobot", "~/.monorobot/apps"):
        err = _refused(body_path, {"folder": value}, "folder", code="bad_folder")
        assert (err.code, err.detail) == ("bad_folder", "$.folder: must not be inside the engine's own folder")
    for value in ("~/../etc", "~/", "~//etc", "~/.."):
        err = _refused(body_path, {"folder": value}, "folder", code="bad_folder")
        assert (err.code, err.detail) == ("bad_folder", "$.folder: must be inside your home folder")


def test_body_path_follows_symlinks_before_judging(home: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (home / "escape").symlink_to(outside)
    (home / "engine").symlink_to(home / ".monorobot")
    assert _refused(body_path, {"folder": str(home / "escape" / "x")}, "folder").detail.endswith("home folder")
    assert _refused(body_path, {"folder": str(home / "engine")}, "folder").detail.endswith("own folder")
    (home / "inside").symlink_to(home / "projects")
    assert body_path({"folder": str(home / "inside")}, "folder") == home / "projects"


def test_body_path_refuses_what_is_not_a_path(home: Path) -> None:
    for value in (3, "", "a\x00b", "/" + "a" * 1100, None):
        assert _refused(body_path, {"folder": value}, "folder").detail == "$.folder: expected a path"


def test_body_path_can_answer_with_its_own_code(home: Path) -> None:
    assert _refused(body_path, {"folder": "/etc"}, "folder", code="bad_folder").code == "bad_folder"
    assert _refused(body_path, {"folder": "rel"}, "folder", code="bad_folder").code == "bad_folder"
    assert _refused(body_path, {"folder": 3}, "folder", code="bad_folder").code == "bad_request"


def test_query_flag_and_text() -> None:
    assert query_flag({"active": "1"}, "active") is True
    assert query_flag({"active": "TRUE"}, "active") is True
    assert query_flag({}, "active") is False
    assert query_flag({"active": "0"}, "active") is False
    assert _refused(query_flag, {"active": "maybe"}, "active").code == "bad_request"
    assert query_text({"q": "pick"}, "q") == "pick"
    assert _refused(query_text, {"q": "x" * 201}, "q").code == "bad_request"


def test_routes_match_whole_paths_and_list_methods_in_a_fixed_order() -> None:
    route = Route("GET", r"/v0/jobs/(?P<id>[A-Za-z0-9_-]{1,64})", None)
    assert route.match("/v0/jobs/j_1") == {"id": "j_1"}
    assert route.match("/v0/jobs/j_1/x") is None
    assert route.match("/x/v0/jobs/j_1") is None
    routes = [Route(m, "/v0/x", None) for m in ("DELETE", "GET", "PATCH", "POST", "GET")]
    assert methods_of(routes) == ["GET", "POST", "PATCH", "DELETE"]


def test_write_private_atomic_writes_a_private_file_and_leaves_no_temp(tmp_path: Path) -> None:
    target = tmp_path / "robots.json"
    old_umask = os.umask(0)
    try:
        write_private_atomic(target, '{"name": "café"}')
    finally:
        os.umask(old_umask)
    assert target.read_bytes() == '{"name": "café"}'.encode()
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    write_private_atomic(target, b"second")
    assert target.read_bytes() == b"second"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["robots.json"]


def test_write_private_atomic_replaces_a_symlink_without_writing_through_it(tmp_path: Path) -> None:
    victim = tmp_path / "victim"
    victim.write_text("keep me")
    target = tmp_path / "state.json"
    target.symlink_to(victim)
    write_private_atomic(target, "new")
    assert victim.read_text() == "keep me"
    assert not target.is_symlink()
    assert target.read_text() == "new"


def test_write_private_atomic_takes_another_mode_and_cleans_up_on_failure(tmp_path: Path) -> None:
    shared = write_private_atomic(tmp_path / "shared.txt", "x", mode=0o644)
    assert stat.S_IMODE(shared.stat().st_mode) == 0o644
    with pytest.raises(FileNotFoundError):
        write_private_atomic(tmp_path / "missing" / "file", "x")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["shared.txt"]
