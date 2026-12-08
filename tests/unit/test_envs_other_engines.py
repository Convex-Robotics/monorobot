"""Unit tests for ``envs.forget_other_engines``: the app and driver envs an older bundled engine built go, with uv's
cached copies of monorobot, once per engine id."""

from __future__ import annotations

import fcntl
import json
import os
import stat
from pathlib import Path

import pytest

from monorobot.packaging import envs
from monorobot.packaging.envs import (
    ACTIVE_FILE,
    ENGINE_MARK_FILE,
    ENV_SCHEMA,
    LOCK_FILE,
    STAMP_FILE,
    env_status,
    forget_other_engines,
    read_pointer,
)

pytestmark = pytest.mark.unit

NEW_ID = "0.2.0-d7a42c05d733"
OLD_ID = "0.2.0-fe643cc10774"
OLDER_ID = "0.2.0-34db01e7dc78"


@pytest.fixture
def bundled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    wheel = tmp_path / "engine" / NEW_ID / "wheels" / "monorobot-0.2.0-py3-none-any.whl"
    wheel.parent.mkdir(parents=True)
    wheel.write_bytes(b"the compiled engine")
    calls = tmp_path / "uv-calls.txt"
    uv = tmp_path / "uv"
    uv.write_text(f'#!/bin/sh\necho "$@" >> "{calls}"\nexit 0\n')
    uv.chmod(uv.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("MONOROBOT_ENGINE_ID", NEW_ID)
    monkeypatch.setenv("MONOROBOT_ENGINE_WHEEL", str(wheel))
    monkeypatch.setenv("MONOROBOT_UV", str(uv))
    envs.reset_marks()
    return {"root": tmp_path / "envs", "wheel": wheel, "uv": uv, "calls": calls}


def _sha(path: Path) -> str:
    return envs._file_sha256(path)


def _env(folder: Path, key: str, *, source: str = "wheel", engine: str | None = OLD_ID,
         sha256: str | None = "0" * 64, monorobot_source: bool = True) -> Path:
    env = folder / key
    (env / "bin").mkdir(parents=True)
    (env / "bin" / "python").write_text("")
    if monorobot_source:
        package = env / "lib" / "python3.12" / "site-packages" / "monorobot"
        package.mkdir(parents=True)
        (package / "serve.py").write_text("SECRET = 'source'\n")
    stamp = {"schema": ENV_SCHEMA, "app": folder.name, "engine_source": source, "engine_id": engine,
             "engine_sha256": sha256, "built_at": 1}
    (env / STAMP_FILE).write_text(json.dumps(stamp))
    return env


def _pointer(folder: Path, active: str | None, previous: str | None) -> None:
    (folder / ACTIVE_FILE).write_text(json.dumps({"active": active, "previous": previous}))


def _keys(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.is_dir())


def test_envs_older_engines_built_go_with_the_cache_copies_once(bundled: dict[str, Path]) -> None:
    root, now = bundled["root"], _sha(bundled["wheel"])
    teleop = root / "teleop"
    _env(teleop, "aaaaaaaaaaaa")
    _env(teleop, "bbbbbbbbbbbb", engine=OLDER_ID)
    _pointer(teleop, "aaaaaaaaaaaa", "bbbbbbbbbbbb")
    wave = root / "wave-hello"
    _env(wave, "cccccccccccc", engine=NEW_ID, sha256=now)
    _env(wave, "dddddddddddd")
    _pointer(wave, "cccccccccccc", "dddddddddddd")
    driver = root / ".drivers" / "hf_so101"
    _env(driver, "eeeeeeeeeeee", engine=NEW_ID, sha256=now)
    _env(driver, "ffffffffffff", engine=OLDER_ID)
    _pointer(driver, "eeeeeeeeeeee", "ffffffffffff")
    dev = root / "dev-app"
    _env(dev, "111111111111", source="checkout", engine=None, sha256=None, monorobot_source=False)
    _env(dev, "222222222222", source="index", engine=None, sha256=None)
    _pointer(dev, "111111111111", "222222222222")
    same_wheel = root / "pick"
    _env(same_wheel, "333333333333", engine=OLD_ID, sha256=now)

    removed = forget_other_engines(envs_root=root)
    assert sorted(removed) == [".drivers/hf_so101/ffffffffffff", "pick/333333333333", "teleop/aaaaaaaaaaaa",
                               "teleop/bbbbbbbbbbbb", "wave-hello/dddddddddddd"]
    assert _keys(teleop) == [] and _keys(wave) == ["cccccccccccc"] and _keys(driver) == ["eeeeeeeeeeee"]
    assert _keys(dev) == ["111111111111", "222222222222"]
    assert [p for p in root.rglob("serve.py") if "cccccccccccc" not in str(p) and "eeeeeeeeeeee" not in str(p)
            and "222222222222" not in str(p)] == []
    assert read_pointer("teleop", envs_root=root) == envs.Pointer(None, None)
    assert read_pointer("wave-hello", envs_root=root) == envs.Pointer("cccccccccccc", None)
    assert env_status("teleop", envs_root=root).state == "missing"
    assert bundled["calls"].read_text().split("\n")[:-1] == ["cache clean monorobot"]
    assert (root / ENGINE_MARK_FILE).read_text().strip() == NEW_ID
    _env(teleop, "444444444444")
    assert forget_other_engines(envs_root=root) == []
    assert bundled["calls"].read_text().count("cache clean") == 1


def test_a_failed_cache_clean_or_a_busy_folder_is_tried_again_at_the_next_start(bundled: dict[str, Path]) -> None:
    root = bundled["root"]
    teleop = root / "teleop"
    _env(teleop, "aaaaaaaaaaaa")
    _env(root / "pick", "bbbbbbbbbbbb")
    bundled["uv"].write_text(f'#!/bin/sh\necho "$@" >> "{bundled["calls"]}"\necho "cache in use" >&2\nexit 2\n')
    fd = os.open(root / "pick" / LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        assert forget_other_engines(envs_root=root) == ["teleop/aaaaaaaaaaaa"]
    finally:
        os.close(fd)
    assert _keys(root / "pick") == ["bbbbbbbbbbbb"]
    assert not (root / ENGINE_MARK_FILE).exists()
    bundled["uv"].write_text(f'#!/bin/sh\necho "$@" >> "{bundled["calls"]}"\nexit 0\n')
    assert forget_other_engines(envs_root=root) == ["pick/bbbbbbbbbbbb"]
    assert (root / ENGINE_MARK_FILE).read_text().strip() == NEW_ID
    assert bundled["calls"].read_text().count("cache clean monorobot") == 2


def test_an_env_being_built_in_this_process_is_left_alone(bundled: dict[str, Path]) -> None:
    root = bundled["root"]
    _env(root / "teleop", "aaaaaaaaaaaa")
    envs._set_mark("teleop", envs._Mark("building", "aaaaaaaaaaaa"))
    try:
        assert forget_other_engines(envs_root=root) == []
    finally:
        envs.reset_marks()
    assert _keys(root / "teleop") == ["aaaaaaaaaaaa"]
    assert not (root / ENGINE_MARK_FILE).exists()


def test_without_a_bundled_engine_nothing_happens(bundled: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    root = bundled["root"]
    _env(root / "teleop", "aaaaaaaaaaaa")
    monkeypatch.delenv("MONOROBOT_ENGINE_WHEEL")
    assert forget_other_engines(envs_root=root) == []
    monkeypatch.setenv("MONOROBOT_ENGINE_WHEEL", str(bundled["wheel"]))
    monkeypatch.delenv("MONOROBOT_ENGINE_ID")
    assert forget_other_engines(envs_root=root) == []
    assert _keys(root / "teleop") == ["aaaaaaaaaaaa"]
    assert not bundled["calls"].exists()
