"""Which Python drives a real arm's calibrate and park helpers (``serve/driver_python.py``)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from monorobot.packaging import envs as envs_module
from monorobot.packaging import install as install_module
from monorobot.packaging.envs import ENV_SCHEMA, STAMP_FILE, AppEnv, driver_stamp, env_key, env_python
from monorobot.serve.driver_python import DriverMissing, driver_python, drivers_dir, family_extra, ready_env
from monorobot.serve.errors import api_error_for

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _engine_env(monkeypatch: pytest.MonkeyPatch):
    for var in (envs_module.ENGINE_WHEEL_ENV, envs_module.ENGINE_SOURCE_ENV, envs_module.ENGINE_ID_ENV,
                envs_module.PYTHON_ENV):
        monkeypatch.delenv(var, raising=False)
    envs_module.reset_marks()
    yield
    envs_module.reset_marks()


def _env(folder: Path, *, extras: list[str], python: bool = True) -> Path:
    (folder / "bin").mkdir(parents=True)
    (folder / STAMP_FILE).write_text(json.dumps({"schema": ENV_SCHEMA, "extras": extras}))
    if python:
        (folder / "bin" / "python").write_text("#!/bin/sh\n")
    return folder


def _driver_env(envs_root: Path, family: str, *, python: bool = True, **changes: object) -> Path:
    stamp = {**driver_stamp(family, env_python()), **changes}
    key = env_key(stamp)
    folder = drivers_dir(family, envs_root=envs_root)
    (folder / key / "bin").mkdir(parents=True)
    (folder / key / STAMP_FILE).write_text(json.dumps({**stamp, "built_at": 1791800000000}))
    if python:
        (folder / key / "bin" / "python").write_text("#!/bin/sh\n")
    (folder / "active.json").write_text(json.dumps({"active": key, "previous": None}))
    return folder / key / "bin" / "python"


class Apps:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
        self.root = root
        self.envs: dict[str, AppEnv] = {}
        monkeypatch.setattr(install_module, "installed_apps",
                            lambda apps_root=None: [types.SimpleNamespace(name=n) for n in self.envs])
        monkeypatch.setattr(envs_module, "env_status", lambda name, **kwargs: self.envs[name])

    def add(self, name: str, state: str, *, extras: list[str], built_at: int) -> Path:
        path = _env(self.root / name / "abcdef012345", extras=extras)
        self.envs[name] = AppEnv(state, key="abcdef012345", built_at=built_at, path=path)
        return path / "bin" / "python"


def _nothing(name: str) -> None:
    return None


def test_no_python_can_drive_it(tmp_path: Path) -> None:
    assert driver_python("hf_so101", envs_root=tmp_path / "envs", find_spec=_nothing) is None


def test_serves_own_python_when_it_can_import_lerobot(tmp_path: Path) -> None:
    asked: list[str] = []

    def find_spec(name: str) -> object:
        asked.append(name)
        return object()
    assert driver_python("hf_so101", envs_root=tmp_path / "envs", find_spec=find_spec) == Path(sys.executable)
    assert asked == ["lerobot"]


def test_the_driver_environment_comes_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    envs_root = tmp_path / "envs"
    apps = Apps(monkeypatch, tmp_path / "apps-envs")
    apps.add("teleop", "ready", extras=["hf_so101"], built_at=5)
    python = _driver_env(envs_root, "hf_so101")
    assert driver_python("hf_so101", envs_root=envs_root, find_spec=lambda name: object()) == python
    env = ready_env("hf_so101", envs_root=envs_root)
    assert env is not None and (env.state, env.python, env.built_at) == ("ready", python, 1791800000000)


def test_a_driver_environment_built_for_another_engine_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    envs_root = tmp_path / "envs"
    _driver_env(envs_root, "hf_so101", engine_version="0.1.0")
    assert envs_module.driver_status("hf_so101", envs_root=envs_root).state == "stale"
    apps = Apps(monkeypatch, tmp_path / "apps-envs")
    teleop = apps.add("teleop", "ready", extras=["hf_so101"], built_at=5)
    assert driver_python("hf_so101", envs_root=envs_root, find_spec=_nothing) == teleop
    env = ready_env("hf_so101", envs_root=envs_root)
    assert env is not None and env.python == teleop


def test_ready_env_is_none_without_a_driver_or_an_app_built_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    Apps(monkeypatch, tmp_path / "apps-envs").add("wave", "ready", extras=["camera"], built_at=30)
    assert ready_env("hf_so101", envs_root=tmp_path / "envs") is None
    assert ready_env("lynxmotion_al5d", envs_root=tmp_path / "envs") is None
    assert ready_env("no_such_family", envs_root=tmp_path / "envs") is None


def test_the_newest_ready_app_environment_with_the_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    envs_root = tmp_path / "envs"
    _driver_env(envs_root, "hf_so101", python=False)
    apps = Apps(monkeypatch, tmp_path / "apps-envs")
    apps.add("replay", "ready", extras=["hf_so101"], built_at=10)
    newest = apps.add("teleop", "ready", extras=["hf_so101", "camera"], built_at=20)
    apps.add("wave", "ready", extras=["camera"], built_at=30)
    apps.add("pick", "stale", extras=["hf_so101"], built_at=40)
    assert driver_python("hf_so101", envs_root=envs_root, find_spec=_nothing) == newest


def test_an_app_environment_without_the_driver_is_not_enough(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    apps = Apps(monkeypatch, tmp_path / "apps-envs")
    apps.add("wave", "ready", extras=["camera"], built_at=30)
    assert driver_python("hf_so101", envs_root=tmp_path / "envs", find_spec=_nothing) is None


def test_a_family_with_no_driver_module_has_none(tmp_path: Path) -> None:
    assert family_extra("lynxmotion_al5d") == ""
    assert family_extra("hf_so101") == "hf_so101"
    assert driver_python("lynxmotion_al5d", envs_root=tmp_path / "envs", find_spec=lambda name: object()) is None


def test_driver_missing_is_a_409_naming_the_family() -> None:
    error = api_error_for(DriverMissing("hf_so101"))
    assert (error.status, error.code, error.info) == (409, "driver_missing", {"family": "hf_so101"})
    assert "hf_so101" in error.detail


def test_the_driver_package_of_each_family_comes_from_its_declaration() -> None:
    from monorobot.serve import driver_python as module

    assert module.DRIVER_MODULES["hf_so101"] == "lerobot"
    assert module.DRIVER_MODULES == {
        "hf_so101": "lerobot", "i2rt_yam_pro": "i2rt", "unitree_go2": "cyclonedds", "softbank_pepper": "qi",
        "agilex_piper": "can",
        "ufactory_xarm": "xarm",
        "franka": "franky",
        "unitree_humanoid": "cyclonedds",
        "enactic_openarm": "can",
        "interbotix_xsarm": "dynamixel_sdk",
        "robotis_omx": "dynamixel_sdk",
        "trossen_arm": "trossen_arm",
        "aldebaran_nao": "qi",
        "kinova_gen3": "google",
        "rainbow_rby1": "rby1_sdk",
    }
    for family, package in module.DRIVER_MODULES.items():
        assert envs_module.DRIVER_MODULES[family_extra(family)][0].split(".")[0] == package


def test_a_family_without_a_driver_package_has_no_entry() -> None:
    from monorobot.serve import driver_python as module

    for family in ("sim_so101", "lynxmotion_al5d", "irobot_create2"):
        assert family not in module.DRIVER_MODULES


def test_the_new_driver_packages_reach_no_helper_today() -> None:
    # Only calibrate (SO-101 types) and park (types that hold after a Stop) ask for a driver's Python.
    from monorobot.detect.types import ROBOT_TYPES
    from monorobot.serve.robots import _SO101_CALIBRATION

    assert {ROBOT_TYPES[slug].family for slug in _SO101_CALIBRATION} == {"hf_so101"}
    for rt in ROBOT_TYPES.values():
        if rt.family == "i2rt_yam_pro":
            assert not rt.works_on("Darwin") and not rt.works_on("Linux")
        if rt.family in ("softbank_pepper", "ufactory_xarm", "franka", "unitree_go2"):
            assert rt.stop_effect != "holds"
