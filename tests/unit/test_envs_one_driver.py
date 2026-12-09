"""An app whose robots need different drivers gets the driver of the robot it is installed or run on, not all of them.

Its environment holds its main robot's driver, or the install target's; another robot's driver is added the first
time the app runs on that robot. An app whose robots share one driver, or have none, is set up as before.
"""

from __future__ import annotations

import json
import shutil
from collections import namedtuple
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from monorobot.cli.init import init_project
from monorobot.cli.main import app
from monorobot.packaging import envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.envs import EnvBuildFailed, build_env, env_status, read_stamp, robots_to_add
from monorobot.packaging.install import install_mrbot
from monorobot.packaging.manifest import Compat, Manifest
from monorobot.paths import envs_root

from .fake_uv import FakeUv, write_fake_uv

runner = CliRunner()

MAIN = "hf_so101_follower"
# Two more drivers, a robot that shares the main robot's driver, and one with no driver.
OTHERS = ["unitree_go2", "kinova_gen3_7dof", "hf_so100_follower", "lynxmotion_al5d"]


@pytest.fixture(autouse=True)
def _engine_env(monkeypatch: pytest.MonkeyPatch):
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV, "UV_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    # The fake uv's Python imports no real driver; which drivers an env gets is what these tests check.
    monkeypatch.setattr(envs, "DRIVER_MODULES", {})
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: namedtuple("Usage", "total used free")(0, 0, 10**15))
    envs.reset_marks()
    yield
    envs.reset_marks()


@pytest.fixture
def fake_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeUv:
    fake = write_fake_uv(tmp_path / "fake-uv")
    monkeypatch.setenv(envs.UV_ENV, str(fake.path))
    return fake


def _install(tmp_path: Path, name: str, robot: str, more: list[str]) -> Path:
    project = init_project(name, parent=tmp_path / f"src-{name}")
    config = yaml.safe_load((project / "robot.yaml").read_text())
    config["robot"] = {"type": robot, "isolate": True, "kwargs": {}}
    (project / "robot.yaml").write_text(yaml.safe_dump(config))
    if more:
        with (project / "pyproject.toml").open("a", encoding="utf-8") as stream:
            stream.write(f"\n[tool.monorobot]\nrobots = {json.dumps(more)}\n")
    path, _ = install_mrbot(build_mrbot(project, author_handle="acme"), force=True)
    return path


def _extras(name: str) -> list[str]:
    env = env_status(name)
    assert env.state == "ready" and env.path is not None, env
    stamp = read_stamp(env.path)
    assert stamp is not None
    return [e for e in stamp["extras"] if e not in envs.DEVICE_EXTRAS]


def _chosen(name: str) -> list[str] | None:
    try:
        return json.loads((envs_root() / name / envs.ROBOTS_FILE).read_text())["robots"]
    except FileNotFoundError:
        return None


def _extra(slug: str) -> str:
    from monorobot.detect.types import ROBOT_TYPES

    return ROBOT_TYPES[slug].extra


def test_the_requirements_can_name_the_robots_whose_drivers_the_env_gets(tmp_path: Path) -> None:
    path = _install(tmp_path, "wave", MAIN, OTHERS)
    manifest = Manifest.load(path / "manifest.json")
    every = envs.requirements_for(path, manifest)
    assert set(every.robot_extras) == {_extra(MAIN), _extra("unitree_go2"), _extra("kinova_gen3_7dof")}
    one = envs.requirements_for(path, manifest, robots=["unitree_go2"])
    assert one.robot_extras == (_extra("unitree_go2"),)
    assert envs.requirements_for(path, manifest, robots=[]).robot_extras == ()
    assert one.left_out == every.left_out


def test_which_apps_pick_their_robots() -> None:
    def manifest(robots: list[str]) -> Manifest:
        return Manifest(name="pick", version="0.1.0", compat=Compat(robots=robots, python=">=3.12"))

    assert envs.picks_robots(manifest([MAIN, *OTHERS]))
    assert envs.picks_robots(manifest(["lynxmotion_al5d", "unitree_go2", MAIN]))
    assert not envs.picks_robots(manifest([MAIN]))
    assert not envs.picks_robots(manifest([MAIN, "hf_so100_follower", "lynxmotion_al5d", "sim_so101_follower"]))
    assert not envs.picks_robots(manifest(["lynxmotion_al5d", "irobot_create2"]))


def test_a_many_robot_app_gets_its_main_robot_s_driver_only(fake_uv: FakeUv, tmp_path: Path) -> None:
    path = _install(tmp_path, "wave", MAIN, OTHERS)
    assert build_env("wave", path).state == "ready"
    assert _extras("wave") == [_extra(MAIN)]
    assert _chosen("wave") is None
    assert robots_to_add("wave", path, [MAIN, "hf_so100_follower", "lynxmotion_al5d"]) == []


def test_installing_for_one_robot_gets_that_robot_s_driver_only(fake_uv: FakeUv, tmp_path: Path) -> None:
    path = _install(tmp_path, "wave", MAIN, OTHERS)
    assert build_env("wave", path, robots=["unitree_go2"]).state == "ready"
    assert _extras("wave") == [_extra("unitree_go2")]
    assert _chosen("wave") == ["unitree_go2"]
    assert robots_to_add("wave", path, [MAIN]) == [MAIN]


def test_running_on_another_robot_adds_its_driver_the_first_time(fake_uv: FakeUv, tmp_path: Path) -> None:
    path = _install(tmp_path, "wave", MAIN, OTHERS)
    first = build_env("wave", path)
    assert robots_to_add("wave", path, ["unitree_go2"]) == ["unitree_go2"]
    # The same driver as the main robot's, or none: nothing to add.
    assert robots_to_add("wave", path, ["hf_so100_follower", "lynxmotion_al5d"]) == []
    # A type the app doesn't list is never added.
    assert robots_to_add("wave", path, ["softbank_nao"]) == []

    second = build_env("wave", path, robots=["unitree_go2"])
    assert second.state == "ready" and second.key != first.key
    assert _extras("wave") == sorted([_extra(MAIN), _extra("unitree_go2")])
    assert _chosen("wave") == [MAIN, "unitree_go2"]
    assert robots_to_add("wave", path, [MAIN, "unitree_go2"]) == []

    # Setting it up again (Set up, `monorobot env`, an engine update) keeps both drivers.
    fake_uv.forget()
    assert build_env("wave", path).key == second.key
    assert fake_uv.calls() == []


def test_a_driver_that_can_t_be_added_leaves_the_env_the_app_had(fake_uv: FakeUv, tmp_path: Path) -> None:
    path = _install(tmp_path, "wave", MAIN, OTHERS)
    first = build_env("wave", path)
    fake_uv.configure(install_exit=1, install_lines=["error: Failed to fetch: `https://pypi.org/simple/cyclonedds/`"])
    with pytest.raises(EnvBuildFailed, match="Failed to fetch") as excinfo:
        build_env("wave", path, robots=["unitree_go2"])
    assert excinfo.value.reason == "network"
    after = env_status("wave")
    assert (after.state, after.key) == ("ready", first.key)
    assert _chosen("wave") == [MAIN]
    assert robots_to_add("wave", path, ["unitree_go2"]) == ["unitree_go2"]


def test_a_first_install_that_fails_still_names_its_robot(fake_uv: FakeUv, tmp_path: Path) -> None:
    """Set up tries the install target's driver again, not the main robot's."""
    path = _install(tmp_path, "wave", MAIN, OTHERS)
    fake_uv.configure(install_exit=1, install_lines=["error: something broke"])
    with pytest.raises(EnvBuildFailed):
        build_env("wave", path, robots=["unitree_go2"])
    assert _chosen("wave") == ["unitree_go2"]
    fake_uv.configure(install_exit=0, install_lines=[])
    build_env("wave", path)
    assert _extras("wave") == [_extra("unitree_go2")]


def test_an_app_whose_robots_share_one_driver_is_set_up_as_before(fake_uv: FakeUv, tmp_path: Path) -> None:
    path = _install(tmp_path, "arm", MAIN, ["hf_so100_follower", "lynxmotion_al5d"])
    manifest = Manifest.load(path / "manifest.json")
    first = build_env("arm", path)
    assert _extras("arm") == [_extra(MAIN)]
    assert build_env("arm", path, robots=["hf_so100_follower"]).key == first.key
    assert build_env("arm", path, robots=["lynxmotion_al5d"]).key == first.key
    assert _chosen("arm") is None
    assert envs.env_robots("arm", manifest) is None
    assert robots_to_add("arm", path, ["hf_so100_follower", "lynxmotion_al5d"]) == []
    stamp = envs.stamp_for("arm", path, manifest, envs.read_origin(path), envs.env_python())
    every = envs.requirements_for(path, manifest)
    assert stamp["extras"] == list(every.extras)


def test_uninstall_forgets_the_robots(fake_uv: FakeUv, tmp_path: Path) -> None:
    path = _install(tmp_path, "wave", MAIN, OTHERS)
    build_env("wave", path, robots=["unitree_go2"])
    envs.remove_envs("wave")
    assert _chosen("wave") is None


def test_the_install_sheet_names_the_target_s_driver() -> None:
    from monorobot.serve.install import Declared, driver_for

    def declared(robots: list[str]) -> Declared:
        return Declared(source="package", robots=sorted(robots), also_uses=None, permissions=None, devices=None,
                        weights_download=None)

    many = declared([MAIN, *OTHERS])
    assert (driver_for(many, target_type="unitree_go2") or {}).get("family") == "unitree_go2"
    assert driver_for(many, target_type="lynxmotion_al5d") is None
    # A simulated SO-101 runs as the SO-101 the app lists.
    assert (driver_for(many, target_type="sim_so101_follower") or {}).get("family") == "hf_so101"
    # No target: as before, the first robot with a driver.
    assert (driver_for(many) or {}).get("family") == driver_for(many, target_type="nothing_like_it")["family"]
    one = declared([MAIN, "lynxmotion_al5d"])
    assert (driver_for(one, target_type="lynxmotion_al5d") or {}).get("family") == "hf_so101"


def test_with_no_target_the_install_sheet_names_the_main_robot_s_driver() -> None:
    """The sheet's robots are sorted; the env gets the app's main robot's driver, the first it lists."""
    from monorobot.serve.install import declared_from_manifest, driver_for, undeclared

    robots = ["unitree_go2", MAIN, "kinova_gen3_7dof"]
    manifest = Manifest(name="wave", version="0.1.0", compat=Compat(robots=robots, python=">=3.12"))
    declared = declared_from_manifest(manifest)
    assert declared.robots[0] == MAIN and declared.main == "unitree_go2"
    assert "main" not in declared.fields()
    assert (driver_for(declared) or {}).get("family") == "unitree_go2"
    assert (driver_for(declared, target_type=MAIN) or {}).get("family") == "hf_so101"
    assert (driver_for(undeclared(robots)) or {}).get("family") == "unitree_go2"


def test_install_env_and_env_take_a_robot(fake_uv: FakeUv, tmp_path: Path) -> None:
    project = init_project("wave", parent=tmp_path / "src")
    config = yaml.safe_load((project / "robot.yaml").read_text())
    config["robot"] = {"type": MAIN, "isolate": True, "kwargs": {}}
    (project / "robot.yaml").write_text(yaml.safe_dump(config))
    with (project / "pyproject.toml").open("a", encoding="utf-8") as stream:
        stream.write(f"\n[tool.monorobot]\nrobots = {json.dumps(OTHERS)}\n")
    package = build_mrbot(project, author_handle="acme")

    refused = runner.invoke(app, ["install", "--env", "--robot", "softbank_nao", str(package)])
    assert refused.exit_code == 2 and "doesn't run on softbank_nao" in refused.output
    alone = runner.invoke(app, ["install", "--robot", "unitree_go2", str(package)])
    assert alone.exit_code == 2 and "goes with --env" in alone.output

    result = runner.invoke(app, ["install", "--env", "--robot", "unitree_go2", str(package)])
    assert result.exit_code == 0, result.output
    assert _extras("wave") == [_extra("unitree_go2")]
    assert "It has the driver for the" in result.output

    result = runner.invoke(app, ["env", "wave", "--robot", "kinova_gen3_7dof"])
    assert result.exit_code == 0, result.output
    assert _extras("wave") == sorted([_extra("unitree_go2"), _extra("kinova_gen3_7dof")])


def test_an_install_on_a_robot_sets_up_that_robot_s_driver() -> None:
    from types import SimpleNamespace

    from monorobot.serve.install import _target_robots

    stored = {"go2-1": {"name": "Go", "type": "unitree_go2"}, "sim-1": {"name": "Sim", "type": "sim_so101_follower"}}
    server = SimpleNamespace(robots=SimpleNamespace(get=stored.get))
    manifest = Manifest(name="wave", version="0.1.0", compat=Compat(robots=[MAIN, *OTHERS], python=">=3.12"))
    assert _target_robots(server, "go2-1", manifest) == ("unitree_go2",)
    assert _target_robots(server, "sim-1", manifest) == (MAIN,)
    assert _target_robots(server, "", manifest) == ()
    assert _target_robots(server, "gone-1", manifest) == ()


def test_a_busy_env_forgets_the_robots_it_was_asked_to_add(fake_uv: FakeUv, tmp_path: Path) -> None:
    path = _install(tmp_path, "wave", MAIN, OTHERS)
    # Not set up yet, and another build holds it.
    envs._set_mark("wave", envs._Mark("building", "elsewhere"))
    with pytest.raises(envs.EnvBusy):
        build_env("wave", path, robots=["unitree_go2"])
    assert not _chosen("wave")
    envs._set_mark("wave", None)

    first = build_env("wave", path)
    envs._set_mark("wave", envs._Mark("building", "elsewhere"))
    with pytest.raises(envs.EnvBusy):
        build_env("wave", path, robots=["kinova_gen3_7dof"])
    envs._set_mark("wave", None)
    assert _chosen("wave") in (None, [MAIN])
    assert env_status("wave").key == first.key
    assert robots_to_add("wave", path, ["kinova_gen3_7dof"]) == ["kinova_gen3_7dof"]


def test_an_env_from_an_older_engine_keeps_every_driver_it_holds(fake_uv: FakeUv, tmp_path: Path) -> None:
    """An older engine set up every robot's driver and wrote no robots.json: that env stays ready, not stale."""
    path = _install(tmp_path, "wave", MAIN, OTHERS)
    every = build_env("wave", path, robots=[MAIN, "unitree_go2", "kinova_gen3_7dof"])
    (envs_root() / "wave" / envs.ROBOTS_FILE).unlink()

    after = env_status("wave")
    assert (after.state, after.key) == ("ready", every.key)
    assert robots_to_add("wave", path, ["unitree_go2", "kinova_gen3_7dof"]) == []

    fake_uv.forget()
    assert build_env("wave", path).key == every.key
    assert fake_uv.calls() == []
    assert _chosen("wave") == [MAIN, "unitree_go2", "kinova_gen3_7dof"]


def _only_here(monkeypatch: pytest.MonkeyPatch, *missing: str) -> None:
    """Robot types in ``missing`` get a driver that doesn't work on this OS; every other type's does."""
    from monorobot.robot_types._schema import RobotType

    monkeypatch.setattr(RobotType, "works_on", lambda self, *_a, **_k: self.slug not in missing)


def test_the_sheet_and_the_env_pick_the_same_robot_for_a_listed_app(
    fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A listing sorts its robots, so it doesn't know the main robot: the install records the robot the sheet
    showed, and the env gets that robot's driver, not the main robot's the manifest names."""
    from monorobot.serve.install import _shown_robots, declared_from_listing, driver_for
    from monorobot.store.catalog import AppEntry, VersionEntry

    _only_here(monkeypatch)
    path = _install(tmp_path, "wave", "unitree_go2", [MAIN, "kinova_gen3_7dof"])
    manifest = Manifest.load(path / "manifest.json")
    assert manifest.compat.robots[0] == "unitree_go2"
    listed = VersionEntry.from_dict("0.1.0", {
        "mrbot_url": "https://example.invalid/wave-0.1.0.mrbot", "sha256": "0" * 64, "size": 1,
        "published_at": "2026-10-01T00:00:00+00:00", "permissions": {"network": False, "gpu": "no"},
    }, "test")
    entry = AppEntry(handle="acme", name="wave", repo="", latest="0.1.0", versions={"0.1.0": listed},
                     robots=sorted(manifest.compat.robots))
    declared = declared_from_listing(entry, listed)
    assert declared is not None
    sheet = (driver_for(declared) or {}).get("family")

    build_env("wave", path, robots=_shown_robots(declared, manifest, existed=False))
    assert sheet == "hf_so101" and _extras("wave") == [_extra(MAIN)]
    # An update keeps the robots its env holds.
    assert _shown_robots(declared, manifest, existed=True) == ()


def test_with_no_target_a_main_robot_that_can_t_run_here_gives_way(
    fake_uv: FakeUv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.serve.install import declared_from_manifest, driver_for, undeclared

    _only_here(monkeypatch, "unitree_go2")
    path = _install(tmp_path, "wave", "unitree_go2", ["kinova_gen3_7dof", MAIN])
    manifest = Manifest.load(path / "manifest.json")
    assert envs.default_robot(manifest.compat.robots) == "kinova_gen3_7dof"
    assert (driver_for(declared_from_manifest(manifest)) or {}).get("family") == robot_family("kinova_gen3_7dof")
    assert (driver_for(undeclared(manifest.compat.robots)) or {}).get("family") == robot_family("kinova_gen3_7dof")
    build_env("wave", path)
    assert _extras("wave") == [_extra("kinova_gen3_7dof")]
    assert envs.env_robots("wave", manifest) == ("kinova_gen3_7dof",)
    # No robot's driver works here: the first, as before.
    _only_here(monkeypatch, "unitree_go2", "kinova_gen3_7dof", MAIN)
    assert envs.default_robot(manifest.compat.robots) == "unitree_go2"


def robot_family(slug: str) -> str:
    from monorobot.detect.types import ROBOT_TYPES

    return ROBOT_TYPES[slug].family


def _sheet_driver(name: str, version: str, manifest: Manifest, *, robot_id: str | None = None) -> str | None:
    """The family of the driver the install sheet names for ``name`` at ``version``, as listed."""
    from types import SimpleNamespace

    from monorobot.serve.install import Offer, build_sheet, declared_from_listing
    from monorobot.store.catalog import AppEntry, VersionEntry

    listed = VersionEntry.from_dict(version, {
        "mrbot_url": f"https://example.invalid/{name}-{version}.mrbot", "sha256": "0" * 64, "size": 1,
        "published_at": "2026-10-01T00:00:00+00:00", "permissions": {"network": False, "gpu": "no"},
    }, "test")
    entry = AppEntry(handle="acme", name=name, repo="", latest=version, versions={version: listed},
                     robots=sorted(manifest.compat.robots))
    declared = declared_from_listing(entry, listed)
    assert declared is not None
    server = SimpleNamespace(drivers=None, robots=None)
    return (build_sheet(server, Offer(entry, listed), declared, robot_id=robot_id)["driver"] or {}).get("family")


def test_an_update_s_sheet_names_the_driver_the_env_keeps(fake_uv: FakeUv, tmp_path: Path) -> None:
    """An installed app set up on a Go2, updated with no target: its env keeps the Go2's driver, so the sheet names
    it, not the main robot's."""
    from monorobot.serve.install import declared_from_manifest, driver_for, held_for

    path = _install(tmp_path, "wave", MAIN, OTHERS)
    manifest = Manifest.load(path / "manifest.json")
    # Not set up yet: the sheet names the main robot's, as a new install's.
    assert _sheet_driver("wave", "0.2.0", manifest) == "hf_so101"
    build_env("wave", path, robots=["unitree_go2"])
    assert _extras("wave") == [_extra("unitree_go2")]

    assert held_for("wave", declared_from_manifest(manifest)) == ("unitree_go2",)
    assert _sheet_driver("wave", "0.2.0", manifest) == "unitree_go2"
    # The env the update sets up holds the same driver.
    assert envs.env_robots("wave", manifest) == ("unitree_go2",)
    # A new install names the main robot's; a target still names its own.
    assert (driver_for(declared_from_manifest(manifest)) or {}).get("family") == "hf_so101"
    assert (driver_for(declared_from_manifest(manifest), held=("unitree_go2",), target_type=MAIN) or {}).get(
        "family") == "hf_so101"


def test_an_update_s_sheet_reads_an_older_env_s_drivers(fake_uv: FakeUv, tmp_path: Path) -> None:
    """An env set up before robots.json: the sheet names a driver its stamp holds."""
    from monorobot.serve.install import declared_from_manifest, held_for

    path = _install(tmp_path, "wave", MAIN, OTHERS)
    manifest = Manifest.load(path / "manifest.json")
    build_env("wave", path, robots=["unitree_go2"])
    (envs_root() / "wave" / envs.ROBOTS_FILE).unlink()
    assert held_for("wave", declared_from_manifest(manifest)) == ("unitree_go2",)
    assert _sheet_driver("wave", "0.2.0", manifest) == "unitree_go2"


def test_an_update_s_sheet_follows_every_driver_the_env_keeps(fake_uv: FakeUv, tmp_path: Path) -> None:
    from monorobot.serve.install import declared_from_manifest, held_for

    path = _install(tmp_path, "wave", "unitree_go2", [MAIN, "kinova_gen3_7dof"])
    manifest = Manifest.load(path / "manifest.json")
    build_env("wave", path, robots=["kinova_gen3_7dof"])
    build_env("wave", path, robots=[MAIN])
    # The app's order, its main robot first; the Go2's driver isn't held.
    assert held_for("wave", declared_from_manifest(manifest)) == (MAIN, "kinova_gen3_7dof")
    assert _sheet_driver("wave", "0.2.0", manifest) in {"hf_so101", robot_family("kinova_gen3_7dof")}
    assert _sheet_driver("wave", "0.2.0", manifest) != "unitree_go2"
