"""``monorobot init``, the project scaffolder."""

from __future__ import annotations

from pathlib import Path

import pytest

from monorobot.cli.init import init_project


def test_creates_directory_with_all_template_files(tmp_path: Path):
    project = init_project("my_app", parent=tmp_path)
    assert project.is_dir()
    for f in ("main.py", "robot.yaml", "pyproject.toml", "README.md", ".gitignore"):
        assert (project / f).is_file(), f"template did not ship {f}"

def test_project_name_substituted_in_pyproject(tmp_path: Path):
    project = init_project("my_pick_app", parent=tmp_path)
    py = (project / "pyproject.toml").read_text()
    assert 'name = "my_pick_app"' in py
    assert "{{PROJECT_NAME}}" not in py

def test_project_name_substituted_in_readme(tmp_path: Path):
    project = init_project("weld_bot", parent=tmp_path)
    readme = (project / "README.md").read_text()
    assert "weld_bot" in readme
    assert "{{PROJECT_NAME}}" not in readme

def test_main_py_has_no_unsubstituted_placeholder(tmp_path: Path):
    project = init_project("app1", parent=tmp_path)
    text = (project / "main.py").read_text()
    assert "{{" not in text

def test_refuses_existing_non_empty_dir_without_force(tmp_path: Path):
    project = tmp_path / "existing"
    project.mkdir()
    (project / "something.txt").write_text("hi")
    with pytest.raises(FileExistsError, match="non-empty"):
        init_project("existing", parent=tmp_path)

def test_force_overwrites_existing_dir(tmp_path: Path):
    project = tmp_path / "existing"
    project.mkdir()
    (project / "old.txt").write_text("stale")
    project2 = init_project("existing", parent=tmp_path, force=True)
    assert project2 == project.resolve()
    assert (project / "main.py").exists()

def test_allows_creating_into_existing_empty_dir(tmp_path: Path):
    project = tmp_path / "empty"
    project.mkdir()
    result = init_project("empty", parent=tmp_path)
    assert result == project.resolve()
    assert (project / "main.py").is_file()

@pytest.mark.parametrize("name", ["bad/name", "My_App", "my app", "1app", "app.v2", ""])
def test_rejects_names_that_cannot_be_published(name: str):
    with pytest.raises(ValueError, match="lowercase letters"):
        init_project(name)

def test_returns_absolute_path(tmp_path: Path):
    project = init_project("relative_test", parent=tmp_path)
    assert project.is_absolute()

def test_scaffolded_robot_yaml_parses_via_AppConfig(tmp_path: Path):
    from monorobot.sdk.app_config import AppConfig

    project = init_project("parse_test", parent=tmp_path)
    cfg = AppConfig.load(project / "robot.yaml")
    assert cfg.robot.type
    assert cfg.rate_hz is not None

def test_scaffolded_main_py_defines_App_subclass(tmp_path: Path):
    import importlib.util

    from monorobot.sdk.app import App

    project = init_project("main_check", parent=tmp_path)
    spec = importlib.util.spec_from_file_location(
        "_test_main", str(project / "main.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    subclasses = [
        obj for obj in vars(mod).values()
        if isinstance(obj, type) and issubclass(obj, App) and obj is not App
    ]
    assert subclasses, "template main.py must define an App subclass"

def test_init_refuses_a_name_that_cannot_be_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from monorobot.cli.main import app as cli_app

    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(cli_app, ["init", "my app"])
    assert result.exit_code == 2
    assert "lowercase letters" in result.output
    assert not (tmp_path / "my app").exists()

def test_init_refuses_when_target_is_a_regular_file(tmp_path: Path) -> None:
    collide = tmp_path / "collide"
    collide.write_text("hi")
    with pytest.raises(FileExistsError, match="not a directory"):
        init_project("collide", parent=tmp_path)

def test_template_pyproject_says_which_extras_come_by_themselves(tmp_path: Path) -> None:
    text = (init_project("extras_app", parent=tmp_path) / "pyproject.toml").read_text()
    said = " ".join(line.strip().lstrip("#").strip() for line in text.splitlines())
    assert "`monorobot start .` installs the drivers of the robots and the devices in robot.yaml by itself" in said
    assert 'such as SO-101 kinematics: "monorobot[hf_so101_ik]"' in said
    assert "add extras for your robot and devices" not in said
    # The YAM Pro's driver is left out on every computer (robot_types/i2rt_yam_pro.toml).
    assert "by itself (not the YAM Pro, which needs a source checkout for now)" in said

def test_the_template_pyproject_comment_holds(tmp_path: Path) -> None:
    """What the comment says comes by itself does, and the kinematics extra it names is taken when added."""
    from monorobot.packaging.envs import folder_requirements

    project = init_project("extras_app", parent=tmp_path)
    robot_yaml = project / "robot.yaml"
    robot_yaml.write_text(robot_yaml.read_text().replace(
        "devices: []", "devices:\n  - {name: room_mic, type: microphone}\n  - {name: cam, type: camera}", 1,
    ))
    _manifest, req = folder_requirements(project)
    assert {"hf_so101", "audio", "camera"} <= set(req.extras)
    assert "hf_so101_ik" not in req.extras

    pyproject = project / "pyproject.toml"
    pyproject.write_text(pyproject.read_text().replace('    "monorobot",\n', '    "monorobot[hf_so101_ik]",\n', 1))
    _manifest, req = folder_requirements(project)
    assert "hf_so101_ik" in req.extras


def test_the_yam_pro_the_template_comment_names_is_left_out(tmp_path: Path) -> None:
    from monorobot.packaging.envs import folder_requirements

    project = init_project("yam_app", parent=tmp_path)
    robot_yaml = project / "robot.yaml"
    robot_yaml.write_text(robot_yaml.read_text().replace("type: hf_so101_follower", "type: i2rt_yam_pro_follower", 1))
    pyproject = project / "pyproject.toml"
    pyproject.write_text(pyproject.read_text().replace('    "monorobot",\n', '    "monorobot[i2rt_yam_pro_ik]",\n', 1))
    _manifest, req = folder_requirements(project)
    assert not {"i2rt_yam_pro", "i2rt_yam_pro_ik"} & set(req.extras)
    assert "i2rt_yam_pro_follower" in req.left_out
