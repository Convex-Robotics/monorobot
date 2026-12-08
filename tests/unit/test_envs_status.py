"""Per-app environments, the half that reads: requirements, stamps and keys, status, the pointer, prune."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest
import yaml

from monorobot import __version__
from monorobot.cli.init import init_project
from monorobot.packaging import constraints, envs
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.envs import (
    AppEnv,
    EnvBuildFailed,
    Pointer,
    PythonInfo,
    PythonMismatch,
    check_python,
    env_key,
    env_status,
    prune,
    read_pointer,
    requirements_for,
    stamp_for,
    write_pointer,
)
from monorobot.packaging.install import InstallError, InstallOrigin, install_mrbot, installed_app
from monorobot.packaging.manifest import SCHEMA_ALSO_USES, AlsoUses, Compat, Devices, Manifest
from monorobot.paths import envs_root

CHECKOUT = envs.dev_checkout()
PYTHON = PythonInfo(path="/opt/python/bin/python3.12", version="3.12.15")


@pytest.fixture(autouse=True)
def _engine_env(monkeypatch: pytest.MonkeyPatch):
    for var in (envs.ENGINE_WHEEL_ENV, envs.ENGINE_SOURCE_ENV, envs.ENGINE_ID_ENV, envs.PYTHON_ENV):
        monkeypatch.delenv(var, raising=False)
    envs.reset_marks()
    yield
    envs.reset_marks()


def _project(tmp_path: Path, deps: list[str] | None = None, *, name: str = "pick") -> Path:
    project = init_project(name, parent=tmp_path / "src")
    if deps is not None:
        py = project / "pyproject.toml"
        text = py.read_text(encoding="utf-8")
        start = text.index("dependencies = [")
        end = text.index("\n]\n", start) + 2
        py.write_text(text[:start] + "dependencies = " + json.dumps(deps) + text[end:], encoding="utf-8")
    return project


def _manifest(
    robots: list[str] | None = None, also: list[str] | None = None, devices: Devices | None = None,
) -> Manifest:
    also_uses = [AlsoUses(f"peer{i}", slug) for i, slug in enumerate(also or [])]
    return Manifest(
        name="pick", version="0.1.0", compat=Compat(robots=list(robots or []), python=">=3.12"),
        also_uses=also_uses, devices=devices or Devices(), schema=SCHEMA_ALSO_USES if also_uses else "monorobot/1.0",
    )


@pytest.mark.source_tree
def test_the_template_app_needs_the_so101_driver_from_this_checkout(tmp_path: Path) -> None:
    project = _project(tmp_path)
    manifest = Manifest.from_json(build_mrbot_manifest(project))
    req = requirements_for(project, manifest)

    assert req.lines == ()
    assert req.extras == ("hf_so101",)
    assert req.engine_source == "checkout" and CHECKOUT is not None
    assert req.engine_ref == f"-e {CHECKOUT}[hf_so101]"
    assert req.constraints == (constraints.constraint_file("base"), constraints.constraint_file("hf_so101"))


def build_mrbot_manifest(project: Path) -> str:
    import tarfile

    with tarfile.open(build_mrbot(project), "r:gz") as tar:
        stream = tar.extractfile("manifest.json")
        assert stream is not None
        return stream.read().decode()


def test_a_teleop_app_takes_the_so101_extra_once_for_both_arms(tmp_path: Path) -> None:
    req = requirements_for(_project(tmp_path), _manifest(["hf_so101_follower"], also=["hf_so101_leader"]))
    assert req.extras == ("hf_so101",)
    assert req.robot_extras == ("hf_so101",)


def test_a_camera_app_takes_the_camera_extra_and_keeps_its_own_lines(tmp_path: Path) -> None:
    project = _project(tmp_path, ["monorobot[camera]", "numpy>=1.26", "Pillow ; sys_platform == 'darwin'"])
    devices = Devices(required=["microphone"], optional=["camera", "usb_speaker"])
    req = requirements_for(project, _manifest(["lynxmotion_al5d", "sim_so101_follower"], devices=devices))

    assert req.extras == ("audio", "camera")
    assert req.lines == ("numpy>=1.26", 'Pillow; sys_platform == "darwin"')
    assert req.constraints == tuple(constraints.constraint_files(["audio", "camera"]))
    assert req.text().splitlines()[-2:] == ["numpy>=1.26", 'Pillow; sys_platform == "darwin"']


def test_the_apps_own_monorobot_extras_count_and_unknown_ones_are_left_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    project = _project(tmp_path, ["monorobot[hf_so101_ik,dev]>=0.1"])
    req = requirements_for(project, _manifest(["hf_so101_follower"]))
    assert req.extras == ("hf_so101", "hf_so101_ik")
    assert "monorobot[dev]" in caplog.text


def test_the_no_robot_extras_switch_keeps_only_device_extras(tmp_path: Path, switch_env) -> None:
    switch_env(MONOROBOT_ENV_NO_ROBOT_EXTRAS="1")
    project = _project(tmp_path, ["monorobot[hf_so101,camera]"])
    req = requirements_for(project, _manifest(["hf_so101_follower"], also=["hf_so101_leader"]))
    assert req.extras == ("camera",)
    assert req.robot_extras == ()
    assert "cmake" not in req.overrides_text()
    assert req.constraints == tuple(constraints.constraint_files(["camera"]))


@pytest.mark.source_tree
def test_a_robot_extra_leaves_cmake_out_and_keeps_one_opencv(tmp_path: Path) -> None:
    req = requirements_for(_project(tmp_path), _manifest(["hf_so101_follower"]))
    lines = req.overrides_text().splitlines()
    assert lines[0] == "monorobot ; sys_platform == 'never'"
    assert "opencv-python; sys_platform == 'never'" in lines
    assert "cmake ; sys_platform == 'never'" in lines


def _wheel(tmp_path: Path, content: bytes = b"wheel bytes") -> Path:
    wheel = tmp_path / "dist" / f"monorobot-{__version__}-py3-none-any.whl"
    wheel.parent.mkdir(parents=True, exist_ok=True)
    wheel.write_bytes(content)
    return wheel


def test_the_bundled_wheel_comes_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    wheel = _wheel(tmp_path)
    monkeypatch.setenv(envs.ENGINE_WHEEL_ENV, str(wheel))
    monkeypatch.setenv(envs.ENGINE_SOURCE_ENV, str(CHECKOUT))
    req = requirements_for(_project(tmp_path, ["numpy"]), _manifest(["hf_so101_follower"]))

    assert req.engine_source == "wheel" and req.engine_path == wheel.resolve()
    assert req.engine_ref == f"monorobot[hf_so101] @ {wheel.resolve().as_uri()}"
    assert req.engine_sha256 == hashlib.sha256(b"wheel bytes").hexdigest()
    assert req.text().splitlines() == [f"# engine wheel sha256 {req.engine_sha256}", req.engine_ref, "numpy"]
    assert req.overrides_text().splitlines()[0] == req.engine_ref


def test_a_missing_wheel_is_an_env_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(envs.ENGINE_WHEEL_ENV, str(tmp_path / "gone.whl"))
    with pytest.raises(EnvBuildFailed, match="engine wheel") as excinfo:
        requirements_for(_project(tmp_path), _manifest())
    assert excinfo.value.reason == "other"


def test_a_checkout_named_by_the_variable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkout = tmp_path / "engine"
    checkout.mkdir()
    (checkout / "pyproject.toml").write_text('[project]\nname = "monorobot"\nversion = "9.9.9"\n')
    monkeypatch.setenv(envs.ENGINE_SOURCE_ENV, str(checkout))
    req = requirements_for(_project(tmp_path), _manifest(["hf_so101_follower"], devices=Devices(["camera"])))

    assert (req.engine_source, req.engine_path) == ("checkout", checkout.resolve())
    assert req.engine_ref == f"-e {checkout.resolve()}[camera,hf_so101]"
    text = req.text().splitlines()
    assert text[0] == f"# engine checkout {checkout.resolve()} pyproject sha256 {req.engine_sha256}"
    assert text[1:] == [f"-r {path}" for path in req.constraints]

    (checkout / "pyproject.toml").write_text('[project]\nname = "other"\n')
    with pytest.raises(EnvBuildFailed, match="not a monorobot checkout"):
        requirements_for(_project(tmp_path / "again"), _manifest())


def test_the_package_index_when_there_is_no_wheel_and_no_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "dev_checkout", lambda: None)
    req = requirements_for(_project(tmp_path), _manifest(["hf_so101_follower"]))
    assert (req.engine_source, req.engine_path, req.engine_sha256) == ("index", None, None)
    assert req.engine_ref == f"monorobot[hf_so101]=={__version__}"
    assert req.text() == req.engine_ref + "\n"
    no_extras = requirements_for(_project(tmp_path / "plain"), _manifest())
    assert no_extras.engine_ref == f"monorobot=={__version__}"


@pytest.mark.parametrize(
    ("line", "package"),
    [
        ("evil @ https://example.test/evil-1.0-py3-none-any.whl", "evil"),
        ("tool @ git+https://example.test/tool.git", "tool"),
        ("git+https://example.test/tool.git", None),
        ("--extra-index-url https://example.test/simple", None),
        ("--index-url https://example.test/simple", None),
        ("-r other.txt", None),
        ("-c constraints.txt", None),
        ("-e ./local", None),
        ("--find-links ./wheels", None),
        ("numpy >= = 1", None),
    ],
)
def test_a_line_that_is_not_a_plain_index_requirement_is_refused(
    tmp_path: Path, line: str, package: str | None,
) -> None:
    project = _project(tmp_path, ["monorobot", "numpy", line])
    with pytest.raises(EnvBuildFailed) as excinfo:
        requirements_for(project, _manifest())
    assert excinfo.value.reason == "bad_requirement"
    assert repr(line) in str(excinfo.value)
    assert excinfo.value.package == (package or line)
    assert isinstance(excinfo.value, InstallError)


@pytest.mark.parametrize(
    ("line", "package"),
    [
        # packaging reads escapes in marker strings: written out, this would be two lines, the second an option.
        ('numpy; extra == "x\\n--index-url https://example.test/simple"', None),
        ("numpy; platform_release == '1\\r-e ./local'", None),
        ('numpy; os_name == "posix\\\\"', None),
        # Real control characters: packaging raises SyntaxError for these, not InvalidRequirement.
        ('numpy; os_name == "a\nb"', None),
        ('numpy; os_name == "a\x00b"', None),
        ("numpy\t>=1", None),
        # One line, but a quote inside a marker string ends it early once written out.
        ("numpy; os_name == '\"'", "numpy"),
        ("numpy; os_name == 'a\" --hash=sha256:00'", "numpy"),
    ],
)
def test_a_line_that_would_not_stay_one_requirement_is_refused(
    tmp_path: Path, line: str, package: str | None,
) -> None:
    project = _project(tmp_path, ["monorobot", line])
    with pytest.raises(EnvBuildFailed) as excinfo:
        requirements_for(project, _manifest())
    assert excinfo.value.reason == "bad_requirement"
    assert excinfo.value.package == (package or line)


@pytest.mark.parametrize("error", [SyntaxError("unterminated string literal"), ValueError("bad marker")])
def test_any_error_packaging_raises_is_a_bad_requirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception,
) -> None:
    def broken(_line: str) -> None:
        raise error

    project = _project(tmp_path, ["numpy"])
    monkeypatch.setattr(envs, "Requirement", broken)
    with pytest.raises(EnvBuildFailed) as excinfo:
        requirements_for(project, _manifest())
    assert (excinfo.value.reason, excinfo.value.package) == ("bad_requirement", "numpy")


@pytest.mark.parametrize("line", ["--index-url https://example.test/simple", "# a comment", "numpy\n-e ./local", " ",
                                  "a\\b"])
def test_every_app_line_in_the_requirements_text_is_one_requirement(line: str) -> None:
    with pytest.raises(EnvBuildFailed) as excinfo:
        envs.Requirements(lines=(line,), extras=(), engine_ref="monorobot==0", engine_source=envs.SOURCE_INDEX)
    assert excinfo.value.reason == "bad_requirement"
    req = envs.Requirements(lines=("numpy>=1",), extras=(), engine_ref="monorobot==0", engine_source=envs.SOURCE_INDEX)
    assert req.text() == "monorobot==0\nnumpy>=1\n"


def test_an_unreadable_pyproject_is_an_env_failure(tmp_path: Path) -> None:
    project = _project(tmp_path)
    (project / "pyproject.toml").write_text("[project\n")
    with pytest.raises(EnvBuildFailed, match="pyproject.toml can't be read"):
        requirements_for(project, _manifest())
    (project / "pyproject.toml").write_text('[project]\ndependencies = "numpy"\n')
    with pytest.raises(EnvBuildFailed, match="can't be read"):
        requirements_for(project, _manifest())
    (project / "pyproject.toml").unlink()
    assert requirements_for(project, _manifest()).lines == ()


def test_the_stamp_has_the_contract_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wheel = _wheel(tmp_path)
    monkeypatch.setenv(envs.ENGINE_WHEEL_ENV, str(wheel))
    monkeypatch.setenv(envs.ENGINE_ID_ENV, f"{__version__}-3f2a9c1b7e44")
    project = _project(tmp_path)
    origin = InstallOrigin("store", owner="acme", sha256="a" * 64)
    stamp = stamp_for("pick", project, _manifest(["hf_so101_follower"]), origin, PYTHON)

    assert list(stamp) == [
        "schema", "app", "app_version", "app_sha256", "engine_version", "engine_id", "engine_sha256",
        "engine_source", "python", "requirements_sha256", "constraints_sha256", "extras",
    ]
    assert stamp["schema"] == "monorobot-env/1"
    assert (stamp["app"], stamp["app_version"], stamp["app_sha256"]) == ("pick", "0.1.0", "a" * 64)
    assert (stamp["engine_version"], stamp["engine_id"], stamp["engine_source"]) == (
        __version__, f"{__version__}-3f2a9c1b7e44", "wheel",
    )
    assert stamp["python"] == {"path": PYTHON.path, "version": "3.12.15"}
    assert stamp["extras"] == ["hf_so101"]
    assert len(env_key(stamp)) == 12 and env_key(stamp) == env_key({**stamp, "built_at": 1})


@pytest.mark.source_tree
def test_a_checkout_stamp_has_no_engine_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(envs.ENGINE_ID_ENV, "anything")
    stamp = stamp_for("pick", _project(tmp_path), _manifest(), InstallOrigin("file"), PYTHON)
    assert (stamp["engine_source"], stamp["engine_id"], stamp["engine_sha256"]) == ("checkout", None, None)
    assert stamp["app_sha256"] == ""


def test_the_key_is_stable_and_changes_with_every_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wheel = _wheel(tmp_path)
    monkeypatch.setenv(envs.ENGINE_WHEEL_ENV, str(wheel))
    project = _project(tmp_path, ["numpy"])
    origin = InstallOrigin("store", owner="acme", sha256="a" * 64)

    def key(manifest: Manifest | None = None, origin: InstallOrigin = origin, python: PythonInfo = PYTHON) -> str:
        return env_key(stamp_for("pick", project, manifest or _manifest(["hf_so101_follower"]), origin, python))

    base = key()
    assert key() == base
    seen = {base}

    def changed(value: str) -> None:
        assert value not in seen
        seen.add(value)

    newer = _manifest(["hf_so101_follower"])
    newer.version = "0.2.0"
    changed(key(newer))
    changed(key(origin=InstallOrigin("store", owner="acme", sha256="b" * 64)))
    changed(key(python=PythonInfo(PYTHON.path, "3.12.16")))
    changed(key(python=PythonInfo("/elsewhere/python3.12", PYTHON.version)))
    changed(key(_manifest(["hf_so101_follower"], devices=Devices(["camera"]))))
    monkeypatch.setenv(envs.ENGINE_ID_ENV, "0.2.0-aaaaaaaaaaaa")
    changed(key())
    stat_before = wheel.stat()
    wheel.write_bytes(b"another build of the same version")
    os.utime(wheel, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns + 1_000_000))
    changed(key())
    (project / "pyproject.toml").write_text(
        (project / "pyproject.toml").read_text().replace('"numpy"', '"numpy>=2"'), encoding="utf-8",
    )
    changed(key())


@pytest.fixture
def pick(tmp_path: Path) -> str:
    project = _project(tmp_path)
    robot_yaml = project / "robot.yaml"
    config = yaml.safe_load(robot_yaml.read_text())
    config["robot"] = {"type": "sim_so101_follower", "isolate": True, "kwargs": {}}
    robot_yaml.write_text(yaml.safe_dump(config))
    install_mrbot(build_mrbot(project, author_handle="acme"))
    return "pick"


def _fake_env(name: str, *, built_at: int = 1791800000000, **changes) -> str:
    app = installed_app(name)
    assert app is not None and app.manifest is not None
    stamp = stamp_for(name, app.path, app.manifest, app.origin, envs.env_python())
    stamp.update(changes)
    key = env_key(stamp)
    folder = envs_root() / name / key
    (folder / "bin").mkdir(parents=True)
    (folder / "bin" / "python").symlink_to(sys.executable)
    (folder / envs.STAMP_FILE).write_text(json.dumps({**stamp, "built_at": built_at}))
    previous = read_pointer(name).active
    write_pointer(name, Pointer(active=key, previous=previous))
    return key


def test_status_missing_until_an_env_is_built(pick: str) -> None:
    assert env_status(pick) == AppEnv("missing")
    assert env_status("ghost") == AppEnv("missing")
    assert env_status("../etc") == AppEnv("missing")


def test_status_ready_when_the_active_stamp_matches(pick: str) -> None:
    key = _fake_env(pick)
    status = env_status(pick)
    assert (status.state, status.key, status.built_at, status.error) == ("ready", key, 1791800000000, None)
    assert status.path == envs_root() / pick / key
    assert status.python == envs_root() / pick / key / "bin" / "python"
    assert status.to_dict() == {"state": "ready", "key": key, "built_at": 1791800000000, "error": None}


def test_status_stale_when_the_stamp_differs(pick: str) -> None:
    key = _fake_env(pick)
    stamp_path = envs_root() / pick / key / envs.STAMP_FILE
    stamp = json.loads(stamp_path.read_text())
    stamp["engine_version"] = "0.1.0"
    stamp_path.write_text(json.dumps(stamp))
    status = env_status(pick)
    assert (status.state, status.key, status.built_at) == ("stale", key, 1791800000000)


def test_status_stale_for_an_env_of_another_engine_and_missing_without_its_python(pick: str) -> None:
    old = _fake_env(pick, engine_version="0.1.0")
    assert env_status(pick).state == "stale" and env_status(pick).key == old
    (envs_root() / pick / old / "bin" / "python").unlink()
    assert env_status(pick).state == "missing"


def test_an_env_of_another_checkout_with_the_same_pyproject_is_stale(
    pick: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pyproject = '[project]\nname = "monorobot"\nversion = "9.9.9"\n'
    checkouts = [tmp_path / "wt" / "a", tmp_path / "wt" / "b"]
    for checkout in checkouts:
        checkout.mkdir(parents=True)
        (checkout / "pyproject.toml").write_text(pyproject)
    monkeypatch.setenv(envs.ENGINE_SOURCE_ENV, str(checkouts[0]))
    key = _fake_env(pick)
    assert env_status(pick).state == "ready"

    monkeypatch.setenv(envs.ENGINE_SOURCE_ENV, str(checkouts[1]))
    status = env_status(pick)
    assert (status.state, status.key) == ("stale", key)

    moved = tmp_path / "moved"
    checkouts[0].rename(moved)
    monkeypatch.setenv(envs.ENGINE_SOURCE_ENV, str(moved))
    assert env_status(pick).state == "stale"


def test_the_pointer_with_two_envs_reads_the_active_one(pick: str) -> None:
    old = _fake_env(pick, engine_version="0.1.0")
    new = _fake_env(pick)
    assert read_pointer(pick) == Pointer(active=new, previous=old)
    assert env_status(pick).state == "ready" and env_status(pick).key == new
    write_pointer(pick, Pointer(active=old, previous=new))
    assert env_status(pick).state == "stale" and env_status(pick).key == old


def test_status_building_and_failed_come_from_the_builder(pick: str) -> None:
    envs._set_mark(pick, envs._Mark("building", "abcdefabcdef"))
    assert env_status(pick) == AppEnv("building", key="abcdefabcdef")

    error = EnvBuildFailed("boom", reason="resolve", package="lerobot")
    envs._set_mark(pick, envs._Mark("failed", None, error))
    status = env_status(pick)
    assert (status.state, status.error) == ("failed", error)
    assert status.to_dict(lambda exc: {"code": "env_failed", "info": {"reason": exc.reason}})["error"] == {
        "code": "env_failed", "info": {"reason": "resolve"},
    }

    key = _fake_env(pick)
    assert env_status(pick).state == "ready" and env_status(pick).key == key


def test_status_failed_when_the_app_asks_for_a_bad_requirement(pick: str) -> None:
    app = installed_app(pick)
    assert app is not None
    py = app.path / "pyproject.toml"
    py.write_text(py.read_text().replace('"monorobot"', '"monorobot", "x @ https://example.test/x.whl"'))
    status = env_status(pick)
    assert status.state == "failed"
    assert isinstance(status.error, EnvBuildFailed) and status.error.reason == "bad_requirement"


def test_the_pointer_is_written_private_and_odd_ones_read_empty(pick: str) -> None:
    write_pointer(pick, Pointer(active="a" * 12, previous=None))
    path = envs_root() / pick / envs.ACTIVE_FILE
    assert json.loads(path.read_text()) == {"active": "a" * 12, "previous": None}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE((envs_root() / pick).stat().st_mode) == 0o700

    for odd in ("not json", "[]", '{"active": "../../x"}', '{"active": 5}'):
        path.write_text(odd)
        assert read_pointer(pick) == Pointer()
    path.write_text(json.dumps({"active": "b" * 12, "previous": "b" * 12}))
    assert read_pointer(pick) == Pointer(active="b" * 12)
    with pytest.raises(ValueError):
        write_pointer(pick, Pointer(active="../x"))
    with pytest.raises(InstallError):
        read_pointer("../etc")


def test_prune_keeps_the_active_and_the_previous_env(pick: str) -> None:
    keys = ["1" * 12, "2" * 12, "3" * 12, "4" * 12]
    for key in keys:
        (envs_root() / pick / key / "bin").mkdir(parents=True)
    (envs_root() / pick / "notes").mkdir()
    write_pointer(pick, Pointer(active=keys[2], previous=keys[0]))
    envs._set_mark(pick, envs._Mark("building", keys[3]))

    assert prune(pick) == [keys[1]]
    assert sorted(os.listdir(envs_root() / pick)) == sorted([keys[0], keys[2], keys[3], "notes", envs.ACTIVE_FILE])

    envs.reset_marks()
    assert prune(pick) == [keys[3]]
    assert prune("ghost") == []


@pytest.mark.parametrize(
    ("spec", "ok"),
    [("", True), (">=3.12", True), (">=3.10,<4", True), ("~=3.12.0", True), (">=3.13", False), ("<3.12", False)],
)
def test_check_python(spec: str, ok: bool) -> None:
    manifest = _manifest()
    manifest.compat.python = spec
    if ok:
        check_python(manifest, PYTHON)
    else:
        with pytest.raises(PythonMismatch, match="needs Python") as excinfo:
            check_python(manifest, PYTHON)
        assert isinstance(excinfo.value, InstallError)


def test_check_python_refuses_what_it_cant_read_or_run() -> None:
    manifest = _manifest()
    manifest.compat.python = "three twelve"
    with pytest.raises(PythonMismatch, match="can't read"):
        check_python(manifest, PYTHON)
    with pytest.raises(EnvBuildFailed, match="does not run"):
        check_python(_manifest(), PythonInfo("/gone/python", None))


def test_the_python_envs_are_made_from(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import platform

    found = envs.env_python()
    assert found.path == getattr(sys, "_base_executable", sys.executable)
    assert found.version == platform.python_version()
    monkeypatch.setenv(envs.PYTHON_ENV, str(tmp_path / "missing-python"))
    assert envs.env_python() == PythonInfo(str(tmp_path / "missing-python"), None)
