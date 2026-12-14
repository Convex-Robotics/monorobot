"""What the env builder takes from the robot declarations: driver modules, disk needs, build exceptions, extras."""

from __future__ import annotations

from pathlib import Path

import pytest

from monorobot import robot_types
from monorobot.packaging import envs
from tests.unit import env_rules_before as before

# Every extra with packages names the modules the env check imports.
DECLARED_DRIVER_MODULES = {
    "hf_so101": ("lerobot.robots.so_follower", "lerobot.teleoperators.so_leader"),
    "hf_so101_ik": ("lerobot.robots.so_follower", "lerobot.teleoperators.so_leader"),
    "i2rt_yam_pro": ("i2rt.robots.get_robot", "i2rt.robots.utils"),
    "i2rt_yam_pro_ik": ("i2rt.robots.get_robot", "i2rt.robots.utils", "i2rt.robots.kinematics"),
    "unitree_go2": ("cyclonedds.domain", "monorobot.hal.adapters.unitree_sdk.unitree_sdk2py.core.channel"),
    "softbank_pepper": ("qi",),
    "agilex_piper": ("can",),
    "ufactory_xarm": ("xarm.wrapper",),
    "franka": ("franky", "panda_py"),
}


def test_the_driver_modules_of_today_s_extras() -> None:
    assert {extra: envs.DRIVER_MODULES[extra] for extra in DECLARED_DRIVER_MODULES} == DECLARED_DRIVER_MODULES


def test_each_driver_module_is_one_the_driver_imports() -> None:
    adapters = Path(envs.__file__).resolve().parents[1] / "hal" / "adapters"
    sources = {path.parent.name: path.parent for path in adapters.glob("*/__init__.py")}
    # The Unitree drivers import cyclonedds through the engine's copy of the maker's SDK.
    support = {"unitree_go2": [sources["unitree_sdk"]]}
    for extra, modules in DECLARED_DRIVER_MODULES.items():
        family = extra.removesuffix("_ik")
        folders = [sources[family], *support.get(family, [])]
        text = "\n".join(p.read_text(encoding="utf-8") for folder in folders for p in folder.rglob("*.py"))
        for module in modules:
            assert f"from {module} import" in text or f"import {module}" in text, (extra, module)


PLATFORMS = [("Darwin", "arm64"), ("Linux", "x86_64"), ("Linux", "aarch64"), ("Darwin", "x86_64")]
# A machine each OS column covers: LibQi's wheels (Pepper, NAO) exist for Apple silicon Macs only.
COVERED = {"Darwin": "arm64", "Linux": "x86_64", "Windows": "x86_64"}
TODAY_FAMILIES = (
    "hf_so101", "sim_so101", "lynxmotion_al5d", "irobot_create2", "i2rt_yam_pro", "unitree_go2", "softbank_pepper",
)
TODAY_ROBOT_EXTRAS = (
    "hf_so101", "hf_so101_ik", "lynxmotion_al5d", "irobot_create2", "i2rt_yam_pro", "i2rt_yam_pro_ik",
    "unitree_go2", "softbank_pepper",
)


def _subsets(items: tuple[str, ...]) -> list[tuple[str, ...]]:
    return [tuple(item for bit, item in enumerate(items) if mask >> bit & 1) for mask in range(1, 1 << len(items))]


@pytest.mark.parametrize(("system", "machine"), PLATFORMS)
def test_every_set_of_today_s_robot_extras_needs_the_free_disk_it_needed_before(system: str, machine: str) -> None:
    for extras in _subsets(TODAY_ROBOT_EXTRAS):
        assert envs.disk_needed_for(extras, system, machine) == before.disk_needed(system, machine), extras
    assert envs.disk_needed_for(["someone_elses_arm"], system, machine) == before.disk_needed(system, machine)
    assert envs.disk_needed_for(["someone_elses_arm", "hf_so101"], system, machine) == before.disk_needed(
        system, machine)


@pytest.mark.parametrize(("system", "machine"), PLATFORMS)
def test_each_family_of_today_needs_what_every_robot_needed_before(system: str, machine: str) -> None:
    for family in (*TODAY_FAMILIES, None):
        assert envs.family_disk_needed(family, system, machine) == before.disk_needed(system, machine), family
    assert envs.disk_needed(system, machine) == before.disk_needed(system, machine)


def test_a_family_s_need_comes_from_its_size_hint() -> None:
    hints = {key: size for rt in robot_types.robot_types().values() if rt.family == "hf_so101"
             for key, size in rt.size_hints}
    for (system, machine), measured in envs.DISK_MEASURED.items():
        hint = hints[(system, machine)]
        # The factor covers what the env took on disk, twice over for a copy from the cache.
        assert 2 * measured <= envs.DISK_PER_DOWNLOADED_BYTE * hint
        assert envs.family_disk_needed("hf_so101", system, machine) == max(
            envs.DISK_FLOOR, envs.DISK_PER_DOWNLOADED_BYTE * hint)


def test_a_bigger_hint_raises_its_family_s_need_and_that_of_families_nobody_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    big = 1024**3
    families = [*robot_types.families(), _family(tmp_path, "test_arm", size_hints=[
        {"system": "Darwin", "machine": "arm64", "bytes": big}])]
    monkeypatch.setattr(robot_types, "families", lambda: tuple(families))

    assert envs.family_disk_needed("test_arm", "Darwin", "arm64") == envs.DISK_PER_DOWNLOADED_BYTE * big
    assert envs.family_disk_needed("softbank_pepper", "Darwin", "arm64") == envs.DISK_PER_DOWNLOADED_BYTE * big
    assert envs.family_disk_needed("hf_so101", "Darwin", "arm64") == envs.DISK_FLOOR
    assert envs.disk_needed_for(["test_arm", "hf_so101"], "Darwin", "arm64") == envs.DISK_PER_DOWNLOADED_BYTE * big
    assert envs.family_disk_needed("test_arm", "Linux", "x86_64") == envs.DISK_FLOOR
    assert envs.family_disk_needed("test_arm", "Linux", "aarch64") == envs.DISK_UNMEASURED


def _family(folder: Path, family: str, **row: object) -> robot_types.Family:
    lines = [f'family = "{family}"', "position = 9000", f'extra = "{family}"', f'extras = ["{family}"]', "",
             "[[robot]]", f'slug = "{family}_one"', 'name = "Test arm"', 'model = "Test"', 'kind = "arm"',
             'macos = "by_hand"', 'linux = "by_hand"', 'connect = "usb"', 'add_by_hand = ["usb"]',
             'stop_effect = "released"', 'capabilities = ["arm"]', "joints = []",
             f'adapter = "test_sdk.{family}:TestArm"', "hal_ports = [6001, 6002]"]
    for key, value in row.items():
        lines.append(f"{key} = {_toml(value)}")
    path = folder / f"{family}.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return robot_types.parse_family(path)


def _toml(value: object) -> str:
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{key} = {_toml(item)}" for key, item in value.items()) + " }"
    return str(value)


SYSTEMS = ("Darwin", "Linux")


def _literal(name: str) -> object:
    import ast

    tree = ast.parse(Path(envs.__file__).read_text(encoding="utf-8"))
    found = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            targets = [node.target]
        elif isinstance(node, ast.Assign):
            targets = node.targets
        else:
            continue
        if node.value is not None and any(isinstance(t, ast.Name) and t.id == name for t in targets):
            found = ast.literal_eval(node.value)
    return found


def test_the_build_exceptions_stay_literals_the_desktop_build_can_read() -> None:
    found = _literal("BUILD_EXCEPTIONS")
    assert isinstance(found, dict) and found == envs.BUILD_EXCEPTIONS
    assert all(isinstance(pkgs, tuple) and all(isinstance(p, str) for p in pkgs) for pkgs in found.values())
    on = _literal("BUILD_EXCEPTIONS_ON")
    assert isinstance(on, dict) and on == envs.BUILD_EXCEPTIONS_ON
    assert set(on) == set(SYSTEMS)


def test_an_exception_on_one_os_only_waits_for_the_desktop_build_to_read_it() -> None:
    # The desktop build prebuilds only BUILD_EXCEPTIONS' wheels, so an entry here would build from source.
    assert envs.BUILD_EXCEPTIONS_ON == {"Darwin": {}, "Linux": {}}


@pytest.mark.parametrize("system", SYSTEMS)
def test_today_s_build_exceptions_are_those_of_before_on_each_os(system: str) -> None:
    assert envs.build_exceptions(system) == before.BUILD_EXCEPTIONS


@pytest.mark.parametrize("system", SYSTEMS)
def test_a_build_exception_is_a_package_that_needs_a_build_on_that_os(system: str) -> None:
    needs = robot_types.needs_a_build(system)
    for extra, packages in envs.build_exceptions(system).items():
        assert set(packages) <= needs.get(extra, set()), (system, extra)


def test_an_exception_on_one_os_is_built_there_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import platform

    # No package is a build exception on every OS today: rustypot stands in for one, as the Feetech SDK was.
    every = {"hf_so101": ("rustypot",), "hf_so101_ik": ("rustypot",)}
    monkeypatch.setattr(envs, "BUILD_EXCEPTIONS", every)
    monkeypatch.setattr(envs, "BUILD_EXCEPTIONS_ON", {"Darwin": {}, "Linux": {"hf_so101": ("evdev",)}})
    assert envs.build_exceptions("Linux") == {"hf_so101": ("rustypot", "evdev"), "hf_so101_ik": ("rustypot",)}
    assert envs.build_exceptions("Darwin") == every
    for system, built in (("Linux", ["evdev", "rustypot"]), ("Darwin", ["rustypot"])):
        monkeypatch.setattr(platform, "system", lambda system=system: system)
        assert _built_from_source(tmp_path, ("hf_so101",)) == built, system


def _built_from_source(folder: Path, extras: tuple[str, ...]) -> list[str]:
    from monorobot.packaging import constraints

    req = envs.Requirements(lines=(), extras=extras, engine_ref="monorobot", engine_source="index",
                            constraints=tuple(constraints.constraint_files(extras)))
    install = envs.uv_commands(folder / "env", req, uv="uv", python="py")[1]
    return sorted(install[at + 1] for at, arg in enumerate(install) if arg == "--no-binary")


@pytest.mark.parametrize("system", SYSTEMS)
def test_every_set_of_today_s_robot_extras_builds_the_packages_it_built_before(
    system: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import platform

    monkeypatch.setattr(platform, "system", lambda: system)
    for extras in _subsets(TODAY_ROBOT_EXTRAS):
        assert _built_from_source(tmp_path, extras) == before.build_exceptions(extras), extras


# (compat.robots, also_uses) pairs, with types no table knows.
APP_ROBOT_LISTS: list[tuple[list[str], list[str]]] = [
    ([], []),
    (["hf_so101_follower"], []),
    (["hf_so101_follower"], ["hf_so101_leader"]),
    (["sim_so101_follower"], []),
    (["lynxmotion_al5d"], []),
    (["lynxmotion_al5d", "sim_so101_follower"], []),
    (["hf_so101_follower", "lynxmotion_al5d"], []),
    (["hf_so101_follower", "lynxmotion_al5d"], ["hf_so101_leader"]),
    (["i2rt_yam_pro_follower"], []),
    (["nonexistent_robot_slug"], []),
    (["acme_arm_v9"], []),
    (["acme_arm_v9", "hf_so101_follower"], []),
    (["future_bot"], []),
]
TODAY_SLUGS = (
    "hf_so101_follower", "hf_so101_leader", "sim_so101_follower", "sim_so101_leader", "lynxmotion_al5d",
    "irobot_create2", "i2rt_yam_pro_follower", "i2rt_yam_pro_leader", "unitree_go2", "softbank_pepper",
)
EVERY_LIST: list[tuple[list[str], list[str]]] = [
    *APP_ROBOT_LISTS,
    *(([slug], []) for slug in TODAY_SLUGS),
    *(([main], [peer]) for main in TODAY_SLUGS for peer in TODAY_SLUGS),
    *(([one, two], []) for one in TODAY_SLUGS for two in TODAY_SLUGS if one < two),
]


@pytest.fixture(scope="module")
def plain_app(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from monorobot.cli.init import init_project

    project = init_project("pick", parent=tmp_path_factory.mktemp("src"))
    py = project / "pyproject.toml"
    text = py.read_text(encoding="utf-8")
    start = text.index("dependencies = [")
    end = text.index("\n]\n", start) + 2
    py.write_text(text[:start] + "dependencies = []" + text[end:], encoding="utf-8")
    return project


def _manifest(robots: list[str], also: list[str]):
    from monorobot.packaging.manifest import SCHEMA_ALSO_USES, AlsoUses, Compat, Manifest

    also_uses = [AlsoUses(f"peer{i}", slug) for i, slug in enumerate(also)]
    return Manifest(name="pick", version="0.1.0", compat=Compat(robots=list(robots), python=">=3.12"),
                    also_uses=also_uses, schema=SCHEMA_ALSO_USES if also_uses else "monorobot/1.0")


def _blocked(system: str) -> set[str]:
    """The extras uv can't install on ``system``: a package needs a build that no build exception allows."""
    allowed = envs.build_exceptions(system)
    return {extra for extra, packages in robot_types.needs_a_build(system).items()
            if not packages <= set(allowed.get(extra, ()))}


@pytest.mark.parametrize("system", SYSTEMS)
def test_every_app_robot_list_installs_what_it_installed_before(
    system: str, plain_app: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import platform

    from monorobot.detect.types import ROBOT_TYPES
    from monorobot.packaging import constraints

    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: COVERED[system])
    known = set(constraints.known_names())
    same = 0
    for robots, also in EVERY_LIST:
        slugs = [*robots, *also]
        new = set(envs.requirements_for(plain_app, _manifest(robots, also)).robot_extras)
        old = before.robot_extras(slugs) & known
        not_here = {ROBOT_TYPES[s].extra for s in slugs if s in ROBOT_TYPES and not ROBOT_TYPES[s].works_on(system)}
        if not not_here:
            assert new == old, (robots, also)
            same += 1
            continue
        # The old install of a type that doesn't work here needed a package built, which --no-build refuses.
        assert new == old - not_here, (robots, also)
        assert not_here - {""} <= _blocked(system), (robots, also)
        assert all(not ROBOT_TYPES[s].works_on(system) for s in slugs
                   if s in ROBOT_TYPES and ROBOT_TYPES[s].extra in old - new), (robots, also)
    assert same > len(TODAY_SLUGS) ** 2 // 2


@pytest.mark.parametrize("system", SYSTEMS)
def test_each_type_that_works_on_an_os_installs_its_extra_there(
    system: str, plain_app: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import platform

    from monorobot.detect.types import ROBOT_TYPES

    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: COVERED[system])
    for slug in TODAY_SLUGS:
        rt = ROBOT_TYPES[slug]
        extras = envs.requirements_for(plain_app, _manifest([slug], [])).robot_extras
        assert extras == ((rt.extra,) if rt.extra and rt.works_on(system) else ()), slug
    works = {slug for slug in TODAY_SLUGS if ROBOT_TYPES[slug].works_on(system)}
    assert works == set(TODAY_SLUGS) - {"i2rt_yam_pro_follower", "i2rt_yam_pro_leader"}


def test_a_type_that_doesn_t_work_here_is_left_out_and_reading_the_requirements_says_nothing(
    plain_app: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    import platform

    from monorobot.detect.types import ROBOT_TYPES

    # The Go2's driver installs on Linux x86_64 only, so the machine is pinned as well as the OS.
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert ROBOT_TYPES["hf_so101_follower"].works_on()
    assert not ROBOT_TYPES["unitree_go2"].works_on()
    caplog.set_level(logging.WARNING, logger="monorobot.envs")
    req = envs.requirements_for(plain_app, _manifest(["hf_so101_follower"], ["unitree_go2"]))
    assert req.extras == ("hf_so101",)
    assert req.left_out == ("unitree_go2",)
    assert not [r for r in caplog.records if r.name == "monorobot.envs"]
    said = envs.left_out_line("pick", req.left_out)
    assert said is not None
    assert said.startswith("pick lists the Go2 EDU, which doesn't work on ")
    assert said.endswith(" yet; setting up the app without its driver")
    assert envs.left_out_line("pick", ()) is None
    two = envs.left_out_line("pick", ("unitree_go2", "i2rt_yam_pro_follower", "i2rt_yam_pro_leader"))
    assert two is not None and " and the " in two and "don't work" in two and two.endswith("their drivers")


@pytest.mark.parametrize(("system", "machine", "works"), [
    ("Linux", "x86_64", True), ("Linux", "aarch64", False), ("Darwin", "arm64", False), ("Darwin", "x86_64", False),
])
def test_a_type_whose_package_has_wheels_for_one_machine_installs_there_only(
    system: str, machine: str, works: bool, plain_app: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # franky-control's marker installs it on Linux x86_64 only; elsewhere the franka extra is empty.
    import platform

    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    for app in (plain_app, _app_asking_for(tmp_path, "franka")):
        req = envs.requirements_for(app, _manifest(["franka_fr3"], []))
        assert req.robot_extras == (("franka",) if works else ()), app
        assert req.left_out == (() if works else ("franka_fr3",)), app


def _app_asking_for(root: Path, extra: str) -> Path:
    app = root / extra
    app.mkdir()
    (app / "pyproject.toml").write_text(
        f'[project]\nname = "pick"\nversion = "0.1.0"\ndependencies = ["monorobot[{extra}]"]\n', encoding="utf-8",
    )
    return app


@pytest.mark.parametrize("system", SYSTEMS)
def test_a_robot_extra_the_app_asks_for_itself_follows_the_same_rule(
    system: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import platform

    from monorobot.packaging import constraints

    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: COVERED[system])
    known = set(constraints.known_names())
    families = {extra: fam for fam in robot_types.families() for extra in fam.extras}
    for extra in TODAY_ROBOT_EXTRAS:
        app = _app_asking_for(tmp_path, extra)
        works = any(rt.works_on(system) for rt in families[extra].robots)
        for robots in ([], [families[extra].robots[0].slug]):
            req = envs.requirements_for(app, _manifest(robots, []))
            if works:
                assert set(req.robot_extras) == ({extra} | before.robot_extras(robots)) & known, (extra, robots)
                continue
            assert extra in _blocked(system), extra
            assert req.robot_extras == (), (extra, robots)
            assert req.left_out, (extra, robots)
            assert set(req.left_out) <= {rt.slug for rt in families[extra].robots}, (extra, robots)
            if robots:
                assert req.left_out == tuple(robots), extra


@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("extra", ["i2rt_yam_pro", "i2rt_yam_pro_ik"])
def test_a_yam_pro_app_that_asks_for_its_driver_itself_is_set_up_without_it(
    system: str, extra: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import platform

    monkeypatch.setattr(platform, "system", lambda: system)
    app = _app_asking_for(tmp_path, extra)
    req = envs.requirements_for(app, _manifest(["i2rt_yam_pro_follower"], []))
    assert req.extras == () and req.left_out == ("i2rt_yam_pro_follower",)
    line = envs.left_out_line("pick", req.left_out)
    assert line is not None and "lists the YAM Pro, which doesn't work on" in line


@pytest.mark.parametrize("system", SYSTEMS)
def test_the_install_sheet_names_the_driver_the_env_downloads(system: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import platform

    from monorobot.detect.types import ROBOT_TYPES
    from monorobot.serve.install import Declared, driver_for, left_out_for

    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: COVERED[system])
    for robots, also in EVERY_LIST:
        declared = Declared(source="package", robots=robots, also_uses=[{"type": slug} for slug in also] or None,
                            permissions=None, devices=None, weights_download=None)
        found = driver_for(declared)
        # An app whose robots need different drivers gets one robot's only: the first it lists that can run here.
        picks = len({ROBOT_TYPES[s].extra for s in robots if s in ROBOT_TYPES and ROBOT_TYPES[s].extra}) > 1
        runs = [s for s in robots
                if s not in ROBOT_TYPES or not ROBOT_TYPES[s].extra or ROBOT_TYPES[s].works_on(system)]
        candidates = [*(runs or robots)[:1], *also] if picks else [*robots, *also]
        first = next((ROBOT_TYPES[s] for s in candidates
                      if s in ROBOT_TYPES and ROBOT_TYPES[s].extra and ROBOT_TYPES[s].works_on(system)), None)
        assert (found or {}).get("family") == (first.family if first else None), (robots, also)
        before_first = next((ROBOT_TYPES[s] for s in candidates if s in ROBOT_TYPES and ROBOT_TYPES[s].extra),
                            None)
        if before_first is not None and before_first.works_on(system):
            assert found is not None and found["family"] == before_first.family
        slugs = [s for s in [*robots, *also] if s in ROBOT_TYPES and ROBOT_TYPES[s].extra]
        assert left_out_for(declared) == list(dict.fromkeys(s for s in slugs if not ROBOT_TYPES[s].works_on(system)))


def test_serve_finds_today_s_driver_packages_as_before() -> None:
    from monorobot.serve import driver_python

    assert {family: driver_python.DRIVER_MODULES[family] for family in before.DRIVER_PACKAGES} == before.DRIVER_PACKAGES
