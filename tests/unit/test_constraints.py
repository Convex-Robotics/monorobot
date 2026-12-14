"""Unit tests for the engine's constraint files (``monorobot/packaging/constraints/``).

The tests that run ``uv`` (offline, local files only) are skipped without it.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import shutil
import subprocess
import tomllib
import zipfile
from pathlib import Path
from urllib.parse import unquote

import pytest
from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

from monorobot import robot_types
from monorobot.packaging import constraints
from scripts import export_constraints

REPO_ROOT = Path(__file__).resolve().parents[2]


def _blocks(name: str) -> list[tuple[str, str]]:
    text = constraints.constraint_file(name).read_text()
    blocks: list[tuple[str, str]] = []
    for entry in re.split(r"\n(?=\S)", text.strip()):
        head = entry.split(" ", 1)[0]
        name_part = re.split(r"==| @ |@", head, maxsplit=1)[0]
        blocks.append((canonicalize_name(name_part), entry))
    return blocks


def _entries(name: str) -> dict[str, str]:
    blocks = _blocks(name)
    names = [package for package, _ in blocks]
    return {package: entry for package, entry in blocks if names.count(package) == 1}


def _requirement(entry: str) -> Requirement:
    return Requirement(entry.split("\n", 1)[0].rstrip(" \\"))


def _pin(entry: str) -> str:
    match = re.match(r"[A-Za-z0-9._-]+==([^\s;\\]+)", entry)
    assert match, entry
    return match.group(1)


def test_every_extra_but_dev_has_a_file() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    extras = set(pyproject["project"]["optional-dependencies"]) - {"dev"}
    assert constraints.known_names() == sorted({"base", *extras})
    assert constraints.known_names() == sorted(export_constraints.names())


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_the_files_match_the_lock() -> None:
    """When this fails, run scripts/export_constraints.py."""
    wanted = export_constraints.export_all()
    assert export_constraints.differences(constraints.CONSTRAINTS_DIR, wanted) == []


def test_camera_uses_the_headless_opencv_only() -> None:
    for name in ("camera", "devices", "hf_so101", "unitree_go2"):
        entries = _entries(name)
        assert "opencv-python-headless" in entries, name
        version = Version(_pin(entries["opencv-python-headless"]))
        assert Version("4.9") <= version < Version("4.14"), name
    # The engine's copy of the Unitree SDK asks for no opencv-python, so the Go2 extra holds none either.
    for name in ("camera", "devices", "hf_so101", "unitree_go2"):
        assert "opencv-python" not in _entries(name), name


_PLATFORMS = [
    {"sys_platform": "darwin", "platform_system": "Darwin", "platform_machine": "arm64"},
    {"sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64"},
    {"sys_platform": "win32", "platform_system": "Windows", "platform_machine": "AMD64"},
]


def test_the_overrides_file_drops_opencv_python_everywhere() -> None:
    """``uv export`` and a wheel's metadata do not carry the lock's override, so it ships as a file."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    assert constraints.override_lines() == pyproject["tool"]["uv"]["override-dependencies"]
    assert constraints.OVERRIDES_FILE.read_text() == export_constraints.overrides()
    by_name = {canonicalize_name(Requirement(line).name): Requirement(line) for line in constraints.override_lines()}
    opencv = by_name["opencv-python"]
    assert opencv.marker is not None
    assert not any(opencv.marker.evaluate(platform) for platform in _PLATFORMS)


def _wheel(folder: Path, name: str, version: str, requires: tuple[str, ...] = ()) -> None:
    info = f"{name.replace('-', '_')}-{version}.dist-info"
    files = {
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
                            + "".join(f"Requires-Dist: {r}\n" for r in requires),
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = []
    for path, text in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=").decode()
        record.append(f"{path},sha256={digest},{len(text.encode())}")
    files[f"{info}/RECORD"] = "\n".join([*record, f"{info}/RECORD,,"]) + "\n"
    with zipfile.ZipFile(folder / f"{name.replace('-', '_')}-{version}-py3-none-any.whl", "w") as whl:
        for path, text in files.items():
            whl.writestr(path, text)


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_only_the_override_keeps_a_second_opencv_out_of_an_env(tmp_path: Path) -> None:
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    _wheel(wheels, "vendor-sdk", "1.0", ("opencv-python",))
    _wheel(wheels, "opencv-python", "5.0.0.93")
    (tmp_path / "req.txt").write_text("vendor-sdk\n")
    # A pin whose marker never matches, as a lock writes it for a package the override drops.
    (tmp_path / "constraints.txt").write_text("opencv-python==5.0.0.93 ; sys_platform == 'never'\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("UV_") and k != "VIRTUAL_ENV"}
    env.update(UV_NO_CONFIG="1", UV_CACHE_DIR=str(tmp_path / "cache"), UV_PYTHON_DOWNLOADS="never")

    def resolve(*extra: str) -> str:
        argv = [shutil.which("uv") or "uv", "pip", "compile", "req.txt", "-c", "constraints.txt", *extra,
                "--no-index", "--find-links", str(wheels), "--offline", "--python-version", "3.12", "--quiet",
                "--no-header"]
        done = subprocess.run(argv, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60, check=False)
        assert done.returncode == 0, done.stderr
        return done.stdout

    assert "opencv-python==" in resolve()
    assert "opencv-python" not in resolve("--override", str(constraints.OVERRIDES_FILE))


# Packages an extra pins that uv cannot install under --no-build, per OS: no wheel for that platform
# in uv.lock, or a git source. Each family's declaration file names them.
NEEDS_A_BUILD_ON_MAC = robot_types.needs_a_build("Darwin")
NEEDS_A_BUILD_ON_LINUX = robot_types.needs_a_build("Linux")
_PYTHON_312 = {
    "os_name": "posix", "python_version": "3.12", "python_full_version": "3.12.10",
    "implementation_name": "cpython", "platform_python_implementation": "CPython",
}
_MAC_ARM64 = {"sys_platform": "darwin", "platform_system": "Darwin", "platform_machine": "arm64", **_PYTHON_312}
_LINUX_X86_64 = {"sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64", **_PYTHON_312}
_WHEEL_PLATFORMS = {
    "Darwin": re.compile(r"macosx_\d+_\d+_(arm64|universal2)"),
    "Linux": re.compile(r"(manylinux\w*|linux)_x86_64"),
}


def _has_a_wheel_for(filenames: list[str], system: str) -> bool:
    for filename in filenames:
        _, _, _, tags = parse_wheel_filename(unquote(filename))
        for tag in tags:
            python = tag.interpreter in ("py3", "cp312") or (tag.abi == "abi3" and tag.interpreter.startswith("cp3"))
            if python and (tag.platform == "any" or _WHEEL_PLATFORMS[system].fullmatch(tag.platform)):
                return True
    return False


def _needs_a_build(system: str, markers: dict[str, str]) -> dict[str, set[str]]:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    wheels: dict[tuple[str, str | None], list[str]] = {}
    for p in lock["package"]:
        files = [w["url"].rsplit("/", 1)[-1] for w in p.get("wheels", [])]
        wheels.setdefault((canonicalize_name(p["name"]), p.get("version")), []).extend(files)
    extras = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    found: dict[str, set[str]] = {}
    for name in constraints.known_names():
        # A package the extra names itself, with a marker that leaves it out here (franky-control has wheels for
        # Linux x86_64 only), installs nothing on this OS: there is no wheel for it here, so it counts.
        # A package with another line that does apply here (torch, from two indexes) is not left out.
        own = {canonicalize_name(Requirement(line).name) for line in extras.get(name, ())}
        blocks = _blocks(name)
        here = {package for package, entry in blocks
                if _requirement(entry).marker is None or _requirement(entry).marker.evaluate(markers)}
        for package, entry in blocks:
            requirement = _requirement(entry)
            if requirement.marker is not None and not requirement.marker.evaluate(markers):
                if package in own - here and not _has_a_wheel_for(wheels.get((package, _pin(entry)), []), system):
                    found.setdefault(name, set()).add(package)
                continue
            if requirement.url or not _has_a_wheel_for(wheels.get((package, _pin(entry)), []), system):
                found.setdefault(name, set()).add(package)
    return found


def test_the_packages_that_need_a_build_on_a_mac_are_named() -> None:
    assert _needs_a_build("Darwin", _MAC_ARM64) == NEEDS_A_BUILD_ON_MAC


def test_the_packages_that_need_a_build_on_linux_are_named() -> None:
    assert _needs_a_build("Linux", _LINUX_X86_64) == NEEDS_A_BUILD_ON_LINUX


# Families whose row says "no" on an OS though their driver installs there with no build. OpenArm on macOS: the
# CAN-FD its motors speak by default has no macOS path in python-can 4.5.0 (slcan there has no CAN-FD).
NO_FOR_ANOTHER_REASON: dict[str, frozenset[str]] = {"Darwin": frozenset({"enactic_openarm"})}


@pytest.mark.parametrize(("system", "needs"), [("Darwin", NEEDS_A_BUILD_ON_MAC), ("Linux", NEEDS_A_BUILD_ON_LINUX)])
def test_a_type_works_on_an_os_only_where_its_driver_needs_no_build_but_the_exceptions(
    system: str, needs: dict[str, set[str]],
) -> None:
    from monorobot.detect import types
    from monorobot.packaging import envs

    allowed = envs.build_exceptions(system)
    blocked = {extra for extra, packages in needs.items() if not packages <= set(allowed.get(extra, ()))}
    for rt in types.all_types():
        extras = {extra for extra in constraints.known_names() if rt.extra and (
            extra == rt.extra or extra.startswith(f"{rt.extra}_"))}
        if rt.family in NO_FOR_ANOTHER_REASON.get(system, ()):
            assert not rt.works_on(system) and not extras & blocked, rt.slug
            continue
        assert rt.works_on(system) == (not extras & blocked), (rt.slug, sorted(extras & blocked))
    assert {extra for extra in needs if extra not in blocked} == set(allowed)


def _sdist(folder: Path, name: str, version: str) -> Path:
    import io
    import tarfile

    base = f"{name}-{version}"
    files = {
        "PKG-INFO": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        "pyproject.toml": '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n',
        "setup.py": f"from setuptools import setup\nsetup(name={name!r}, version={version!r})\n",
    }
    path = folder / f"{base}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for member, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"{base}/{member}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_a_build_exception_still_checks_the_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No package is a build exception since lerobot 0.7 dropped the Feetech SDK (source only); the rule stays, so
    it is checked here on a package of the SO-101 extra, rustypot, as if it had no wheel."""
    import sys

    from monorobot.packaging import envs

    name, version = "rustypot", _pin(_entries("hf_so101")["rustypot"])
    monkeypatch.setattr(envs, "BUILD_EXCEPTIONS", {"hf_so101": (name,)})
    links = tmp_path / "links"
    links.mkdir()
    fake = _sdist(links, name, version)
    fake_hash = hashlib.sha256(fake.read_bytes()).hexdigest()
    assert fake_hash not in re.findall(r"sha256:([0-9a-f]{64})", _entries("hf_so101")[name])

    env_dir = tmp_path / "env"
    uv = shutil.which("uv") or "uv"
    req = envs.Requirements(
        lines=(), extras=("hf_so101",), engine_ref="monorobot[hf_so101]==0", engine_source=envs.SOURCE_INDEX,
        constraints=tuple(constraints.constraint_files(["hf_so101"])),
    )
    venv, install = envs.uv_commands(env_dir, req, uv=uv, python=sys.executable)
    assert "--no-build" not in install and install[install.index("--no-binary") + 1] == name
    environ = {k: v for k, v in os.environ.items() if not k.startswith("UV_") and k != "VIRTUAL_ENV"}
    environ.update(UV_NO_CONFIG="1", UV_CACHE_DIR=str(tmp_path / "cache"), UV_PYTHON_DOWNLOADS="never")

    def run(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(argv, cwd=tmp_path, env=environ, capture_output=True, text=True, timeout=120,
                              check=False)

    made = run(venv)
    assert made.returncode == 0, made.stderr
    (env_dir / envs.REQUIREMENTS_FILE).write_text(f"{name}\n")
    (env_dir / envs.OVERRIDES_FILE).write_text("")
    local = [*install, "--no-index", "--find-links", str(links)]

    refused = run(local)
    assert refused.returncode != 0
    assert "Hash mismatch" in refused.stderr and name in refused.stderr, refused.stderr
    assert not list(env_dir.glob(f"lib/python*/site-packages/{name}*"))

    # With the fake's own hash the same command passes the check and goes on to a build, which fails
    # offline for want of setuptools.
    own = tmp_path / "own-hash.txt"
    own.write_text(f"{name}=={version} \\\n    --hash=sha256:{fake_hash}\n")
    locked = str(constraints.constraint_file("hf_so101"))
    swapped = [str(own) if arg == locked else arg for arg in local]
    assert swapped != local
    assert "Hash mismatch" not in run(swapped).stderr


def test_the_so101_driver_is_lerobot_0_7_from_0_7_1() -> None:
    for name in ("hf_so101", "hf_so101_ik"):
        version = Version(_pin(_entries(name)["lerobot"]))
        assert Version("0.7.1") <= version < Version("0.8"), name
        assert "feetech-servo-sdk" not in _entries(name), name


_LINUX_ARM64 = {**_LINUX_X86_64, "platform_machine": "aarch64"}
_GPU_PACKAGES = ("nvidia-", "cuda-", "triton")
_SO101_EXTRAS = ("hf_so101", "hf_so101_ik")


def _pins_on(name: str, environment: dict[str, str]) -> dict[str, tuple[str, frozenset[str]]]:
    pins: dict[str, tuple[str, frozenset[str]]] = {}
    for package, entry in _blocks(name):
        marker = _requirement(entry).marker
        if marker is not None and not marker.evaluate(environment):
            continue
        assert package not in pins, (name, package)
        pins[package] = _pin_and_hashes(entry)
    return pins


def _locked(lock: dict, package: str, registry: str) -> tuple[str, frozenset[str]]:
    (found,) = [p for p in lock["package"]
                if canonicalize_name(p["name"]) == package and p["source"].get("registry") == registry]
    files = [*found.get("wheels", []), *([found["sdist"]] if "sdist" in found else [])]
    return found["version"], frozenset(f["hash"] for f in files)


def test_linux_x86_64_gets_the_cpu_torch_and_every_other_platform_pypis() -> None:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    for name in _SO101_EXTRAS:
        linux, mac, arm = (_pins_on(name, env) for env in (_LINUX_X86_64, _MAC_ARM64, _LINUX_ARM64))
        for package in constraints.TORCH_CPU_PACKAGES:
            assert linux[package] == _locked(lock, package, constraints.TORCH_CPU_INDEX), (name, package)
            assert Version(linux[package][0]).local == "cpu", (name, package)
            assert mac[package] == arm[package] == _locked(lock, package, export_constraints.PYPI), (name, package)
        assert not [p for p in linux if p.startswith(_GPU_PACKAGES)], name
        assert not [p for p in mac if p.startswith(_GPU_PACKAGES)], name
        assert [p for p in arm if p.startswith("nvidia-")], name
        assert set(linux) == set(mac), name
    for name in set(constraints.known_names()) - set(_SO101_EXTRAS):
        assert not [p for p, _ in _blocks(name) if p in constraints.TORCH_CPU_PACKAGES], name


def test_the_cpu_index_is_explicit_and_taken_on_linux_x86_64_only() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    uv = pyproject["tool"]["uv"]
    (index,) = [i for i in uv["index"] if i["url"] == constraints.TORCH_CPU_INDEX]
    assert index["explicit"] is True
    extras = pyproject["project"]["optional-dependencies"]
    for package in constraints.TORCH_CPU_PACKAGES:
        (source,) = uv["sources"][package]
        assert source["index"] == index["name"], package
        marker = Marker(source["marker"])
        assert marker.evaluate(_LINUX_X86_64) and not marker.evaluate(_MAC_ARM64), package
        assert not marker.evaluate(_LINUX_ARM64), package
        for extra in _SO101_EXTRAS:              # a source applies to a direct dependency only
            names = {canonicalize_name(Requirement(r).name) for r in extras[extra]}
            assert package in names, (extra, package)


def test_an_install_asks_uv_for_the_cpu_build_where_its_files_pin_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monorobot.packaging import envs

    for extras, environment, wanted in (
        (["hf_so101"], _LINUX_X86_64, "cpu"), (["camera", "hf_so101_ik"], _LINUX_X86_64, "cpu"),
        (["hf_so101"], _MAC_ARM64, None), (["hf_so101_ik"], _LINUX_ARM64, None),
        (["camera", "audio"], _LINUX_X86_64, None), ([], _LINUX_X86_64, None),
    ):
        files = constraints.constraint_files(extras)
        assert constraints.torch_backend(files, environment) == wanted, (extras, environment["platform_machine"])

    def argv(extras: tuple[str, ...]) -> list[str]:
        req = envs.Requirements(lines=(), extras=extras, engine_ref="monorobot==0", engine_source=envs.SOURCE_INDEX,
                                constraints=tuple(constraints.constraint_files(extras)))
        return envs.uv_commands(tmp_path / "env", req, uv="uv", python="py")[1]

    import platform
    import sys
    here = "cpu" if sys.platform == "linux" and platform.machine() == "x86_64" else None
    so101 = argv(("hf_so101",))
    assert (so101[so101.index("--torch-backend") + 1] if "--torch-backend" in so101 else None) == here
    assert "--torch-backend" not in argv(("camera",))

    real = constraints.torch_backend
    monkeypatch.setattr(constraints, "torch_backend", lambda files: real(files, _LINUX_X86_64))
    so101 = argv(("hf_so101",))
    at = so101.index("--torch-backend")
    assert so101[at + 1] == "cpu" and at < so101.index("-r")
    assert "--torch-backend" not in argv(("camera",))


def _lock_package(name: str, version: str, registry: str, *, hashed: bool = True) -> dict:
    wheel = {"url": f"https://example.invalid/{name}-{version}-py3-none-any.whl", "size": 1}
    if hashed:
        wheel["hash"] = "sha256:" + "0" * 64
    return {"name": name, "version": version, "source": {"registry": registry}, "wheels": [wheel]}


def test_the_export_refuses_a_package_env_installs_cant_get_from_its_index() -> None:
    cpu, pypi = constraints.TORCH_CPU_INDEX, export_constraints.PYPI
    fine = [_lock_package("numpy", "2.2.6", pypi), _lock_package("torch", "2.11.0+cpu", cpu),
            _lock_package("torchvision", "0.26.0+cpu", cpu), {"name": "monorobot", "source": {"editable": "."}}]
    assert export_constraints.index_problems({"package": fine}) == []
    for bad, why in (
        (_lock_package("torch", "2.11.0+cu130", "https://download.pytorch.org/whl/cu130"), "reach no index"),
        (_lock_package("numpy", "2.2.6+cpu", cpu), "takes only torch, torchvision"),
        (_lock_package("torch", "2.11.0", cpu), "not a +cpu build"),
        (_lock_package("torch", "2.11.0+cpu", cpu, hashed=False), "without a sha256"),
    ):
        problems = export_constraints.index_problems({"package": [*fine, bad]})
        assert len(problems) == 1 and why in problems[0], (bad["name"], problems)
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    assert export_constraints.index_problems(lock) == []


def test_every_version_pin_is_exact_and_hashed() -> None:
    for name in constraints.known_names():
        for package, entry in _blocks(name):
            if " @ git+" in entry.split("\n", 1)[0]:
                assert re.search(r"@[0-9a-f]{40}\b", entry), (name, package)
                continue
            assert "==" in entry.split("\n", 1)[0], (name, package)
            assert "--hash=sha256:" in entry, (name, package)
            assert "monorobot" != package, name


def _pin_and_hashes(entry: str) -> tuple[str, frozenset[str]]:
    first = entry.split("\n", 1)[0]
    pin = first.split(" @ ", 1)[1].split()[0] if " @ " in first else _pin(entry)
    return pin, frozenset(re.findall(r"--hash=(sha256:[0-9a-f]{64})", entry))


def test_each_extra_holds_the_base_pins_and_every_file_agrees() -> None:
    base = {package for package, _ in _blocks("base")}
    seen: dict[tuple[str, str], tuple[str, frozenset[str]]] = {}
    for name in constraints.known_names():
        blocks = _blocks(name)
        assert base <= {package for package, _ in blocks}, name
        for package, entry in blocks:
            key = (package, str(_requirement(entry).marker))
            assert seen.setdefault(key, _pin_and_hashes(entry)) == _pin_and_hashes(entry), (name, package)


def test_constraint_files_puts_base_first_and_lists_each_once() -> None:
    files = constraints.constraint_files(["hf_so101", "camera", "hf_so101"])
    assert [p.name for p in files] == [
        "constraints-base.txt", "constraints-hf_so101.txt", "constraints-camera.txt",
    ]
    assert all(p.is_file() and p.parent == constraints.CONSTRAINTS_DIR for p in files)
    assert constraints.constraint_files([]) == [constraints.constraint_file("base")]


@pytest.mark.parametrize("name", ["", "dev", "no_such_extra", "../constraints-base", "base/x"])
def test_an_unknown_name_has_no_file(name: str) -> None:
    with pytest.raises(ValueError, match="no constraint file"):
        constraints.constraint_file(name)


def test_check_mode_names_missing_stale_and_extra_files(tmp_path: Path) -> None:
    (tmp_path / "constraints-base.txt").write_text("numpy==1.0\n")
    (tmp_path / "constraints-gone.txt").write_text("")
    wanted = {"constraints-base.txt": "numpy==2.0\n", "constraints-camera.txt": "x==1\n"}
    assert export_constraints.differences(tmp_path, wanted) == [
        "missing: constraints-camera.txt",
        "stale: constraints-base.txt",
        "not an extra any more: constraints-gone.txt",
    ]
    export_constraints.write(tmp_path, wanted)
    assert export_constraints.differences(tmp_path, wanted) == []
    assert not (tmp_path / "constraints-gone.txt").exists()


def test_the_published_metadata_has_no_direct_reference() -> None:
    """PyPI refuses a wheel whose requirements name a URL: the YAM Pro's git-pinned SDK is in a dependency group."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    lines = [*project["dependencies"], *(line for extra in project["optional-dependencies"].values() for line in extra)]
    assert [line for line in lines if Requirement(line).url is not None] == []


I2RT_PIN = "i2rt @ git+https://github.com/i2rt-robotics/i2rt.git@cbe48976b44aae45af856c62545be00ea2feed11"


def test_the_yam_pro_files_keep_the_pinned_sdk_from_its_group() -> None:
    assert export_constraints.groups() >= {"i2rt_yam_pro", "i2rt_yam_pro_ik"}
    for extra in ("i2rt_yam_pro", "i2rt_yam_pro_ik"):
        text = constraints.constraint_file(extra).read_text(encoding="utf-8")
        assert f"\n{I2RT_PIN}\n" in text
