import json
import subprocess
import sys
import textwrap

import pytest

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.registry import PORT_REGISTRY, get_ports, list_robots, load_adapter
from tests.sandbox import sandboxed_env


@pytest.mark.unit
def test_known_robots_have_ports():
    for name in [
        "unitree_go2", "i2rt_yam_pro_follower", "i2rt_yam_pro_leader",
        "hf_so101_follower", "lynxmotion_al5d", "softbank_pepper",
    ]:
        cmd, tel = get_ports(name)
        assert isinstance(cmd, int)
        assert isinstance(tel, int)
        assert cmd != tel

@pytest.mark.unit
def test_unknown_robot_raises():
    with pytest.raises(ValueError, match="Unknown robot"):
        get_ports("nonexistent_robot")

@pytest.mark.unit
def test_all_ports_unique():
    all_ports = [p for pair in PORT_REGISTRY.values() for p in pair]
    assert len(all_ports) == len(set(all_ports)), "Duplicate port detected in PORT_REGISTRY"

@pytest.mark.unit
def test_load_adapter_unknown_raises():
    with pytest.raises(ValueError, match="Unknown robot"):
        load_adapter("nonexistent_robot")

@pytest.mark.unit
def test_load_adapter_returns_registered_class(switch_env):
    from monorobot.hal.adapters.unitree_go2 import Go2Adapter

    switch_env(MONOROBOT_SIM_ONLY=None)
    adapter = load_adapter("unitree_go2", host="192.168.123.161")
    assert isinstance(adapter, Go2Adapter)

@pytest.mark.unit
def test_list_robots_includes_known():
    robots = list_robots()
    assert "unitree_go2" in robots
    assert "i2rt_yam_pro_follower" in robots
    assert "i2rt_yam_pro_leader" in robots

@pytest.mark.unit
@pytest.mark.parametrize("role", ["follower", "leader"])
def test_yam_role_loads_its_actual_adapter_without_connecting(role, switch_env):
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter, YAMProLeaderAdapter

    switch_env(MONOROBOT_SIM_ONLY=None)
    expected = YAMProFollowerAdapter if role == "follower" else YAMProLeaderAdapter
    adapter = load_adapter(f"i2rt_yam_pro_{role}", channel="can0" if role == "follower" else "can1")
    assert type(adapter) is expected
    assert not adapter.is_connected()

@pytest.mark.unit
def test_yam_requires_an_explicit_role():
    assert "i2rt_yam_pro" not in list_robots()
    with pytest.raises(ValueError, match="Unknown robot"):
        load_adapter("i2rt_yam_pro")
    with pytest.raises(ValueError, match="Unknown robot"):
        get_ports("i2rt_yam_pro")



# The sim-only interlock. tests/conftest.py sets MONOROBOT_SIM_ONLY=1 for every test here.

REFUSED = {
    "hf_so101_follower": "usb", "hf_so101_leader": "usb", "lynxmotion_al5d": "usb", "irobot_create2": "usb",
    "i2rt_yam_pro_follower": "can", "i2rt_yam_pro_leader": "can",
    "unitree_go2": "network", "softbank_pepper": "network",
}
CONNECT_WORDS = {"usb": "opens a USB serial port", "can": "drives a CAN bus", "network": "connects over the network"}
SIMULATED = ("sim_so101_follower", "sim_so101_leader")
# Every row of the table, today's and any added later: each one that is not simulated is refused the same way.
NOT_SIMULATED = {rt.slug: rt.connect for rt in ROBOT_TYPES.values() if not rt.simulated}
EVERY_SIMULATED = tuple(rt.slug for rt in ROBOT_TYPES.values() if rt.simulated)


def _adapter_package(slug: str) -> str:
    from monorobot.hal import registry

    return registry._BUILTIN_PACKAGES[slug]


def _imported_from(package: str) -> list[str]:
    return sorted(m for m in sys.modules if m == package or m.startswith(package + "."))


def _forget(monkeypatch, package: str) -> None:
    """Removes ``package`` from sys.modules and the class cache until the test ends."""
    from monorobot.hal import registry

    for name in _imported_from(package):
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(registry, "_RESOLVED_CLASSES", {})


def _own_registry(monkeypatch) -> None:
    from monorobot.hal import registry

    monkeypatch.setattr(registry, "_ADAPTER_MAP", dict(registry._ADAPTER_MAP))
    monkeypatch.setattr(registry, "PORT_REGISTRY", dict(registry.PORT_REGISTRY))
    monkeypatch.setattr(registry, "_RESOLVED_CLASSES", dict(registry._RESOLVED_CLASSES))


@pytest.mark.unit
def test_every_type_that_is_not_simulated_is_listed_here():
    from monorobot.detect.types import all_types

    assert REFUSED.items() <= {rt.slug: rt.connect for rt in all_types() if not rt.simulated}.items()
    assert set(SIMULATED) <= {rt.slug for rt in all_types() if rt.simulated}
    assert set(REFUSED.values()) == {"usb", "can", "network"}


@pytest.mark.unit
@pytest.mark.parametrize("slug", sorted(NOT_SIMULATED))
@pytest.mark.parametrize("isolate", [False, True])
def test_under_the_interlock_a_robot_that_is_not_simulated_is_never_built(slug, isolate, monkeypatch):
    from monorobot.hal import registry
    from monorobot.hal.supervisor import AdapterSupervisor

    built = []
    monkeypatch.setattr(registry, "_load_class", lambda name: lambda **kw: built.append((name, kw)))
    monkeypatch.setattr(AdapterSupervisor, "start", lambda self: built.append(("spawned", self.robot_name)))
    words = CONNECT_WORDS[NOT_SIMULATED[slug]]
    with pytest.raises(
        registry.SimOnlyError,
        match=f"^{slug} is not a simulated robot: it {words}, and MONOROBOT_SIM_ONLY=1 is set, "
              "so only simulated robots are loaded$",
    ):
        load_adapter(slug, isolate=isolate, port="/dev/ttyACM0", channel="can0", ip="192.0.2.1")
    assert built == []


@pytest.mark.unit
@pytest.mark.parametrize("slug", sorted(NOT_SIMULATED))
def test_a_refused_types_adapter_module_is_never_imported(slug, monkeypatch):
    from monorobot.hal import registry

    package = _adapter_package(slug)
    _forget(monkeypatch, package)
    for isolate in (False, True):
        with pytest.raises(registry.SimOnlyError):
            load_adapter(slug, isolate=isolate)
    assert _imported_from(package) == []


@pytest.mark.unit
def test_in_a_fresh_process_the_go2_and_the_yam_pro_are_refused_before_their_modules_load(child_home):
    code = textwrap.dedent("""
        import json, sys
        from monorobot.hal.registry import SimOnlyError, load_adapter
        out = {}
        for slug in sys.argv[1:]:
            try:
                load_adapter(slug)
                out[slug] = "loaded"
            except SimOnlyError:
                out[slug] = "refused"
        out["imported"] = sorted(m for m in sys.modules if m.startswith("monorobot.hal.adapters."))
        print(json.dumps(out))
    """)
    slugs = ["unitree_go2", "i2rt_yam_pro_follower", "i2rt_yam_pro_leader", "softbank_pepper"]
    proc = subprocess.run(
        [sys.executable, "-c", code, *slugs],
        env=sandboxed_env(child_home, MONOROBOT_SIM_ONLY="1"), cwd=child_home,
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == {**dict.fromkeys(slugs, "refused"), "imported": []}


@pytest.mark.unit
def test_under_the_interlock_a_simulated_arm_and_an_apps_own_adapter_still_load(tmp_path):
    from examples.custom_robot.fake_arm import FakeArm

    leader = load_adapter("sim_so101_leader", robot_id="sim-leader-1", state_dir=str(tmp_path))
    assert type(leader).__name__ == "SimSO101LeaderAdapter"
    follower = load_adapter("sim_so101_follower", robot_id="sim-follower-1", state_dir=str(tmp_path))
    assert type(follower).__name__ == "SimSO101FollowerAdapter"
    assert isinstance(load_adapter("fake_arm"), FakeArm)


@pytest.mark.unit
def test_under_the_interlock_an_apps_registration_of_a_built_in_adapter_by_path_is_refused(monkeypatch):
    from monorobot.hal import registry

    package = _adapter_package("unitree_go2")
    _forget(monkeypatch, package)
    _own_registry(monkeypatch)
    registry.register_adapter("my_dog", f"{package}.Go2Adapter", cmd_port=6401, tel_port=6402)
    with pytest.raises(
        registry.SimOnlyError,
        match=r"^my_dog is not a simulated robot \(it loads unitree_go2's adapter\): it connects over the network",
    ):
        load_adapter("my_dog")
    assert _imported_from(package) == []


@pytest.mark.unit
def test_under_the_interlock_an_apps_class_made_from_a_built_in_adapter_is_refused(monkeypatch, tmp_path):
    from monorobot.hal import registry
    from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter
    from monorobot.hal.adapters.sim_so101 import SimSO101LeaderAdapter

    class MyYam(YAMProFollowerAdapter):
        pass

    class MySimLeader(SimSO101LeaderAdapter):
        pass

    _own_registry(monkeypatch)
    registry.register_adapter("my_yam", MyYam, cmd_port=6403, tel_port=6404)
    registry.register_adapter("my_sim_leader", MySimLeader, cmd_port=6405, tel_port=6406)
    with pytest.raises(
        registry.SimOnlyError,
        match=r"^my_yam is not a simulated robot \(it loads i2rt_yam_pro_\w+'s adapter\): it drives a CAN bus",
    ):
        load_adapter("my_yam")
    arm = load_adapter("my_sim_leader", robot_id="sim-leader-2", state_dir=str(tmp_path))
    assert type(arm) is MySimLeader


# An app's own module (on sys.path, not in a built-in package) whose adapter is made from a built-in one.
_APP_MODULE = '''\
"""An app's own adapter, made from {base}."""
from {package} import {base}

BUILT = []


class MyRobot({base}):
    def __init__(self, **kwargs):
        BUILT.append(kwargs)
        if {refuse_to_build}:
            raise RuntimeError("built past the interlock")     # never the real adapter's own set-up
        super().__init__(**kwargs)
'''

_BASE_SLUGS = {
    "YAMProFollowerAdapter": "i2rt_yam_pro_follower", "Go2Adapter": "unitree_go2",
    "SimSO101LeaderAdapter": "sim_so101_leader",
}


def _app_module(base: str, tag: str, tmp_path, monkeypatch, request):
    """Writes the app's module for ``base`` on ``sys.path`` and returns its name."""
    module = f"ras_l1_app_{base.lower()}_{tag}"
    slug = _BASE_SLUGS[base]
    source = _APP_MODULE.format(package=_adapter_package(slug), base=base, refuse_to_build=slug not in SIMULATED)
    (tmp_path / f"{module}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    request.addfinalizer(lambda: sys.modules.pop(module, None))
    return module


@pytest.mark.unit
@pytest.mark.parametrize(("base", "behind", "words"), [
    ("YAMProFollowerAdapter", r"i2rt_yam_pro_\w+", "drives a CAN bus"),
    ("Go2Adapter", "unitree_go2", "connects over the network"),
])
@pytest.mark.parametrize("isolate", [False, True])
def test_under_the_interlock_an_apps_class_made_from_a_built_in_adapter_and_registered_by_path_is_refused(
    base, behind, words, isolate, monkeypatch, tmp_path, request,
):
    from monorobot.hal import registry
    from monorobot.hal.supervisor import AdapterSupervisor

    module = _app_module(base, "isolated" if isolate else "here", tmp_path, monkeypatch, request)
    _own_registry(monkeypatch)
    spawned = []

    def start(self):
        spawned.append(self.robot_name)
        raise RuntimeError("a driver process started past the interlock")

    monkeypatch.setattr(AdapterSupervisor, "start", start)

    registry.register_adapter("my_robot", f"{module}.MyRobot", cmd_port=6411, tel_port=6412)
    assert "my_robot" not in registry._RESOLVED_CLASSES
    with pytest.raises(
        registry.SimOnlyError,
        match=rf"^my_robot is not a simulated robot \(it loads {behind}'s adapter\): it {words}, "
              "and MONOROBOT_SIM_ONLY=1 is set",
    ):
        load_adapter("my_robot", isolate=isolate)
    app = sys.modules[module]
    assert app.BUILT == [] and spawned == []
    with pytest.raises(registry.SimOnlyError):                     # again, with the class now resolved
        load_adapter("my_robot", isolate=isolate)
    assert app.BUILT == [] and spawned == []


@pytest.mark.unit
def test_under_the_interlock_an_apps_class_made_from_the_simulated_leader_and_registered_by_path_loads(
    monkeypatch, tmp_path, request,
):
    from monorobot.hal import registry

    module = _app_module("SimSO101LeaderAdapter", "here", tmp_path, monkeypatch, request)
    _own_registry(monkeypatch)
    registry.register_adapter("my_sim_leader", f"{module}.MyRobot", cmd_port=6413, tel_port=6414)
    arm = load_adapter("my_sim_leader", robot_id="sim-leader-3", state_dir=str(tmp_path))
    assert type(arm).__name__ == "MyRobot" and len(sys.modules[module].BUILT) == 1


@pytest.mark.unit
def test_without_the_interlock_no_type_is_refused(switch_env):
    from monorobot.hal import registry

    switch_env(MONOROBOT_SIM_ONLY=None)
    for slug in [*NOT_SIMULATED, *EVERY_SIMULATED]:
        registry._check_sim_only(slug)


@pytest.mark.unit
def test_the_integration_stand_ins_claim_ports_of_their_own():
    """A clash between two files run in one session leaves the second stand-in unregistered."""
    import re
    from pathlib import Path

    claim = re.compile(r'register_adapter\(\s*"(\w+)",[^)]*?cmd_port=(\d+),\s*tel_port=(\d+)')
    claims = [(path.name, name, int(cmd), int(tel))
              for path in sorted((Path(__file__).parents[1] / "integration").glob("*.py"))
              for name, cmd, tel in claim.findall(path.read_text(encoding="utf-8"))]
    stand_ins = {name for _file, name, _cmd, _tel in claims}
    # The engine's own robots, leaving out any stand-in an earlier test of this session already registered.
    taken = {port: name for name, ports in PORT_REGISTRY.items() if name not in stand_ins for port in ports}
    for file, name, cmd, tel in claims:
        for port in (cmd, tel):
            # One stand-in may register again under its own name (with ``override``), never on another's port.
            assert taken.get(port, name) == name, f"{file}: {name} takes port {port}, already {taken[port]}'s"
            taken[port] = name
    assert len(claims) >= 5
