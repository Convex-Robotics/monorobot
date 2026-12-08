"""``scripts/build_compiled_wheel.py``: the compiled engine wheel Robot App Store bundles, without engine source.

Compiling needs Cython and a C compiler, so these tests check the script's own decisions on small inputs.
``scripts/test_compiled_wheel.sh`` runs the whole suite against a real compiled wheel.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import types
import zipfile
from collections import Counter
from pathlib import Path

import pytest

from scripts import build_compiled_wheel as bcw

REPO_ROOT = Path(__file__).resolve().parents[2]
SUFFIX = ".cpython-312-darwin.so"
MAIN = b'import sys\n\n\ndef main():\n    return 0\n\n\nif __name__ == "__main__":\n    sys.exit(main())\n'


def _plain(**extra: bytes) -> dict[str, bytes]:
    """A plain wheel's package files: packages, modules, a launched one, the kept files and data."""
    files = {
        "monorobot/__init__.py": b'"""monorobot."""\n__version__ = "0.2.0"\n',
        "monorobot/__main__.py": b"from monorobot.cli.main import app\n",
        "monorobot/cli/__init__.py": b"",
        "monorobot/cli/main.py": b"app = None\n",
        "monorobot/cli/templates/app_template/main.py": b"from monorobot.sdk.app import App\n",
        "monorobot/cli/templates/app_template/robot.yaml": b"robot: {}\n",
        "monorobot/hal/__init__.py": b"",
        "monorobot/hal/server.py": b'if __name__ == "__main__":\n    print("try a driver")\n',
        "monorobot/packaging/__init__.py": b"",
        "monorobot/packaging/constraints/__init__.py": b"",
        "monorobot/packaging/constraints/constraints-base.txt": b"numpy==2.0.0\n",
    }
    for module in bcw.LAUNCHED:
        files[f"{module.replace('.', '/')}.py"] = MAIN
        package = module.rsplit(".", 1)[0].replace(".", "/")
        files.setdefault(f"{package}/__init__.py", b"")
    for module in bcw.PUBLIC_STUBS:
        base = module.replace(".", "/")
        if f"{base}/__init__.py" not in files:
            files.setdefault(f"{base}.py", b'"""A public module."""\n\n\ndef f(x: int = 1) -> int:\n    return x\n')
        parts = base.split("/")
        for i in range(2, len(parts)):
            files.setdefault("/".join(parts[:i]) + "/__init__.py", b"")
    files.update(extra)
    return files


def test_plan_compiles_the_modules_keeps_two_files_and_copies_the_data():
    todo = bcw.plan(_plain())
    assert "monorobot/__init__.py" in todo.compiled and "monorobot/cli/main.py" in todo.compiled
    assert "monorobot/hal/server.py" in todo.compiled, "a developer script is compiled like the rest"
    assert todo.kept == ["monorobot/__main__.py", "monorobot/cli/templates/app_template/main.py"]
    assert "monorobot/packaging/constraints/constraints-base.txt" in todo.data
    assert "monorobot/cli/templates/app_template/robot.yaml" in todo.data
    assert sorted(todo.launched) == sorted(bcw.LAUNCHED)


def test_the_unitree_sdk_copy_ships_as_source_since_cyclonedds_reads_its_annotations():
    copy = "monorobot/hal/adapters/unitree_sdk/"
    todo = bcw.plan(_plain(**{
        "monorobot/hal/adapters/__init__.py": b"",
        f"{copy}__init__.py": b"",
        f"{copy}unitree_sdk2py/idl/_String_.py": b"from dataclasses import dataclass\n",
        f"{copy}LICENSE": b"BSD-3-Clause\n",
    }))
    assert f"{copy}__init__.py" in todo.kept and f"{copy}unitree_sdk2py/idl/_String_.py" in todo.kept
    assert not [p for p in todo.compiled if p.startswith(copy)]
    assert f"{copy}LICENSE" in todo.data


def test_plan_refuses_a_python_m_module_nobody_decided_about():
    with pytest.raises(bcw.BuildError, match=r"monorobot\.cli\.tool has a __main__ block: add it to LAUNCHED"):
        bcw.plan(_plain(**{"monorobot/cli/tool.py": MAIN}))


def test_plan_refuses_a_launched_module_whose_block_is_not_sys_exit_main():
    launched = bcw.LAUNCHED[0].replace(".", "/") + ".py"
    with pytest.raises(bcw.BuildError, match="is not exactly sys.exit"):
        bcw.plan(_plain(**{launched: b'if __name__ == "__main__":\n    main()\n'}))


def test_plan_refuses_a_python_file_outside_the_modules_and_the_loaders_names():
    with pytest.raises(bcw.BuildError, match=r"monorobot/examples/demo\.py is a \.py outside the package's modules"):
        bcw.plan(_plain(**{"monorobot/examples/demo.py": b"print(1)\n"}))
    with pytest.raises(bcw.BuildError, match="takes a name the compiled engine's loader uses"):
        bcw.plan(_plain(**{"monorobot/_loader.py": b""}))


@pytest.mark.source_tree
def test_this_checkout_accounts_for_every_python_m_module_and_public_stub():
    files = {}
    for path in (REPO_ROOT / "monorobot").rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            files[path.relative_to(REPO_ROOT).as_posix()] = path.read_bytes()
    todo = bcw.plan(files)
    assert sorted(todo.launched) == sorted(bcw.LAUNCHED)
    spawned = set()
    for path, data in files.items():
        if path.endswith(".py"):
            text = data.decode("utf-8")
            spawned |= {m for m in bcw.LAUNCHED if f'"{m}"' in text}
    assert spawned == set(bcw.LAUNCHED), "every LAUNCHED module is named by a spawn site"


def test_modules_of_one_last_name_get_init_names_of_their_whole_dotted_name():
    adapters = ["monorobot.hal.adapters.ufactory_xarm.adapter", "monorobot.hal.adapters.franka_fr3.adapter"]
    assert [bcw.cython_init_name(m) for m in adapters] == ["adapter", "adapter"], "what Cython would export twice"
    assert [bcw.init_name(m) for m in adapters] == ["monorobot__hal__adapters__ufactory_xarm__adapter",
                                                    "monorobot__hal__adapters__franka_fr3__adapter"]
    assert bcw.shared_files(adapters) == [sorted(adapters)], "one file holds both"


def test_shared_files_never_put_two_modules_of_one_init_name_together():
    # The one way two modules get one init name: underscores next to a dot ("a_" + "__" + "b" == "a" + "__" + "_b").
    modules = ["monorobot.hal.base", "monorobot.devices.base", "monorobot.a_.b", "monorobot.a._b", "monorobot.hal",
               "monorobot.serve.video", "monorobot.video", "monorobot.units"]
    files = bcw.shared_files(modules)
    assert len(files) == 2, "as many files as the most common init name needs"
    for group in files:
        names = [bcw.init_name(m) for m in group]
        assert len(names) == len(set(names)), group
    assert sorted(m for g in files for m in g) == sorted(modules)
    assert bcw.shared_files(list(reversed(modules))) == files, "the same modules give the same files"
    sizes = [len(g) for g in files]
    assert max(sizes) - min(sizes) <= 1, "the files are even"


@pytest.mark.source_tree
def test_shared_files_of_this_checkout_are_as_few_as_its_names_allow():
    modules = [bcw.module_name(p.relative_to(REPO_ROOT).as_posix()) for p in (REPO_ROOT / "monorobot").rglob("*.py")
               if "templates" not in p.parts and p.name != "__main__.py"]
    modules = [m for m in modules if m != "monorobot"]
    assert max(Counter(bcw.cython_init_name(m) for m in modules).values()) > 1, "drivers share last names"
    assert all(bcw.init_name(m).isidentifier() for m in modules), "each init name is a C name"
    files = bcw.shared_files(modules)
    assert len(files) == 1, "one shared file, however many drivers: macOS checks each new file on its first load"


def test_the_init_function_is_renamed_on_its_two_lines_only():
    c = ("/* PyInit_adapter */\n"
         "__Pyx_PyMODINIT_FUNC PyInit_adapter(void) CYTHON_SMALL_CODE; /*proto*/\n"
         "__Pyx_PyMODINIT_FUNC PyInit_adapter(void)\n{ return PyModuleDef_Init(&__pyx_moduledef); }\n"
         "__Pyx_PyMODINIT_FUNC PyInit_adapter_more(void)\n"
         'static const char k[] = "PyInit_adapter";\n')
    module = "monorobot.hal.adapters.ufactory_xarm.adapter"
    out = bcw.rename_init(c, module)
    assert out.count("PyInit_monorobot__hal__adapters__ufactory_xarm__adapter(void)") == 2
    assert "/* PyInit_adapter */" in out and '"PyInit_adapter"' in out and "PyInit_adapter_more(void)" in out
    with pytest.raises(bcw.BuildError, match="0 lines"):
        bcw.rename_init(c, "monorobot.hal.adapters.ufactory_xarm.driver")


def test_the_loader_loads_a_module_by_its_init_name_and_gives_it_its_own_name(tmp_path: Path):
    namespace = {"__file__": str(tmp_path / "monorobot" / f"_loader{SUFFIX}"), "__name__": "monorobot._loader"}
    exec(compile(bcw.LOADER_SOURCE, "monorobot/_loader.py", "exec"), namespace)
    module = "monorobot.hal.adapters.ufactory_xarm.adapter"
    assert namespace["_init_name"](module) == bcw.init_name(module), "the loader and the compile agree"
    loads = []

    class Imp:
        @staticmethod
        def create_dynamic(load):
            loads.append(load)
            made = types.ModuleType(load.name)
            made.__package__ = load.parent
            return made

    namespace["_imp"] = Imp
    table = bcw.module_table([[module, "monorobot.hal"]], SUFFIX, [], ["monorobot.hal"])
    finder = namespace["CompiledEngineFinder"](table)
    for name in (module, "monorobot.hal"):
        spec = finder.find_spec(name)
        made = spec.loader.create_module(spec)
        assert loads[-1].name == bcw.init_name(name)
        assert loads[-1].origin == str(tmp_path / "monorobot" / "_engine" / f"engine-1{SUFFIX}")
        assert (made.__name__, made.__package__, made.__file__) == (name, spec.parent, spec.origin)
    assert loads[-1].submodule_search_locations == [str(tmp_path / "monorobot" / "hal")]


def test_the_table_says_which_file_and_whether_a_module_is_found_as_a_package():
    files = bcw.shared_files(["monorobot.hal", "monorobot.hal.subprocess_entry", "monorobot.units"])
    table = bcw.module_table(files, SUFFIX, ["monorobot.hal.subprocess_entry"], ["monorobot.hal"])
    assert table["schema"] == bcw.TABLE_SCHEMA
    assert table["files"] == [f"engine-1{SUFFIX}"]
    assert table["modules"] == {
        "monorobot.hal": [0, True],
        "monorobot.hal.subprocess_entry": [0, True],
        "monorobot.units": [0, False],
    }


def test_the_loader_finds_each_module_where_its_own_file_would_be(tmp_path: Path):
    namespace = {"__file__": str(tmp_path / "monorobot" / f"_loader{SUFFIX}"), "__name__": "monorobot._loader"}
    exec(compile(bcw.LOADER_SOURCE, "monorobot/_loader.py", "exec"), namespace)
    table = bcw.module_table([["monorobot.hal", "monorobot.hal.subprocess_entry", "monorobot.units"]], SUFFIX,
                             ["monorobot.hal.subprocess_entry"], ["monorobot.hal"])
    finder = namespace["CompiledEngineFinder"](table)
    here = tmp_path / "monorobot"
    units = finder.find_spec("monorobot.units")
    assert units.origin == str(here / f"units{SUFFIX}") and units.submodule_search_locations is None
    assert units.loader.is_package("monorobot.units") is False
    hal = finder.find_spec("monorobot.hal")
    assert hal.origin == str(here / "hal" / f"__init__{SUFFIX}")
    assert hal.submodule_search_locations == [str(here / "hal")]
    entry = finder.find_spec("monorobot.hal.subprocess_entry")
    assert entry.submodule_search_locations == [str(here / "hal" / "subprocess_entry")], "its launcher's folder"
    assert finder.find_spec("monorobot.other") is None and finder.find_spec("numpy") is None
    assert entry.loader.get_code("monorobot.hal.subprocess_entry") is None


def test_monorobot_init_gets_the_loader_after_its_own_lines():
    source = _plain()["monorobot/__init__.py"].decode() + bcw.INIT_TAIL
    lines = source.splitlines()
    assert lines[:2] == ['"""monorobot."""', '__version__ = "0.2.0"'], "its own lines keep their numbers"
    assert "_compiled_engine.install()" in lines
    ast.parse(source)


def test_a_stub_keeps_the_interface_and_drops_the_code():
    source = '''"""The module."""
from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from monorobot.hal.base import RobotBase
import logging
log = logging.getLogger(__name__)
LIMIT = 3.0
Pose = tuple[float, float, float]
SECRET_TABLE = {"a": 1, "b": 2}


class App:
    """An app."""
    rate_hz: float = 30.0
    _state: int = 0

    def run(self, robot: RobotBase, *, timeout_s: float = 5.0, name: str = "x", cb=print) -> int:
        """Runs it."""
        secret = robot.do_the_hidden_thing()
        return secret

    def _helper(self) -> None:
        pass

    @property
    def ready(self) -> bool:
        return True


def _private() -> None:
    pass


if __name__ == "__main__":
    App().run(None)
'''
    stub = bcw.stub_source(source, "monorobot.sdk.app")
    tree = ast.parse(stub)
    assert stub.startswith("# The public interface of monorobot.sdk.app")
    assert ast.get_docstring(tree) == "The module."
    assert "do_the_hidden_thing" not in stub and "secret" not in stub
    assert "_helper" not in stub and "_private" not in stub
    assert "def run(self, robot: RobotBase, *, timeout_s: float=5.0, name: str='x', cb=...) -> int:" in stub
    assert '"""Runs it."""' in stub
    assert "rate_hz: float = 30.0" in stub and "_state" not in stub, "a class's public fields stay"
    assert "@property" in stub and "def ready(self) -> bool:" in stub
    assert "from monorobot.hal.base import RobotBase" in stub and "if TYPE_CHECKING" not in stub
    assert "LIMIT = 3.0" in stub and "Pose = tuple[float, float, float]" in stub
    assert "SECRET_TABLE: Any" in stub and "log: Any" in stub, "not `= ...`, which a type checker reads as an ellipsis"
    assert "from typing import Any" in stub
    assert "__main__" not in stub


def test_a_dataclass_keeps_its_private_fields_since_they_are_its_constructors_arguments():
    source = (
        "from dataclasses import dataclass, field\n\n\n"
        "@dataclass(frozen=True)\nclass Pose:\n    x: float\n    _cache: dict = field(default_factory=dict)\n\n\n"
        "class Plain:\n    _cache: dict = {}\n"
    )
    stub = bcw.stub_source(source, "monorobot.sdk.motion")
    assert "@dataclass(frozen=True)" in stub and "_cache: dict = ..." in stub
    assert stub.count("_cache") == 1, "a plain class's private field goes"


def test_a_plain_attribute_of_a_dataclass_is_a_classvar_not_a_constructor_argument():
    source = (
        "import threading\nfrom dataclasses import dataclass\nfrom typing import NamedTuple\n\n\n"
        "@dataclass\nclass P:\n    x: float\n    LOCK = threading.Lock()\n    NAMES = sorted(['a'])\n"
        "    TITLE = 'p'\n\n\n"
        "class N(NamedTuple):\n    x: float\n    LOCK = threading.Lock()\n\n\n"
        "class Plain:\n    LOCK = threading.Lock()\n"
    )
    stub = bcw.stub_source(source, "monorobot.sdk.motion")
    tree = ast.parse(stub)
    body = {c.name: [ast.unparse(s) for s in c.body] for c in tree.body if isinstance(c, ast.ClassDef)}
    assert body["P"] == ["x: float", "LOCK: ClassVar[Any]", "NAMES: ClassVar[Any]", "TITLE = 'p'"], (
        "`LOCK: Any` would make P(1.0) miss two arguments")
    assert body["N"] == ["x: float"], "a NamedTuple's body holds only its fields"
    assert body["Plain"] == ["LOCK: Any"]
    assert "from typing import Any, ClassVar" in stub


def test_an_attribute_init_sets_that_a_base_declares_is_left_to_the_base():
    base = (
        "from typing import ClassVar\n\n\n"
        "class Follower:\n    ARM: ClassVar[int] = 1\n\n"
        "    def __init__(self, name: str) -> None:\n        self.name = name\n"
    )
    shared = (
        "from monorobot.hal.adapters.arm.follower import Follower\n\n\n"
        "class Local(Follower):\n    pass\n\n\n"
        "class SharedStop(Local):\n"
        "    def __init__(self, *, arm: int, label: str) -> None:\n"
        "        self.ARM = arm  # type: ignore[misc]\n        self.name = label\n        self.label = label\n"
        "        super().__init__(label)\n"
    )
    index = bcw.ClassIndex({"monorobot.hal.adapters.arm.follower": (base, False),
                            "monorobot.hal.adapters.arm.bimanual": (shared, False)})
    stub = bcw.stub_source(shared, "monorobot.hal.adapters.arm.bimanual", index=index)
    cls = next(n for n in ast.parse(stub).body if isinstance(n, ast.ClassDef) and n.name == "SharedStop")
    fields = [ast.unparse(s) for s in cls.body if isinstance(s, ast.AnnAssign)]
    assert fields == ["label: str"], "ARM stays the base's ClassVar, name its str"
    alone = bcw.stub_source(shared, "monorobot.hal.adapters.arm.bimanual")
    assert "ARM: int" in alone, "a base outside the index can't be seen"


DRIVER_SOURCE = '''"""Base classes."""
from abc import ABC, abstractmethod


class Robot(ABC):
    """Adapters implement ``_do_connect``."""

    def connect(self) -> bool:
        return self._do_connect()

    @abstractmethod
    def _do_connect(self) -> bool:
        """Open the connection."""

    def _bookkeeping(self) -> None:
        """Internal."""


class Device(ABC):
    def _require_connected(self) -> None:
        """Raise unless connected."""

    def _internal(self) -> None:
        pass


class Mixin:
    def _do_connect(self) -> bool:
        """The mixin's way."""
        return True

    def _helper(self) -> None:
        pass


class Arm(Mixin, Robot):
    def _require_connected(self) -> None:
        pass


class Camera(Device):
    def _require_connected(self) -> None:
        """Its own words."""
'''


def test_a_stub_keeps_the_protected_methods_drivers_call_or_override(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bcw, "SUBCLASS_API", {"monorobot.hal.toy": {"Device": ("_require_connected",)}})
    stub = bcw.stub_source(DRIVER_SOURCE, "monorobot.hal.toy")
    classes = {c.name: c for c in ast.parse(stub).body if isinstance(c, ast.ClassDef)}

    def methods(name: str) -> dict[str, str | None]:
        return {f.name: ast.get_docstring(f) for f in classes[name].body if isinstance(f, ast.FunctionDef)}

    assert methods("Robot") == {"connect": None, "_do_connect": "Open the connection."}, "an abstract hook stays"
    assert "@abstractmethod" in stub
    assert methods("Device") == {"_require_connected": "Raise unless connected."}, "a listed helper stays"
    assert methods("Mixin") == {"_do_connect": None}, "a mixin's method that fills a hook, bare"
    assert methods("Arm") == {}, "a robot's own _require_connected is not a hook of its bases"
    assert methods("Camera") == {"_require_connected": None}, "an override, a bare signature"
    for hidden in ("_bookkeeping", "_internal", "_helper", "Internal", "Its own words", "The mixin's way"):
        assert hidden not in stub, hidden


def test_a_stub_declares_the_attributes_init_sets():
    source = '''from __future__ import annotations
from monorobot.hal.base import RobotBase
from monorobot.sdk.app_config import AppConfig


class App:
    default_rate_hz: float = 60.0

    def __init__(self, config: AppConfig, label=None, *, name: str | None = None) -> None:
        from monorobot.proc import Handle
        self.config = config
        self.rate_hz: float = float(config.rate_hz or self.default_rate_hz)
        self.robot: RobotBase = None  # type: ignore[assignment]
        self.peers: dict[str, RobotBase] = {}
        self.tick = 0
        self.title = "app"
        self.label = label
        self.name = name or type(self).__name__
        self.handle: Handle | None = None
        self.default_rate_hz = 30.0
        self._secret_state = {"hidden": True}
        if config.rate_hz:
            self.limited = True
        try:
            self.later: int = 1
        except OSError:
            pass

        def callback() -> None:
            self.not_an_attribute = 1

    @property
    def ready(self) -> bool:
        return True

    def setup(self) -> None:
        self.from_setup = 1
'''
    stub = bcw.stub_source(source, "monorobot.sdk.app")
    tree = ast.parse(stub)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    fields = {n.target.id: ast.unparse(n.annotation) for n in cls.body if isinstance(n, ast.AnnAssign)}
    assert fields == {
        "config": "AppConfig", "rate_hz": "float", "robot": "RobotBase", "peers": "dict[str, RobotBase]",
        "tick": "int", "title": "str", "label": "Any", "name": "str", "handle": "Any", "limited": "bool",
        "later": "int", "default_rate_hz": "float",
    }, "each from its annotation, its argument's or its literal's; a name only __init__ imports is Any"
    assert "default_rate_hz: float = 60.0" in stub and stub.count("default_rate_hz") == 1, "a class field stays as is"
    for hidden in ("_secret_state", "not_an_attribute", "from_setup", "monorobot.proc", "Handle"):
        assert hidden not in stub, hidden
    assert stub.count("ready") == 1, "a property is not declared again"
    assert "from typing import Any" in stub


def test_a_stub_imports_only_what_its_public_names_use():
    source = '''"""A driver."""
from __future__ import annotations
import logging
import time
from typing import Any, TypeVar
import numpy as np
from monorobot.hal.adapters.hf_so101.common import _plan_move, _stream_plan, Calibration
from monorobot.hal.base import ArmRobot, LeaderArm
from monorobot.proc import unblock_signals
from monorobot.sdk.api_keys import api_key

__all__ = ["Leader", "api_key"]
_T = TypeVar("_T")
_INTERNAL = {"x": 1}
log = logging.getLogger(__name__)


class _Cache:
    pass


class _Hidden:
    pass


def _helper() -> _Hidden:
    return _Hidden()


def _requires(fn):
    return fn


class Leader(LeaderArm):
    def __init__(self, cache: _Cache) -> None:
        unblock_signals()
        self._plan = _plan_move()

    @_requires
    def move(self, joints: np.ndarray, *, wait: _T) -> _T:
        time.sleep(1)
        return _stream_plan(joints)
'''
    stub = bcw.stub_source(source, "monorobot.hal.adapters.hf_so101.leader")
    for hidden in ("_plan_move", "_stream_plan", "Calibration", "ArmRobot", "unblock_signals", "monorobot.proc",
                   "_INTERNAL", "_Hidden", "_helper", "_requires", "import time", "__future__"):
        assert hidden not in stub, hidden
    assert "import numpy as np" in stub and "from monorobot.hal.base import LeaderArm" in stub
    assert "from monorobot.sdk.api_keys import api_key" in stub, "a name __all__ lists stays"
    assert "_T = TypeVar('_T')" in stub and "class _Cache:" in stub, "private names a public signature uses stay"
    assert "from typing import Any, TypeVar" in stub and "log: Any" in stub
    assert "def move(self, joints: np.ndarray, *, wait: _T) -> _T:" in stub


def test_a_package_stub_exports_its_public_imports_as_a_stub_must():
    source = "from monorobot.sdk.app import App\nfrom monorobot.sdk.robot import Robot, _wire\nimport logging\n"
    stub = bcw.stub_source(source, "monorobot.sdk", package=True)
    assert "from monorobot.sdk.app import App as App" in stub
    assert "from monorobot.sdk.robot import Robot as Robot" in stub and "_wire" not in stub
    assert "logging" not in stub
    module = bcw.stub_source(source, "monorobot.sdk.helpers")
    assert "import" not in module.split("\n", 1)[1], "a module that is not a package exports none of its imports"


def test_public_stubs_refuses_a_stub_that_imports_a_module_without_one():
    files = _plain(**{
        "monorobot/sdk/app.py": b"from monorobot.proc import Handle\n\n\ndef run(h: Handle) -> None:\n    pass\n",
        "monorobot/proc.py": b"class Handle: ...\n",
    })
    with pytest.raises(bcw.BuildError, match=r"monorobot\.proc \(from monorobot\.sdk\.app\)"):
        bcw.public_stubs(files)
    del files["monorobot/proc.py"]
    files["monorobot/sdk/app.py"] = b"from monorobot.hal.base import ArmRobot\n\n\ndef run(a: ArmRobot) -> None: ...\n"
    stubs = bcw.public_stubs(files)
    assert stubs[bcw.PY_TYPED] == b"", "PEP 561's marker: mypy reads an installed package's stubs only with it"
    assert set(stubs) == {bcw.PY_TYPED} | {bcw.stub_path(m, set(files)) for m in bcw.PUBLIC_STUBS}


@pytest.mark.source_tree
def test_the_public_sdk_stubs_of_this_checkout_parse_and_name_what_the_docs_import():
    stubs = {}
    for module in bcw.PUBLIC_STUBS:
        base = REPO_ROOT / module.replace(".", "/")
        path = base / "__init__.py" if (base / "__init__.py").exists() else base.with_suffix(".py")
        stubs[module] = bcw.stub_source(path.read_text(encoding="utf-8"), module)
        ast.parse(stubs[module])
    assert "\nclass App:" in stubs["monorobot.sdk.app"]
    assert "class TeleopBridge" in stubs["monorobot.sdk.teleop"]
    assert "class Module" in stubs["monorobot.sdk.module"] and "class StreamingModule" in stubs["monorobot.sdk.module"]
    assert "class RobotBase" in stubs["monorobot.hal.base"] and "class ArmRobot" in stubs["monorobot.hal.base"]
    assert "def load_adapter(" in stubs["monorobot.hal.registry"] and "def register_adapter(" in stubs[
        "monorobot.hal.registry"]
    assert "class SafetyViolation" in stubs["monorobot.hal.safety"]
    assert "TelemetryFrame" in stubs["monorobot.hal.protocol"]
    assert "class USBCamera" in stubs["monorobot.devices.camera.usb"]


# What an app is told to import: the template, the examples, the docs and the website's code samples, and the release
# notes' SDK modules. Each must have a stub, or an editor can't resolve it in the compiled engine.
APP_IMPORTS = """\
import monorobot
from monorobot.devices.camera import Camera, USBCamera
from monorobot.devices.camera.base import Camera as CameraBase
from monorobot.devices.microphone import Microphone, USBMicrophone
from monorobot.devices.speaker import Speaker, USBSpeaker
from monorobot.hal.adapters.hf_so101 import SO100FollowerAdapter, SO101FollowerAdapter, SO101LeaderAdapter
from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter, YAMProLeaderAdapter
from monorobot.hal.adapters.lynxmotion_al5d import AL5DAdapter
from monorobot.hal.base import ArmRobot, RobotBase
from monorobot.hal.capabilities import RobotCapabilities
from monorobot.hal.protocol import TelemetryFrame
from monorobot.hal.registry import RegistrationError, load_adapter, register_adapter
from monorobot.hal.safety import SafetyViolation
from monorobot.sdk import MissingApiKey, Robot, api_key, api_key_provider
from monorobot.sdk.app import App
from monorobot.sdk.inbox import Inbox, Message
from monorobot.sdk.kinematics.al5d import AL5DPose, Unreachable, al5d_fk, al5d_ik
from monorobot.sdk.kinematics.so101 import PlanError, SO101Planner
from monorobot.sdk.models import Budget, ModelClient, ModelError
from monorobot.sdk.module import Module, StreamingModule
from monorobot.sdk.motion import MotionRunner, Segment, send_tick
from monorobot.sdk.teleop import TeleopBridge
from monorobot.sdk.testing.openrouter import StandIn

version: str = monorobot.__version__
"""


def _repo_files() -> dict[str, bytes]:
    return {p.relative_to(REPO_ROOT).as_posix(): p.read_bytes() for p in (REPO_ROOT / "monorobot").rglob("*.py")
            if "__pycache__" not in p.parts}


def _engine_imports(text: str) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names if a.name.split(".")[0] == "monorobot"}
        elif isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").split(".")[0] == "monorobot":
            found.add(node.module)
    return found


@pytest.mark.source_tree
def test_every_module_an_app_is_told_to_import_has_a_stub():
    told = _engine_imports(APP_IMPORTS)
    for path in [REPO_ROOT / "monorobot/cli/templates/app_template/main.py", *(REPO_ROOT / "examples").rglob("*.py")]:
        told |= _engine_imports(path.read_text(encoding="utf-8"))
    for path in [*(REPO_ROOT / "docs").rglob("*.md"), REPO_ROOT / "README.md"]:
        for block in re.findall(r"```python[^\n]*\n(.*?)```", path.read_text(encoding="utf-8"), re.S):
            try:
                told |= _engine_imports(block)
            except SyntaxError:
                pass
    assert told - set(bcw.PUBLIC_STUBS) == set()


@pytest.mark.source_tree
def test_the_stubs_of_this_checkout_import_only_stubbed_modules_and_names_they_define():
    files = _repo_files()
    stubs = bcw.public_stubs(files)
    names = set(files)
    bound: dict[str, set[str]] = {}
    for module in bcw.PUBLIC_STUBS:
        tree = ast.parse(stubs[bcw.stub_path(module, names)])
        bound[module] = {n for stmt in tree.body for n in bcw._bound_names(stmt)}
    for module in bcw.PUBLIC_STUBS:
        text = stubs[bcw.stub_path(module, names)].decode()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("monorobot"):
                for alias in node.names:
                    assert alias.name in bound[node.module] or f"{node.module}.{alias.name}" in bound, (
                        f"{module} imports {alias.name} from {node.module}, whose stub has no such name")
                    assert not alias.name.startswith("_"), f"{module} imports the private {alias.name}"
    sdk = stubs["monorobot/sdk/__init__.pyi"].decode()
    assert "api_key" in sdk and "from monorobot.sdk.api_keys import" in sdk
    app = stubs["monorobot/sdk/app.pyi"].decode()
    for field in ("config: AppConfig", "rate_hz: float", "robot: RobotBase", "peers: dict[str, RobotBase]",
                  "tick: int"):
        assert f"\n    {field}\n" in app, field
    assert "monorobot.proc" not in app and "rpc_protocol" not in app, "imports only its bodies used"
    assert "\n    name: str\n" in stubs["monorobot/sdk/module.pyi"].decode()
    leader = stubs["monorobot/hal/adapters/hf_so101/leader.pyi"].decode()
    assert "_plan_move" not in leader and "_stream_plan" not in leader
    bimanual = ast.parse(stubs["monorobot/hal/adapters/hf_so101/bimanual.pyi"])
    shared = next(c for c in bimanual.body if isinstance(c, ast.ClassDef) and c.name == "SharedStopFollower")
    assert "ARM" not in ast.unparse(shared), "SO101FollowerAdapter's ClassVar, not an instance attribute again"


def _driver_sections(source: str) -> dict[str, set[str]]:
    """By class: the protected names its "for drivers" section binds (from that comment to the next one)."""
    lines = source.splitlines()
    found: dict[str, set[str]] = {}
    for cls in ast.parse(source).body:
        if not isinstance(cls, ast.ClassDef):
            continue
        marks = [i + 1 for i in range(cls.lineno, cls.end_lineno or cls.lineno) if lines[i].strip().startswith("# ---")]
        for start, end in zip(marks, [*marks[1:], (cls.end_lineno or 0) + 1]):
            if lines[start - 1].rstrip().endswith("for drivers"):
                found.setdefault(cls.name, set()).update(
                    name for stmt in cls.body if start < stmt.lineno < end for name in bcw._bound_names(stmt)
                    if bcw._private(name))
    return found


@pytest.mark.source_tree
def test_subclass_api_names_real_methods_and_every_for_drivers_helper():
    for module, classes in bcw.SUBCLASS_API.items():
        tree = ast.parse((REPO_ROOT / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8"))
        defined = {c.name: {n for s in c.body for n in bcw._bound_names(s)} for c in tree.body
                   if isinstance(c, ast.ClassDef)}
        for cls, names in classes.items():
            assert set(names) <= defined.get(cls, set()), f"{module}.{cls} has no {set(names) - defined[cls]}"
    sections = _driver_sections((REPO_ROOT / "monorobot/hal/base.py").read_text(encoding="utf-8"))
    assert sections, "hal/base.py marks the helpers it gives drivers"
    stub = ast.parse(bcw.stub_source((REPO_ROOT / "monorobot/hal/base.py").read_text(encoding="utf-8"),
                                     "monorobot.hal.base"))
    kept = {c.name: {n for s in c.body for n in bcw._bound_names(s)} for c in stub.body if isinstance(c, ast.ClassDef)}
    for cls, names in sections.items():
        assert names <= kept[cls], f"{cls}'s stub lacks its drivers' helpers {names - kept[cls]}: add to SUBCLASS_API"


# The examples' own type errors, which mypy reports against the engine's source too, except the last two: the stubs
# leave out Module._is_setup and _framework_teardown, App's bookkeeping that scene_analyzer.py reaches into.
EXAMPLE_ERRORS = {
    ("examples/apps/vla_deploy_demo/main.py", '"Device" has no attribute "latest_frame"'),
    ("examples/apps/vla_deploy_demo/main.py", '"RobotBase" has no attribute "move_joints"'),
    ("examples/custom_robot/fake_arm.py", '"RobotBase" has no attribute "move_joints"'),
    ("examples/custom_robot/fake_arm.py", '"RobotBase" has no attribute "move_to_home"'),
    ("examples/custom_robot/fake_arm.py", '"RobotBase" has no attribute "get_latest_telemetry"'),
    ("examples/custom_robot/fake_arm.py", '"Device" has no attribute "get_reading"'),
    ("examples/modules/scene_analyzer.py", '"MotionDetectorModule" has no attribute "_is_setup"'),
    ("examples/modules/scene_analyzer.py", '"FrameStatsModule" has no attribute "_framework_teardown"'),
}

# A driver's and a device's author: the protected helpers the base classes give them, and the public drivers built
# on those bases, none of them abstract to a type checker.
DRIVER_AUTHOR = """\
from typing import Any

import numpy as np

from monorobot.devices.camera import Camera
from monorobot.devices.camera.usb import USBCamera
from monorobot.hal.adapters.hf_so101 import SO100FollowerAdapter, SO101FollowerAdapter, SO101LeaderAdapter
from monorobot.hal.adapters.hf_so101.bimanual import SO101BimanualAdapter, SO101BimanualLeaderAdapter
from monorobot.hal.adapters.hf_so101.lekiwi import LeKiwiAdapter
from monorobot.hal.adapters.hf_so101.xlerobot import XLeRobotAdapter
from monorobot.hal.adapters.i2rt_yam_pro import YAMProFollowerAdapter, YAMProLeaderAdapter
from monorobot.hal.adapters.lynxmotion_al5d import AL5DAdapter
from monorobot.hal.base import HeadRobot, LeaderArm, MobileArmRobot, RobotBase


class MyCam(Camera):
    def get_frame(self) -> np.ndarray:
        self._require_connected()
        return np.zeros((1, 1, 3))


def lead(arm: LeaderArm) -> None:
    arm._require_position_control_mode()


def turn(head: HeadRobot, stops: int) -> bool:
    return head._wait(0.1, stops) and not head._stopped_since(stops)


def reach(base: MobileArmRobot) -> bool:
    return base._arm_move("reach", lambda stops: base._wait(0.1, stops))


def drivers(*a: Any, **k: Any) -> list[RobotBase]:
    return [SO100FollowerAdapter(*a, **k), SO101FollowerAdapter(*a, **k), SO101LeaderAdapter(*a, **k),
            SO101BimanualAdapter(*a, **k), SO101BimanualLeaderAdapter(*a, **k), LeKiwiAdapter(*a, **k),
            XLeRobotAdapter(*a, **k), YAMProFollowerAdapter(*a, **k), YAMProLeaderAdapter(*a, **k),
            AL5DAdapter(*a, **k)]


def camera(*a: Any, **k: Any) -> Camera:
    return USBCamera(*a, **k)
"""
MYPY_CONFIG = """\
[mypy]
python_version = 3.12
ignore_missing_imports = True
warn_unused_configs = True

[mypy-monorobot,monorobot.*]
ignore_missing_imports = False
"""


def _stub_only_python(tmp_path: Path) -> Path:
    """A Python whose site-packages holds the generated stubs and py.typed, and no engine module."""
    import sys
    import venv

    env = tmp_path / "engine"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(env)
    python = env / "bin" / "python"
    site = Path(subprocess.run([str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                               capture_output=True, text=True, check=True).stdout.strip())
    for path, data in bcw.public_stubs(_repo_files()).items():
        (site / path).parent.mkdir(parents=True, exist_ok=True)
        (site / path).write_bytes(data)
    assert not list(site.rglob("*.py")) and sys.prefix != str(env)
    found = subprocess.run([str(python), "-I", "-c", "import monorobot.sdk.app"], capture_output=True, text=True,
                           cwd=tmp_path, check=False)
    assert "ModuleNotFoundError" in found.stderr, "no engine module, compiled or source, is on its path"
    return python


def _type_check(tmp_path: Path, python: Path, files: list[str]) -> list[tuple[str, str]]:
    import sys

    (tmp_path / "mypy.ini").write_text(MYPY_CONFIG, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MYPY", "PYTHONPATH"))}
    done = subprocess.run(
        [sys.executable, "-m", "mypy", "--config-file", str(tmp_path / "mypy.ini"), "--python-executable", str(python),
         "--no-incremental", "--explicit-package-bases", "--cache-dir", str(tmp_path / "cache"), "--no-pretty",
         "--hide-error-context", "--show-error-codes", "--no-error-summary", *files],
        cwd=tmp_path / "app", capture_output=True, text=True, env=env, timeout=300, check=False,
    )
    errors = re.findall(r"^(\S+?):\d+: error: (.*?)(?:  \[[a-z-]+\])?$", done.stdout, re.M)
    assert done.returncode in (0, 1) and (errors or done.returncode == 0), done.stdout + done.stderr
    return [(path, message.split(";")[0]) for path, message in errors]


@pytest.mark.source_tree
def test_the_template_and_the_examples_type_check_against_the_stubs_alone(tmp_path: Path):
    pytest.importorskip("mypy", reason="mypy is in the dev extra")
    python = _stub_only_python(tmp_path)
    app = tmp_path / "app"
    shutil.copytree(REPO_ROOT / "examples", app / "examples")
    shutil.copy(REPO_ROOT / "monorobot/cli/templates/app_template/main.py", app / "main.py")
    (app / "app_imports.py").write_text(APP_IMPORTS, encoding="utf-8")
    (app / "driver_author.py").write_text(DRIVER_AUTHOR, encoding="utf-8")
    examples = sorted(p.relative_to(app).as_posix() for p in (app / "examples").rglob("*.py"))

    assert _type_check(tmp_path, python, ["main.py", "app_imports.py", "driver_author.py"]) == [], (
        "the template, every import, and a driver's author's protected helpers")
    errors = set(_type_check(tmp_path, python, examples))
    assert errors == EXAMPLE_ERRORS


@pytest.mark.source_tree
def test_without_py_typed_mypy_reads_none_of_the_stubs(tmp_path: Path):
    pytest.importorskip("mypy", reason="mypy is in the dev extra")
    python = _stub_only_python(tmp_path)
    site = next((tmp_path / "engine").rglob("site-packages"))
    (site / bcw.PY_TYPED).unlink()
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "main.py").write_text("from monorobot.sdk.app import App\n", encoding="utf-8")
    assert _type_check(tmp_path, python, ["main.py"]) == [
        ("main.py", 'Skipping analyzing "monorobot.sdk.app": module is installed, but missing library stubs or '
                    "py.typed marker")]


def _compiled(**change: bytes | None) -> dict[str, bytes]:
    """A compiled wheel's files that pass every check, but RECORD (write_wheel adds it)."""
    groups = bcw.shared_files(["monorobot.cli", "monorobot.cli.main", *bcw.LAUNCHED,
                               *(m for m in bcw.PUBLIC_STUBS if m != "monorobot")])
    packages = [m for m in bcw.PUBLIC_STUBS if m != "monorobot" and m.count(".") < 2] + ["monorobot.cli"]
    packages += ["monorobot.devices.camera", "monorobot.devices.microphone", "monorobot.devices.speaker",
                 "monorobot.hal.adapters", "monorobot.hal.adapters.hf_so101", "monorobot.hal.adapters.i2rt_yam_pro",
                 "monorobot.hal.adapters.lynxmotion_al5d", "monorobot.sdk.kinematics", "monorobot.sdk.testing"]
    packages = [p for p in packages if p in {m for g in groups for m in g}]
    table = bcw.module_table(groups, SUFFIX, bcw.LAUNCHED, packages)
    files: dict[str, bytes] = {
        f"monorobot/__init__{SUFFIX}": b"\xcf\xfa\xed\xfe an extension",
        f"monorobot/_loader{SUFFIX}": b"\xcf\xfa\xed\xfe an extension",
        bcw.TABLE: json.dumps(table).encode(),
        "monorobot/__main__.py": b"from monorobot.cli.main import app\n",
        "monorobot/cli/templates/app_template/main.py": b"from monorobot.sdk.app import App\n",
        "monorobot/packaging/constraints/constraints-base.txt": b"numpy==2.0.0\n",
        "monorobot-0.2.0.dist-info/METADATA": b"Name: monorobot\nVersion: 0.2.0\n",
        "monorobot-0.2.0.dist-info/WHEEL": bcw.wheel_metadata("cp312-cp312-macosx_11_0_arm64", "test"),
    }
    for name in table["files"]:
        files[f"{bcw.SHARED_FOLDER}/{name}"] = b"\xcf\xfa\xed\xfe a shared file"
    for module in bcw.LAUNCHED:
        files[f"{module.replace('.', '/')}/__main__.py"] = bcw.launcher_text(module).encode()
    for module in bcw.PUBLIC_STUBS:
        files[bcw._stub_in_wheel(module, table)] = b"def f() -> None: ...\n"
    files[bcw.PY_TYPED] = b""
    for name, data in change.items():
        if data is None:
            files.pop(name, None)
        else:
            files[name] = data
    return files


def _wheel(tmp_path: Path, files: dict[str, bytes], name: str = "monorobot-0.2.0-cp312-cp312-macosx_11_0_arm64.whl"):
    dest = tmp_path / name
    bcw.write_wheel(dest, files, info_dir="monorobot-0.2.0.dist-info", date_time=(2026, 10, 30, 0, 0, 0))
    return dest


def _results(path: Path, **kwargs) -> dict[str, bcw.Result]:
    return {r.name: r for r in bcw.verify(path, **kwargs)}


def test_a_good_compiled_wheel_passes_every_check(tmp_path: Path):
    results = _results(_wheel(tmp_path, _compiled()))
    assert all(r.ok for r in results.values()), [r.line() for r in results.values()]
    assert results["no engine source"].text == "only 2 kept .py files and 4 launchers"
    assert results["stubs"].text == f"{len(bcw.PUBLIC_STUBS)} stubs, the public SDK's, and {bcw.PY_TYPED}"


def test_the_wheel_is_the_same_for_the_same_files(tmp_path: Path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one = _wheel(tmp_path / "a", _compiled())
    two = _wheel(tmp_path / "b", dict(reversed(list(_compiled().items()))))
    assert one.read_bytes() == two.read_bytes()
    with zipfile.ZipFile(one) as zf:
        names = zf.namelist()
        assert names[-1] == "monorobot-0.2.0.dist-info/RECORD"
        assert zf.getinfo(f"monorobot/__init__{SUFFIX}").external_attr >> 16 == 0o100755


@pytest.mark.parametrize(("change", "check", "named"), [
    ({"monorobot/hal/base.py": b"class RobotBase: ...\n"}, "no engine source", "monorobot/hal/base.py"),
    ({"monorobot/hal/proxy.c": b"/* C */"}, "no engine source", "monorobot/hal/proxy.c"),
    ({"monorobot/hal/__pycache__/base.cpython-312.pyc": b"x"}, "no engine source", "base.cpython-312.pyc"),
    ({"monorobot/video/encode/__main__.py": b"import os\nos.system('x')\n"}, "no engine source",
     "monorobot/video/encode/__main__.py"),
    ({"monorobot/serve/api.pyi": b"def secret() -> None: ...\n"}, "stubs", "monorobot/serve/api.pyi"),
    ({"monorobot/sdk/app.pyi": None}, "stubs", "monorobot/sdk/app.pyi"),
    ({"monorobot/py.typed": None}, "stubs", "no monorobot/py.typed"),
    ({f"monorobot/serve/api{SUFFIX}": b"\xcf\xfa\xed\xfe"}, "extensions", f"monorobot/serve/api{SUFFIX}"),
    ({f"{bcw.SHARED_FOLDER}/engine-1{SUFFIX}": None}, "extensions", f"engine-1{SUFFIX}"),
    ({bcw.TABLE: None}, "extensions", bcw.TABLE),
])
def test_each_fault_fails_its_check_and_names_it(tmp_path: Path, change: dict, check: str, named: str):
    result = _results(_wheel(tmp_path, _compiled(**change)))[check]
    assert not result.ok
    assert named in result.text


def test_a_binary_that_names_the_build_folder_or_a_home_folder_fails(tmp_path: Path):
    files = _compiled(**{f"monorobot/__init__{SUFFIX}": b"\xcf\xfa\xed\xfe /Users/someone/work/x"})
    result = _results(_wheel(tmp_path, files), forbidden=["/Users/someone"])["no build paths"]
    assert not result.ok and "/Users/someone" in result.text


def test_a_plain_wheel_name_or_a_wrong_tag_fails(tmp_path: Path):
    plain = _results(_wheel(tmp_path, _compiled(), name="monorobot-0.2.0-py3-none-any.whl"))
    assert not plain["name"].ok


def test_every_module_of_the_plain_wheel_must_be_in_the_compiled_one(tmp_path: Path):
    plain = {"monorobot/__init__.py": b"", "monorobot/cli/__init__.py": b"", "monorobot/cli/main.py": b"",
             "monorobot/cli/lost.py": b""}
    result = _results(_wheel(tmp_path, _compiled()), plain=plain)["extensions"]
    assert not result.ok and "monorobot.cli.lost" in result.text


def test_record_problems_names_each_changed_file(tmp_path: Path):
    path = _wheel(tmp_path, _compiled())
    files, _ = bcw.read_wheel(path)
    files["monorobot/__main__.py"] = b"changed\n"
    files["monorobot/added.py"] = b"x = 1\n"
    problems = bcw.record_problems(files, "monorobot-0.2.0.dist-info")
    assert "monorobot/__main__.py differs from RECORD" in problems
    assert "monorobot/added.py not in RECORD" in problems


def test_the_test_runner_script_parses():
    script = REPO_ROOT / "scripts" / "test_compiled_wheel.sh"
    assert os.access(script, os.X_OK)
    assert os.system(f"bash -n '{script}'") == 0
