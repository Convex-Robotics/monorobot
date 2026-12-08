#!/usr/bin/env python3
"""Build the compiled engine wheel that Robot App Store bundles: no engine module as Python source.

Needs uv, a Python 3.12 and a C compiler. Exits 0 when every check passed, 1 when one failed, 2 when it could not run.
"""

from __future__ import annotations

import argparse
import ast
import base64
import calendar
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKAGE = "monorobot"
PYTHON_MINOR = (3, 12)
CPYTHON_TAG = "cp312"

KEPT_SOURCE = {
    "monorobot/__main__.py": "python -m monorobot runs it; it only imports the compiled command line",
    "monorobot/cli/templates/app_template/main.py": "a template monorobot init copies into a new app, not engine code",
}

# cyclonedds builds each message type from its class annotations, which a compiled module no longer resolves.
KEPT_SOURCE_FOLDERS = {
    "monorobot/hal/adapters/unitree_sdk/": "the maker's BSD-3 SDK; cyclonedds reads its message annotations",
    "monorobot/hal/adapters/kinova_sdk/": "the maker's BSD-3 API; its message modules stay as the compiler wrote them",
}


def is_kept(path: str) -> bool:
    return path in KEPT_SOURCE or path.startswith(tuple(KEPT_SOURCE_FOLDERS))

# Modules the engine runs as `python -m`. `-m` needs a code object, which a compiled module has not got, so each
# becomes a package whose __main__.py is a launcher.
LAUNCHED = (
    "monorobot.hal.device_subprocess_entry",
    "monorobot.hal.subprocess_entry",
    "monorobot.video.encode",
    "monorobot.video.recorder",
)

DEVELOPER_SCRIPTS = {
    "monorobot.hal.server": "`python server.py <robot>`, a developer's way to try a driver without an app",
}

# Only these modules get a .pyi stub: every module an app imports, and every engine module those stubs import.
PUBLIC_STUBS = (
    "monorobot",
    "monorobot.devices",
    "monorobot.devices.base",
    "monorobot.devices.camera",
    "monorobot.devices.camera.base",
    "monorobot.devices.camera.usb",
    "monorobot.devices.microphone",
    "monorobot.devices.microphone.base",
    "monorobot.devices.microphone.usb",
    "monorobot.devices.speaker",
    "monorobot.devices.speaker.base",
    "monorobot.devices.speaker.usb",
    "monorobot.hal",
    "monorobot.hal.adapters",
    "monorobot.hal.adapters.hf_so101",
    "monorobot.hal.adapters.hf_so101.bimanual",
    "monorobot.hal.adapters.hf_so101.follower",
    "monorobot.hal.adapters.hf_so101.leader",
    "monorobot.hal.adapters.hf_so101.lekiwi",
    "monorobot.hal.adapters.hf_so101.so100",
    "monorobot.hal.adapters.hf_so101.xlerobot",
    "monorobot.hal.adapters.i2rt_yam_pro",
    "monorobot.hal.adapters.i2rt_yam_pro.common",
    "monorobot.hal.adapters.i2rt_yam_pro.follower",
    "monorobot.hal.adapters.i2rt_yam_pro.leader",
    "monorobot.hal.adapters.lynxmotion_al5d",
    "monorobot.hal.adapters.lynxmotion_al5d.adapter",
    "monorobot.hal.adapters.lynxmotion_al5d.kinematics",
    "monorobot.hal.base",
    "monorobot.hal.capabilities",
    "monorobot.hal.hold",
    "monorobot.hal.protocol",
    "monorobot.hal.registry",
    "monorobot.hal.safety",
    "monorobot.sdk",
    "monorobot.sdk.api_keys",
    "monorobot.sdk.app",
    "monorobot.sdk.app_config",
    "monorobot.sdk.bindings",
    "monorobot.sdk.camera",
    "monorobot.sdk.inbox",
    "monorobot.sdk.kinematics",
    "monorobot.sdk.kinematics.al5d",
    "monorobot.sdk.kinematics.so101",
    "monorobot.sdk.models",
    "monorobot.sdk.module",
    "monorobot.sdk.motion",
    "monorobot.sdk.robot",
    "monorobot.sdk.telemetry",
    "monorobot.sdk.teleop",
    "monorobot.sdk.testing",
    "monorobot.sdk.testing.openrouter",
)

# PEP 561's marker: without it mypy reads no stub of an installed package.
PY_TYPED = f"{PACKAGE}/py.typed"

# macOS checks every new native file on its first load (amfid, about 0.2 s a file), so all modules but
# monorobot/__init__ and the loader share as few extension files as their init names allow.
LOADER_MODULE = "monorobot._loader"
SHARED_FOLDER = "monorobot/_engine"
TABLE = f"{SHARED_FOLDER}/modules.json"
TABLE_SCHEMA = "monorobot-compiled/1"
# Appended, not prepended, so the line numbers of monorobot/__init__ stay the same.
INIT_TAIL = (
    "\n\n"
    "# The compiled engine (scripts/build_compiled_wheel.py): its modules are in a few shared extension files.\n"
    "from monorobot import _loader as _compiled_engine  # noqa: E402\n"
    "\n"
    "_compiled_engine.install()\n"
    "del _compiled_engine\n"
)

# Cython's "safe" type inference makes some locals C doubles and ints, which differ from Python at the edges.
# inspect.signature, typer and pydantic need real bound functions with signatures.
COMPILER_DIRECTIVES = {
    "language_level": 3,
    "binding": True,
    "annotation_typing": False,
    "infer_types": False,
    "always_allow_keywords": True,
    "embedsignature": False,
    "emit_code_comments": False,
    "profile": False,
    "linetrace": False,
}
EXTRA_COMPILE_ARGS = ("-g0", "-O2", "-DCYTHON_CLINE_IN_TRACEBACK=0", "-Wno-unreachable-code")

SOURCE_SUFFIXES = (".c", ".cpp", ".cc", ".h", ".pyx", ".pxd", ".pxi", ".o", ".html", ".pyc", ".pyo")
WHEEL_NAME = re.compile(r"^monorobot-(?P<version>[0-9A-Za-z.+!_]+)-(?P<tags>[^-]+-[^-]+-[^-]+)\.whl$")
EXTENSION = re.compile(r"\.cpython-312-[^/]+\.so$")
PLAIN_TAGS = "py3-none-any"
SHOWN = 8
TOOLCHAIN_TIMEOUT_S = 15 * 60
COMPILE_TIMEOUT_S = 60 * 60


class BuildError(Exception):
    pass


def say(message: str) -> None:
    print(f"build_compiled_wheel: {message}", file=sys.stderr, flush=True)


def _names(paths: Iterable[str]) -> str:
    items = sorted(paths)
    shown = ", ".join(items[:SHOWN])
    return shown if len(items) <= SHOWN else f"{shown} and {len(items) - SHOWN} more"


def module_name(path: str) -> str:
    parts = path[: -len(".py")].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def importable(path: str, files: set[str]) -> bool:
    parts = path.split("/")
    return all("/".join(parts[:i]) + "/__init__.py" in files for i in range(1, len(parts)))


def launcher_text(module: str) -> str:
    return (
        f'"""``python -m {module}``: runs the compiled module\'s main() (scripts/build_compiled_wheel.py)."""\n'
        "\n"
        "import sys\n"
        "\n"
        f"from {module} import main\n"
        "\n"
        "sys.exit(main())\n"
    )


def main_block(source: str) -> ast.If | None:
    for node in ast.parse(source).body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
            and len(node.test.comparators) == 1
            and isinstance(node.test.comparators[0], ast.Constant)
            and node.test.comparators[0].value == "__main__"
        ):
            return node
    return None


def runs_main(block: ast.If) -> bool:
    if len(block.body) != 1 or block.orelse:
        return False
    return ast.dump(block.body[0]) == ast.dump(ast.parse("sys.exit(main())").body[0])


@dataclass
class Plan:
    compiled: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    data: list[str] = field(default_factory=list)
    launched: list[str] = field(default_factory=list)


def plan(files: dict[str, bytes]) -> Plan:
    names = set(files)
    result = Plan()
    problems: list[str] = []
    for path in sorted(names):
        if not path.startswith(f"{PACKAGE}/"):
            continue
        if not path.endswith(".py"):
            result.data.append(path)
            continue
        if is_kept(path):
            result.kept.append(path)
            continue
        if not importable(path, names):
            problems.append(f"{path} is a .py outside the package's modules (KEPT_SOURCE names the ones kept)")
            continue
        name = module_name(path)
        if name == LOADER_MODULE or path.startswith(f"{SHARED_FOLDER}/"):
            problems.append(f"{path} takes a name the compiled engine's loader uses")
            continue
        block = main_block(files[path].decode("utf-8"))
        if name in LAUNCHED:
            if path.endswith("/__init__.py"):
                problems.append(f"{name} is a package; LAUNCHED takes modules")
            elif block is None or not runs_main(block):
                problems.append(f"{name} is in LAUNCHED but its __main__ block is not exactly sys.exit(main())")
            else:
                result.launched.append(name)
        elif block is not None and name not in DEVELOPER_SCRIPTS:
            problems.append(f"{name} has a __main__ block: add it to LAUNCHED (python -m runs it) or DEVELOPER_SCRIPTS")
        result.compiled.append(path)
    if f"{PACKAGE}/__init__.py" not in result.compiled:
        problems.append("the wheel has no monorobot/__init__.py")
    missing = sorted(set(LAUNCHED) - set(result.launched))
    if missing:
        problems.append(f"LAUNCHED names modules the wheel hasn't got: {', '.join(missing)}")
    compiled = {module_name(p) for p in result.compiled}
    absent = sorted(set(PUBLIC_STUBS) - compiled)
    if absent:
        problems.append(f"PUBLIC_STUBS names modules the wheel hasn't got: {', '.join(absent)}")
    if problems:
        raise BuildError("; ".join(problems))
    return result


def cython_init_name(module: str) -> str:
    """Cython names a module's init function ``PyInit_<last name>``, a package's after its folder."""
    return module.rsplit(".", 1)[-1]


def init_name(module: str) -> str:
    """Cython exports ``PyInit_<last name>``, so two modules of one last name would not link into one file.

    CPython calls ``PyInit_<last part>`` of the name it loads, so each init is renamed to the dotted name, dots as
    ``__`` (as in Cython's ``__pyx_module_is_main_<a__b>``), and the loader loads the module under that name.
    """
    return module.replace(".", "__")


def init_rename(module: str) -> tuple[str, str]:
    return (rf"^__Pyx_PyMODINIT_FUNC PyInit_{re.escape(cython_init_name(module))}\(void\)",
            f"__Pyx_PyMODINIT_FUNC PyInit_{init_name(module)}(void)")


def rename_init(text: str, module: str) -> str:
    """The same rename the compile stage applies to each C file."""
    pattern, new = init_rename(module)
    text, count = re.subn(pattern, new, text, flags=re.M)
    if count != 2:
        raise BuildError(f"{module}: {count} lines declare its init function PyInit_{cython_init_name(module)}, not 2")
    return text


def shared_files(modules: Iterable[str]) -> list[list[str]]:
    """No two modules of one shared file may share an init name."""
    files: list[list[str]] = []
    taken: list[set[str]] = []
    for module in sorted(modules):
        name = init_name(module)
        free = [i for i in range(len(files)) if name not in taken[i]]
        if not free:
            files.append([])
            taken.append(set())
            free = [len(files) - 1]
        best = min(free, key=lambda i: (len(files[i]), i))
        files[best].append(module)
        taken[best].add(name)
    return files


def shared_file_name(index: int, suffix: str) -> str:
    return f"engine-{index + 1}{suffix}"


def module_table(files: list[list[str]], suffix: str, launched: Iterable[str], packages: Iterable[str]) -> dict:
    is_package = set(packages) | set(launched)
    return {
        "schema": TABLE_SCHEMA,
        "suffix": suffix,
        "files": [shared_file_name(i, suffix) for i in range(len(files))],
        "modules": {m: [i, m in is_package] for i, group in enumerate(files) for m in sorted(group)},
    }


LOADER_SOURCE = '''"""Where the compiled engine's modules are (written by scripts/build_compiled_wheel.py).

The engine's modules are compiled into a few shared extension files under ``_engine/`` (macOS checks every new
native file on its first load, so a few files start much faster than one a module). This finder gives each module
the ``__name__``, ``__file__``, ``__path__`` and ``__spec__`` it would have as a file of its own, from the table in
``_engine/modules.json``. ``monorobot/__init__`` installs it.
"""

import _imp
import json
import os
import sys
from importlib.machinery import ModuleSpec

_HERE = os.path.dirname(os.path.abspath(__file__))
_TABLE = os.path.join(_HERE, "_engine", "modules.json")


def _init_name(fullname):
    """The name its shared file knows the module by: CPython calls ``PyInit_<last part>`` of the name it loads,
    and the compile named each module's init function for its whole dotted name, the dots as ``__``."""
    return fullname.replace(".", "__")


def _origin(fullname, package, suffix):
    """Where the module's own file would be: ``<folder>/<name><suffix>``, or ``<folder>/__init__<suffix>``."""
    parts = fullname.split(".")[1:]
    if package:
        return os.path.join(_HERE, *parts, "__init__" + suffix)
    return os.path.join(_HERE, *parts[:-1], parts[-1] + suffix)


class CompiledEngineLoader:
    """Loads a module from the shared extension file the table names."""

    def __init__(self, table):
        self._table = table

    def create_module(self, spec):
        index = self._table["modules"][spec.name][0]
        shared = os.path.join(_HERE, "_engine", self._table["files"][index])
        load = ModuleSpec(_init_name(spec.name), self, origin=shared)
        load.has_location = True
        if spec.submodule_search_locations is not None:
            load.submodule_search_locations = list(spec.submodule_search_locations)
        module = _imp.create_dynamic(load)
        # Made under its init name: its own name and package before its code runs (the import sets __spec__).
        module.__name__ = spec.name
        module.__package__ = spec.parent
        module.__file__ = spec.origin
        return module

    def exec_module(self, module):
        _imp.exec_dynamic(module)

    def is_package(self, fullname):
        return bool(self._table["modules"][fullname][1])

    def get_code(self, fullname):
        return None

    def get_source(self, fullname):
        return None

    def get_filename(self, fullname):
        return _origin(fullname, self.is_package(fullname), self._table["suffix"])


class CompiledEngineFinder:
    """Finds the engine's modules in the table, and nothing else."""

    def __init__(self, table):
        self._table = table
        self._loader = CompiledEngineLoader(table)

    def find_spec(self, fullname, path=None, target=None):
        entry = self._table["modules"].get(fullname)
        if entry is None:
            return None
        package = bool(entry[1])
        origin = _origin(fullname, package, self._table["suffix"])
        spec = ModuleSpec(fullname, self._loader, origin=origin, is_package=package)
        spec.has_location = True
        if package:
            spec.submodule_search_locations = [os.path.dirname(origin)]
        return spec

    def invalidate_caches(self):
        pass


def install():
    """Put the finder first on ``sys.meta_path``, once."""
    if any(type(finder).__name__ == "CompiledEngineFinder" for finder in sys.meta_path):
        return
    with open(_TABLE, encoding="utf-8") as stream:
        table = json.load(stream)
    sys.meta_path.insert(0, CompiledEngineFinder(table))
'''


def stub_path(module: str, files: set[str]) -> str:
    base = module.replace(".", "/")
    return f"{base}/__init__.pyi" if f"{base}/__init__.py" in files else f"{base}.pyi"


_KEEP_DEFAULT = (type(None), bool, int, float)
_MAX_DEFAULT_TEXT = 60


def _simple_default(node: ast.expr) -> ast.expr:
    if isinstance(node, ast.Constant):
        short_text = isinstance(node.value, str) and len(node.value) <= _MAX_DEFAULT_TEXT
        if isinstance(node.value, _KEEP_DEFAULT) or short_text:
            return node
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool):
            return node
    return ast.Constant(value=Ellipsis)


def _type_like(node: ast.expr | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Constant):
        return not isinstance(node.value, str) or len(node.value) <= _MAX_DEFAULT_TEXT
    if isinstance(node, (ast.Name, ast.Attribute)):
        return True
    if isinstance(node, ast.Subscript):
        return _type_like(node.value) and all(_type_like(e) for e in _elements(node.slice))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _type_like(node.left) and _type_like(node.right)
    if isinstance(node, ast.Tuple):
        return all(_type_like(e) for e in node.elts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id in {"TypeVar", "NewType", "ParamSpec"}
    return False


def _elements(node: ast.expr) -> list[ast.expr]:
    return list(node.elts) if isinstance(node, ast.Tuple) else [node]


def _private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    first = body[0] if body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        return [first]
    return []


_BUILTINS = frozenset(dir(__import__("builtins")))
_ANY = "Any"
_CLASS_VAR = "ClassVar"
_LITERAL_TYPES = {bool: "bool", int: "int", float: "float", str: "str", bytes: "bytes"}
# Annotated fields are constructor arguments, private ones too. A NamedTuple or TypedDict body may hold nothing else.
_TUPLE_FIELD_BASES = {"NamedTuple", "TypedDict"}
_FIELD_BASES = _TUPLE_FIELD_BASES | {"Struct", "BaseModel"}

# Protected methods drivers and devices call or override, kept in the stubs. Protected abstract methods need no entry.
SUBCLASS_API: dict[str, dict[str, tuple[str, ...]]] = {
    "monorobot.devices.base": {"Device": ("_require_connected",)},
    "monorobot.hal.base": {
        "LeaderArm": ("_require_position_control_mode",),
        "QuadrupedRobot": ("_do_trick", "_do_toggle_trick"),
        "HeadRobot": ("_stopped_since", "_wait"),
        "LeggedHumanoidRobot": ("_stopped_since", "_wait"),
        "MobileArmRobot": ("_stopped_since", "_wait", "_arm_move"),
        "MobileBimanualRobot": ("_stopped_since", "_wait", "_arm_move"),
    },
}


@dataclass
class _Scope:
    names: set[str]
    wants: set[str] = field(default_factory=set)
    hooks: dict[str, set[str]] = field(default_factory=dict)
    own_hooks: dict[str, set[str]] = field(default_factory=dict)
    inherited: dict[str, set[str]] = field(default_factory=dict)


def _last_name(node: ast.expr) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def _dotted_parts(node: ast.expr) -> list[str]:
    if isinstance(node, ast.Call):
        return _dotted_parts(node.func)
    if isinstance(node, ast.Attribute):
        return [*_dotted_parts(node.value), node.attr]
    return [node.id] if isinstance(node, ast.Name) else []


def _bound_names(node: ast.stmt) -> list[str]:
    if isinstance(node, ast.Import):
        return [a.asname or a.name.split(".")[0] for a in node.names]
    if isinstance(node, ast.ImportFrom):
        return [a.asname or a.name for a in node.names if a.name != "*"]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        return [node.target.id] if isinstance(node.target, ast.Name) else []
    if isinstance(node, (ast.If, ast.Try)):
        blocks = [node.body, node.orelse]
        if isinstance(node, ast.Try):
            blocks += [node.finalbody, *(h.body for h in node.handlers)]
        return [name for block in blocks for stmt in block for name in _bound_names(stmt)]
    return []


def _annotation_names(node: ast.expr | None) -> set[str]:
    found: set[str] = set()
    for sub in ast.walk(node) if node is not None else ():
        if isinstance(sub, ast.Name):
            found.add(sub.id)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            try:
                found |= _annotation_names(ast.parse(sub.value, mode="eval").body)
            except SyntaxError:
                pass
    return found


def _used_names(node: ast.AST) -> set[str]:
    found: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and not isinstance(sub.ctx, ast.Store):
            found.add(sub.id)
        elif isinstance(sub, ast.arg):
            found |= _annotation_names(sub.annotation)
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found |= _annotation_names(sub.returns)
        elif isinstance(sub, ast.AnnAssign):
            found |= _annotation_names(sub.annotation)
    return found


def _known(annotation: ast.expr | None, scope: _Scope) -> ast.expr:
    if annotation is not None and _annotation_names(annotation) <= scope.names | _BUILTINS:
        return annotation
    scope.wants.add(_ANY)
    return ast.Name(id=_ANY, ctx=ast.Load())


def _value_type(value: ast.expr, params: dict[str, ast.expr | None], scope: _Scope) -> ast.expr:
    if isinstance(value, ast.Constant) and type(value.value) in _LITERAL_TYPES:
        return ast.Name(id=_LITERAL_TYPES[type(value.value)], ctx=ast.Load())
    if isinstance(value, ast.JoinedStr):
        return ast.Name(id="str", ctx=ast.Load())
    if isinstance(value, ast.Name) and params.get(value.id) is not None:
        return _known(params[value.id], scope)
    if isinstance(value, ast.Attribute) and value.attr in ("__name__", "__qualname__"):
        return ast.Name(id="str", ctx=ast.Load())
    if isinstance(value, ast.BoolOp) and isinstance(value.op, ast.Or):
        types = [_value_type(v, params, scope) for v in value.values]
        kinds = {ast.dump(t) for t in [*map(_without_none, types[:-1]), types[-1]]}
        if len(kinds) == 1 and not (isinstance(types[-1], ast.Name) and types[-1].id == _ANY):
            return types[-1]
    return _known(None, scope)


def _without_none(annotation: ast.expr) -> ast.expr:
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        for one, other in ((annotation.left, annotation.right), (annotation.right, annotation.left)):
            if isinstance(other, ast.Constant) and other.value is None:
                return one
    return annotation


_Assigned = tuple[str, "ast.expr | None", "ast.expr | None"]


def _init_assignments(cls: ast.ClassDef) -> tuple[dict[str, ast.expr | None], list[_Assigned]]:
    init = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    if init is None or not init.args.args:
        return {}, []
    args = init.args
    params = {a.arg: a.annotation for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]}
    me = (args.posonlyargs or args.args)[0].arg
    found: list[_Assigned] = []

    def visit(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            pairs: list[tuple[ast.expr, ast.expr | None, ast.expr | None]] = []
            if isinstance(node, ast.AnnAssign):
                pairs.append((node.target, node.annotation, node.value))
            elif isinstance(node, ast.Assign):
                pairs += [(t, None, node.value) for t in node.targets]
            for target, annotation, value in pairs:
                if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == me:
                    found.append((target.attr, annotation, value))
            for field_name in ("body", "orelse", "finalbody"):
                inner = getattr(node, field_name, None)
                if isinstance(inner, list):
                    visit(inner)
            for handler in getattr(node, "handlers", []):
                visit(handler.body)

    visit(init.body)
    return params, found


def _init_attributes(cls: ast.ClassDef, taken: set[str], scope: _Scope) -> list[ast.stmt]:
    params, assigned = _init_assignments(cls)
    taken = taken | scope.inherited.get(cls.name, set())
    found: dict[str, ast.expr] = {}
    annotated: set[str] = set()
    for name, annotation, value in assigned:
        if _private(name) or name in taken or name in annotated:
            continue
        if annotation is not None:
            found[name] = _known(annotation, scope)
            annotated.add(name)
        elif name not in found:
            found[name] = _value_type(value, params, scope) if value is not None else _known(None, scope)
    return [ast.AnnAssign(target=ast.Name(id=name, ctx=ast.Store()), annotation=annotation, value=None, simple=1)
            for name, annotation in found.items()]


def _class_defs(body: list[ast.stmt]) -> Iterable[ast.ClassDef]:
    for node in body:
        if isinstance(node, ast.ClassDef):
            yield node
        elif isinstance(node, (ast.If, ast.Try)):
            blocks = [node.body, node.orelse] + ([node.finalbody, *(h.body for h in node.handlers)]
                                                 if isinstance(node, ast.Try) else [])
            for block in blocks:
                yield from _class_defs(block)


def _import_froms(body: list[ast.stmt]) -> Iterable[ast.ImportFrom]:
    for node in body:
        if isinstance(node, ast.ImportFrom):
            yield node
        elif isinstance(node, (ast.If, ast.Try)):
            blocks = [node.body, node.orelse] + ([node.finalbody, *(h.body for h in node.handlers)]
                                                 if isinstance(node, ast.Try) else [])
            for block in blocks:
                yield from _import_froms(block)


def _absolute(node: ast.ImportFrom, module: str, *, package: bool) -> str:
    if not node.level:
        return node.module or ""
    parts = (module if package else module.rpartition(".")[0]).split(".")
    parent = ".".join(parts[: len(parts) - node.level + 1])
    return ".".join(p for p in (parent, node.module or "") if p)


def _abstract(node: ast.stmt) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
        _last_name(d) == "abstractmethod" for d in node.decorator_list)


@dataclass
class _Module:
    classes: dict[str, ast.ClassDef]
    imports: dict[str, tuple[str, str]]


def _own_hooks(module: str, cls: ast.ClassDef) -> set[str]:
    listed = set(SUBCLASS_API.get(module, {}).get(cls.name, ()))
    return listed | {m.name for m in cls.body
                     if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and _abstract(m) and _private(m.name)}


class ClassIndex:
    def __init__(self, sources: dict[str, tuple[str, bool]]) -> None:
        self.modules: dict[str, _Module] = {}
        for module, (text, package) in sources.items():
            tree = ast.parse(text)
            classes = {c.name: c for c in _class_defs(tree.body)}
            imports = {a.asname or a.name: (_absolute(n, module, package=package), a.name)
                       for n in _import_froms(tree.body) for a in n.names if a.name != "*"}
            self.modules[module] = _Module(classes, imports)
        self._kept: dict[tuple[str, str], set[str]] | None = None

    def _resolve(self, module: str, name: str) -> tuple[str, ast.ClassDef] | None:
        seen: set[tuple[str, str]] = set()
        while (module, name) not in seen and module in self.modules:
            seen.add((module, name))
            found = self.modules[module]
            if name in found.classes:
                return module, found.classes[name]
            if name not in found.imports:
                return None
            module, name = found.imports[name]
        return None

    def ancestors(self, module: str, cls: ast.ClassDef) -> list[tuple[str, ast.ClassDef]]:
        found: list[tuple[str, ast.ClassDef]] = []
        todo = [(module, base.id) for base in cls.bases if isinstance(base, ast.Name)]
        while todo:
            where, name = todo.pop()
            resolved = self._resolve(where, name)
            if resolved is None or any(c is resolved[1] for _, c in found):
                continue
            found.append(resolved)
            todo += [(resolved[0], b.id) for b in resolved[1].bases if isinstance(b, ast.Name)]
        return found

    def declared_by_bases(self, module: str, cls: ast.ClassDef) -> set[str]:
        names: set[str] = set()
        for _, base in self.ancestors(module, cls):
            names |= {name for stmt in base.body for name in _bound_names(stmt)}
            names |= {name for name, _, _ in _init_assignments(base)[1]}
        return names

    def hooks(self, module: str, name: str) -> set[str]:
        if self._kept is None:
            self._kept = {}
            for where, found in self.modules.items():
                for one in found.classes.values():
                    line = [(where, one), *self.ancestors(where, one)]
                    names = set().union(*(_own_hooks(m, c) for m, c in line))
                    for m, c in line:
                        self._kept.setdefault((m, c.name), set()).update(names)
        return self._kept.get((module, name), set())


def _public_decorators(decorators: list[ast.expr]) -> list[ast.expr]:
    return [d for d in decorators if not any(_private(part) for part in _dotted_parts(d))]


def _stub_function(node: ast.FunctionDef | ast.AsyncFunctionDef, *, docstring: bool = True) -> ast.stmt:
    args = node.args
    stub_args = ast.arguments(
        posonlyargs=args.posonlyargs,
        args=args.args,
        vararg=args.vararg,
        kwonlyargs=args.kwonlyargs,
        kw_defaults=[None if d is None else _simple_default(d) for d in args.kw_defaults],
        kwarg=args.kwarg,
        defaults=[_simple_default(d) for d in args.defaults],
    )
    body = [*(_docstring(node.body) if docstring else []), ast.Expr(value=ast.Constant(value=Ellipsis))]
    kind = ast.AsyncFunctionDef if isinstance(node, ast.AsyncFunctionDef) else ast.FunctionDef
    return kind(
        name=node.name, args=stub_args, body=body, decorator_list=_public_decorators(node.decorator_list),
        returns=node.returns, type_comment=None, type_params=[], lineno=0,
    )


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _stub_class(node: ast.ClassDef, scope: _Scope) -> ast.ClassDef:
    bases = {_last_name(b) for b in node.bases}
    fields = "tuple" if bases & _TUPLE_FIELD_BASES else "class" if bases & _FIELD_BASES or any(
        "dataclass" in _last_name(d) for d in node.decorator_list) else ""
    enum = any(b.endswith(("Enum", "Flag")) for b in bases)
    body = _stub_body(node.body, scope, in_class=True, fields=fields, enum=enum, owner=node.name)
    docstring = _docstring(body)
    taken = {name for stmt in node.body for name in _bound_names(stmt)}
    members = [*docstring, *_init_attributes(node, taken, scope), *body[len(docstring):]]
    if not members[len(docstring):]:
        members.append(ast.Expr(value=ast.Constant(value=Ellipsis)))
    return ast.ClassDef(
        name=node.name, bases=node.bases, keywords=node.keywords, body=members,
        decorator_list=_public_decorators(node.decorator_list), type_params=[],
    )


def _stub_body(body: list[ast.stmt], scope: _Scope, *, in_class: bool, fields: str = "",
               enum: bool = False, owner: str = "") -> list[ast.stmt]:
    hooks = scope.hooks.get(owner, set()) if in_class else set()
    out: list[ast.stmt] = list(_docstring(body))
    for node in body[len(out):]:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if not in_class:
                out.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not _private(node.name):
                out.append(_stub_function(node))
            elif node.name in hooks:
                out.append(_stub_function(node, docstring=node.name in scope.own_hooks.get(owner, set())))
        elif isinstance(node, ast.ClassDef):
            if not (in_class and _private(node.name)):
                out.append(_stub_class(node, scope))
        elif isinstance(node, ast.AnnAssign):
            if in_class and isinstance(node.target, ast.Name) and _private(node.target.id) and not fields:
                continue
            value = None
            if node.value is not None:
                value = node.value if _type_like(node.value) else ast.Constant(value=Ellipsis)
            out.append(ast.AnnAssign(target=node.target, annotation=node.annotation, value=value, simple=node.simple))
        elif isinstance(node, ast.Assign):
            targets = [t for t in node.targets if isinstance(t, ast.Name)]
            if len(targets) != len(node.targets) or fields == "tuple" or (
                    in_class and all(_private(t.id) and t.id not in hooks for t in targets)):
                continue
            if _type_like(node.value) or targets[0].id == "__all__" or enum:
                value = node.value if _type_like(node.value) or targets[0].id == "__all__" else ast.Constant(
                    value=Ellipsis)
                out.append(ast.Assign(targets=targets, value=value, lineno=0))
            else:
                # A type checker reads `x = ...` as an ellipsis. In a dataclass a bare annotation is a constructor
                # argument, so a plain attribute becomes a ClassVar.
                annotation = _value_type(node.value, {}, scope)
                if fields:
                    scope.wants.add(_CLASS_VAR)
                    annotation = ast.Subscript(value=ast.Name(id=_CLASS_VAR, ctx=ast.Load()), slice=annotation,
                                               ctx=ast.Load())
                out += [ast.AnnAssign(target=ast.Name(id=t.id, ctx=ast.Store()), annotation=annotation, value=None,
                                      simple=1) for t in targets]
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            out.append(node)
        elif isinstance(node, ast.If):
            if main_block_test(node):
                continue
            then = _stub_body(node.body, scope, in_class=in_class, fields=fields, enum=enum, owner=owner)
            orelse = _stub_body(node.orelse, scope, in_class=in_class, fields=fields, enum=enum,
                                owner=owner) if node.orelse else []
            if _is_type_checking(node.test):
                out.extend(then)
            elif then or orelse:
                out.append(ast.If(test=node.test, body=then or [ast.Pass()], orelse=orelse))
        elif isinstance(node, ast.Try):
            out.extend(_stub_body(node.body, scope, in_class=in_class, fields=fields, enum=enum, owner=owner))
    return out


def main_block_test(node: ast.If) -> bool:
    return main_block(ast.unparse(ast.Module(body=[node], type_ignores=[]))) is not None


def _exported(body: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        target = node.target if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else (
            node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None)
        if isinstance(target, ast.Name) and target.id == "__all__" and node.value is not None:
            names |= {e.value for e in ast.walk(node.value) if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    return names


def _engine_import(node: ast.ImportFrom) -> bool:
    return node.level > 0 or (node.module or "").split(".")[0] == PACKAGE


def _reexport(body: list[ast.stmt]) -> list[ast.stmt]:
    """A stub re-exports an import only in the ``import x as x`` form."""
    out: list[ast.stmt] = []
    for node in body:
        if isinstance(node, ast.ImportFrom) and _engine_import(node):
            names = [ast.alias(name=a.name, asname=a.asname or (None if _private(a.name) or a.name == "*" else a.name))
                     for a in node.names]
            out.append(ast.ImportFrom(module=node.module, names=names, level=node.level))
        elif isinstance(node, ast.If):
            out.append(ast.If(test=node.test, body=_reexport(node.body), orelse=_reexport(node.orelse)))
        else:
            out.append(node)
    return out


def _leaves(body: list[ast.stmt]) -> Iterable[ast.stmt]:
    for node in body:
        if isinstance(node, ast.If):
            yield from _leaves(node.body)
            yield from _leaves(node.orelse)
        else:
            yield node


def _prune(body: list[ast.stmt], needed: set[str]) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    for node in body:
        if isinstance(node, ast.Import):
            names = [a for a in node.names if (a.asname or a.name.split(".")[0]) in needed]
            if names:
                out.append(ast.Import(names=names))
        elif isinstance(node, ast.ImportFrom):
            names = [a for a in node.names if a.name != "*" and (a.asname or a.name) in needed]
            if node.module != "__future__" and names:
                out.append(ast.ImportFrom(module=node.module, names=names, level=node.level))
        elif isinstance(node, ast.If):
            then, orelse = _prune(node.body, needed), _prune(node.orelse, needed)
            if then or orelse:
                out.append(ast.If(test=node.test, body=then or [ast.Pass()], orelse=orelse))
        elif isinstance(node, ast.Pass):
            continue
        else:
            bound = _bound_names(node)
            if bound and all(_private(b) for b in bound) and not set(bound) & needed:
                continue
            out.append(node)
    return out


def stub_source(source: str, module: str, *, package: bool = False, index: ClassIndex | None = None) -> str:
    tree = ast.parse(source)
    index = index or ClassIndex({module: (source, package)})
    classes = list(_class_defs(tree.body))
    scope = _Scope(names={name for stmt in tree.body for name in _bound_names(stmt)},
                   hooks={c.name: index.hooks(module, c.name) for c in classes},
                   own_hooks={c.name: _own_hooks(module, c) for c in classes},
                   inherited={c.name: index.declared_by_bases(module, c) for c in classes})
    body = _stub_body(tree.body, scope, in_class=False)
    exported = _exported(body)
    if package and not exported:
        body = _reexport(body)
        exported = {a.asname for n in _leaves(body) if isinstance(n, ast.ImportFrom) and _engine_import(n)
                    for a in n.names if a.asname and a.asname == a.name}
    needed = set(exported)
    while True:
        more = set(needed)
        for node in _leaves(body):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            bound = _bound_names(node)
            if not bound or not all(_private(b) for b in bound) or set(bound) & needed:
                more |= _used_names(node)
        more |= {n for node in ast.walk(ast.Module(body=body, type_ignores=[])) if isinstance(node, ast.If)
                 for n in _used_names(node.test)}
        if more == needed:
            break
        needed = more
    body = _prune(body, needed)
    docstring = _docstring(body)
    imported = {a.asname or a.name for n in _leaves(body) if isinstance(n, ast.ImportFrom) and n.module == "typing"
                for a in n.names}
    wanted = sorted(scope.wants & needed - imported)
    if wanted:
        body.insert(len(docstring), ast.ImportFrom(module="typing", names=[ast.alias(name=n) for n in wanted], level=0))
    text = ast.unparse(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])))
    header = f"# The public interface of {module}, a stub: the module itself is compiled (build_compiled_wheel.py).\n"
    return f"{header}{text}\n"


def stub_imports(stub: str, module: str, *, package: bool) -> set[str]:
    base = module if package else module.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(ast.parse(stub)):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            parts = base.split(".")
            parent = ".".join(parts[: len(parts) - node.level + 1]) if node.level else ""
            name = ".".join(p for p in (parent, node.module or "") if p)
            found.add(name)
            found |= {f"{name}.{a.name}" for a in node.names}
    return {m for m in found if m.split(".")[0] == PACKAGE}


def public_stubs(files: dict[str, bytes]) -> dict[str, bytes]:
    """A stub may import only engine modules that have a stub too: a type checker cannot read a compiled module."""
    names = set(files)
    modules = {module_name(p): p for p in names
               if p.startswith(f"{PACKAGE}/") and p.endswith(".py") and importable(p, names)}
    stubbed = set(PUBLIC_STUBS)
    out: dict[str, bytes] = {}
    unstubbed: dict[str, str] = {}
    sources = {m: (files[modules[m]].decode("utf-8"), stub_path(m, names).endswith("/__init__.pyi"))
               for m in PUBLIC_STUBS}
    index = ClassIndex(sources)
    for module in PUBLIC_STUBS:
        path = stub_path(module, names)
        text, package = sources[module]
        text = stub_source(text, module, package=package, index=index)
        out[path] = text.encode("utf-8")
        for imported in sorted(stub_imports(text, module, package=package)):
            parts = imported.split(".")
            for wanted in (".".join(parts[:i]) for i in range(1, len(parts) + 1)):
                if wanted in modules and wanted not in stubbed:
                    unstubbed.setdefault(wanted, module)
    if unstubbed:
        raise BuildError("stubs import engine modules that have no stub (add them to PUBLIC_STUBS): " + ", ".join(
            f"{m} (from {by})" for m, by in sorted(unstubbed.items())))
    out[PY_TYPED] = b""
    return out


def _run(argv: Sequence[str], *, env: dict[str, str], cwd: Path | None = None, timeout: float, what: str,
         capture: bool = False) -> str:
    try:
        done = subprocess.run(
            list(argv), env=env, cwd=cwd, stdin=subprocess.DEVNULL, timeout=timeout, check=False, text=True,
            stdout=subprocess.PIPE if capture else sys.stderr, stderr=sys.stderr,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BuildError(f"{what}: {exc}") from exc
    if done.returncode != 0:
        raise BuildError(f"{what} failed (exit {done.returncode})")
    return done.stdout if capture else ""


def clean_env(work: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    keep = ("PATH", "TMPDIR", "LANG", "LC_ALL", "SOURCE_DATE_EPOCH", "DEVELOPER_DIR", "SDKROOT", "UV_CACHE_DIR")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.setdefault("PATH", "/usr/bin:/bin")
    env.update({
        "HOME": str(work / "home"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PIP_CONFIG_FILE": os.devnull,
        "UV_NO_CONFIG": "1",
        "UV_PYTHON_DOWNLOADS": "never",
        "NO_COLOR": "1",
    })
    if extra:
        env.update(extra)
    (work / "home").mkdir(parents=True, exist_ok=True)
    return env


def toolchain(*, uv: str, python: str, work: Path, repo: Path) -> Path:
    env = clean_env(work)
    venv = work / "toolchain"
    if venv.exists():
        shutil.rmtree(venv)
    reqs = _run(
        [uv, "export", "--project", str(repo), "--python", python, "--locked", "--only-group", "compile",
         "--no-emit-project", "--no-header", "--no-annotate", "--format", "requirements-txt"],
        env=env, timeout=TOOLCHAIN_TIMEOUT_S, what="uv export of the compile group (is uv.lock up to date?)",
        capture=True,
    )
    if "--hash=sha256:" not in reqs or "cython==" not in reqs.lower():
        raise BuildError("uv export gave the compile group without Cython or without its hashes")
    req_file = work / "toolchain-requirements.txt"
    req_file.write_text(reqs, encoding="utf-8")
    _run([uv, "venv", str(venv), "--python", python, "--no-project", "--quiet"], env=env,
         timeout=TOOLCHAIN_TIMEOUT_S, what="uv venv (the compile toolchain)")
    venv_python = venv / "bin" / "python"
    _run([uv, "pip", "install", "--python", str(venv_python), "--require-hashes", "--no-deps", "--no-build",
          "--quiet", "-r", str(req_file)],
         env=env, timeout=TOOLCHAIN_TIMEOUT_S, what="uv pip install (the compile toolchain)")
    return venv_python


_COMPILE_STAGE = r'''
import json, os, re, sys, sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    os.chdir(spec["src"])
    import Cython
    from Cython.Build import cythonize
    from Cython.Compiler import Options
    from setuptools import Distribution, Extension
    from setuptools.command.build_ext import build_ext

    Options.docstrings = True
    Options.annotate = False
    jobs = spec["jobs"]
    # The C files, one a module (a package's __init__ is named for its folder by Cython, PyInit_<package>).
    cythonize([Extension(p[: -len(".py")].replace("/", "."), [p]) for p in spec["sources"]],
              compiler_directives=spec["directives"], nthreads=jobs, quiet=True, force=True)
    c_file = lambda p: p[: -len(".py")] + ".c"
    counts = {"wrappers": 0, "sites": 0, "left": 0}
    for p in spec["sources"]:
        module = p[: -len(".py")].replace("/", ".").removesuffix(".__init__")
        path = Path(c_file(p))
        text, done = cpython_argument_errors(path.read_text(encoding="utf-8"), module)
        if p in spec["inits"]:
            # A module of a shared file: its init function named for its whole dotted name (init_rename).
            pattern, new = spec["inits"][p]
            text, renamed = re.subn(pattern, new, text, flags=re.M)
            if renamed != 2:
                raise SystemExit(f"{module}: {renamed} lines declare its init function, not 2")
        path.write_text(text, encoding="utf-8")
        for key in counts:
            counts[key] += done[key]
    print(f"argument errors in CPython's words: {counts['sites']} sites in {counts['wrappers']} functions, "
          f"{counts['left']} left with Cython's", file=sys.stderr)
    extensions = [Extension(e["name"], [c_file(p) for p in e["sources"]], extra_compile_args=spec["cflags"])
                  for e in spec["extensions"]]

    class ParallelBuildExt(build_ext):
        """Each extension's C files compiled side by side, `jobs` at a time; then linked in their order."""

        def build_extensions(self):
            self.check_extensions_list(self.extensions)
            compiler = self.compiler
            one = compiler._compile

            def compile(sources, output_dir=None, macros=None, include_dirs=None, debug=False, extra_preargs=None,
                        extra_postargs=None, depends=None):
                macros, objects, extra_postargs, pp_opts, build = compiler._setup_compile(
                    output_dir, macros, include_dirs, sources, depends, extra_postargs)
                cc_args = compiler._get_cc_args(pp_opts, debug, extra_preargs)
                todo = [o for o in objects if o in build]
                with ThreadPoolExecutor(jobs) as pool:
                    list(pool.map(lambda o: one(o, build[o][0], build[o][1], cc_args, extra_postargs, pp_opts), todo))
                return objects

            compiler.compile = compile
            for ext in self.extensions:
                self.build_extension(ext)

    dist = Distribution({"name": "monorobot", "ext_modules": extensions})
    cmd = ParallelBuildExt(dist)
    cmd.inplace = True
    cmd.build_temp = spec["build_temp"]
    cmd.build_lib = os.path.join(spec["build_temp"], "lib")
    cmd.ensure_finalized()
    cmd.run()
    print(json.dumps({"cython": Cython.__version__, "platform": sysconfig.get_platform(),
                      "suffix": sysconfig.get_config_var("EXT_SUFFIX")}))


# An argument count error as CPython words it, naming the missing arguments (Cython's own says "takes at least 2
# positional arguments (1 given)"): put after Python.h in every C file, and called by the wrappers that parse
# arguments, in place of Cython's __Pyx_RaiseArgtupleInvalid (cpython_argument_errors).
ARG_ERROR_HELPER = r"""
/* scripts/build_compiled_wheel.py: an argument count error in CPython's words, naming what is missing. */
static __attribute__((unused)) void __Pyx_Monorobot_ArgError(const char *qualname, Py_ssize_t num_min,
        Py_ssize_t num_max, Py_ssize_t num_found, PyObject *const *values, Py_ssize_t start,
        PyObject **const *names) {
    PyObject *missing, *text = NULL, *last, *head, *sep;
    Py_ssize_t j, n;
    if (num_found > num_max) {
        if (num_min == num_max)
            PyErr_Format(PyExc_TypeError, "%.200s() takes %zd positional argument%s but %zd %s given", qualname,
                         num_max, num_max == 1 ? "" : "s", num_found, num_found == 1 ? "was" : "were");
        else
            PyErr_Format(PyExc_TypeError, "%.200s() takes from %zd to %zd positional arguments but %zd were given",
                         qualname, num_min, num_max, num_found);
        return;
    }
    missing = PyList_New(0);
    if (!missing) return;
    for (j = start; j < num_min; j++) {
        if (values == NULL || values[j] == NULL) {
            PyObject *quoted = PyUnicode_FromFormat("'%U'", *names[j]);
            if (!quoted || PyList_Append(missing, quoted) < 0) { Py_XDECREF(quoted); Py_DECREF(missing); return; }
            Py_DECREF(quoted);
        }
    }
    n = PyList_GET_SIZE(missing);
    if (n == 0) {
        PyErr_Format(PyExc_TypeError, "%.200s() missing required positional arguments", qualname);
    } else if (n == 1) {
        PyErr_Format(PyExc_TypeError, "%.200s() missing 1 required positional argument: %U", qualname,
                     PyList_GET_ITEM(missing, 0));
    } else {
        if (n == 2) {
            text = PyUnicode_FromFormat("%U and %U", PyList_GET_ITEM(missing, 0), PyList_GET_ITEM(missing, 1));
        } else {
            last = PyList_GET_ITEM(missing, n - 1);
            head = PyList_GetSlice(missing, 0, n - 1);
            sep = PyUnicode_FromString(", ");
            if (head && sep) {
                PyObject *joined = PyUnicode_Join(sep, head);
                if (joined) text = PyUnicode_FromFormat("%U, and %U", joined, last);
                Py_XDECREF(joined);
            }
            Py_XDECREF(head);
            Py_XDECREF(sep);
        }
        if (text) PyErr_Format(PyExc_TypeError, "%.200s() missing %zd required positional arguments: %U", qualname,
                               n, text);
        Py_XDECREF(text);
    }
    Py_DECREF(missing);
}
"""
WRAPPER = re.compile(r"^static PyObject \*__pyx_pw_\w+\(.*?^\}$", re.M | re.S)
NAMES = re.compile(r"PyObject \*\* const __pyx_pyargnames\[\] = \{([^}]*)\};")
TRACEBACK = re.compile(r'__Pyx_AddTraceback\("([^"]+)"')
AT_INDEX = re.compile(r'__Pyx_RaiseArgtupleInvalid\("[^"]*", \d+, (\d+), (\d+), i\);')
AT_COUNT = re.compile(r'__Pyx_RaiseArgtupleInvalid\("[^"]*", \d+, (\d+), (\d+), __pyx_nargs\);')
WORDS = (
    ('"%s() needs keyword-only argument %U"', '"%s() missing 1 required keyword-only argument: \'%U\'"'),
    ('"%s() got multiple values for keyword argument \'%U\'"', '"%s() got multiple values for argument \'%U\'"'),
)


def cpython_argument_errors(text, module):
    """The generated C with every argument count error worded as CPython words it (naming the missing arguments, and
    the function by its qualified name), and Cython's keyword messages as CPython's. A wrapper without its argument
    names keeps Cython's words; the counts say how many."""
    done = {"wrappers": 0, "sites": 0, "left": 0}

    def wrapper(match):
        body = match.group(0)
        names, traceback = NAMES.search(body), TRACEBACK.search(body)
        sites = len(AT_INDEX.findall(body)) + len(AT_COUNT.findall(body))
        if not sites:
            return body
        if not names or not traceback:
            done["left"] += sites
            return body
        qual = traceback.group(1)
        qual = qual[len(module) + 1:] if qual.startswith(module + ".") else qual
        qual = qual.replace("\\", "\\\\").replace('"', '\\"')
        body = AT_INDEX.sub(lambda m: f'__Pyx_Monorobot_ArgError("{qual}", {m[1]}, {m[2]}, i, values, i, '
                                      "__pyx_pyargnames);", body)
        body = AT_COUNT.sub(lambda m: "{ PyObject ** const __pyx_mr_names[] = {" + names.group(1) + "}; "
                                      f'__Pyx_Monorobot_ArgError("{qual}", {m[1]}, {m[2]}, __pyx_nargs, NULL, '
                                      "__pyx_nargs, __pyx_mr_names); }", body)
        done["wrappers"] += 1
        done["sites"] += sites
        return body

    text = WRAPPER.sub(wrapper, text)
    for old, new in WORDS:
        text = text.replace(old, new)
    include = '#include "Python.h"\n'
    if include not in text:
        raise SystemExit(f"{module}: no Python.h include in its C file")
    text = text.replace(include, include + ARG_ERROR_HELPER, 1)
    return text, done


if __name__ == "__main__":
    main()
'''


@dataclass
class Compiled:
    cython: str
    platform: str
    suffix: str


def toolchain_suffix(python: Path) -> str:
    out = subprocess.run([str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"],
                         capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL)
    return out.stdout.strip()


def compile_modules(*, python: Path, src: Path, sources: Sequence[str], extensions: Sequence[dict], work: Path,
                    jobs: int, epoch: str, inits: dict[str, tuple[str, str]]) -> Compiled:
    spec = {
        "src": str(src),
        "sources": list(sources),
        "extensions": list(extensions),
        "inits": inits,
        "directives": COMPILER_DIRECTIVES,
        "cflags": [*EXTRA_COMPILE_ARGS, f"-ffile-prefix-map={work}=.", f"-ffile-prefix-map={work.resolve()}=."],
        "jobs": jobs,
        "build_temp": str(work / "build-temp"),
    }
    spec_file = work / "compile-spec.json"
    spec_file.write_text(json.dumps(spec), encoding="utf-8")
    stage = work / "compile_stage.py"
    stage.write_text(_COMPILE_STAGE, encoding="utf-8")
    env = clean_env(work, {"SOURCE_DATE_EPOCH": epoch, "ZERO_AR_DATE": "1"})
    out = _run([str(python), "-I", str(stage), str(spec_file)], env=env, cwd=src, timeout=COMPILE_TIMEOUT_S,
               what="compiling the engine (Cython, then the C compiler)", capture=True)
    info = json.loads(out.strip().splitlines()[-1])
    return Compiled(cython=info["cython"], platform=info["platform"], suffix=info["suffix"])


def strip_binary(path: Path) -> None:
    """arm64 macOS loads only a validly signed binary, so the ad hoc signature is redone after stripping."""
    if sys.platform == "darwin":
        subprocess.run(["strip", "-x", str(path)], check=True, stdin=subprocess.DEVNULL)
        subprocess.run(["codesign", "--force", "--sign", "-", str(path)], check=True, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.run(["strip", "--strip-unneeded", str(path)], check=True, stdin=subprocess.DEVNULL)


def platform_tag(platform: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", platform)


def record_hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")


def read_wheel(path: Path) -> tuple[dict[str, bytes], dict[str, zipfile.ZipInfo]]:
    try:
        with zipfile.ZipFile(path) as zf:
            infos = {i.filename: i for i in zf.infolist() if not i.is_dir()}
            return {name: zf.read(name) for name in infos}, infos
    except (OSError, zipfile.BadZipFile) as exc:
        raise BuildError(f"can't read {path}: {exc}") from exc


def dist_info(files: Iterable[str]) -> str:
    dirs = {name.split("/", 1)[0] for name in files if name.split("/", 1)[0].endswith(".dist-info")}
    if len(dirs) != 1:
        raise BuildError(f"the wheel has {len(dirs)} .dist-info folders")
    return dirs.pop()


def wheel_metadata(tag: str, generator: str) -> bytes:
    return (
        "Wheel-Version: 1.0\n"
        f"Generator: {generator}\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {tag}\n"
    ).encode()


def write_wheel(dest: Path, files: dict[str, bytes], *, info_dir: str, date_time: tuple[int, ...]) -> None:
    record = f"{info_dir}/RECORD"
    body = {k: v for k, v in files.items() if k != record}
    order = sorted(n for n in body if not n.startswith(f"{info_dir}/"))
    order += sorted(n for n in body if n.startswith(f"{info_dir}/"))
    rows = io.StringIO()
    writer = csv.writer(rows, lineterminator="\n")
    for name in order:
        writer.writerow([name, record_hash(body[name]), str(len(body[name]))])
    writer.writerow([record, "", ""])
    body[record] = rows.getvalue().encode("utf-8")
    order.append(record)
    tmp = dest.with_name(dest.name + ".part")
    with zipfile.ZipFile(tmp, "w") as zf:
        for name in order:
            info = zipfile.ZipInfo(name, date_time=date_time)
            info.external_attr = (0o100755 if EXTENSION.search(name) else 0o100644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            zf.writestr(info, body[name], compresslevel=6)
    tmp.replace(dest)


@dataclass
class Result:
    name: str
    ok: bool
    text: str

    def line(self) -> str:
        return f"{'PASS' if self.ok else 'FAIL'} {self.name}: {self.text}"


def _stub_in_wheel(module: str, table: dict | None) -> str:
    base = module.replace(".", "/")
    package = module == PACKAGE or bool(((table or {}).get("modules", {}).get(module) or [0, False])[1])
    return f"{base}/__init__.pyi" if package else f"{base}.pyi"


def table_problems(files: dict[str, bytes], package: set[str], suffix: str | None) -> tuple[dict | None, list[str]]:
    raw = files.get(TABLE)
    if raw is None:
        return None, [f"no {TABLE}"]
    try:
        table = json.loads(raw)
    except ValueError as exc:
        return None, [f"{TABLE} is not JSON: {exc}"]
    problems = []
    if table.get("schema") != TABLE_SCHEMA or table.get("suffix") != suffix:
        problems.append(f"{TABLE} is not a {TABLE_SCHEMA} table for {suffix}")
    shared = table.get("files") or []
    modules = table.get("modules") or {}
    missing = [f for f in shared if f"{SHARED_FOLDER}/{f}" not in package]
    if missing:
        problems.append(f"{TABLE} names shared files the wheel hasn't got: {_names(missing)}")
    def placed(entry: object) -> bool:
        return isinstance(entry, list) and len(entry) == 2 and isinstance(entry[0], int) and 0 <= entry[0] < len(shared)

    bad = sorted(m for m, entry in modules.items() if not placed(entry))
    if bad:
        problems.append(f"{TABLE} gives no shared file for {_names(bad)}")
    for index in range(len(shared)):
        names = [init_name(m) for m, entry in modules.items() if entry[0] == index] if not bad else []
        if len(names) != len(set(names)):
            problems.append(f"{shared[index]} would hold two modules of one init name")
    not_packages = sorted(m for m in LAUNCHED if not (modules.get(m) or [0, False])[1])
    if not_packages:
        problems.append(f"launched modules not found as packages: {_names(not_packages)}")
    if PACKAGE in modules or LOADER_MODULE in modules:
        problems.append(f"{TABLE} names monorobot or its loader, which have files of their own")
    return table, problems


def verify(path: Path, *, forbidden: Sequence[str] = (), plain: dict[str, bytes] | None = None) -> list[Result]:
    results: list[Result] = []
    match = WHEEL_NAME.match(path.name)
    files, _ = read_wheel(path)
    info_dir = dist_info(files)
    wheel_text = files.get(f"{info_dir}/WHEEL", b"").decode("utf-8", "replace")
    tags = match.group("tags") if match else ""
    name_ok = bool(match) and tags.startswith(f"{CPYTHON_TAG}-{CPYTHON_TAG}-") and f"Tag: {tags}\n" in wheel_text \
        and "Root-Is-Purelib: false" in wheel_text
    said = "the same tag" if name_ok else repr(wheel_text)
    results.append(Result("name", name_ok, f"{path.name}, WHEEL says {said}"))

    problems = record_problems(files, info_dir)
    results.append(Result("record", not problems, _names(problems) if problems else
                          f"{len(files) - 1} files, each with its sha256 and size"))

    package = {n for n in files if n.startswith(f"{PACKAGE}/")}
    launchers = {f"{m.replace('.', '/')}/__main__.py": m for m in LAUNCHED}
    stray_py = sorted(n for n in package if n.endswith(".py") and not is_kept(n) and n not in launchers)
    kept_py = sum(1 for n in package if n.endswith(".py") and is_kept(n))
    wrong_launchers = sorted(n for n, m in launchers.items() if files.get(n) != launcher_text(m).encode("utf-8"))
    sources = sorted(n for n in package if n.endswith(SOURCE_SUFFIXES) or "/__pycache__/" in n)
    bad = stray_py + sources
    results.append(Result(
        "no engine source", not bad and not wrong_launchers,
        f"engine source in the wheel: {_names(bad)}" if bad else
        f"launchers that are not this script's: {_names(wrong_launchers)}" if wrong_launchers else
        f"only {kept_py} kept .py files and {len(launchers)} launchers",
    ))

    binaries = sorted(n for n in package if EXTENSION.search(n))
    suffixes = {m.group(0) for n in binaries if (m := EXTENSION.search(n))}
    suffix = suffixes.pop() if len(suffixes) == 1 else None
    table, problems = table_problems(files, package, suffix)

    allowed_stubs = {_stub_in_wheel(m, table) for m in PUBLIC_STUBS}
    stubs = {n for n in package if n.endswith(".pyi")}
    extra_stubs = sorted(stubs - allowed_stubs)
    missing_stubs = sorted(allowed_stubs - stubs)
    typed = PY_TYPED in files
    results.append(Result(
        "stubs", not extra_stubs and not missing_stubs and typed,
        f"stubs of modules that are not public: {_names(extra_stubs)}" if extra_stubs else
        f"public modules without a stub: {_names(missing_stubs)}" if missing_stubs else
        f"no {PY_TYPED}, so a type checker reads none of the stubs" if not typed else
        f"{len(stubs)} stubs, the public SDK's, and {PY_TYPED}",
    ))

    if suffix is None:
        problems.append("the extension files have no single CPython 3.12 suffix")
    if table is not None and suffix is not None:
        expected = {f"{PACKAGE}/__init__{suffix}", f"{PACKAGE}/_loader{suffix}"}
        expected |= {f"{SHARED_FOLDER}/{f}" for f in table.get("files", [])}
        stray = sorted(set(binaries) - expected)
        absent = sorted(expected - set(binaries))
        if stray or absent:
            problems.append(f"extension files the table doesn't name: {_names(stray)}" if stray else
                            f"extension files missing: {_names(absent)}")
        if plain is not None:
            wanted = {module_name(p) for p in plain if p.startswith(f"{PACKAGE}/") and p.endswith(".py")
                      and not is_kept(p) and importable(p, set(plain))} - {PACKAGE}
            lost = sorted(wanted - set(table.get("modules", {})))
            if lost:
                problems.append(f"modules of the plain wheel not in the compiled one: {_names(lost)}")
    count = len((table or {}).get("modules", {}))
    results.append(Result(
        "extensions", not problems,
        "; ".join(problems) if problems else
        f"{count} modules in {len(binaries) - 2} shared files, monorobot/__init__ and its loader apart ({suffix})",
    ))

    leaks: list[str] = []
    needles = [s.encode("utf-8") for s in dict.fromkeys(forbidden) if s]
    for name in binaries:
        leaks += [f"{name} holds {n.decode()!r}" for n in needles if n in files[name]]
    results.append(Result("no build paths", not leaks, _names(leaks) if leaks else
                          f"no binary holds the {len(needles)} build or home paths"))
    return results


def record_problems(files: dict[str, bytes], info_dir: str) -> list[str]:
    record = files.get(f"{info_dir}/RECORD")
    if record is None:
        return ["no RECORD"]
    rows = {row[0]: row for row in csv.reader(io.StringIO(record.decode("utf-8"))) if row}
    problems = []
    for name, data in files.items():
        if name == f"{info_dir}/RECORD":
            continue
        row = rows.get(name)
        if row is None:
            problems.append(f"{name} not in RECORD")
        elif row[1] != record_hash(data) or row[2] != str(len(data)):
            problems.append(f"{name} differs from RECORD")
    problems += [f"{n} in RECORD but not in the wheel" for n in rows if n not in files]
    return problems


_CHECK_INSTALLED = r'''
import importlib, importlib.machinery, json, os, subprocess, sys, sysconfig
table_modules, launched = json.loads(sys.argv[1]), json.loads(sys.argv[2])
site = {os.path.realpath(sysconfig.get_paths()[k]) for k in ("purelib", "platlib")}
out = {"file": None, "not_compiled": [], "outside": [], "failed": [], "needs": {}, "launchers": {}}
import monorobot
out["file"] = monorobot.__file__
for name in ["monorobot", "monorobot._loader"] + table_modules:
    try:
        mod = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "monorobot":
            out["needs"][name] = exc.name
            continue
        out["failed"].append(f"{name}: {exc!r}")
        continue
    except Exception as exc:
        out["failed"].append(f"{name}: {exc!r}")
        continue
    loader = type(getattr(mod, "__loader__", None)).__name__
    wanted = "ExtensionFileLoader" if name in ("monorobot", "monorobot._loader") else "CompiledEngineLoader"
    if loader != wanted or type(mod.__spec__.loader).__name__ != wanted:
        out["not_compiled"].append(f"{name} ({loader})")
    path = os.path.realpath(getattr(mod, "__file__", "") or "")
    if not any(path.startswith(s + os.sep) for s in site):
        out["outside"].append(f"{name}: {path}")
for name in launched + ["monorobot"]:
    argv = [sys.executable, "-P", "-m", name] + (["--version"] if name == "monorobot" else [])
    done = subprocess.run(argv, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    ran = not any(word in done.stderr for word in ("Traceback", "No module named", "No code object"))
    out["launchers"][name] = [done.returncode, ran, done.stderr[-300:]]
print(json.dumps(out))
'''


def check_installed(wheel: Path, python: str) -> list[Result]:
    files, _ = read_wheel(wheel)
    table = json.loads(files[TABLE])
    modules = sorted(table["modules"])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV"))}
    env["PYTHONNOUSERSITE"] = "1"
    done = subprocess.run(
        [python, "-I", "-c", _CHECK_INSTALLED, json.dumps(modules), json.dumps(list(LAUNCHED))],
        capture_output=True, text=True, timeout=900, check=False, stdin=subprocess.DEVNULL, env=env,
        cwd=tempfile.gettempdir(),
    )
    if done.returncode != 0:
        return [Result("installed", False, f"the check could not run: {done.stderr.strip()[-2000:]}")]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    file = out["file"] or ""
    results = [Result("installed", "site-packages" in file and EXTENSION.search(file) is not None,
                      f"monorobot is {file}")]
    bad = out["failed"] + [f"{n}: not the compiled module" for n in out["not_compiled"]]
    bad += [f"{n}: outside site-packages" for n in out["outside"]]
    needs = sorted({v.split(".")[0] for v in out["needs"].values()})
    total = len(modules) + 2
    results.append(Result(
        "imports", not bad,
        _names(bad) if bad else
        f"{total - len(out['needs'])} of {total} modules imported, each the compiled one from site-packages"
        + (f"; {len(out['needs'])} need a robot or device extra not installed here ({', '.join(needs)})"
           if needs else ""),
    ))
    failed = {k: v for k, v in out["launchers"].items() if not v[1] or (k == "monorobot" and v[0] != 0)}
    results.append(Result("python -m", not failed, f"{failed}" if failed else
                          f"python -m monorobot --version and the {len(LAUNCHED)} launchers ran their module's main"))
    return results


def build(*, wheel: Path, out: Path, work: Path, uv: str, python: str, jobs: int, repo: Path) -> tuple[Path, dict]:
    files, infos = read_wheel(wheel)
    match = WHEEL_NAME.match(wheel.name)
    if not match or match.group("tags") != PLAIN_TAGS:
        raise BuildError(f"{wheel.name} is not a plain monorobot wheel (monorobot-<version>-{PLAIN_TAGS}.whl)")
    version = match.group("version")
    info_dir = dist_info(files)
    todo = plan(files)
    init = f"{PACKAGE}/__init__.py"
    epoch = os.environ.get("SOURCE_DATE_EPOCH") or str(calendar.timegm((*infos[init].date_time, 0, 0, 0)))
    date_time = infos[init].date_time

    say("the compile toolchain (uv.lock's compile group)")
    toolchain_python = toolchain(uv=uv, python=python, work=work, repo=repo)
    suffix = toolchain_suffix(toolchain_python)
    if not suffix.startswith(f".cpython-{PYTHON_MINOR[0]}{PYTHON_MINOR[1]}-"):
        raise BuildError(f"the toolchain's Python builds {suffix} extensions, not CPython 3.12's")

    shared_modules = sorted(module_name(p) for p in todo.compiled if p != init)
    groups = shared_files(shared_modules)
    packages = [module_name(p) for p in todo.compiled if p.endswith("/__init__.py") and p != init]
    table = module_table(groups, suffix, todo.launched, packages)
    path_of = {module_name(p): p for p in todo.compiled}
    loader_path = f"{LOADER_MODULE.replace('.', '/')}.py"
    say(f"{len(todo.compiled)} modules to compile into {len(groups)} shared files (and monorobot/__init__ and its "
        f"loader on their own), {len(todo.kept)} kept, {len(todo.launched)} launched, {len(todo.data)} data files")

    src = work / "src"
    if src.exists():
        shutil.rmtree(src)
    for path in todo.compiled:
        dest = src / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(files[path] + (INIT_TAIL.encode("utf-8") if path == init else b""))
    (src / loader_path).write_text(LOADER_SOURCE, encoding="utf-8")
    (src / SHARED_FOLDER).mkdir(parents=True, exist_ok=True)
    extensions = [
        {"name": f"{PACKAGE}.__init__", "sources": [init]},
        {"name": LOADER_MODULE, "sources": [loader_path]},
    ]
    extensions += [{"name": f"{SHARED_FOLDER.replace('/', '.')}.{shared_file_name(i, '')}",
                    "sources": [path_of[m] for m in group]} for i, group in enumerate(groups)]
    say(f"compiling with {jobs} jobs")
    inits = {path_of[m]: init_rename(m) for m in shared_modules}
    compiled = compile_modules(python=toolchain_python, src=src, sources=[*todo.compiled, loader_path],
                               extensions=extensions, work=work, jobs=jobs, epoch=epoch, inits=inits)

    result: dict[str, bytes] = {}
    for path in todo.data + todo.kept:
        result[path] = files[path]
    binaries = [f"{PACKAGE}/__init__{suffix}", f"{LOADER_MODULE.replace('.', '/')}{suffix}"]
    binaries += [f"{SHARED_FOLDER}/{f}" for f in table["files"]]
    for name in binaries:
        built = src / name
        if not built.is_file():
            raise BuildError(f"the compile made no {name}")
        strip_binary(built)
        result[name] = built.read_bytes()
    result[TABLE] = (json.dumps(table, indent=1, sort_keys=True) + "\n").encode("utf-8")
    for module in todo.launched:
        result[f"{module.replace('.', '/')}/__main__.py"] = launcher_text(module).encode("utf-8")
    result.update(public_stubs(files))
    tag = f"{CPYTHON_TAG}-{CPYTHON_TAG}-{platform_tag(compiled.platform)}"
    for name, data in files.items():
        if name.startswith(f"{info_dir}/") and name not in (f"{info_dir}/RECORD", f"{info_dir}/WHEEL"):
            result[name] = data
    result[f"{info_dir}/WHEEL"] = wheel_metadata(tag, f"build_compiled_wheel.py (Cython {compiled.cython})")

    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"monorobot-{version}-{tag}.whl"
    write_wheel(dest, result, info_dir=info_dir, date_time=date_time)
    return dest, files


def build_plain(*, uv: str, python: str, work: Path, repo: Path) -> Path:
    epoch = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%ct"], capture_output=True, text=True,
                           check=False).stdout.strip() or "315532800"
    plain = work / "plain"
    if plain.exists():
        shutil.rmtree(plain)
    _run([uv, "build", "--wheel", "--out-dir", str(plain), "--python", python, str(repo)],
         env=clean_env(work, {"SOURCE_DATE_EPOCH": epoch}), timeout=TOOLCHAIN_TIMEOUT_S, what="uv build --wheel")
    wheels = sorted(plain.glob(f"monorobot-*-{PLAIN_TAGS}.whl"))
    if len(wheels) != 1:
        raise BuildError(f"uv build made {len(wheels)} wheels")
    return wheels[0]


def _print(results: list[Result]) -> bool:
    for r in results:
        print(r.line(), flush=True)
    failed = [r for r in results if not r.ok]
    say(f"{len(results) - len(failed)} of {len(results)} checks passed")
    return not failed


def default_forbidden(work: Path | None) -> list[str]:
    found = [str(Path.home())]
    if work is not None:
        found += [str(work), str(work.resolve())]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--wheel", type=Path, help="the plain wheel to compile (default: build one from this checkout)")
    parser.add_argument("--out", type=Path, help="the folder the compiled wheel goes to")
    parser.add_argument("--work", type=Path, help="the build folder (default: a new temporary one, removed after)")
    parser.add_argument("--uv", default=None, help="the uv to use (default: the one on the PATH)")
    parser.add_argument("--python", default=None, help="the Python 3.12 to build for (default: this one)")
    parser.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)))
    parser.add_argument("--repo", type=Path, default=REPO, help="the checkout whose uv.lock pins the toolchain")
    parser.add_argument("--verify", type=Path, metavar="WHEEL", help="only check a compiled wheel")
    parser.add_argument("--check-installed", type=Path, metavar="WHEEL",
                        help="import every module of WHEEL from --python, which has it installed")
    args = parser.parse_args(argv)

    python = args.python or sys.executable
    try:
        if args.verify:
            return 0 if _print(verify(args.verify, forbidden=default_forbidden(None))) else 1
        if args.check_installed:
            return 0 if _print(check_installed(args.check_installed, python)) else 1
        if args.out is None:
            parser.error("--out is needed to build")
        uv = args.uv or shutil.which("uv")
        if uv is None:
            raise BuildError("no uv on the PATH (pass --uv)")
        version = subprocess.run([python, "-c", "import sys; print(sys.version_info[:2])"], capture_output=True,
                                 text=True, check=False).stdout.strip()
        if version != str(PYTHON_MINOR):
            raise BuildError(f"{python} is Python {version}; the engine is compiled for {PYTHON_MINOR}")
        work = (args.work or Path(tempfile.mkdtemp(prefix="monorobot-compile-"))).resolve()
        work.mkdir(parents=True, exist_ok=True)
        try:
            wheel = args.wheel.resolve() if args.wheel else build_plain(uv=uv, python=python, work=work, repo=args.repo)
            dest, plain = build(wheel=wheel, out=args.out.resolve(), work=work, uv=uv, python=python, jobs=args.jobs,
                                repo=args.repo.resolve())
            ok = _print(verify(dest, forbidden=default_forbidden(work), plain=plain))
        finally:
            if args.work is None:
                shutil.rmtree(work, ignore_errors=True)
        if not ok:
            dest.unlink(missing_ok=True)
            return 1
        print(f"WHEEL={dest}", flush=True)
        return 0
    except BuildError as exc:
        say(str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
