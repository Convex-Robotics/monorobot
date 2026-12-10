"""The UFACTORY driver's limits equal the SDK's own table, read here on its own from the vendored x_config.py, and
agree with MuJoCo Menagerie's xArm 7 and Lite 6."""

from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path
from typing import Any

import pytest

from monorobot.detect.types import ROBOT_TYPES
from monorobot.hal.adapters.ufactory_xarm import adapter as xa
from monorobot.hal.capabilities import normalize_capabilities
from tests.robots.limits import assert_each_limit_is_refused

pytestmark = pytest.mark.unit

FOLDER = Path(xa.__file__).parent / "sdk_limits"
SLUGS = sorted(xa.ADAPTERS)
MENAGERIE = "370c43965323c0944b433b202aac5058b5f907a9"
# MuJoCo Menagerie at that commit, the joints' range attributes, as written (ufactory_xarm7/xarm7.xml takes the
# joint class default of -6.28319 6.28319 where a joint has none; ufactory_lite6/lite6.xml writes every one).
_FULL = (-6.28319, 6.28319)
MENAGERIE_RANGES = {
    "ufactory_xarm7": (_FULL, (-2.059, 2.0944), _FULL, (-0.19198, 3.927), _FULL, (-1.69297, 3.14159), _FULL),
    "ufactory_lite6": (_FULL, (-2.61799, 2.61799), (-0.061087, 5.23599), _FULL, (-2.1642, 2.1642), _FULL),
}
# The table each type's own arm uses in the SDK (the first of each model's tables).
MENAGERIE_TABLE = {"ufactory_xarm7": "XARM7_X4", "ufactory_lite6": "XARM6_X9"}


class _Reader:
    """Evaluates the table's few kinds of expression: numbers, -x, a * b, math.pi, Axis.X and Type.X, and tuples,
    lists and dicts of them. Nothing else is run."""

    def __init__(self, names: dict[str, int]) -> None:
        self.names = names

    def value(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self.value(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            return self.value(node.left) * self.value(node.right)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if (node.value.id, node.attr) == ("math", "pi"):
                return math.pi
            return self.names[f"{node.value.id}.{node.attr}"]
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(self.value(item) for item in node.elts)
        if isinstance(node, ast.Dict):
            return {self.value(k): self.value(v) for k, v in zip(node.keys, node.values, strict=True)}
        raise AssertionError(f"x_config.py holds an expression this reader does not know: {ast.dump(node)}")


def _robot_class() -> ast.ClassDef:
    tree = ast.parse((FOLDER / "x_config.py.txt").read_text(encoding="utf-8"))
    xconf = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "XCONF")
    return next(n for n in xconf.body if isinstance(n, ast.ClassDef) and n.name == "Robot")


def source_tables() -> tuple[dict[str, int], dict[int, dict[int, tuple]]]:
    """The type names (``"XARM6_X4"`` -> 6) and ``JOINT_LIMITS`` (axis -> type -> limits) of the vendored file."""
    robot = _robot_class()
    names: dict[str, int] = {}
    for inner in (n for n in robot.body if isinstance(n, ast.ClassDef) and n.name in ("Axis", "Type")):
        for item in inner.body:
            if isinstance(item, ast.Assign) and isinstance(item.value, ast.Constant):
                names[f"{inner.name}.{item.targets[0].id}"] = item.value.value  # type: ignore[attr-defined]
    table = next(n for n in robot.body if isinstance(n, ast.Assign) and n.targets[0].id == "JOINT_LIMITS")  # type: ignore[attr-defined]
    return names, _Reader(names).value(table.value)


def source_limits(slug: str) -> list[tuple[tuple[float, float], ...]]:
    names, table = source_tables()
    model = xa.MODELS[slug]
    return [table[model.axis][names[f"Type.{key}"]] for key in model.source_tables]


@pytest.mark.parametrize("slug", SLUGS)
def test_the_limits_are_the_tighter_of_the_source_s_tables(slug: str) -> None:
    tables = source_limits(slug)
    caps = normalize_capabilities(xa.ADAPTERS[slug].CAPABILITIES)
    model = xa.MODELS[slug]
    assert all(len(t) == model.axis for t in tables)
    expected = [(max(t[i][0] for t in tables), min(t[i][1] for t in tables)) for i in range(model.axis)]
    assert caps["joint_limits_lo"] == [lo for lo, _ in expected], f"{slug} lower limits"
    assert caps["joint_limits_hi"] == [hi for _, hi in expected], f"{slug} upper limits"


def test_each_model_s_tables_are_the_ones_its_arm_uses() -> None:
    names, table = source_tables()
    for slug, model in xa.MODELS.items():
        # The type the arm reports is the first table; the 1305 one is the same type with 1305 after it.
        assert names[f"Type.{model.source_tables[0]}"] == model.device_type, slug
        for later in model.source_tables[1:]:
            assert names[f"Type.{later}"] == int(f"{model.axis}1305"), slug
    # The Lite 6 and the 850 are 6-joint types of their own (the SDK's is_lite6 and is_850).
    assert names["Type.XARM6_X9"] == 9 and names["Type.XARM6_X12"] == 12
    assert set(table) == {5, 6, 7}


@pytest.mark.parametrize("slug", sorted(MENAGERIE_RANGES))
def test_the_source_agrees_with_mujoco_menagerie(slug: str) -> None:
    names, table = source_tables()
    model = xa.MODELS[slug]
    own = table[model.axis][names[f"Type.{MENAGERIE_TABLE[slug]}"]]
    menagerie = MENAGERIE_RANGES[slug]
    for i, ((lo, hi), (m_lo, m_hi)) in enumerate(zip(own, menagerie, strict=True)):
        assert lo == pytest.approx(m_lo, abs=1e-3) and hi == pytest.approx(m_hi, abs=1e-3), f"{slug} joint {i + 1}"
    # The driver's limits are inside the model's range, rounding aside.
    for (lo, hi), (m_lo, m_hi) in zip(model.limits_rad, menagerie, strict=True):
        assert m_lo - 1e-4 <= lo < hi <= m_hi + 1e-4


@pytest.mark.parametrize("slug", SLUGS)
def test_one_degree_past_each_limit_is_refused(slug: str) -> None:
    assert_each_limit_is_refused(xa.ADAPTERS[slug], [0.0] * xa.MODELS[slug].axis)


@pytest.mark.parametrize("slug", SLUGS)
def test_the_driver_refuses_one_degree_past_each_limit_itself(slug: str) -> None:
    cls = xa.ADAPTERS[slug]
    adapter = cls(host="192.0.2.1")
    lo, hi = cls.CAPABILITIES["joint_limits_lo"], cls.CAPABILITIES["joint_limits_hi"]
    for i in range(cls.MODEL.axis):
        for past in (lo[i] - math.radians(1.0), hi[i] + math.radians(1.0)):
            target = [0.0] * cls.MODEL.axis
            target[i] = past
            with pytest.raises(ValueError, match=f"joint {i} "):
                adapter.move_joints(target)


def test_the_files_are_the_downloaded_ones() -> None:
    lines = (FOLDER / "SOURCE.txt").read_text(encoding="utf-8").splitlines()
    assert any("xarm-python-sdk 1.18.12" in line for line in lines)
    sums = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and len(parts[1]) == 64:
            sums[parts[0]] = parts[1]
    assert set(sums) == {"x_config.py.txt", "LICENSE"}
    for name, digest in sums.items():
        assert hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() == digest, name


def test_the_wheel_the_file_came_from_is_the_locked_one() -> None:
    lock = (Path(xa.__file__).parents[4] / "uv.lock").read_text(encoding="utf-8")
    wheel = "ac656adba70bbb6bf1c28099003197a04c3ddb30fd5999721d1390a4fda5f51c"
    assert f"xarm_python_sdk-1.18.12-py3-none-any.whl\", hash = \"sha256:{wheel}\"" in lock
    assert wheel in (FOLDER / "SOURCE.txt").read_text(encoding="utf-8")


def test_the_licence_is_beside_the_file() -> None:
    text = (FOLDER / "LICENSE").read_text(encoding="utf-8")
    assert "Copyright (c) 2018, UFACTORY Inc." in text
    assert "Neither the name of the copyright holder" in text


def test_notice_names_the_vendored_table() -> None:
    notice = (Path(xa.__file__).parents[4] / "NOTICE").read_text(encoding="utf-8")
    assert "Vendored: monorobot/hal/adapters/ufactory_xarm/sdk_limits/" in notice
    assert "xarm-python-sdk" in notice


@pytest.mark.parametrize("slug", SLUGS)
def test_the_row_names_its_source(slug: str) -> None:
    row = ROBOT_TYPES[slug]
    model = xa.MODELS[slug]
    assert row.preview is True
    assert row.tested_against == "a stand-in for xarm-python-sdk 1.18.12"
    assert row.limits_source is not None and "xarm-python-sdk 1.18.12" in row.limits_source
    assert "x_config.py" in row.limits_source and "JOINT_LIMITS" in row.limits_source
    if slug in MENAGERIE_RANGES:
        assert MENAGERIE in row.limits_source
    assert row.joints == model.joint_names
    assert row.model == model.model
    assert row.stop_effect == "stops" and row.capabilities == ("arm",)
    assert row.default_net_port == 502 and row.address_kwargs == ("host", "net_port")
    assert row.extra == "ufactory_xarm"
