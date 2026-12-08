"""``packaging/pyproject_edit.py``: one value written into ``pyproject.toml`` as a text edit, the rest kept."""

from __future__ import annotations

import os
import stat
import tomllib
from pathlib import Path

import pytest

from monorobot.packaging import pyproject_edit
from monorobot.packaging.pyproject_edit import (
    PyprojectEditError,
    set_tool_value,
    set_value,
    set_value_in_text,
    toml_string,
)

pytestmark = pytest.mark.unit

PROJECT = """\
[project]
name = "desk-lamp"   # the app's name
version = "0.3.1"
dependencies = [
    "monorobot",
]
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "pyproject.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _tool(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))["tool"]["monorobot"]


def test_a_file_with_no_tool_table_gets_one_at_the_end(tmp_path: Path) -> None:
    path = _write(tmp_path, PROJECT)
    set_tool_value(path, "description", "Points a lamp where you work.")
    text = path.read_text(encoding="utf-8")
    assert text == PROJECT + '\n[tool.monorobot]\ndescription = "Points a lamp where you work."\n'
    assert _tool(path) == {"description": "Points a lamp where you work."}


def test_a_file_with_no_final_line_break(tmp_path: Path) -> None:
    path = _write(tmp_path, PROJECT.rstrip("\n"))
    set_tool_value(path, "description", "Hello.")
    assert tomllib.loads(path.read_text(encoding="utf-8"))["project"]["version"] == "0.3.1"
    assert _tool(path) == {"description": "Hello."}


def test_a_tool_table_without_the_key_gets_it_after_its_header(tmp_path: Path) -> None:
    original = PROJECT + '\n[tool.monorobot]\nauthor = "tinkerbench"\nrobots = ["lynxmotion_al5d"]\n'
    path = _write(tmp_path, original)
    set_tool_value(path, "description", "New text.")
    text = path.read_text(encoding="utf-8")
    assert '[tool.monorobot]\ndescription = "New text."\nauthor = "tinkerbench"\n' in text
    assert _tool(path) == {"description": "New text.", "author": "tinkerbench", "robots": ["lynxmotion_al5d"]}


def test_an_existing_value_is_replaced_and_every_other_line_kept(tmp_path: Path) -> None:
    original = (
        PROJECT
        + "\n# Store settings.\n[tool.monorobot]\n"
        + 'author = "tinkerbench"\n'
        + '  description = "old one"\n'
        + 'gpu = "no"\n'
    )
    path = _write(tmp_path, original)
    set_tool_value(path, "description", "The new one.")
    assert path.read_text(encoding="utf-8") == original.replace('"old one"', '"The new one."')


def test_a_multi_line_value_is_replaced_whole(tmp_path: Path) -> None:
    original = PROJECT + '\n[tool.monorobot]\ndescription = """\nTwo\n[lines]\n"""\nlicense = "MIT"\n'
    path = _write(tmp_path, original)
    set_tool_value(path, "description", "One line.")
    assert path.read_text(encoding="utf-8") == PROJECT + (
        '\n[tool.monorobot]\ndescription = "One line."\nlicense = "MIT"\n'
    )


def test_other_tables_after_it_stay_where_they_are(tmp_path: Path) -> None:
    original = (
        PROJECT
        + '\n[tool.monorobot]\nauthor = "tinkerbench"\n'
        + '\n[tool.monorobot.weights]\n"weights/model.pt" = "hf://acme/lamp/model.pt"\n'
        + '\n[tool.monorobot.store]\nicon = "store/icon.png"\n'
        + '\n[[tool.other.list]]\ndescription = "not this one"\n'
    )
    path = _write(tmp_path, original)
    set_tool_value(path, "description", "Lamp.")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data["tool"]["monorobot"]["description"] == "Lamp."
    assert data["tool"]["monorobot"]["weights"] == {"weights/model.pt": "hf://acme/lamp/model.pt"}
    assert data["tool"]["monorobot"]["store"] == {"icon": "store/icon.png"}
    assert data["tool"]["other"]["list"] == [{"description": "not this one"}]
    assert data["project"] == tomllib.loads(PROJECT)["project"]


def test_only_a_sub_table_present_adds_the_table_itself(tmp_path: Path) -> None:
    original = PROJECT + '\n[tool.monorobot.weights]\n"weights/a.pt" = "hf://acme/lamp/a.pt"\n'
    path = _write(tmp_path, original)
    set_tool_value(path, "description", "Lamp.")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data["tool"]["monorobot"] == {"weights": {"weights/a.pt": "hf://acme/lamp/a.pt"}, "description": "Lamp."}


def test_the_same_key_in_another_table_is_left_alone(tmp_path: Path) -> None:
    original = '[project]\nname = "x"\ndescription = "project text"\n\n[tool.monorobot]\nlicense = "MIT"\n'
    path = _write(tmp_path, original)
    set_tool_value(path, "description", "tool text")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data["project"]["description"] == "project text"
    assert data["tool"]["monorobot"]["description"] == "tool text"


def test_windows_line_endings_are_kept(tmp_path: Path) -> None:
    original = '[project]\r\nname = "x"\r\n\r\n[tool.monorobot]\r\nlicense = "MIT"\r\n'
    path = tmp_path / "pyproject.toml"
    path.write_bytes(original.encode())
    set_tool_value(path, "description", "Hi.")
    assert path.read_bytes() == (
        b'[project]\r\nname = "x"\r\n\r\n[tool.monorobot]\r\ndescription = "Hi."\r\nlicense = "MIT"\r\n'
    )


def test_another_table_works_too(tmp_path: Path) -> None:
    path = _write(tmp_path, PROJECT)
    set_value(path, ("project",), "version", "0.1.0")
    assert path.read_text(encoding="utf-8") == PROJECT.replace('"0.3.1"', '"0.1.0"')


@pytest.mark.parametrize("text", [
    'It says "hello" and waves.',
    "A path like C:\\robots\\lamp and a backslash at the end \\",
    "Bougie de bureau: déjà vu, 日本語, émoji 🤖",
    "Tab\there, a line\nbreak, a bell \x07 and a delete \x7f",
    "''' and \"\"\" and # not a comment",
    "",
])
def test_the_value_read_back_equals_the_text(tmp_path: Path, text: str) -> None:
    path = _write(tmp_path, PROJECT + '\n[tool.monorobot]\ndescription = "old"\n')
    set_tool_value(path, "description", text)
    assert _tool(path)["description"] == text
    assert "\n" not in path.read_text(encoding="utf-8").split("description = ", 1)[1].split("\n", 1)[0]


def test_toml_string_escapes() -> None:
    assert toml_string('a"b\\c') == '"a\\"b\\\\c"'
    assert toml_string("\x01") == '"\\u0001"'
    with pytest.raises(PyprojectEditError, match="lone surrogate"):
        toml_string("bad \ud800")


def test_invalid_toml_is_refused_and_left_as_it_was(tmp_path: Path) -> None:
    original = "[project\nname = 1\n"
    path = _write(tmp_path, original)
    with pytest.raises(PyprojectEditError, match="not valid TOML"):
        set_tool_value(path, "description", "x")
    assert path.read_text(encoding="utf-8") == original


def test_a_layout_it_cannot_edit_safely_is_refused(tmp_path: Path) -> None:
    # tool.monorobot set with dotted keys from [tool]: adding a [tool.monorobot] header would redefine it.
    original = '[project]\nname = "x"\n\n[tool]\nmonorobot.license = "MIT"\n'
    path = _write(tmp_path, original)
    with pytest.raises(PyprojectEditError):
        set_tool_value(path, "description", "x")
    assert path.read_text(encoding="utf-8") == original


def test_a_tool_monorobot_that_is_not_a_table_is_refused(tmp_path: Path) -> None:
    original = '[tool]\nmonorobot = "nope"\n'
    path = _write(tmp_path, original)
    with pytest.raises(PyprojectEditError, match="not a table"):
        set_tool_value(path, "description", "x")
    assert path.read_text(encoding="utf-8") == original


def test_a_link_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "real.toml"
    real.write_text(PROJECT, encoding="utf-8")
    link = tmp_path / "pyproject.toml"
    link.symlink_to(real)
    with pytest.raises(PyprojectEditError, match="is a link"):
        set_tool_value(link, "description", "x")
    assert real.read_text(encoding="utf-8") == PROJECT


def test_bad_names_are_refused(tmp_path: Path) -> None:
    with pytest.raises(PyprojectEditError):
        set_value_in_text(PROJECT, ("tool", "mono robot"), "description", "x")
    with pytest.raises(PyprojectEditError):
        set_value_in_text(PROJECT, ("tool", "monorobot"), "a.b", "x")


def test_a_file_that_reads_back_differently_is_put_back(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path, PROJECT)
    os.chmod(path, 0o640)
    real_write = pyproject_edit._write
    writes: list[bytes] = []

    def corrupting_write(target: Path, data: bytes, mode: int) -> None:
        writes.append(data)
        real_write(target, data if len(writes) > 1 else data + b"\nbroken = [\n", mode)

    monkeypatch.setattr(pyproject_edit, "_write", corrupting_write)
    with pytest.raises(PyprojectEditError, match="put back"):
        set_tool_value(path, "description", "x")
    assert path.read_text(encoding="utf-8") == PROJECT
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


def test_the_file_keeps_its_mode_and_leaves_no_temp_file(tmp_path: Path) -> None:
    path = _write(tmp_path, PROJECT)
    os.chmod(path, 0o644)
    set_tool_value(path, "description", "x")
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pyproject.toml"]
