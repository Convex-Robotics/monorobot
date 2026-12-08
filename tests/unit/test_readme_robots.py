"""The "Supported robots" table of docs/robots.md is written by hand; this keeps it in step with the robot table."""

from __future__ import annotations

import re
from pathlib import Path

from monorobot.detect.types import ROBOT_TYPES

REPO_ROOT = Path(__file__).resolve().parents[2]
ROBOTS = REPO_ROOT / "docs" / "robots.md"
README = REPO_ROOT / "README.md"


def _rows() -> list[str]:
    text = ROBOTS.read_text(encoding="utf-8")
    section = text.split("# Supported robots\n", 1)[1]
    rows = []
    for line in section.splitlines():
        if line.startswith("|"):
            rows.append(line)
        elif rows:
            break
    return rows[2:]       # the header and its rule


def _slugs(row: str) -> set[str]:
    return set(re.findall(r"`([a-z][a-z0-9_]+)`", row.split("|")[2]))


def test_the_table_is_found() -> None:
    rows = _rows()
    assert len(rows) >= 7
    assert all(_slugs(row) for row in rows)


def test_every_robot_that_is_not_simulated_has_a_row() -> None:
    listed = {slug for row in _rows() for slug in _slugs(row)}
    missing = [rt.slug for rt in ROBOT_TYPES.values() if not rt.simulated and rt.slug not in listed]
    assert missing == []


def test_every_slug_in_the_table_is_a_robot_type() -> None:
    listed = {slug for row in _rows() for slug in _slugs(row)}
    assert listed - set(ROBOT_TYPES) == set()


def test_a_preview_robot_s_row_says_preview() -> None:
    for row in _rows():
        if any(ROBOT_TYPES[slug].preview for slug in _slugs(row) if slug in ROBOT_TYPES):
            assert "Preview" in row, row


NEW_IN_0_5_0 = (
    "hf_so101_bimanual", "hf_so101_bimanual_leader", "lerobot_lekiwi", "interbotix_wx250s", "interbotix_vx300s",
    "interbotix_wx250s_leader", "robotis_omx_f", "robotis_omx_l", "trossen_wxai", "trossen_wxai_leader",
    "elephant_mycobot_280", "elephant_mycobot_320", "elephant_mecharm_270", "aldebaran_nao6", "enactic_openarm_v1",
    "enactic_openarm_v1_bimanual", "kinova_gen3_7dof", "kinova_gen3_6dof", "rainbow_rby1_a", "rainbow_rby1_m",
    "interbotix_px100", "interbotix_px150", "interbotix_rx150", "interbotix_rx200", "interbotix_wx200",
    "interbotix_wx250", "interbotix_vx250", "interbotix_vx300", "interbotix_vx300s_leader",
    "robotis_open_manipulator_x", "xlerobot_omni", "koch_v11_follower", "koch_v11_leader",
)


def test_each_robot_new_in_0_5_0_has_a_row_and_an_entry_in_the_notes() -> None:
    listed = {slug for row in _rows() for slug in _slugs(row)}
    notes = (REPO_ROOT / "docs" / "release-notes-0.5.0.md").read_text(encoding="utf-8")
    assert [slug for slug in NEW_IN_0_5_0 if slug not in listed or f"`{slug}`" not in notes] == []


NERO_CAVEAT = ("On the NERO, the frames of its seventh joint (0x170 out, 0x2A9 in) and the 0xFF byte that enables its "
               "motors are not confirmed in the maker's sources.")


def test_the_nero_row_and_the_release_notes_say_what_is_unconfirmed() -> None:
    [row] = [row for row in _rows() if "agilex_nero" in _slugs(row)]
    assert NERO_CAVEAT in row
    notes = (REPO_ROOT / "docs" / "release-notes-0.5.0.md").read_text(encoding="utf-8")
    assert NERO_CAVEAT in " ".join(notes.split())


def test_the_xarm_row_and_the_release_notes_say_connect_never_clears_an_error() -> None:
    [row] = [row for row in _rows() if "ufactory_xarm6" in _slugs(row)]
    notes = " ".join((REPO_ROOT / "docs" / "release-notes-0.5.0.md").read_text(encoding="utf-8").split())
    for text in (row, notes):
        assert "refuses an arm that reports an error or a warning" in text and "`clear_errors()`" in text
    assert "uv run --extra ufactory_xarm python scripts/check_xarm.py" in notes


PIPER_END = (
    "finishes normally with every motor on first moves the arm slowly to its home pose, then sends that stop. "
    "A Stop, an app that fails while run from the window, an arm with only some motors on, or a move home that "
    "fails sends the stop where the arm is."
)


def test_the_piper_row_the_notes_and_the_type_say_when_the_end_of_an_app_moves_home() -> None:
    [row] = [row for row in _rows() if "agilex_piper" in _slugs(row)]
    notes = " ".join((REPO_ROOT / "docs" / "release-notes-0.5.0.md").read_text(encoding="utf-8").split())
    toml = (REPO_ROOT / "monorobot" / "robot_types" / "agilex_piper.toml").read_text(encoding="utf-8")
    toml_comment = " ".join(line.lstrip("# ") for line in toml.splitlines() if line.startswith("#"))
    for text in (row, notes, toml_comment):
        assert PIPER_END in text
        assert "An app that ends with the motors on" not in text


def test_the_readme_lists_robots_by_kind_and_links_the_full_table() -> None:
    text = README.read_text(encoding="utf-8")
    section = text.split("\n## Robots\n", 1)[1].split("\n## ", 1)[0]
    kinds = [line.split("**")[1] for line in section.splitlines() if line.startswith("- **")]
    assert kinds == ["Arms:", "Mobile bases:", "Legged robots:", "Humanoids:", "Heads:", "Simulated:"]
    assert "https://convexrobotics.ai/docs/robots/" in section


# A README example whose every type is a preview says "(preview)"; one that has run on a real robot does not.
README_EXAMPLES = {
    "Hugging Face SO-101": ("hf_so101_follower",), "I2RT YAM Pro": ("i2rt_yam_pro_follower",),
    "Lynxmotion AL5D": ("lynxmotion_al5d",), "UFACTORY xArm": ("ufactory_xarm6",),
    "iRobot Create 2": ("irobot_create2",), "Unitree Go2 EDU": ("unitree_go2",),
    "SoftBank Pepper": ("softbank_pepper",), "Pollen Robotics Reachy Mini": ("pollen_reachy_mini",),
}


def test_the_readme_marks_its_preview_examples() -> None:
    section = README.read_text(encoding="utf-8").split("\n## Robots\n", 1)[1].split("\n## ", 1)[0]
    for name, slugs in README_EXAMPLES.items():
        assert name in section, name
        preview = all(ROBOT_TYPES[slug].preview for slug in slugs)
        assert (f"{name} (preview)" in section) == preview, name
