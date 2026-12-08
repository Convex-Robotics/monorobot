"""Today's robots stay exactly as they were: the table, the registry maps and the env lists, against a golden file.

Never rewrite the golden file to make this test pass: a difference means a robot of today changed.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.unit import robot_table_snapshot

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
GOLDEN = HERE / "golden" / "robot_table.json"
SNAPSHOT_SCRIPT = HERE / "robot_table_snapshot.py"

TODAY_DRIVER_FAMILIES = ["hf_so101", "i2rt_yam_pro", "unitree_go2", "softbank_pepper"]


_WHICH_MONOROBOT = (
    "import json, sysconfig, monorobot; "
    "paths = sysconfig.get_paths(); "
    "print(json.dumps({'file': monorobot.__file__, 'site': sorted({paths['purelib'], paths['platlib']})}))"
)


def _fresh_snapshot() -> str:
    out = subprocess.run(
        [sys.executable, "-I", str(SNAPSHOT_SCRIPT)],
        capture_output=True, text=True, encoding="utf-8", check=True, cwd=REPO_ROOT, timeout=120,
    )
    return out.stdout


def _snapshot_monorobot() -> tuple[Path, list[Path]]:
    out = subprocess.run(
        [sys.executable, "-I", "-c", _WHICH_MONOROBOT],
        capture_output=True, text=True, encoding="utf-8", check=True, cwd=REPO_ROOT, timeout=120,
    )
    found = json.loads(out.stdout)
    return Path(found["file"]).resolve(), [Path(site).resolve() for site in found["site"]]


def _is_this_checkout(package_file: Path, repo_root: Path, site_dirs: list[Path]) -> bool:
    if package_file.is_relative_to(repo_root / "monorobot"):
        return True
    return any(package_file.is_relative_to(site / "monorobot") for site in site_dirs)


def test_the_snapshot_reads_this_checkout() -> None:
    # ``python -I`` leaves the checkout off sys.path, so an editable install of another worktree would be compared.
    package_file, site_dirs = _snapshot_monorobot()
    assert _is_this_checkout(package_file, REPO_ROOT.resolve(), site_dirs), (
        f"the snapshot loads {package_file}, which is neither {REPO_ROOT / 'monorobot'} nor a wheel in "
        f"{', '.join(map(str, site_dirs))}"
    )


def test_another_worktree_is_not_this_checkout(tmp_path: Path) -> None:
    here, other, site = tmp_path / "here", tmp_path / "other", tmp_path / "venv" / "site-packages"
    assert _is_this_checkout(here / "monorobot" / "__init__.py", here, [site])
    assert _is_this_checkout(site / "monorobot" / "__init__.py", here, [site])
    assert not _is_this_checkout(other / "monorobot" / "__init__.py", here, [site])
    assert not _is_this_checkout(here / "monorobot_old" / "__init__.py", here, [site])


def test_the_table_is_what_it_was() -> None:
    package_file, site_dirs = _snapshot_monorobot()
    assert _is_this_checkout(package_file, REPO_ROOT.resolve(), site_dirs), package_file
    assert _fresh_snapshot() == GOLDEN.read_text(encoding="utf-8")


def test_today_s_driver_families_keep_their_order() -> None:
    from monorobot.detect.types import driver_families

    found = driver_families()
    assert set(TODAY_DRIVER_FAMILIES) <= set(found)
    assert [family for family in found if family in TODAY_DRIVER_FAMILIES] == TODAY_DRIVER_FAMILIES


def test_no_robot_of_today_is_a_preview() -> None:
    from monorobot.detect.types import ROBOT_TYPES

    # The Go2 runs on a transport that has never been run on a real robot.
    for slug in robot_table_snapshot.TODAY_SLUGS:
        assert getattr(ROBOT_TYPES[slug], "preview", False) is (slug == "unitree_go2"), slug
