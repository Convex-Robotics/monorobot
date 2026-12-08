"""Write the Reachy Mini joint limits the driver reads from the maker's wheel, or check the written files.

    python -I scripts/derive_reachy_mini_urdf.py reachy_mini-1.14.0-py3-none-any.whl          # writes them
    python -I scripts/derive_reachy_mini_urdf.py reachy_mini-1.14.0-py3-none-any.whl --check  # exit 1 if they differ

The wheel is the one on the package index (its SHA-256 is checked first). From its
``reachy_mini/descriptions/reachy_mini/urdf/robot.urdf`` this keeps the nine joints a motor turns (``yaw_body``,
``stewart_1`` to ``stewart_6``, ``right_antenna``, ``left_antenna``): each joint's name, type, parent, child and
``<limit>``, and an empty ``<link>`` for each link they name. No mesh, no origin, no inertia, no passive joint.
It also copies the wheel's LICENSE (Apache-2.0). Nothing of the wheel is imported or run: it is read as a zip file.
Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import xml.etree.ElementTree as ElementTree
import zipfile
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "monorobot" / "hal" / "adapters" / "pollen_reachy_mini" / "description"
DERIVED = OUT_DIR / "reachy_mini_joints.urdf"
LICENSE = OUT_DIR / "LICENSE"

WHEEL_SHA256 = "7fc5fb12d209d59ee053590ac43f13ee712c9906793b00f733bef67f554f77b9"
URDF_IN_WHEEL = "reachy_mini/descriptions/reachy_mini/urdf/robot.urdf"
URDF_SHA256 = "0a95c5e5506019e1f049d8b9ea9d9c5af941824d8579afc32c08547375b6b744"
LICENSE_IN_WHEEL = "reachy_mini-1.14.0.dist-info/licenses/LICENSE"
LICENSE_SHA256 = "1cd66cd7ef50bb247f43d247f7c2a3259a600d951170e778d75c9278e5680f03"

MOTOR_JOINTS = ("yaw_body", "stewart_1", "stewart_2", "stewart_3", "stewart_4", "stewart_5", "stewart_6",
                "right_antenna", "left_antenna")
LIMIT_KEYS = ("lower", "upper", "effort", "velocity")

HEADER = (
    " Written by scripts/derive_reachy_mini_urdf.py from reachy_mini/descriptions/reachy_mini/urdf/robot.urdf in the "
    "reachy_mini 1.14.0 wheel (Pollen Robotics, Apache-2.0, see LICENSE). Do not edit: run the script. Only the nine "
    "joints a motor turns, with their limits as the maker wrote them; no meshes. See SOURCE.txt. "
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_wheel(wheel: Path) -> tuple[bytes, bytes]:
    """The maker's robot.urdf and LICENSE, after checking the wheel's and their SHA-256."""
    if _sha256(wheel.read_bytes()) != WHEEL_SHA256:
        raise SystemExit(f"{wheel} is not the reachy_mini 1.14.0 wheel (its SHA-256 differs)")
    with zipfile.ZipFile(wheel) as archive:
        urdf = archive.read(URDF_IN_WHEEL)
        licence = archive.read(LICENSE_IN_WHEEL)
    if _sha256(urdf) != URDF_SHA256 or _sha256(licence) != LICENSE_SHA256:
        raise SystemExit(f"{wheel}: robot.urdf or LICENSE is not the file this script was written from")
    return urdf, licence


def derive(urdf: bytes) -> str:
    """The stripped URDF, as text."""
    root = ElementTree.fromstring(urdf)
    joints = {joint.get("name"): joint for joint in root.findall("joint")}
    out = ElementTree.Element("robot", {"name": "reachy_mini"})
    out.append(ElementTree.Comment(HEADER))
    links: list[str] = []
    kept: list[ElementTree.Element] = []
    for name in MOTOR_JOINTS:
        joint = joints.get(name)
        if joint is None:
            raise SystemExit(f"robot.urdf has no joint {name!r}")
        limit = joint.find("limit")
        if limit is None:
            raise SystemExit(f"robot.urdf: joint {name!r} has no <limit>")
        parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
        element = ElementTree.Element("joint", {"name": name, "type": joint.get("type")})
        ElementTree.SubElement(element, "parent", {"link": parent})
        ElementTree.SubElement(element, "child", {"link": child})
        ElementTree.SubElement(element, "limit", {key: limit.get(key) for key in LIMIT_KEYS if limit.get(key)})
        kept.append(element)
        links += [link for link in (parent, child) if link not in links]
    for link in links:
        ElementTree.SubElement(out, "link", {"name": link})
    out.extend(kept)
    ElementTree.indent(out, space="  ")
    return '<?xml version="1.0"?>\n' + ElementTree.tostring(out, encoding="unicode") + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write or check the Reachy Mini joint limits file.")
    parser.add_argument("wheel", type=Path, help="reachy_mini-1.14.0-py3-none-any.whl, from the package index")
    parser.add_argument("--check", action="store_true", help="exit 1 unless the written files are up to date")
    args = parser.parse_args(argv)
    urdf, licence = read_wheel(args.wheel)
    text = derive(urdf)
    if args.check:
        same = DERIVED.read_text(encoding="utf-8") == text and LICENSE.read_bytes() == licence
        print("up to date" if same else f"{DERIVED.name} or {LICENSE.name} differs from what this script writes")
        return 0 if same else 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DERIVED.write_text(text, encoding="utf-8")
    LICENSE.write_bytes(licence)
    print(f"wrote {DERIVED} and {LICENSE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
