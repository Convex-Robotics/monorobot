"""Write the engine's robot table as JSON, for the copies the desktop app and the website keep.

Maintainers sync those copies; contributors don't need to.

    python scripts/export_robot_types.py --out PATH     # write it to PATH
    python scripts/export_robot_types.py --stdout       # print it
    python scripts/export_robot_types.py --check PATH   # exit 0 when PATH holds exactly it, else 1 and a diff

It reads only ``monorobot.robot_types``, so no robot SDK is needed.
"""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

from monorobot.robot_types import export_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the engine's robot table as JSON.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--out", type=Path, metavar="PATH", help="write the table to PATH")
    what.add_argument("--stdout", action="store_true", help="print the table")
    what.add_argument("--check", type=Path, metavar="PATH", help="exit 1 unless PATH holds exactly the table")
    args = parser.parse_args(argv)
    text = export_text()
    if args.stdout:
        sys.stdout.buffer.write(text.encode("utf-8"))
        return 0
    if args.out is not None:
        args.out.write_bytes(text.encode("utf-8"))
        return 0
    try:
        data = args.check.read_bytes()
    except OSError as error:
        print(f"{args.check}: cannot read it: {error.strerror or error}", file=sys.stderr)
        return 1
    if data == text.encode("utf-8"):
        return 0
    found = data.decode("utf-8", errors="replace")
    diff = difflib.unified_diff(found.splitlines(keepends=True), text.splitlines(keepends=True),
                                fromfile=str(args.check), tofile="the engine's robot table")
    sys.stderr.writelines(diff)
    print(f"\n{args.check} is not the engine's robot table: run scripts/export_robot_types.py --out {args.check}",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
