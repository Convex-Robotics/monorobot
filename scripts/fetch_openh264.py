#!/usr/bin/env python3
"""Fetch the pinned OpenH264 library for the engine's real-encoder tests: engine CI's one download of it.

No test or harness downloads the library but this step. It prints the library's path; the tests load it through
``MONOROBOT_OPENH264``. Exit code 1 for a platform with no pin, an unreachable host or a file that isn't the pinned one.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and check the pinned OpenH264 library.")
    parser.add_argument("--home", type=Path, required=True, help="the MONOROBOT_HOME to put it under")
    parser.add_argument("--base", help="a loopback http server to fetch from instead of the codec's host (tests)")
    args = parser.parse_args(argv)

    from monorobot.switches import is_loopback_http

    if args.base is not None and not is_loopback_http(args.base):
        print("--base must be a loopback http URL with a port", file=sys.stderr)
        return 2
    os.environ["MONOROBOT_HOME"] = str(args.home.expanduser().absolute())

    from monorobot.store.errors import StoreError
    from monorobot.video import codec

    pin = codec.platform_pin()
    if pin is None:
        print(f"no OpenH264 library is pinned for {codec.platform_key()}", file=sys.stderr)
        return 1
    try:
        archive = codec.fetch(args.base or codec.HOST, pin)
        library = codec.unpack(archive, pin)
    except (StoreError, OSError) as exc:
        print(f"the OpenH264 library wasn't fetched: {exc}", file=sys.stderr)
        return 1
    print(f"{pin.library}: both SHA-256 values are the pinned ones", file=sys.stderr)
    print(library)
    return 0


if __name__ == "__main__":
    sys.exit(main())
