"""A recorder child that hangs: ``serve_hooks --recorder tests.e2e.recorder_hang``.

It never reads a picture, as a codec stuck on its first picture would. Serve must never wait for it:
a Stop answers as fast as with no recorder.
"""

from __future__ import annotations

import time


def main() -> None:
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
