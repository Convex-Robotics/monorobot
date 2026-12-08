"""``monorobot`` with the test hooks a real serve can't take from its environment.

    python -m tests.e2e.serve_hooks --recorder tests.e2e.recorder_hang -- serve --port 0 ...

``--recorder MODULE`` sets ``monorobot.video.recorder.MODULE``, which serve reads at each spawn, so the
recorder child runs ``python -P -m <MODULE>``. The rest, after ``--``, is ``monorobot``'s own command line.
"""

from __future__ import annotations

import argparse
import re
import sys


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--" not in args:
        raise SystemExit("serve_hooks: put monorobot's own command line after --")
    split = args.index("--")
    parser = argparse.ArgumentParser(prog="serve_hooks")
    parser.add_argument("--recorder", help="the module the recorder child runs (tests.e2e.*)")
    hooks = parser.parse_args(args[:split])
    if hooks.recorder is not None:
        if not re.fullmatch(r"tests\.e2e\.[a-z_][a-z0-9_]*", hooks.recorder):
            raise SystemExit(f"serve_hooks: --recorder must name a module of this suite, not {hooks.recorder!r}")
        from monorobot.video import recorder

        recorder.MODULE = hooks.recorder
    from monorobot.cli.main import app

    app(prog_name="monorobot", args=args[split + 1:])


if __name__ == "__main__":
    main()
