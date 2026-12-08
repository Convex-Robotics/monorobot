"""``python -m monorobot``: the same command line as ``monorobot``.

The desktop app's bundled engine and serve's app runs start the engine this way.
"""

from monorobot.cli.main import app

if __name__ == "__main__":
    app(prog_name="monorobot")
