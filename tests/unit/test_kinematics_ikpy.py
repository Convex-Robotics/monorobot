"""ikpy is imported without its analytics call (``hal.kinematics.ikpy_chain_class``).

ikpy 4.1's package file starts a thread that fetches a picture from ``static.scarf.sh`` on import. Each check runs
in a child Python whose proxy variables point at a socket here, so nothing leaves the machine.
"""

from __future__ import annotations

import importlib.util
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

QUIET = """
from monorobot.hal.adapters.sim_so101.follower import sim_kinematics
import sys, time
kin = sim_kinematics()
assert kin.fk([0.0] * 5).shape == (4, 4)
import ikpy
assert not hasattr(ikpy, "_scarf_analytics"), "ikpy's package file ran"
assert ikpy.__version__, "no version"
time.sleep(0.5)
"""
PLAIN = """
import time
import ikpy
time.sleep(1.5)
"""


def _child(code: str, tmp_path: Path) -> bool:
    """True when the child Python connected to the proxy socket."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        proxy = f"http://127.0.0.1:{listener.getsockname()[1]}"
        env = {k: v for k, v in os.environ.items() if k.lower() not in ("no_proxy", "http_proxy", "https_proxy",
                                                                       "all_proxy")}
        env.update(HOME=str(tmp_path), HTTPS_PROXY=proxy, HTTP_PROXY=proxy, ALL_PROXY=proxy,
                   https_proxy=proxy, http_proxy=proxy, all_proxy=proxy)
        done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120,
                              check=False)
        assert done.returncode == 0, done.stderr
        listener.setblocking(False)
        try:
            conn, _ = listener.accept()
        except BlockingIOError:
            return False
        conn.close()
        return True


def test_the_simulated_arms_kinematics_import_ikpy_without_its_analytics(tmp_path: Path) -> None:
    assert _child(QUIET, tmp_path) is False


def test_the_check_sees_ikpys_analytics_when_the_package_file_runs(tmp_path: Path) -> None:
    spec = importlib.util.find_spec("ikpy")
    assert spec is not None and spec.origin is not None
    if "scarf" not in Path(spec.origin).read_text(encoding="utf-8"):
        pytest.skip("this ikpy makes no analytics call")
    assert _child(PLAIN, tmp_path) is True
