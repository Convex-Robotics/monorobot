"""The Panda in its own driver process, on a stand-in ``panda_py`` that writes everything sent to it to a file.

panda-python runs on Linux x86_64 only, so a ``sitecustomize`` tells the driver process it is on such a computer.
"""


from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path

import pytest

from monorobot.hal.adapters.franka.panda import JOINT_LIMITS_RAD
from monorobot.hal.registry import load_adapter
from monorobot.hal.rpc_protocol import LATCHED_ERROR
from monorobot.hal.safety import SafetyViolation
from tests.robots import fake_panda
from tests.robots.fake_sdk import fake_package_dir, put_on_child_path

pytestmark = pytest.mark.timeout(60)

ROOT = Path(__file__).resolve().parents[2]
TARGET = [0.05, -0.75, 0.05, -2.30, 0.05, 1.60, 0.80]

STAND_IN = '''
"""A stand-in for panda-python 1.1.1, for one test: a FakePanda, everything sent written to a file."""
import json
import os
import sys

from tests.robots.fake_panda import FakePanda, modules


class _FileRecorder:
    def add(self, channel, what, args=(), kwargs=None):
        with open(os.environ["PANDA_SENT"], "a", encoding="utf-8") as out:
            out.write(json.dumps([what, list(args), dict(kwargs or {})], default=str) + "\\n")


_modules = modules(FakePanda(_FileRecorder(), speedup=20.0))
sys.modules["panda_py.libfranka"] = _modules["panda_py.libfranka"]
sys.modules["panda_py.exceptions"] = _modules["panda_py.exceptions"]
for _name in ("Panda", "Desk", "IncompatibleVersionError", "libfranka", "exceptions", "__version__"):
    globals()[_name] = getattr(_modules["panda_py"], _name)
'''

# The driver process only: this computer is said to be Linux on x86_64, where panda-python has wheels.
ON_LINUX = '''
import platform

platform.system = lambda: "Linux"
platform.machine = lambda: "x86_64"
'''


@pytest.fixture
def sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env) -> Iterator[Path]:
    switch_env(MONOROBOT_SIM_ONLY=None)
    put_on_child_path(monkeypatch, ROOT)
    put_on_child_path(monkeypatch, fake_package_dir(tmp_path, {"panda_py/__init__.py": STAND_IN,
                                                               "sitecustomize.py": ON_LINUX}))
    path = tmp_path / "sent.jsonl"
    monkeypatch.setenv("PANDA_SENT", str(path))
    yield path


@pytest.fixture
def arm(sent: Path):
    proxy = load_adapter("franka_panda", isolate=True, host="172.16.0.2", realtime="ignore", dynamics=0.3)
    try:
        yield proxy, sent
    finally:
        proxy.close()


def _calls(path: Path) -> list[tuple[str, list, dict]]:
    if not path.is_file():
        return []
    return [tuple(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]  # type: ignore[misc]


def test_a_move_then_a_stop_then_the_close(arm) -> None:
    proxy, path = arm
    assert proxy.is_connected() is True
    assert proxy.move_joints(TARGET, 1.0) is True
    assert proxy.get_joint_positions() == pytest.approx(TARGET, abs=1e-9)
    proxy.emergency_stop()
    proxy.close()

    calls = _calls(path)
    assert [args for what, args, _ in calls if what == "move_to_joint_position"] == [[TARGET]]
    stop_at = calls.index(next(c for c in calls if c[0] == "stop"))
    assert [c for c in calls[:stop_at] if c[0] in fake_panda.MOTION]
    assert [c for c in calls[stop_at:] if c[0] in fake_panda.MOTION] == []
    assert "Desk" not in [what for what, _args, _kw in calls]


def test_a_stop_from_the_window_latches_the_driver(arm) -> None:
    proxy, path = arm
    proxy.stop_and_latch()
    with pytest.raises(RuntimeError, match=LATCHED_ERROR):
        proxy.move_joints(TARGET, 0.5)
    proxy.close()
    calls = _calls(path)
    assert "stop" in [what for what, _args, _kw in calls]
    assert [c for c in calls if c[0] in fake_panda.MOTION] == []


def test_a_target_past_a_limit_is_refused_before_it_reaches_the_driver(arm) -> None:
    proxy, path = arm
    beyond = list(TARGET)
    beyond[5] = JOINT_LIMITS_RAD[5][0] - math.radians(1.0)
    with pytest.raises(SafetyViolation, match="Joint 5"):
        proxy.move_joints(beyond)
    assert [c for c in _calls(path) if c[0] in fake_panda.MOTION] == []
