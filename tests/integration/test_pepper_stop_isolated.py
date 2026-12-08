"""Pepper in its own driver process, on a recording stand-in for NAOqi (``tests/fake_qi``): a stop is its last command.

On a real Pepper, ``ALMotion.rest()`` after a stop's ``killAll()`` and stiffness 0 stiffens the body again and moves
it into its rest posture. The stand-in connects to nothing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from monorobot.hal.adapters.softbank_pepper import PepperAdapter
from monorobot.hal.registry import RegistrationError, load_adapter, register_adapter
from monorobot.hal.rpc_protocol import LATCHED_ERROR
from tests.fake_qi import Call, fake_qi_module, moves_or_stiffens

pytestmark = pytest.mark.timeout(60)


def _file_recorder(path: str):
    def record(call: Call) -> None:
        service, method, args, kwargs = call
        with open(path, "a", encoding="utf-8") as out:
            out.write(json.dumps([service, method, list(args), kwargs], default=str) + "\n")

    return record


class RecordedPepper(PepperAdapter):
    """``PepperAdapter`` on the NAOqi stand-in, which writes each call to ``calls_path``."""

    def __init__(self, *, calls_path: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._calls_path = calls_path

    def _do_connect(self) -> bool:
        sys.modules["qi"] = fake_qi_module(_file_recorder(self._calls_path))
        return super()._do_connect()

    def get_latched(self) -> bool:
        """Whether the adapter's own latch is set (a read: a latched driver still runs it)."""
        return self._latched


try:
    register_adapter("recorded_pepper", RecordedPepper, cmd_port=6421, tel_port=6422)
except RegistrationError:
    pass  # this module was imported twice in one interpreter


def _calls(path: Path) -> list[Call]:
    return [
        (service, method, tuple(args), kwargs)
        for service, method, args, kwargs in (json.loads(line) for line in path.read_text().splitlines())
    ]


def _after_the_last_stop(calls: list[Call]) -> list[Call]:
    stops = [at for at, call in enumerate(calls) if call[1:3] == ("setStiffnesses", ("Body", 0.0))]
    assert stops, "no stop reached Pepper"
    return calls[stops[-1] + 1:]


@pytest.fixture
def pepper(tmp_path: Path, switch_env):
    # A Pepper adapter class loads only with the interlock off; its stand-in for NAOqi reaches nothing.
    switch_env(MONOROBOT_SIM_ONLY=None)
    calls = tmp_path / "naoqi.jsonl"
    proxy = load_adapter("recorded_pepper", isolate=True, ip="192.0.2.1", calls_path=str(calls))
    try:
        yield proxy, calls
    finally:
        proxy.close()


def test_a_stop_from_the_window_then_the_close_moves_nothing(pepper) -> None:
    proxy, path = pepper
    proxy.move_base(0.2, 0.0, 0.0)
    proxy.stop_and_latch()
    with pytest.raises(RuntimeError, match=LATCHED_ERROR):
        proxy.move_base(0.2, 0.0, 0.0)               # the app's on_shutdown(): refused
    assert proxy.get_latched() is True                 # the driver latched Pepper's own latch, not a plain stop
    proxy.close()
    calls = _calls(path)
    assert [call for call in _after_the_last_stop(calls) if moves_or_stiffens(call)] == []
    assert "rest" not in [method for _service, method, _args, _kwargs in calls]


def test_a_second_ctrl_c_then_the_close_moves_nothing(pepper) -> None:
    proxy, path = pepper
    proxy.move_base(0.2, 0.0, 0.0)
    proxy.emergency_stop()
    proxy.close()
    calls = _calls(path)
    assert [call for call in _after_the_last_stop(calls) if moves_or_stiffens(call)] == []
    assert "rest" not in [method for _service, method, _args, _kwargs in calls]


def test_a_close_with_no_stop_still_goes_to_rest(pepper) -> None:
    proxy, path = pepper
    proxy.close()
    moves = [call for call in _calls(path) if moves_or_stiffens(call)]
    assert [call[:2] for call in moves][-1] == ("ALMotion", "rest")


def test_the_driver_reads_pepper_ten_times_a_second(pepper) -> None:
    """Each reading is four NAOqi calls over Wi-Fi."""
    proxy, _path = pepper
    assert proxy._supervisor.tel_hz == PepperAdapter.TELEMETRY_HZ == 10.0
