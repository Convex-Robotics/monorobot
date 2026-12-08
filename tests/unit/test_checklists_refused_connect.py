"""The WidowX AI and Kinova checklists' Lower step, when the driver will not connect: the step records the driver's
own sentence when it gave one, and the last error line it logged otherwise, never "None"."""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
LIBRARY_SAYS = "the controller did not answer within 5 s (a timeout from the maker's library)"
SENTENCE = "Its controller is not on firmware 1.11, so it was not taken over."


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_refused", REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _refusing(logger: str, words: str | None) -> type:
    class Refusing:
        """A toy driver whose connect is refused: it logs what went wrong, and gives ``words`` as its sentence."""

        MODEL = None

        def __init__(self, **settings: Any) -> None:
            self.lower_words: str | None = None

        def connect(self) -> bool:
            logging.getLogger(logger).info("connecting")
            logging.getLogger(logger).error(LIBRARY_SAYS)
            logging.getLogger(logger).info("closed")
            self.lower_words = words
            return False

        def is_connected(self) -> bool:
            return False

        def disconnect(self) -> None:
            pass

    return Refusing


@pytest.mark.parametrize(("words", "recorded"), [(SENTENCE, SENTENCE), (None, LIBRARY_SAYS)],
                         ids=["the driver's sentence", "the log's last error line"])
def test_the_widowx_ai_checklists_lower_step_says_why_the_connect_was_refused(words: str | None,
                                                                              recorded: str) -> None:
    module = _script("check_widowx_ai")
    checklist = module.Checklist(False, {"host": "192.168.1.2"}, ask=lambda question: "yes", say=lambda _: None,
                                 make_adapter=_refusing("monorobot.hal.adapters.trossen_arm.adapter", words))
    driver_log = logging.getLogger("monorobot.hal.adapters.trossen_arm")
    driver_log.addHandler(checklist.log)
    level = driver_log.level
    driver_log.setLevel(logging.INFO)
    try:
        checklist.step8()
    finally:
        driver_log.removeHandler(checklist.log)
        driver_log.setLevel(level)
    last = checklist.steps[-1]
    assert (last.number, last.result, last.saw) == (8, "FAIL", f"the driver did not connect again: {recorded}")
    assert checklist.info["lower: connect refused"] == f"connecting | {LIBRARY_SAYS} | closed", (
        "the log is recorded as step 1 records it")


@pytest.mark.parametrize(("words", "recorded"), [(SENTENCE, SENTENCE), (None, LIBRARY_SAYS)],
                         ids=["the driver's sentence", "the log's last error line"])
def test_the_kinova_checklists_lower_step_says_why_the_connect_was_refused(words: str | None, recorded: str) -> None:
    pytest.importorskip("google.protobuf")
    module = _script("check_kinova")
    toy = _refusing("monorobot.hal.adapters.kinova_gen3.adapter", words)
    checklist = module.Checklist("kinova_gen3_7dof", {"host": "127.0.0.1"}, ask=lambda question: "yes",
                                 say=lambda _: None, make_adapter=toy)
    checklist.adapter = toy()
    checklist.step8()
    last = checklist.steps[-1]
    assert (last.number, last.result, last.saw) == (8, "FAIL", f"the driver did not connect: {recorded}")
