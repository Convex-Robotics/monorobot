"""``monorobot.sdk.inbox``: serve's run input file, and ``request.txt`` from a terminal."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

import pytest

from monorobot.sdk import inbox as inbox_module
from monorobot.sdk.inbox import Inbox, Message

pytestmark = pytest.mark.timeout(30)


def _line(seq: int, text: str, *, at: int = 1762862400123, kind: str = "text") -> bytes:
    return (json.dumps({"seq": seq, "at": at, "kind": kind, "text": text}) + "\n").encode()


def _append(path: Path, data: bytes) -> None:
    with path.open("ab") as handle:
        handle.write(data)


def _settled(inbox: Inbox) -> list[Message]:
    """Poll the way an app's loop does until a save has settled, or give up after a second."""
    end = time.monotonic() + 1.0
    found: list[Message] = []
    while time.monotonic() < end:
        found += inbox.poll()
        if found:
            # Look a little more, to see that one save made one message.
            for _ in range(4):
                time.sleep(inbox_module.SETTLE_S / 2)
                found += inbox.poll()
            return found
        time.sleep(0.02)
    return found


# -- the run's input file


def test_messages_come_in_order_and_once(tmp_path: Path) -> None:
    path = tmp_path / "r_1.input.jsonl"
    path.write_bytes(b"")
    inbox = Inbox(path)
    assert inbox.source == "run"
    assert inbox.poll() == []
    _append(path, _line(1, "pick the red block") + _line(2, "now the blue one"))
    found = inbox.poll()
    assert [(m.seq, m.text, m.kind) for m in found] == [
        (1, "pick the red block", "text"), (2, "now the blue one", "text"),
    ]
    assert found[0].at == pytest.approx(1762862400.123)
    assert inbox.poll() == []
    _append(path, _line(3, "stop"))
    assert [m.seq for m in inbox.poll()] == [3]


def test_a_partial_last_line_waits_for_its_end(tmp_path: Path) -> None:
    path = tmp_path / "in.jsonl"
    path.write_bytes(b"")
    inbox = Inbox(path)
    whole = _line(1, "pointez le bol é")
    _append(path, whole[:10])
    assert inbox.poll() == []
    _append(path, whole[10:-1])
    assert inbox.poll() == []
    _append(path, b"\n")
    assert [m.text for m in inbox.poll()] == ["pointez le bol é"]


def test_a_bad_line_is_skipped_with_one_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "in.jsonl"
    path.write_bytes(b"")
    inbox = Inbox(path)
    bad = [b"not json\n", b'{"seq": 0, "at": 1, "kind": "text", "text": "x"}\n',
           b'{"seq": 2, "at": 1, "kind": "voice", "text": "x"}\n', b'["a list"]\n',
           b'{"seq": true, "at": 1, "kind": "text", "text": "x"}\n']
    with caplog.at_level(logging.WARNING, logger="monorobot.sdk.inbox"):
        _append(path, b"".join(bad[:3]) + _line(4, "kept"))
        assert [m.text for m in inbox.poll()] == ["kept"]
        _append(path, b"".join(bad[3:]))
        assert inbox.poll() == []
    assert len([r for r in caplog.records if r.name == "monorobot.sdk.inbox"]) == 1
    assert "kept" not in caplog.text


def test_the_run_file_named_by_serve_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "in.jsonl"
    path.write_bytes(_line(1, "hello"))
    monkeypatch.setenv("MONOROBOT_RUN_INPUT", str(path))
    inbox = Inbox()
    assert inbox.source == "run"
    assert [m.text for m in inbox.poll()] == ["hello"]


def test_a_missing_run_file_reads_as_no_messages(tmp_path: Path) -> None:
    inbox = Inbox(tmp_path / "gone.jsonl")
    assert inbox.poll() == []
    assert inbox.wait(0.05) == []


def test_wait_returns_the_message_as_it_arrives(tmp_path: Path) -> None:
    path = tmp_path / "in.jsonl"
    path.write_bytes(b"")
    inbox = Inbox(path)

    def later() -> None:
        time.sleep(0.15)
        _append(path, _line(1, "go"))

    threading.Thread(target=later).start()
    t0 = time.monotonic()
    found = inbox.wait(5.0)
    took = time.monotonic() - t0
    assert [m.text for m in found] == ["go"]
    assert 0.1 < took < 1.0


def test_wait_ends_at_its_timeout(tmp_path: Path) -> None:
    path = tmp_path / "in.jsonl"
    path.write_bytes(b"")
    t0 = time.monotonic()
    assert Inbox(path).wait(0.2) == []
    assert 0.18 < time.monotonic() - t0 < 0.8


def test_wait_wakes_when_the_app_is_stopping(tmp_path: Path) -> None:
    path = tmp_path / "in.jsonl"
    path.write_bytes(b"")
    stopping = threading.Event()
    inbox = Inbox(path, stopping=stopping)
    threading.Timer(0.1, stopping.set).start()
    t0 = time.monotonic()
    assert inbox.wait(10.0) == []
    assert time.monotonic() - t0 < 0.5
    t0 = time.monotonic()
    assert inbox.wait(10.0) == []           # already stopping: at once
    assert time.monotonic() - t0 < 0.1


# -- request.txt, from a terminal


def test_without_serve_the_inbox_watches_request_txt_in_the_data_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MONOROBOT_RUN_INPUT", raising=False)
    monkeypatch.setenv("MONOROBOT_APP_DATA", str(tmp_path / "data"))
    (tmp_path / "data").mkdir()
    inbox = Inbox()
    assert inbox.source == "request_file"
    (tmp_path / "data" / "request.txt").write_text("  point at the bowl \n")
    found = _settled(inbox)
    assert [(m.seq, m.text, m.kind) for m in found] == [(1, "point at the bowl", "text")]
    assert abs(found[0].at - time.time()) < 5


def test_without_a_data_folder_setting_it_is_data_here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MONOROBOT_RUN_INPUT", raising=False)
    monkeypatch.delenv("MONOROBOT_APP_DATA", raising=False)
    monkeypatch.chdir(tmp_path)
    assert "data/request.txt" in repr(Inbox()).replace(os.sep, "/")


def test_a_request_txt_already_there_is_ignored(tmp_path: Path) -> None:
    request = tmp_path / "request.txt"
    request.write_text("an old request")
    inbox = Inbox(request_file=request)
    assert _settled(inbox) == []
    time.sleep(0.02)
    request.write_text("a new one")
    assert [m.text for m in _settled(inbox)] == ["a new one"]


def test_a_save_is_read_only_once_it_has_settled(tmp_path: Path) -> None:
    request = tmp_path / "request.txt"
    inbox = Inbox(request_file=request)
    request.write_text("half")
    assert inbox.poll() == []                       # first look: settling
    assert inbox.poll() == []                       # too soon to take
    with request.open("a") as handle:
        handle.write(" written")
    time.sleep(inbox_module.SETTLE_S + 0.02)
    assert inbox.poll() == []                       # it changed since: settling again
    time.sleep(inbox_module.SETTLE_S + 0.02)
    assert [m.text for m in inbox.poll()] == ["half written"]


def test_a_truncate_then_write_save_is_one_message(tmp_path: Path) -> None:
    request = tmp_path / "request.txt"
    inbox = Inbox(request_file=request)
    request.write_text("first")
    assert [m.text for m in _settled(inbox)] == ["first"]
    with request.open("w") as handle:               # truncates
        inbox.poll()
        handle.write("second")
    assert [m.text for m in _settled(inbox)] == ["second"]


def test_an_empty_file_is_ignored(tmp_path: Path) -> None:
    request = tmp_path / "request.txt"
    inbox = Inbox(request_file=request)
    request.write_text("   \n")
    assert _settled(inbox) == []
    request.write_text("now something")
    assert [m.seq for m in _settled(inbox)] == [1]


def test_the_same_text_twice_in_a_row_is_one_message(tmp_path: Path) -> None:
    request = tmp_path / "request.txt"
    inbox = Inbox(request_file=request)
    request.write_text("wave")
    assert [m.text for m in _settled(inbox)] == ["wave"]
    time.sleep(0.02)
    request.write_text("wave\n")
    assert _settled(inbox) == []
    request.write_text("nod")
    assert [(m.seq, m.text) for m in _settled(inbox)] == [(2, "nod")]


def test_wait_sees_a_save_in_request_txt(tmp_path: Path) -> None:
    request = tmp_path / "request.txt"
    inbox = Inbox(request_file=request)
    threading.Timer(0.05, lambda: request.write_text("go")).start()
    assert [m.text for m in inbox.wait(3.0)] == ["go"]
