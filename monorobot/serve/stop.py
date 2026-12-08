"""Serve's direct Stop: ``stop_and_latch`` sent straight to each robot's driver, whatever the app is doing.

The stop sockets send nothing else, ever. A driver counts any message as "the app is alive", so a ping or a
keepalive would switch off its frozen-app watchdog.
"""

from __future__ import annotations

import collections
import itertools
import logging
import os
import queue
import re
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import zmq

from monorobot.hal.rpc_protocol import STOP_AND_LATCH_METHOD, Request, decode_response, encode_request
from monorobot.serve.events import now_ms
from monorobot.serve.runs import ACTIVE_STATES

if TYPE_CHECKING:
    from monorobot.serve.robots import RobotsService
    from monorobot.serve.runs import Run, RunManager

log = logging.getLogger("monorobot.serve")

REPLY_WAIT_S = 0.25
HANDOFF_WAIT_S = 0.2
IDLE_POLL_MS = 500
KEEP_CONFIRMED = 200

_ENDPOINT_RE = re.compile(r"tcp://(?:127\.0\.0\.1|localhost):[0-9]{1,5}|ipc:///[^\s]{1,1000}")


@dataclass(frozen=True)
class Stopped:
    robot_id: str
    job_id: str | None = None


# A hook runs before a Stop answers: it must be quick. ``robot_ids`` None means every robot.
RobotHook = Callable[[frozenset[str] | None, str], Iterable[Stopped]]


def _drain(fd: int) -> None:
    try:
        while os.read(fd, 4096):
            pass
    except OSError:
        pass       # empty now (EAGAIN)


def is_driver_endpoint(endpoint: object) -> bool:
    return isinstance(endpoint, str) and _ENDPOINT_RE.fullmatch(endpoint) is not None


def driver_links(run: Run, report: dict[str, Any]) -> list[tuple[str, str, str]]:
    peers = report.get("peers")
    entries = [(run.plan.robot, report.get("robot"))]
    entries += [(robot, peers.get(name) if isinstance(peers, dict) else None) for name, robot in run.plan.peers.items()]
    links: list[tuple[str, str, str]] = []
    for robot, entry in entries:
        endpoint = entry.get("cmd") if isinstance(entry, dict) else None
        if endpoint is None:
            continue
        if not is_driver_endpoint(endpoint):
            log.warning("run %s: %s's driver endpoint %r is not on this computer; serve won't connect to it",
                        run.id, robot.name, str(endpoint)[:80])
            continue
        links.append((robot.robot_id, robot.name, endpoint))
    return links


@dataclass(eq=False)
class _Link:
    """Touched by the socket thread only: a ZMQ socket belongs to one thread."""

    run_id: str
    robot_id: str
    name: str
    endpoint: str
    socket: Any
    pending: dict[int, float] = field(default_factory=dict)
    closing: bool = False


@dataclass(eq=False)
class _Batch:
    run_ids: list[str]
    sent: list[str] = field(default_factory=list)
    done: threading.Event = field(default_factory=threading.Event)


class StopController:
    def __init__(
        self,
        runs: RunManager,
        robots: RobotsService | None = None,
        *,
        clock_ms: Callable[[], int] = now_ms,
        reply_wait_s: float = REPLY_WAIT_S,
    ) -> None:
        self._runs = runs
        self._clock_ms = clock_ms
        self._reply_wait_s = reply_wait_s
        self._lock = threading.Lock()
        self._hooks: list[RobotHook] = []
        self._commands: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self._ids = itertools.count(1)
        self._confirmed: collections.OrderedDict[str, dict[str, int]] = collections.OrderedDict()
        self._thread: threading.Thread | None = None
        self._running = False
        self._wake_w: int | None = None
        runs.on_report(self._connect)
        runs.on_end(self._release)
        runs.latch_with(self.latch)
        if robots is not None:
            robots.on_lost(runs.robot_lost)


    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                return
            wake_r, wake_w = os.pipe()
            os.set_blocking(wake_r, False)
            os.set_blocking(wake_w, False)
            self._wake_w = wake_w
            self._running = True
            self._thread = threading.Thread(target=self._loop, args=(wake_r, wake_w), daemon=True, name="serve-stop")
            self._thread.start()

    def close(self, timeout: float = 2.0) -> None:
        """Call after the runs have ended: every stop socket closes."""
        with self._lock:
            thread, self._thread = self._thread, None
            self._running = False
            self._wake_locked()
        if thread is not None:
            thread.join(timeout)

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running


    def add_robot_hook(self, fn: RobotHook) -> None:
        with self._lock:
            self._hooks.append(fn)

    def _call_hooks(self, robot_ids: frozenset[str] | None, source: str) -> list[Stopped]:
        with self._lock:
            hooks = list(self._hooks)
        stopped: list[Stopped] = []
        for hook in hooks:
            try:
                stopped.extend(hook(robot_ids, source) or ())
            except Exception:  # noqa: BLE001 - one broken hook must not keep the Stop from answering
                log.exception("a stop hook failed")
        return stopped


    def stop_run(self, run_id: str, source: str) -> dict[str, Any]:
        answer = self._runs.request_stop(run_id, source)
        if answer["state"] in ACTIVE_STATES:
            robots = [answer["robot_id"], *(peer["robot_id"] for peer in answer["peers"].values())]
            self._call_hooks(frozenset(robots), source)
        return answer

    def stop(self, robot_id: str | None, source: str) -> dict[str, Any]:
        answers = self._runs.stop_robots(robot_id, source)
        stopped = self._call_hooks(None if robot_id is None else frozenset([robot_id]), source)
        sent_at = self._clock_ms()
        robots: list[str] = []
        for answer in answers:
            for one in (answer["robot_id"], *(peer["robot_id"] for peer in answer["peers"].values())):
                if one not in robots:
                    robots.append(one)
        jobs: list[str] = []
        for item in stopped:
            if item.robot_id not in robots:
                robots.append(item.robot_id)
            if item.job_id is not None and item.job_id not in jobs:
                jobs.append(item.job_id)
        return {"runs": [answer["id"] for answer in answers], "robots": robots, "parks_cancelled": jobs,
                "sent_at": sent_at}

    def shutdown(self) -> dict[str, Any]:
        ids = self._runs.begin_shutdown("shutdown")
        self._call_hooks(None, "shutdown")
        return {"stopping": True, "runs_stopped": ids}

    def shutdown_and_wait(self) -> list[str]:
        ids = self._runs.begin_shutdown("shutdown")
        self._call_hooks(None, "shutdown")
        self._runs.shutdown(source="shutdown")
        return ids

    def confirmations(self, run_id: str) -> dict[str, int]:
        with self._lock:
            return dict(self._confirmed.get(run_id, {}))


    def latch(self, runs: list[Run]) -> list[str]:
        """Returns once each ``stop_and_latch`` is written to its socket. A Stop never waits for a driver's reply."""
        batch = _Batch([run.id for run in runs])
        if not self._post(("latch", batch)):
            return []
        if not batch.done.wait(HANDOFF_WAIT_S):
            log.error("serve's stop_and_latch for %s was not written within %d ms",
                      ", ".join(batch.run_ids), int(HANDOFF_WAIT_S * 1000))
        return list(batch.sent)

    def _connect(self, run: Run, report: dict[str, Any]) -> None:
        links = driver_links(run, report)
        if links:
            self._post(("connect", (run.id, links)))

    def _release(self, run: Run) -> None:
        self._post(("release", run.id))


    def _post(self, command: tuple[str, Any]) -> bool:
        with self._lock:
            if not self._running:
                return False
            self._commands.put(command)
            self._wake_locked()
        return True

    def _wake_locked(self) -> None:
        """Call with ``_lock`` held: the pipe can't then be closed, and its number reused, meanwhile."""
        if self._wake_w is None:
            return
        try:
            os.write(self._wake_w, b"x")
        except OSError:
            pass      # the pipe is full: a wake-up is waiting already

    def _loop(self, wake_r: int, wake_w: int) -> None:
        context = zmq.Context()
        poller = zmq.Poller()
        poller.register(wake_r, zmq.POLLIN)
        links: dict[str, list[_Link]] = {}
        by_socket: dict[Any, _Link] = {}
        try:
            while True:
                try:
                    events = dict(poller.poll(self._poll_ms(links)))
                    if wake_r in events:
                        _drain(wake_r)
                    while True:       # commands first: a latch waits on nothing else
                        try:
                            kind, arg = self._commands.get_nowait()
                        except queue.Empty:
                            break
                        if kind == "latch":
                            self._send(arg, links)
                        elif kind == "connect":
                            self._open(context, poller, links, by_socket, *arg)
                        elif kind == "release":
                            for link in links.get(arg, ()):
                                link.closing = True
                    for sock, link in list(by_socket.items()):
                        if sock in events:
                            self._receive(link)
                    self._expire(links)
                    self._close_done(poller, links, by_socket)
                except Exception:  # noqa: BLE001 - one bad turn must not end the thread every Stop needs
                    log.exception("the stop thread failed on a turn; going on")
                    time.sleep(0.05)
                with self._lock:
                    if not self._running:
                        break
        finally:
            with self._lock:
                self._running = False
                if self._wake_w == wake_w:
                    self._wake_w = None
            while True:
                try:
                    kind, arg = self._commands.get_nowait()
                except queue.Empty:
                    break
                if kind == "latch":
                    arg.done.set()
            for link in by_socket.values():
                link.socket.close(linger=0)
            context.term()
            for fd in (wake_r, wake_w):
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _poll_ms(self, links: dict[str, list[_Link]]) -> int:
        sent = [at for run_links in links.values() for link in run_links for at in link.pending.values()]
        if not sent:
            return IDLE_POLL_MS
        left = min(sent) + self._reply_wait_s - time.monotonic()
        return max(0, min(IDLE_POLL_MS, int(left * 1000) + 1))

    def _open(
        self, context: Any, poller: Any, links: dict[str, list[_Link]], by_socket: dict[Any, _Link],
        run_id: str, robots: list[tuple[str, str, str]],
    ) -> None:
        for old in links.pop(run_id, []):
            poller.unregister(old.socket)
            by_socket.pop(old.socket, None)
            old.socket.close(linger=0)
        opened: list[_Link] = []
        for robot_id, name, endpoint in robots:
            sock = context.socket(zmq.DEALER)
            sock.setsockopt(zmq.LINGER, 0)
            try:
                sock.connect(endpoint)
            except zmq.ZMQError as exc:
                log.warning("run %s: could not connect to %s's driver at %s: %s", run_id, name, endpoint, exc)
                sock.close(linger=0)
                continue
            link = _Link(run_id=run_id, robot_id=robot_id, name=name, endpoint=endpoint, socket=sock)
            poller.register(sock, zmq.POLLIN)
            by_socket[sock] = link
            opened.append(link)
        links[run_id] = opened
        log.debug("run %s: serve's stop sockets connected to %s", run_id, ", ".join(link.name for link in opened))

    def _send(self, batch: _Batch, links: dict[str, list[_Link]]) -> None:
        try:
            for run_id in batch.run_ids:
                for link in links.get(run_id, ()):
                    req_id = next(self._ids)
                    payload = encode_request(Request(id=req_id, method=STOP_AND_LATCH_METHOD, args=[], kwargs={}))
                    try:
                        link.socket.send(payload, zmq.NOBLOCK)
                    except zmq.ZMQError as exc:
                        log.warning("run %s: could not send the stop to %s's driver: %s", run_id, link.name, exc)
                        continue
                    link.pending[req_id] = time.monotonic()
                    batch.sent.append(link.robot_id)
        finally:
            batch.done.set()

    def _receive(self, link: _Link) -> None:
        while True:
            try:
                payload = link.socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                return
            except zmq.ZMQError as exc:
                log.debug("run %s: reading %s's driver failed: %s", link.run_id, link.name, exc)
                return
            try:
                reply = decode_response(payload)
            except Exception as exc:  # noqa: BLE001 - a reply that doesn't decode is only logged
                log.warning("run %s: %s's driver sent an unreadable reply: %s", link.run_id, link.name, exc)
                continue
            sent = link.pending.pop(reply.id, None)
            if sent is None:
                continue
            took = int((time.monotonic() - sent) * 1000)
            if reply.ok:
                log.info("run %s: %s's driver confirmed the stop in %d ms", link.run_id, link.name, took)
                with self._lock:
                    self._confirmed.setdefault(link.run_id, {})[link.robot_id] = took
                    self._confirmed.move_to_end(link.run_id)
                    while len(self._confirmed) > KEEP_CONFIRMED:
                        self._confirmed.popitem(last=False)
            else:
                first = (reply.error or "").strip().splitlines()[:1]
                log.warning("run %s: %s's driver answered the stop with an error: %s",
                            link.run_id, link.name, first[0] if first else "?")

    def _expire(self, links: dict[str, list[_Link]]) -> None:
        now = time.monotonic()
        for run_links in links.values():
            for link in run_links:
                late = [req_id for req_id, at in link.pending.items() if now - at >= self._reply_wait_s]
                for req_id in late:
                    del link.pending[req_id]
                if late:
                    self._unconfirmed(link)

    def _unconfirmed(self, link: _Link) -> None:
        wait_ms = int(self._reply_wait_s * 1000)
        log.warning("run %s: %s's driver did not confirm the stop within %d ms", link.run_id, link.name, wait_ms)
        try:
            run = self._runs.run(link.run_id)
        except Exception:  # noqa: BLE001 - a run serve no longer keeps has no log to write to
            return
        self._runs.note(run, "WARNING", f"{link.name} did not confirm the stop within {wait_ms} ms")

    @staticmethod
    def _close_done(poller: Any, links: dict[str, list[_Link]], by_socket: dict[Any, _Link]) -> None:
        for run_id in list(links):
            keep: list[_Link] = []
            for link in links[run_id]:
                if link.closing and not link.pending:
                    poller.unregister(link.socket)
                    by_socket.pop(link.socket, None)
                    link.socket.close(linger=0)
                else:
                    keep.append(link)
            if keep:
                links[run_id] = keep
            else:
                del links[run_id]


__all__ = [
    "HANDOFF_WAIT_S",
    "REPLY_WAIT_S",
    "RobotHook",
    "StopController",
    "Stopped",
    "driver_links",
    "is_driver_endpoint",
]
