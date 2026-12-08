"""One Kortex API session with a Kinova arm, through the engine's copy of the maker's API (``kinova_sdk``)."""

from __future__ import annotations

import logging
import threading
import types
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

# The arm's API port (the maker's utilities.py). The cyclic port, 10001, is never opened.
API_PORT = 10000
# The maker's session settings (utilities.py): the arm closes a silent session after 10 s, and stops the moves
# this session started after 2 s without hearing from it (Session.proto, CreateSessionInfo).
SESSION_INACTIVITY_MS = 10_000
CONNECTION_INACTIVITY_MS = 2_000
CONNECT_TIMEOUT_S = 5.0
ANSWER_S = 3.0
CLOSE_S = 1.0


class KortexError(RuntimeError):
    """The arm could not be reached or refused the session. ``sub_code``: the arm's sub error code name
    (``INVALID_PASSWORD``, ...), if it gave one."""

    def __init__(self, words: str, sub_code: str | None = None) -> None:
        super().__init__(words)
        self.sub_code = sub_code


def modules() -> types.SimpleNamespace:
    """The copy's message modules and clients; raises ImportError when protobuf is not installed."""
    from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from monorobot.hal.adapters.kinova_sdk.kortex_api.autogen.messages import (
        Base_pb2,
        Common_pb2,
        Errors_pb2,
        ProductConfiguration_pb2,
        Session_pb2,
    )
    from monorobot.hal.adapters.kinova_sdk.kortex_api.RouterClient import RouterClient, RouterClientSendOptions
    from monorobot.hal.adapters.kinova_sdk.kortex_api.SessionManager import SessionManager
    from monorobot.hal.adapters.kinova_sdk.kortex_api.TCPTransport import TCPTransport

    return types.SimpleNamespace(
        Base=Base_pb2, Common=Common_pb2, Errors=Errors_pb2, Product=ProductConfiguration_pb2, Session=Session_pb2,
        BaseClient=BaseClient, RouterClient=RouterClient, SendOptions=RouterClientSendOptions,
        SessionManager=SessionManager, TCPTransport=TCPTransport,
    )


def sub_code_name(exc: BaseException, pb: Any = None) -> str | None:
    sub = getattr(exc, "error_sub_code", None)
    if sub is None:
        error = getattr(exc, "error", None)
        sub = getattr(error, "error_sub_code", None)
    if pb is not None and isinstance(sub, int):
        try:
            return str(pb.Errors.SubErrorCodes.Name(sub))
        except ValueError:
            return None
    return None


def error_words(exc: BaseException, pb: Any = None) -> str:
    """What the arm or the copy said; never raises. Printing the copy's ``KServerException`` raises ValueError for a
    code the copy has no name for (a newer firmware can send one), so such an error is given by its numbers."""
    name = sub_code_name(exc, pb)
    if name is not None:
        return f"{name} ({type(exc).__name__})"
    try:
        text = str(exc).strip()
    except Exception:  # noqa: BLE001 - whatever its own printing raises, the words must still come
        codes = [f"{attr} {getattr(exc, attr)}" for attr in ("error_code", "error_sub_code")
                 if isinstance(getattr(exc, attr, None), int)]
        return f"{type(exc).__name__} ({', '.join(codes)})" if codes else type(exc).__name__
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def one_frame_at_a_time(transport: Any) -> None:
    """Lock ``transport.send`` while each frame is written, never while its answer is awaited. The copy's
    ``TCPTransport`` builds every frame in one shared attribute with no lock, and the driver sends from several
    threads, so two frames at once could reach the arm as one garbled frame."""
    lock = threading.Lock()
    send = transport.send

    def send_whole(payload: Any) -> None:
        with lock:
            send(payload)

    transport.send = send_whole


class KortexLink:
    """A session with one arm; opening moves nothing. ``open()`` raises ``KortexError``; ``close()`` never raises and
    is safe to repeat. ``on_lost`` is called from the maker's session thread when the arm stops answering."""

    def __init__(self, host: str, username: str, password: str, *, port: int = API_PORT,
                 on_lost: Callable[[], None] | None = None) -> None:
        self.host, self.username, self.password, self.port = host, username, password, port
        self._on_lost = on_lost
        self.pb: Any = None
        self.base: Any = None
        self._transport: Any = None
        self._session: Any = None
        self._connected = False

    def options(self, seconds: float = ANSWER_S) -> Any:
        options = self.pb.SendOptions()
        options.timeout_ms = int(seconds * 1000)
        return options

    def _lost(self) -> None:
        logger.error("the Kinova arm at %s stopped answering", self.host)
        if self._on_lost is not None:
            self._on_lost()

    def _router_error(self, exc: BaseException) -> None:
        logger.warning("the Kinova arm at %s: %s", self.host, exc)

    def open(self) -> None:
        try:
            self.pb = pb = modules()
        except ImportError as exc:
            from monorobot.install_hints import missing

            words = missing("kinova_gen3", why="protobuf is not installed",
                            checkout="protobuf is not installed: install monorobot's kinova_gen3 extra")
            raise KortexError(words) from exc
        transport = pb.TCPTransport()
        one_frame_at_a_time(transport)
        try:
            transport.sock.settimeout(CONNECT_TIMEOUT_S)
            transport.connect(self.host, self.port)
            transport.sock.settimeout(None)
        except OSError as exc:
            try:
                transport.sock.close()
            except OSError:
                pass
            raise KortexError(f"no answer from {self.host}:{self.port} ({exc.strerror or exc}). Is the arm on, and "
                              f"this computer on its network?") from exc
        self._transport, self._connected = transport, True
        try:
            router = pb.RouterClient(transport, self._router_error)
            session = pb.SessionManager(router, self._lost)
            info = pb.Session.CreateSessionInfo(
                username=self.username, password=self.password, session_inactivity_timeout=SESSION_INACTIVITY_MS,
                connection_inactivity_timeout=CONNECTION_INACTIVITY_MS)
            try:
                session.CreateSession(info, self.options())
            except TimeoutError as exc:
                raise KortexError(f"no answer from {self.host}:{self.port} to the session request. Is it a Kinova "
                                  f"arm, and has it finished starting?") from exc
            except Exception as exc:  # noqa: BLE001 - the copy raises its own classes
                raise KortexError(f"the arm refused the session ({error_words(exc, pb)}): check the username and "
                                  f"password settings", sub_code=sub_code_name(exc, pb)) from exc
            self._session = session
            self.base = pb.BaseClient(router)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        session, transport, connected = self._session, self._transport, self._connected
        self._session = self._transport = self.base = None
        self._connected = False
        if session is not None:
            try:
                session.CloseSession(self.options(CLOSE_S))
            except Exception as exc:  # noqa: BLE001 - closing goes on
                logger.debug("closing the session with %s: %s", self.host, exc)
        if transport is not None and connected:
            try:
                transport.disconnect()
            except Exception as exc:  # noqa: BLE001 - the socket may already be gone
                logger.debug("closing the connection to %s: %s", self.host, exc)
                try:
                    transport.sock.close()
                except OSError:
                    pass


__all__ = ["ANSWER_S", "API_PORT", "KortexError", "KortexLink", "error_words", "modules", "one_frame_at_a_time",
           "sub_code_name"]
