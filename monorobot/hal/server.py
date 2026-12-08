"""HALServer: serves one robot adapter over ZMQ for external clients (the SDK's ``Robot``).

A REP socket on cmd_port answers each Command after a SafetyMonitor check; a PUB socket on tel_port publishes
``adapter.get_telemetry()`` at tel_hz. ``load_adapter(..., isolate=True)`` uses ``subprocess_entry`` instead.
"""

from __future__ import annotations

import inspect
import logging
import signal
import threading
import time
from typing import Any

import zmq

from monorobot.hal.base import HEAD_CALLS, HeadRobot, RobotBase
from monorobot.hal.protocol import Command, Response
from monorobot.hal.registry import load_adapter
from monorobot.hal.safety import RobotCapabilities, SafetyMonitor

logger = logging.getLogger(__name__)

class HALServer:
    """Serves one robot adapter over ZMQ. ``run()`` blocks until SIGTERM/SIGINT, then e-stops and disconnects it.

    The adapter is loaded from the registry by ``robot_name`` when ``adapter`` is None.
    """

    def __init__(
        self,
        robot_name: str,
        cmd_port: int = 5555,
        tel_port: int = 5556,
        tel_hz: float = 10.0,
        adapter: RobotBase | None = None,
    ):
        self.robot_name = robot_name
        self.cmd_port = cmd_port
        self.tel_port = tel_port
        self.tel_hz = tel_hz

        if adapter is None:
            self.adapter = load_adapter(robot_name)
        else:
            self.adapter = adapter

        self.capabilities = RobotCapabilities.of(self.adapter)
        self.safety_monitor = SafetyMonitor(self.capabilities)

        self.context: zmq.Context | None = None
        self.cmd_socket: zmq.Socket | None = None
        self.tel_socket: zmq.Socket | None = None

        self._running = False
        self._tel_thread: threading.Thread | None = None

        signal.signal(signal.SIGTERM, self._signal_handler)
        signal.signal(signal.SIGINT, self._signal_handler)

    def _signal_handler(self, signum: int, frame: Any) -> None:
        logger.info(f"Received signal {signum}, shutting down...")
        self._running = False

    def run(self) -> None:
        """Connect the adapter, bind both sockets and serve until a shutdown signal.

        Raises ``RuntimeError`` if the adapter fails to connect.
        """
        try:
            logger.info(f"Connecting to {self.robot_name}...")
            if not self.adapter.connect():
                raise RuntimeError(f"Failed to connect to {self.robot_name}")
            logger.info(f"Connected to {self.robot_name}")

            self.context = zmq.Context()

            # 1 s receive timeout so the CMD loop notices a shutdown signal.
            self.cmd_socket = self.context.socket(zmq.REP)
            self.cmd_socket.setsockopt(zmq.RCVTIMEO, 1000)
            self.cmd_socket.bind(f"tcp://127.0.0.1:{self.cmd_port}")
            logger.info(f"CMD socket listening on 127.0.0.1:{self.cmd_port}")

            self.tel_socket = self.context.socket(zmq.PUB)
            self.tel_socket.bind(f"tcp://127.0.0.1:{self.tel_port}")
            logger.info(f"TEL socket publishing on 127.0.0.1:{self.tel_port}")

            self._running = True
            self._tel_thread = threading.Thread(
                target=self._telemetry_loop,
                daemon=True,
            )
            self._tel_thread.start()
            logger.info(f"Telemetry loop started ({self.tel_hz}Hz)")

            logger.info(f"{self.robot_name} HALServer ready. Waiting for commands...")
            self._cmd_loop()

        except Exception as e:
            logger.error(f"HALServer error: {e}", exc_info=True)
            raise

        finally:
            self._shutdown()

    def _cmd_loop(self) -> None:
        while self._running:
            try:
                raw_msg = self.cmd_socket.recv_json()
                command = Command(**raw_msg)

                logger.debug(
                    f"Received command: {command.method}({command.params})"
                )

                response = self._dispatch(command)
                self.cmd_socket.send_json(response.model_dump())

            except zmq.error.ContextTerminated:
                break
            except zmq.error.Again:
                continue
            except Exception as e:
                logger.error(f"Error in CMD loop: {e}", exc_info=True)
                # REP must answer every request, or the socket's state machine wedges.
                try:
                    response = Response(
                        id=getattr(command, "id", "unknown"),
                        success=False,
                        error=str(e),
                    )
                    self.cmd_socket.send_json(response.model_dump())
                except Exception as send_err:
                    logger.error(f"Failed to send error response: {send_err}")

    def _dispatch(self, command: Command) -> Response:
        try:
            self.safety_monitor.validate(command.method, command.params)
            logger.debug(f"Safety check passed for {command.method}")

            method_name = command.method
            # A private method is not a command: a client must not reach past the adapter's own checks.
            if method_name.startswith("_") or not hasattr(self.adapter, method_name):
                raise ValueError(f"Unknown method: {method_name}")

            method = getattr(self.adapter, method_name)
            self._refuse_a_head_call_on_another_robot(method_name, method, command.params)
            result = method(**command.params)

            logger.debug(f"{method_name} completed successfully")

            return Response(
                id=command.id,
                success=True,
                result=result,
            )

        except Exception as e:
            logger.error(f"Dispatch error for {command.method}: {e}")
            return Response(
                id=command.id,
                success=False,
                error=str(e),
            )

    def _refuse_a_head_call_on_another_robot(self, name: str, method: Any, params: dict[str, Any]) -> None:
        """A head call (the SDK's ``Robot.move_head`` and the like) on a robot that is not a head, whose method of the
        same name takes other arguments, is refused with a message saying so, not a TypeError about its keywords."""
        adapter = self.adapter
        capabilities = getattr(adapter, "CAPABILITIES", None)
        if name not in HEAD_CALLS or isinstance(adapter, HeadRobot) \
                or (isinstance(capabilities, dict) and capabilities.get("kind") == "head"):
            return
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):
            return                      # no signature to read: the call itself says what is wrong
        try:
            signature.bind(**params)
            return
        except TypeError:
            pass
        raise ValueError(f"{name}({', '.join(params)}) is a head call, for heads only, and this robot "
                         f"({type(adapter).__name__}) is not a head; its own {name} takes {signature}")

    def _telemetry_loop(self) -> None:
        interval = 1.0 / self.tel_hz

        while self._running:
            try:
                frame = self.adapter.get_telemetry()
                self.tel_socket.send_json(frame.model_dump())
                logger.debug(f"Published telemetry: ts={frame.ts}")
                time.sleep(interval)

            except Exception as e:
                logger.error(f"Error in telemetry loop: {e}", exc_info=True)
                time.sleep(interval)

    def _shutdown(self) -> None:
        logger.info("Shutting down HALServer...")

        self._running = False

        if self._tel_thread and self._tel_thread.is_alive():
            self._tel_thread.join(timeout=2.0)
            logger.debug("Telemetry thread stopped")

        try:
            self.adapter.emergency_stop()
            logger.debug("Emergency stop called on adapter")
        except Exception as e:
            logger.error(f"Error during emergency stop: {e}")

        try:
            self.adapter.disconnect()
            logger.debug("Adapter disconnected")
        except Exception as e:
            logger.error(f"Error disconnecting adapter: {e}")

        if self.cmd_socket:
            self.cmd_socket.close()
            logger.debug("CMD socket closed")

        if self.tel_socket:
            self.tel_socket.close()
            logger.debug("TEL socket closed")

        if self.context:
            self.context.term()
            logger.debug("ZMQ context terminated")

        logger.info("HALServer shutdown complete")

if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.DEBUG,
        format="[%(name)s] %(levelname)s: %(message)s",
    )

    if len(sys.argv) < 2:
        print("Usage: python server.py <robot_name>  (its driver gets no settings: one that needs any is refused)")
        sys.exit(1)

    robot_name = sys.argv[1]
    from monorobot.hal.registry import required_settings

    needed = required_settings(robot_name)
    if needed:
        print(f"{robot_name}'s driver needs {', '.join(needed)}, and this server gives it no settings "
              "(none is ever guessed). Run it as an app with `monorobot start`.", file=sys.stderr)
        sys.exit(2)
    server = HALServer(robot_name)
    server.run()
