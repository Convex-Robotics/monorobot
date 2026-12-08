"""A fake robot and device that log what happens to them, and small apps that drive them.

``test_app_watchdog`` runs ``main`` or ``sim_main`` in a process of its own, then kills or freezes it. The driver and
device processes log one ``<event> <unix time>`` line per event, so a test can tell when the robot was stopped.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from examples.custom_robot.fake_arm import FakeArm
from monorobot.devices.base import Device
from monorobot.hal.registry import RegistrationError, load_adapter, register_adapter


def log_event(path: str, event: str) -> None:
    with open(path, "a") as f:
        f.write(f"{event} {time.time():.6f}\n")


def read_events(path: str | Path) -> list[tuple[str, float]]:
    try:
        lines = Path(path).read_text().splitlines()
    except FileNotFoundError:
        return []
    return [(event, float(ts)) for event, ts in (line.rsplit(" ", 1) for line in lines if line)]


class LoggedArm(FakeArm):
    """FakeArm that drives like a wheeled base until stopped, and logs each lifecycle step.

    With ``disconnect_s``, ``disconnect()`` first takes that long, as an SO-101 folding to rest
    does, and ``emergency_stop()`` cuts it short.
    """

    DISCONNECT_TIMEOUT_S = 10.0  # room for a slow disconnect_s

    def __init__(self, *, log_path: str, name: str = "logged_arm", disconnect_s: float = 0.0) -> None:
        super().__init__(name=name)
        self._log = log_path
        self._disconnect_s = disconnect_s
        self._speed = 0.0
        self._stop_count = 0

    def _do_connect(self) -> bool:
        log_event(self._log, "connect")
        return super()._do_connect()

    def _do_disconnect(self) -> None:
        if self._disconnect_s > 0 and self.is_connected():  # the driver disconnects again on exit
            # Counted before the line goes out: a test stops the arm once it reads it, maybe before hold_for() begins.
            stops = self._stop_count
            log_event(self._log, "disconnect_begin")
            if not self.hold_for(self._disconnect_s, since=stops):
                log_event(self._log, "disconnect_cut_short")
        log_event(self._log, "disconnect")
        super()._do_disconnect()

    def emergency_stop(self) -> None:
        self._speed = 0.0
        log_event(self._log, "emergency_stop")
        # Counted once its line is out: a close it cuts short (hold_for) then logs that after it, whatever thread is
        # quicker to write.
        self._stop_count += 1

    def drive(self, speed: float) -> bool:
        """Keep moving at ``speed`` until the next command, as a Create 2 does."""
        self._speed = speed
        log_event(self._log, "drive")
        return True

    def drive_after(self, seconds: float, speed: float) -> bool:
        """``drive(speed)`` after ``seconds``, whatever happens meanwhile.

        As a command that was waiting for a bus or a lock when a stop came, and goes out after it.
        """
        log_event(self._log, "drive_after")
        time.sleep(seconds)
        return self.drive(speed)

    def get_speed(self) -> float:
        return self._speed

    def hold_for(self, seconds: float, since: int | None = None) -> bool:
        """A long call: True after ``seconds``, False as soon as ``emergency_stop()`` cuts in.

        ``since``: the stop count to compare with (one taken earlier); else the count now.
        """
        stop_count = self._stop_count if since is None else since
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self._stop_count != stop_count:
                return False
            time.sleep(0.01)
        return True


class LoggedDevice(Device):
    """A device with nothing to stream that logs its connect and disconnect."""

    def __init__(self, *, name: str, log_path: str) -> None:
        super().__init__(name=name)
        self._log = log_path
        self._connected = False

    def get_ctor_kwargs(self) -> dict[str, Any]:
        return {"name": self.name, "log_path": self._log}

    def connect(self) -> bool:
        self._connected = True
        log_event(self._log, "device_connect")
        return True

    def disconnect(self) -> None:
        if self._connected:
            log_event(self._log, "device_disconnect")
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected


try:
    register_adapter("logged_fake_arm", LoggedArm, cmd_port=6021, tel_port=6022)
except RegistrationError:
    pass  # imported twice in one interpreter


def _run_driving_app(log_path: str) -> None:
    from monorobot.sdk.app import App
    from monorobot.sdk.app_config import AppConfig

    class DrivingApp(App):
        default_rate_hz = 10

        def setup(self) -> None:
            print("READY " + json.dumps({"driver": self.robot._supervisor.proc.pid}), flush=True)

        def loop(self) -> None:
            self.robot.drive(0.3)

    config = Path(log_path).with_suffix(".yaml")
    config.write_text(json.dumps({  # JSON is YAML too
        "robot": {"type": "logged_fake_arm", "isolate": True, "kwargs": {"log_path": log_path}},
    }))
    DrivingApp(AppConfig.load(config)).run()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_path")
    parser.add_argument("--app", action="store_true", help="run an App that keeps driving instead")
    parser.add_argument("--device", action="store_true")
    parser.add_argument("--heartbeat-interval-s", type=float, default=None)
    parser.add_argument("--reconnect", action="store_true", help="disconnect() and connect() first")
    parser.add_argument("--fork", action="store_true", help="fork a child, without exec, that sleeps")
    parser.add_argument("--drive-after-s", type=float, default=None, help="then call drive_after(S, 0.9)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.app:
        _run_driving_app(args.log_path)
        return

    arm = load_adapter(
        "logged_fake_arm", isolate=True, log_path=args.log_path,
        heartbeat_interval_s=args.heartbeat_interval_s,
    )
    pids = {"driver": arm._supervisor.proc.pid}
    if args.device:
        arm.attach_device("probe", LoggedDevice(name="probe", log_path=args.log_path))
        pids["device"] = arm.devices["probe"]._supervisor.proc.pid
    if args.reconnect:
        arm.disconnect()
        arm.connect()
    if args.fork:
        # As multiprocessing's "fork" start method (the Linux default) or a DataLoader worker does.
        child = os.fork()
        if child == 0:
            time.sleep(60)
            os._exit(0)
        pids["child"] = child
    arm.drive(0.3)
    print("READY " + json.dumps(pids), flush=True)
    if args.drive_after_s is not None:
        arm.drive_after(args.drive_after_s, 0.9)
    while True:
        time.sleep(1.0)  # until killed


def sim_main(argv: list[str] | None = None) -> None:
    """Load the simulated SO-101 follower isolated, stream a slow move, print READY and wait to be killed.

    At ``time_scale`` 0.25 (about 45 degrees a second) a kill right after READY catches the arm mid-move. Goals go as
    a stream (``send_teleop_action``) because a paced ``move_joints`` returns only once the arm got there.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("state_dir")
    parser.add_argument("--robot-id", default="sim-follower-1")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    arm = load_adapter(
        "sim_so101_follower", isolate=True, robot_id=args.robot_id, state_dir=args.state_dir,
        time_scale=0.25, on_exit="rest",
    )
    goal = [math.radians(100.0), math.radians(-30.0), math.radians(60.0), 0.0, 0.0]
    arm.send_teleop_action(goal, 1.0)
    print("READY " + json.dumps({"driver": arm._supervisor.proc.pid}), flush=True)
    while True:
        time.sleep(0.02)  # until killed
        arm.send_teleop_action(goal, 1.0)
