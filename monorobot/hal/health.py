"""Health snapshots of isolated adapter and device subprocesses (``proxy.get_health()``)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ComponentHealth:
    """Snapshot of one subprocess's health.

    ``exit_code`` is None while alive; negative on POSIX means killed by that signal. ``death_reason`` is
    ``"clean_exit"``, ``"killed_by_signal"`` or ``"crashed_nonzero"``. ``last_stderr`` holds up to 30 lines.
    ``missed_heartbeats`` counts consecutive pings unanswered while no other call was running; 3 or more means
    the process is likely hung even if the OS reports it alive.
    """

    alive: bool
    started_at: float = 0.0
    uptime_s: float = 0.0
    exit_code: int | None = None
    death_reason: str | None = None
    last_stderr: list[str] = field(default_factory=list)
    missed_heartbeats: int = 0

    @classmethod
    def from_supervisor(cls, supervisor: Any, missed_heartbeats: int = 0) -> ComponentHealth:
        """Snapshot the subprocess owned by an ``AdapterSupervisor`` or ``DeviceSupervisor``."""
        proc = supervisor.proc
        started = getattr(supervisor, "started_at", 0.0)
        exit_code = None
        alive = supervisor.is_alive()
        if proc is not None and not alive:
            exit_code = proc.poll()
        return cls(
            alive=alive,
            started_at=started,
            uptime_s=max(0.0, time.time() - started) if started else 0.0,
            exit_code=exit_code,
            death_reason=classify_death(exit_code),
            last_stderr=supervisor.stderr_tail(30),
            missed_heartbeats=missed_heartbeats,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass
class SystemHealth:
    """Health of an isolated adapter and its attached devices."""

    robot: ComponentHealth
    devices: dict[str, ComponentHealth] = field(default_factory=dict)
    overall_healthy: bool = field(init=False)

    def __post_init__(self) -> None:
        self.overall_healthy = self.robot.alive and all(
            d.alive for d in self.devices.values()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "robot": self.robot.to_dict(),
            "devices": {name: d.to_dict() for name, d in self.devices.items()},
            "overall_healthy": self.overall_healthy,
        }

def classify_death(exit_code: int | None) -> str | None:
    if exit_code is None:
        return None
    if exit_code == 0:
        return "clean_exit"
    if exit_code < 0:
        return "killed_by_signal"
    return "crashed_nonzero"
