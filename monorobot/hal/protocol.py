"""JSON messages of the HALServer ZMQ API: Command, Response, TelemetryFrame.

CMD channel (REQ/REP): the app sends a Command, HALServer replies with a Response.
TEL channel (PUB/SUB): HALServer publishes a TelemetryFrame at tel_hz (default 10 Hz).
"""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field


class Command(BaseModel):
    """A request from an app: ``method`` names a public adapter method, ``params`` are its keyword arguments."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    method: str
    params: dict[str, Any] = Field(default_factory=dict)

class Response(BaseModel):
    """HAL server reply to a Command."""

    id: str                           # echoes Command.id
    success: bool
    result: Any | None = None
    error: str | None = None

class TelemetryFrame(BaseModel):
    """Robot state snapshot published by HALServer at a fixed rate."""

    ts: float                         # Unix epoch seconds
    robot: str
    joints: list[float]               # joint angles in radians
    pose: list[float]                 # EEF pose [x, y, z, qx, qy, qz, qw]
    gripper: float                    # 0.0 = fully open, 1.0 = fully closed
    is_moving: bool
    base_velocity: list[float] | None = None   # [vx, vy, vyaw] for mobile robots
    imu: list[float] | None = None             # [roll, pitch, yaw] for legged robots
    battery_pct: float | None = None           # 0.0–100.0 percent charge remaining
    # Slow-changing readings, sent about once a second and None in between (SO-101: supply_v, max_temp_c).
    # The Create 2 sends its safety sensors in every frame.
    extra: dict[str, float] | None = None
