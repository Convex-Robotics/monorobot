"""Cameras: the list, which never opens a camera, the scan job, the previews and the camera roles."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from monorobot.serve import mjpeg
from monorobot.serve.api import API_VERSION
from monorobot.serve.body import ID_PATTERN, body_dict
from monorobot.serve.request import Reply, Request, Route
from monorobot.serve.robots import CAMERA_INDEX_MAX, RobotsService

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer


def _get_cameras(server: EngineServer, _req: Request) -> Any:
    return server.cameras.list()


def _scan(server: EngineServer, _req: Request) -> Any:
    return Reply(202, {"job": server.cameras.start_scan().to_dict()})


def _camera_preview(server: EngineServer, req: Request) -> Any:
    index = int(req.params["index"])
    if index > CAMERA_INDEX_MAX:
        raise mjpeg.no_camera(f"no camera slot {index}")
    return mjpeg.reply(server.frames, index, closing=server.closing)


def _robot_camera_preview(server: EngineServer, req: Request) -> Any:
    """The camera opens by its ``unique_id`` when the robot's entry has one.

    One this computer doesn't list now is ``no_camera``, never another camera's slot.
    """
    robot_id, name = req.params["id"], req.params["name"]
    robot = server.robots.get(robot_id)
    if robot is None:
        raise RobotsService.unknown(robot_id)
    entry = next((camera for camera in robot.cameras if camera.get("name") == name), None)
    index = server.cameras.slot_of(entry) if entry is not None else None
    if index is None or not 0 <= index <= CAMERA_INDEX_MAX:
        raise mjpeg.no_camera(f"{robot_id} has no camera named {name}")
    return mjpeg.reply(server.frames, index, closing=server.closing)


def _get_app_cameras(server: EngineServer, req: Request) -> Any:
    return server.app_cameras.view(req.params["id"], req.params["app"])


def _patch_app_cameras(server: EngineServer, req: Request) -> Any:
    value = body_dict(req.body, "map")
    return server.app_cameras.save(req.params["id"], req.params["app"], value)


ROUTES: list[Route] = [
    Route("GET", rf"/{API_VERSION}/cameras", _get_cameras),
    Route("POST", rf"/{API_VERSION}/cameras/scan", _scan),
    Route("GET", rf"/{API_VERSION}/cameras/(?P<index>[0-9]{{1,3}})\.mjpeg", _camera_preview),
    Route("GET", rf"/{API_VERSION}/robots/(?P<id>{ID_PATTERN})/cameras/(?P<name>[A-Za-z0-9_]{{1,64}})\.mjpeg",
          _robot_camera_preview),
    Route("GET", rf"/{API_VERSION}/robots/(?P<id>{ID_PATTERN})/app-cameras/(?P<app>[^/]+)", _get_app_cameras),
    Route("PATCH", rf"/{API_VERSION}/robots/(?P<id>{ID_PATTERN})/app-cameras/(?P<app>[^/]+)", _patch_app_cameras),
]
CAPABILITIES: tuple[str, ...] = ("cameras", "camera_roles")
