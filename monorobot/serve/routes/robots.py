"""Robot routes: the robot types, the serial ports, the probe, and the robots themselves."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from monorobot.detect.store import is_robot_id
from monorobot.detect.types import all_types, device_kwargs, to_dict
from monorobot.serve.api import API_VERSION, ApiError
from monorobot.serve.body import ID_PATTERN, body_bool, body_enum, body_int, body_list, body_str, refuse
from monorobot.serve.request import Reply, Request, Route
from monorobot.serve.robots import (
    CAMERAS_MAX,
    RELEASED_HOW,
    ROLES,
    SET_TYPES,
    RobotsService,
    clean_cameras,
    clean_name,
)

if TYPE_CHECKING:
    from monorobot.serve.server import EngineServer

SCAN_KIND = "robots_scan"
SCAN_KEY = "robots_scan"
SCAN_STEPS = ["scan"]
VIAS = ("usb", "address", "robot_computer", "sim")
MAX_DEVICE = 1024
MAX_SLUG = 64
MAX_HOST = 300

_ROBOT = rf"/{API_VERSION}/robots/(?P<id>{ID_PATTERN})"


def _robot_types(_server: EngineServer, _req: Request) -> Any:
    return {"types": [to_dict(rt) for rt in all_types()]}


def _ports(server: EngineServer, _req: Request) -> Any:
    return {"ports": [{**port.to_dict(), "setting": server.robots.setting_on(port)} for port in server.robots.ports()]}


def _probe(server: EngineServer, req: Request) -> Any:
    device = body_str(req.body, "port", max_len=MAX_DEVICE) or ""
    slug = body_str(req.body, "type", max_len=MAX_SLUG, required=False)
    return server.robots.probe(device, slug).to_dict()


def _list(server: EngineServer, _req: Request) -> Any:
    return {"robots": server.robots.list(), "scanned_at": server.robots.scanned_at}


def _get(server: EngineServer, req: Request) -> Any:
    robot_id = req.params["id"]
    robot = server.robots.get(robot_id)
    payload = server.robots.payload(robot_id)
    if robot is None or payload is None:
        raise RobotsService.unknown(robot_id)
    history: dict[str, Any] = {"first_seen_at": robot.added_at, "runs": 0, "run_ms": 0, "clips": 0, "recent": []}
    robot_history = getattr(getattr(server, "runs", None), "robot_history", None)
    if robot_history is not None:
        history.update(robot_history(robot_id))
    count_clips = getattr(getattr(server, "clips", None), "count", None)
    if count_clips is not None:
        history["clips"] = count_clips(robot_id)
    return {"robot": payload, "history": history}


def _scan(server: EngineServer, _req: Request) -> Any:
    def work(ctx: Any) -> dict[str, Any]:
        ctx.step("scan", "Looking for robots")
        found = server.usb_watcher.scan_now()
        ctx.message(f"Found {len(found['found'])}, lost {len(found['lost'])}, changed {len(found['changed'])}")
        return found

    job = server.jobs.start(SCAN_KIND, "", work, steps=list(SCAN_STEPS), exclusive_key=SCAN_KEY)
    return Reply(202, {"job": job.to_dict()})


def _name(body: dict[str, Any]) -> str | None:
    value = body_str(body, "name", max_len=200, required=False)
    return clean_name(value) if value is not None else None


def _add(server: EngineServer, req: Request) -> Any:
    via = body_enum(req.body, "via", VIAS)
    if via != "sim":
        # The sim-only interlock runs before any field is judged.
        server.robots.refuse_sim_only()
    if via == "robot_computer":
        raise ApiError(501, "coming_soon", "Robots with their own computer are coming soon.",
                       "adding a robot computer is not in this version")
    slug = body_str(req.body, "type", max_len=MAX_SLUG) or ""
    name = _name(req.body)
    if via == "sim":
        return {"robot": server.sim.add(slug, name=name), "probe": None}
    if via == "usb" and "ports" in req.body:
        return _add_set(server, req, slug, name)
    if via == "usb":
        if len(device_kwargs(slug)) > 1:
            raise refuse("ports", f"a {slug} names each of its ports: {', '.join(device_kwargs(slug))}")
        device = body_str(req.body, "port", max_len=MAX_DEVICE) or ""
        force = bool(body_bool(req.body, "force", required=False, default=False))
        robot, result = server.robots.add_usb(device, slug, name=name, force=force)
        return {"robot": robot, "probe": result.to_dict() if result is not None else None}
    host = body_str(req.body, "host", max_len=MAX_HOST, required=False) or ""
    net_port = body_int(req.body, "net_port", min=1, max=65535, required=False)
    robot, checked = server.robots.add_address(host, slug, net_port=net_port, name=name)
    return {"robot": robot, "probe": None, "checked": checked}


def _add_set(server: EngineServer, req: Request, slug: str, name: str | None) -> Any:
    if "port" in req.body:
        raise refuse("port", "a set takes ports, one per arm, not port")
    if "force" in req.body:
        raise refuse("force", "a set is never added without each arm's probe")
    if slug not in SET_TYPES:
        raise refuse("ports", f"only a two-arm set ({', '.join(SET_TYPES)}) is added with ports")
    ports = req.body.get("ports")
    names = device_kwargs(slug)
    if not isinstance(ports, dict) or sorted(ports) != sorted(names):
        raise refuse("ports", f"expected an object with exactly {', '.join(names)}")
    for setting, device in ports.items():
        if not isinstance(device, str) or not device or len(device) > MAX_DEVICE:
            raise refuse(f"ports.{setting}", "expected a serial port")
    absorb = body_list(req.body, "absorb", max_items=len(names), required=False) or []
    if not all(is_robot_id(robot_id) for robot_id in absorb):
        raise refuse("absorb", "expected robot ids")
    robot, results = server.robots.add_set(slug, ports, absorb=list(absorb), name=name)
    return {"robot": robot, "probes": {setting: result.to_dict() for setting, result in results.items()}}


def _patch(server: EngineServer, req: Request) -> Any:
    robot_id = req.params["id"]
    name = _name(req.body)
    role = body_enum(req.body, "role", ROLES, required=False)
    cameras = body_list(req.body, "cameras", max_items=CAMERAS_MAX, required=False)

    def label(index: int, unique_id: str | None) -> str | None:
        camera = server.cameras.find(index=index, unique_id=unique_id)
        return camera["name"] if camera is not None else None

    checked = clean_cameras(cameras, label) if cameras is not None else None
    swap = body_bool(req.body, "swap_sides", required=False)
    if swap is False:
        raise refuse("swap_sides", "true, or leave it out")
    if swap:
        # A refusal of another field after the swap would answer 400 with the sides already swapped.
        if (name, role, cameras) != (None, None, None):
            raise refuse("swap_sides", "send it alone, with no other change")
        return {"robot": server.robots.swap_sides(robot_id)}
    return {"robot": server.robots.patch(robot_id, name=name, role=role, cameras=checked)}


def _delete(server: EngineServer, req: Request) -> Any:
    removed = server.robots.remove(req.params["id"])
    server.app_cameras.forget_robot(removed)
    return {"removed": removed}


def _calibrate(server: EngineServer, req: Request) -> Any:
    """``device``: which arm of a set, required for a set and refused for a robot with one board."""
    device = body_str(req.body, "device", max_len=MAX_SLUG, required=False)
    return Reply(202, {"job": server.calibration.start(req.params["id"], device=device).to_dict()})


def _park(server: EngineServer, req: Request) -> Any:
    return Reply(202, {"job": server.parks.start(req.params["id"]).to_dict()})


def _release(server: EngineServer, req: Request) -> Any:
    """The arm drops: ``confirmed`` is ``true`` only once the person said the arm is supported."""
    confirmed = body_bool(req.body, "confirmed", required=False)
    return server.holds.release(req.params["id"], confirmed=confirmed is True)


def _released_by_hand(server: EngineServer, req: Request) -> Any:
    """Nothing is sent to the arm."""
    if body_bool(req.body, "confirm") is not True:
        raise refuse("confirm", "true once the person said the arm is lowered by hand or its power is off")
    how = body_enum(req.body, "how", RELEASED_HOW, required=False, default="lowered_by_hand") or "lowered_by_hand"
    return {"robot": server.robots.released_by_hand(req.params["id"], how=how)}


ROUTES: list[Route] = [
    Route("GET", rf"/{API_VERSION}/robot-types", _robot_types),
    Route("GET", rf"/{API_VERSION}/ports", _ports),
    Route("POST", rf"/{API_VERSION}/robots/probe", _probe),
    Route("POST", rf"/{API_VERSION}/robots/scan", _scan),
    Route("GET", rf"/{API_VERSION}/robots", _list),
    Route("POST", rf"/{API_VERSION}/robots", _add),
    Route("GET", _ROBOT, _get),
    Route("PATCH", _ROBOT, _patch),
    Route("DELETE", _ROBOT, _delete),
    Route("POST", rf"{_ROBOT}/calibrate", _calibrate),
    Route("POST", rf"{_ROBOT}/park", _park),
    Route("POST", rf"{_ROBOT}/release", _release),
    Route("POST", rf"{_ROBOT}/released-by-hand", _released_by_hand),
]
CAPABILITIES: tuple[str, ...] = ("robots", "park", "robots_by_address", "release", "lower_kinds", "robot_sets")
