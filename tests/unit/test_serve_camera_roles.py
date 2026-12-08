"""Camera roles (``serve/app_cameras.py``) and the run plan that uses them (``serve/run_plan.py``)."""

from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path
from typing import Any

import pytest

from monorobot.sdk.app_config import AppConfig
from monorobot.serve.api import ApiError
from monorobot.serve.app_cameras import (
    AppCamerasService,
    AppCameraStore,
    CameraRole,
    camera_roles,
    check_answers,
    resolve,
    store_path,
)
from monorobot.serve.run_plan import CameraUse, LeftOut, RecordCamera, settings_yaml
from tests.unit.test_serve_run_plan import World, install

pytestmark = pytest.mark.unit

ROLES_YAML = """\
robot:
  type: hf_so101_follower
devices:
  - {name: wrist, type: camera, required: true, description: "on the gripper", kwargs: {device_index: 0}}
  - {name: mic, type: microphone, required: false}
  - {name: env, type: camera, required: false, description: "  looks at the table  ", kwargs: {device_index: 1}}
"""
ONE_YAML = """\
robot:
  type: hf_so101_follower
devices:
  - {name: front, type: camera, required: true}
"""
NONE_YAML = """\
robot:
  type: hf_so101_follower
"""
WRIST = CameraRole("wrist", True, "on the gripper")
ENV = CameraRole("env", False, "looks at the table")


def cam(name: str, index: int, unique_id: str | None = None) -> dict[str, Any]:
    return {"name": name, "index": index, "unique_id": unique_id, "label": None}


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calibration"))
    return World(tmp_path)


def robot_with(world: World, *cameras: dict[str, Any]) -> None:
    world.sim("sim-follower-1", "sim_so101_follower", cameras=list(cameras))


def test_an_apps_camera_roles_are_its_camera_devices_in_order() -> None:
    config = AppConfig.from_dict({"robot": {"type": "hf_so101_follower"}, "devices": [
        {"name": "wrist", "type": "camera", "description": "on the gripper"},
        {"name": "mic", "type": "microphone"},
        {"name": "env", "type": "usb_camera", "required": False},
    ]})
    assert camera_roles(config) == [WRIST, CameraRole("env", False, "")]


@pytest.mark.parametrize("bad", [12, True, "x" * 121, "two\nlines", "tab\there"])
def test_a_bad_description_never_fails_a_run_it_reads_as_none(bad: Any) -> None:
    """YAML 1.1 reads a bare ``on`` as true; the loader reads any bad description as none."""
    config = AppConfig.from_dict({"robot": {"type": "hf_so101_follower"}, "devices": [
        {"name": "wrist", "type": "camera", "description": bad},
        {"name": "mic", "type": "microphone", "description": bad}]})
    assert [d.description for d in config.devices] == ["", ""]


def test_a_blank_description_is_none_and_one_is_trimmed() -> None:
    config = AppConfig.from_dict({"robot": {"type": "hf_so101_follower"}, "devices": [
        {"name": "a", "type": "camera", "description": "   "},
        {"name": "b", "type": "camera", "description": " " + "x" * 120 + " "},
    ]})
    assert [d.description for d in config.devices] == ["", "x" * 120]


def sources(got: list[Any]) -> list[tuple[str, str | None, str | None]]:
    return [(g.role.name, g.camera, g.source) for g in got]


def test_a_saved_answer_wins_and_a_null_one_means_no_camera() -> None:
    got = resolve([WRIST, ENV], ["cam_a", "cam_b"], {"wrist": "cam_b", "env": None})
    assert sources(got) == [("wrist", "cam_b", "saved"), ("env", None, "saved")]


def test_a_role_named_like_a_camera_gets_it_with_no_question() -> None:
    got = resolve([WRIST, ENV], ["env", "wrist", "top"], {})
    assert sources(got) == [("wrist", "wrist", "same_name"), ("env", "env", "same_name")]


def test_one_role_and_one_camera_match_with_no_question() -> None:
    assert sources(resolve([WRIST], ["cam_a"], {})) == [("wrist", "cam_a", "only_one")]


def test_anything_else_is_ambiguous_and_the_window_asks() -> None:
    assert sources(resolve([WRIST, ENV], ["cam_a", "cam_b"], {})) == [("wrist", None, None), ("env", None, None)]
    assert sources(resolve([WRIST], ["cam_a", "cam_b"], {})) == [("wrist", None, None)]
    assert sources(resolve([WRIST, ENV], ["cam_a"], {})) == [("wrist", None, None), ("env", None, None)]
    assert sources(resolve([WRIST], [], {})) == [("wrist", None, None)]


def test_an_answer_naming_a_gone_camera_reads_as_no_answer() -> None:
    assert sources(resolve([WRIST], ["cam_a"], {"wrist": "renamed"})) == [("wrist", "cam_a", "only_one")]
    assert sources(resolve([WRIST, ENV], ["env"], {"wrist": "gone"})) == [("wrist", None, None),
                                                                          ("env", "env", "same_name")]


def test_an_answer_takes_a_camera_before_the_automatic_rules_do() -> None:
    got = resolve([WRIST, ENV], ["env", "top"], {"wrist": "env"})
    assert sources(got) == [("wrist", "env", "saved"), ("env", None, None)]
    # Two answers naming one camera (a hand-edited file): the first role in robot.yaml order keeps it.
    got = resolve([WRIST, ENV], ["cam_a"], {"env": "cam_a", "wrist": "cam_a"})
    assert sources(got) == [("wrist", "cam_a", "saved"), ("env", None, None)]


def test_check_answers_refuses_what_isnt_a_map_of_the_apps_roles() -> None:
    roles = [WRIST, ENV]
    assert check_answers({"wrist": "cam_a", "env": None}, roles, "pick", key="map") == {"wrist": "cam_a", "env": None}
    for value, where in (
        ([], "$.map: expected an object of camera roles"),
        ({"side": "cam_a"}, "$.map.side: pick has no camera role side"),
        ({"wrist": 3}, "$.map.wrist: expected a camera's name or null"),
        ({"wrist": ""}, "$.map.wrist: expected a camera's name or null"),
        ({"wrist": "cam_a", "env": "cam_a"}, "$.map: cam_a is given to wrist and env; a camera plays one role"),
    ):
        with pytest.raises(ApiError) as caught:
            check_answers(value, roles, "pick", key="map")
        assert (caught.value.status, caught.value.code, caught.value.detail) == (400, "bad_request", where)


def test_answers_are_saved_per_robot_and_app_in_a_private_file() -> None:
    store = AppCameraStore()
    assert store.answers("sim-follower-1", "pick") == {}
    store.put("sim-follower-1", "pick", {"wrist": "cam_a", "env": None})
    store.put("sim-follower-2", "pick", {"wrist": "cam_b"})
    store.put("sim-follower-1", "wave", {"front": "cam_a"})
    assert AppCameraStore().answers("sim-follower-1", "pick") == {"wrist": "cam_a", "env": None}
    assert stat.S_IMODE(os.stat(store_path()).st_mode) == 0o600
    data = json.loads(store_path().read_text())
    assert data == {"schema": "monorobot-app-cameras/1", "maps": {
        "sim-follower-1": {"pick": {"env": None, "wrist": "cam_a"}, "wave": {"front": "cam_a"}},
        "sim-follower-2": {"pick": {"wrist": "cam_b"}}}}
    store.put("sim-follower-1", "pick", {})
    store.forget_robot("sim-follower-2")
    assert json.loads(store_path().read_text())["maps"] == {"sim-follower-1": {"wave": {"front": "cam_a"}}}


@pytest.mark.parametrize("text", ["{not json", '{"schema": "monorobot-app-cameras/2", "maps": {}}', '[1, 2]'])
def test_an_unreadable_file_reads_as_no_answers_and_is_set_aside_before_a_write(text: str) -> None:
    store_path().parent.mkdir(parents=True, exist_ok=True)
    store_path().write_text(text)
    store = AppCameraStore()
    assert store.answers("r", "a") == {}
    assert store_path().read_text() == text
    store.put("r", "b", {"wrist": None})
    assert json.loads(store_path().read_text()) == {"schema": "monorobot-app-cameras/1",
                                                    "maps": {"r": {"b": {"wrist": None}}}}
    aside = store_path().with_name("app_cameras.json.unreadable")
    assert aside.read_text() == text                                 # a newer engine's answers are never lost


def test_junk_entries_of_a_readable_file_are_left_out() -> None:
    store_path().parent.mkdir(parents=True, exist_ok=True)
    store_path().write_text('{"schema": "monorobot-app-cameras/1", "maps": {"r": {"a": {"x": 3, "y": "c"}, '
                            '"b": 4}, "s": []}}')
    store = AppCameraStore()
    assert store.answers("r", "a") == {"y": "c"}
    store.put("r", "c", {})
    assert json.loads(store_path().read_text())["maps"] == {"r": {"a": {"y": "c"}}}


def test_concurrent_writers_never_lose_each_others_answers() -> None:
    store = AppCameraStore()
    barrier = threading.Barrier(16)

    def write(n: int) -> None:
        barrier.wait()
        for round_ in range(10):
            store.put(f"robot-{n}", "pick", {"wrist": f"cam_{round_}"})

    threads = [threading.Thread(target=write, args=(n,)) for n in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    maps = json.loads(store_path().read_text())["maps"]
    assert maps == {f"robot-{n}": {"pick": {"wrist": "cam_9"}} for n in range(16)}
    assert not list(store_path().parent.glob("app_cameras.json.*.tmp"))


def service(world: World, present: set[str] | None = None) -> AppCamerasService:
    def slot(entry: dict[str, Any]) -> int | None:
        return entry["index"] if present is None or entry["name"] in present else None
    return AppCamerasService(world.bus, world.robots, camera_slot=slot)


def test_the_view_says_each_roles_camera_and_whether_a_run_can_start(world: World) -> None:
    install("pick", ROLES_YAML, ["hf_so101_follower"])
    robot_with(world, cam("cam_a", 0), cam("env", 1))
    view = service(world).view("sim-follower-1", "pick")
    assert view == {
        "robot_id": "sim-follower-1", "app": "pick",
        "roles": [
            {"name": "wrist", "required": True, "description": "on the gripper", "camera": None, "source": None,
             "present": False},
            {"name": "env", "required": False, "description": "looks at the table", "camera": "env",
             "source": "same_name", "present": True}],
        "cameras": [{"name": "cam_a", "index": 0, "label": None, "present": True},
                    {"name": "env", "index": 1, "label": None, "present": True}],
        "saved": {}, "complete": False, "missing": ["wrist"], "ask": ["wrist"],
    }


def test_a_patch_saves_answers_as_get_and_says_so_on_the_robots_topic(world: World) -> None:
    install("pick", ROLES_YAML, ["hf_so101_follower"])
    robot_with(world, cam("cam_a", 0), cam("env", 1))
    view = service(world, present={"env"}).save("sim-follower-1", "pick", {"wrist": "cam_a"})
    assert [(r["name"], r["camera"], r["source"], r["present"]) for r in view["roles"]] == [
        ("wrist", "cam_a", "saved", False), ("env", "env", "same_name", True)]
    assert (view["saved"], view["complete"], view["missing"], view["ask"]) == ({"wrist": "cam_a"}, False, ["wrist"], [])
    topic, data = world.bus.events[-1]
    assert (topic, data["event"], data["robot_id"], data["app"]) == ("robots", "app_cameras", "sim-follower-1", "pick")
    assert data["app_cameras"] == view
    assert service(world).view("sim-follower-1", "pick")["complete"] is True      # plugged in now


def test_the_service_refuses_an_unknown_robot_app_or_camera(world: World) -> None:
    install("pick", ROLES_YAML, ["hf_so101_follower"])
    install("broken", "robot: [", ["hf_so101_follower"])
    robot_with(world, cam("cam_a", 0))
    svc = service(world)
    for call, expected in (
        (lambda: svc.view("nobody", "pick"), (404, "robot_unknown", None)),
        (lambda: svc.view("sim-follower-1", "nothing"), (404, "not_installed", None)),
        (lambda: svc.view("sim-follower-1", "broken"), (409, "app_broken", None)),
        (lambda: svc.save("sim-follower-1", "pick", {"wrist": "cam_z"}),
         (404, "no_camera", {"role": "wrist", "camera": "cam_z", "reason": "unknown"})),
        (lambda: svc.save("sim-follower-1", "pick", {"side": "cam_a"}), (400, "bad_request", None)),
    ):
        with pytest.raises(ApiError) as caught:
            call()
        assert (caught.value.status, caught.value.code, caught.value.info) == expected
    assert svc.store.answers("sim-follower-1", "pick") == {}


def test_a_robot_yaml_of_any_shape_is_app_broken_and_never_breaks_the_apps_list(world: World) -> None:
    install("odd", "robot:\n  type: hf_so101_follower\n  kwargs: 5\n", ["hf_so101_follower"])
    robot_with(world, cam("cam_a", 0))
    with pytest.raises(ApiError) as caught:
        service(world).view("sim-follower-1", "odd")
    assert (caught.value.status, caught.value.code) == (409, "app_broken")
    from monorobot.paths import apps_root
    from monorobot.serve.app_cameras import roles_of_folder
    assert roles_of_folder(apps_root() / "odd") is None             # GET /v0/apps lists it, with cameras null
    assert world.refused("odd")[:2] == (409, "app_broken")


def test_a_patch_racing_a_robots_delete_never_saves_for_the_gone_robot(world: World) -> None:
    install("pick", ROLES_YAML, ["hf_so101_follower"])
    robot_with(world, cam("cam_a", 0))
    svc = service(world)
    real_get, calls = world.robots.get, []

    def get(robot_id: str) -> Any:
        calls.append(robot_id)
        return real_get(robot_id) if len(calls) == 1 else None      # forgotten between the check and the write
    world.robots.get = get                                            # type: ignore[method-assign]
    with pytest.raises(ApiError) as caught:
        svc.save("sim-follower-1", "pick", {"wrist": "cam_a"})
    assert caught.value.code == "robot_unknown"
    assert not store_path().exists()


def test_an_app_with_no_camera_roles_is_complete_and_asks_nothing(world: World) -> None:
    install("idle", NONE_YAML, ["hf_so101_follower"])
    robot_with(world, cam("cam_a", 0))
    view = service(world).view("sim-follower-1", "idle")
    assert (view["roles"], view["complete"], view["missing"], view["ask"]) == ([], True, [], [])


def plan(world: World, app: str = "pick", **kwargs: Any) -> Any:
    return world.plan(app, **kwargs)


def refused(world: World, app: str = "pick", **kwargs: Any) -> tuple[int, str, Any]:
    return world.refused(app, **kwargs)


def test_a_run_by_role_uses_the_saved_map_then_the_automatic_rules(world: World) -> None:
    install("pick", ROLES_YAML, ["hf_so101_follower"])
    robot_with(world, cam("top", 0), cam("env", 1), cam("side", 2))
    saved = {"wrist": "side"}
    p = plan(world, cameras={}, camera_answers=lambda robot_id, app: saved if (robot_id, app) == (
        "sim-follower-1", "pick") else {})
    assert p.camera_rule == "roles"
    assert p.cameras == (CameraUse(device="wrist", camera="side", index=2), CameraUse(device="env", camera="env",
                                                                                      index=1))
    assert p.cameras_left_out == ()
    assert p.record == RecordCamera(camera="side", index=2, device="wrist")          # its first role's camera
    assert p.settings["devices"] == {"wrist": {"kwargs": {"device_index": 2}}, "env": {"kwargs": {"device_index": 1}}}


def test_the_runs_own_answers_win_over_the_saved_ones_for_that_run(world: World) -> None:
    install("pick", ROLES_YAML, ["hf_so101_follower"])
    robot_with(world, cam("top", 0), cam("env", 1), cam("side", 2))
    p = plan(world, cameras={"wrist": "env"}, camera_answers=lambda *_: {"wrist": "side", "env": "top"})
    # The run gave "env" to the wrist; the saved env answer still holds (top), and nothing is saved.
    assert p.cameras == (CameraUse("wrist", "env", 1), CameraUse("env", "top", 0))
    p = plan(world, cameras={"wrist": "top"}, camera_answers=lambda *_: {"wrist": "side", "env": "top"})
    # The run took "top" for the wrist: the saved env answer naming it is dropped, so env gets its namesake.
    assert p.cameras == (CameraUse("wrist", "top", 0), CameraUse("env", "env", 1))
    robot_with(world, cam("top", 0), cam("side", 2))
    p = plan(world, cameras={"wrist": "top"}, camera_answers=lambda *_: {"wrist": "side", "env": "top"})
    assert p.cameras == (CameraUse("wrist", "top", 0),)            # and with no namesake, none: left out
    assert p.cameras_left_out == (LeftOut(role="env", camera=None, reason="none"),)


def test_one_role_and_one_camera_run_with_no_question(world: World) -> None:
    install("wave", ONE_YAML, ["hf_so101_follower"])
    robot_with(world, cam("anything", 3))
    p = plan(world, "wave", cameras={})
    assert (p.cameras, p.camera_rule) == ((CameraUse("front", "anything", 3),), "roles")


def test_a_required_role_with_no_camera_is_no_camera_naming_it(world: World) -> None:
    install("pick", ROLES_YAML, ["hf_so101_follower"])
    robot_with(world, cam("cam_a", 0), cam("cam_b", 1))                        # ambiguous: two of each
    assert refused(world, cameras={}) == (409, "no_camera", {"role": "wrist", "camera": None, "reason": "none"})
    robot_with(world)
    assert refused(world, cameras={}) == (409, "no_camera", {"role": "wrist", "camera": None, "reason": "none"})
    robot_with(world, cam("cam_a", 0))
    assert refused(world, cameras={"wrist": None}) == (409, "no_camera",
                                                       {"role": "wrist", "camera": None, "reason": "none"})


def test_a_required_roles_unplugged_camera_is_no_camera_naming_both(world: World) -> None:
    install("pick", ROLES_YAML, ["hf_so101_follower"])
    robot_with(world, cam("wrist", 0, unique_id="0x1"))
    assert refused(world, cameras={}, camera_slot=lambda entry: None) == (
        409, "no_camera", {"role": "wrist", "camera": "wrist", "reason": "unplugged"})


def test_an_optional_role_with_none_is_left_out_and_the_plan_says_so(world: World) -> None:
    install("pick", ROLES_YAML, ["hf_so101_follower"])
    robot_with(world, cam("wrist", 0), cam("env", 1, unique_id="0x2"))
    p = plan(world, cameras={}, camera_slot=lambda entry: None if entry["unique_id"] else entry["index"])
    assert p.cameras == (CameraUse("wrist", "wrist", 0),)
    assert p.cameras_left_out == (LeftOut(role="env", camera="env", reason="unplugged"),)
    assert "env" not in p.settings["devices"]                                    # never opened with its own index
    robot_with(world, cam("wrist", 0), cam("top", 1))
    p = plan(world, cameras={})
    assert p.cameras_left_out == (LeftOut(role="env", camera=None, reason="none"),)
    assert settings_yaml(p.settings).endswith("devices:\n  wrist:\n    kwargs:\n      device_index: 0\n")


def test_a_run_naming_a_camera_the_robot_doesnt_have_is_refused(world: World) -> None:
    install("pick", ROLES_YAML, ["hf_so101_follower"])
    robot_with(world, cam("wrist", 0))
    assert refused(world, cameras={"env": "gone"}) == (409, "no_camera",
                                                       {"role": "env", "camera": "gone", "reason": "unknown"})


def test_a_runs_bad_cameras_are_refused_with_also_before_any_robot_check(world: World) -> None:
    install("pick", ROLES_YAML, ["hf_so101_follower"])
    for cameras, where in (({"side": "x"}, "$.cameras.side: pick has no camera role side"),
                           ({"wrist": "x", "env": "x"}, "$.cameras: x is given to wrist and env; a camera plays one "
                                                       "role")):
        assert refused(world, robot_id="nobody", cameras=cameras)[:2] == (400, "bad_request")
        assert world.detail(robot_id="nobody", app="pick", cameras=cameras) == where


def test_a_legacy_run_keeps_the_positional_rule_and_ignores_names_and_answers(world: World) -> None:
    install("pick", ROLES_YAML, ["hf_so101_follower"])
    robot_with(world, cam("env", 0), cam("wrist", 1))          # named the other way round
    p = plan(world, camera_answers=lambda *_: {"wrist": "wrist"})
    assert p.camera_rule == "position"
    assert p.cameras == (CameraUse("wrist", "env", 0), CameraUse("env", "wrist", 1))
    assert p.record == RecordCamera(camera="env", index=0, device="wrist")
    robot_with(world)
    assert refused(world) == (409, "no_camera", {"role": "wrist", "camera": None, "reason": "none"})
    robot_with(world, cam("only", 0))
    p = plan(world)
    assert p.cameras_left_out == (LeftOut(role="env", camera=None, reason="none"),)


def test_a_run_with_cameras_records_its_first_or_the_one_it_names(world: World) -> None:
    install("pick", ROLES_YAML, ["hf_so101_follower"])
    robot_with(world, cam("wrist", 0), cam("env", 1), cam("top", 2))
    assert plan(world, cameras={}, record_camera="env").record == RecordCamera("env", 1, "env")
    assert refused(world, cameras={}, record_camera="top") == (
        409, "no_camera", {"role": None, "camera": "top", "reason": "not_in_run"})
    assert refused(world, cameras={}, record_camera="nope") == (
        409, "no_camera", {"role": None, "camera": "nope", "reason": "unknown"})


def test_a_run_with_no_camera_records_only_the_camera_it_names(world: World) -> None:
    install("idle", NONE_YAML, ["hf_so101_follower"])
    robot_with(world, cam("wrist", 4, unique_id="0x4"))
    p = plan(world, "idle")
    assert (p.cameras, p.record) == ((), None)
    p = plan(world, "idle", record_camera="wrist", camera_slot=lambda entry: 7)
    assert p.record == RecordCamera(camera="wrist", index=7, device=None)        # serve's hub opens it
    assert p.settings["devices"] == {}                                           # the app never does
    assert refused(world, "idle", record_camera="wrist", camera_slot=lambda entry: None) == (
        409, "no_camera", {"role": None, "camera": "wrist", "reason": "unplugged"})
    assert refused(world, "idle", record_camera="side") == (
        409, "no_camera", {"role": None, "camera": "side", "reason": "unknown"})


def test_a_run_whose_optional_cameras_were_all_left_out_may_record_a_robot_camera(world: World) -> None:
    install("pick", ROLES_YAML.replace("required: true, description", "required: false, description"),
            ["hf_so101_follower"])
    robot_with(world, cam("cam_a", 0), cam("cam_b", 1))
    p = plan(world, cameras={}, record_camera="cam_b")
    assert p.cameras == () and len(p.cameras_left_out) == 2
    assert p.record == RecordCamera("cam_b", 1, None)
