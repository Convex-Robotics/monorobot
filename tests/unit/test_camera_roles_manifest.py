"""Camera roles in the package and the listing.

``monorobot build`` writes robot.yaml's camera devices into the manifest as ``cameras``, a publish copies them
into the listing, and serve shows them.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging.build import BuildError, build_mrbot
from monorobot.packaging.manifest import (
    MANIFEST_FILENAME,
    CameraRole,
    Compat,
    Devices,
    Manifest,
    ManifestError,
    cameras_from_list,
)
from monorobot.serve.api import version_dict
from monorobot.serve.app_cameras import roles_of_folder
from monorobot.serve.install import declared_from_listing, declared_from_manifest
from monorobot.store.catalog import AppEntry, VersionEntry, declared_fields

pytestmark = pytest.mark.unit

ROBOT_YAML = """\
rate_hz: 30
robot:
  type: hf_so101_follower
devices:
  - {name: wrist, type: camera, description: "on the gripper"}
  - {name: mic, type: microphone, required: false}
  - {name: env, type: monorobot.devices.camera.usb.USBCamera, required: false}
"""


def _project(tmp_path: Path, robot_yaml: str = ROBOT_YAML) -> Path:
    project = init_project("roles", parent=tmp_path)
    (project / "robot.yaml").write_text(robot_yaml)
    return project


def _manifest_of(tarball: Path) -> dict:
    with tarfile.open(tarball, "r:gz") as tar:
        stream = tar.extractfile(tar.getmember(MANIFEST_FILENAME))
        assert stream is not None
        return json.loads(stream.read())


def test_build_writes_the_camera_roles_into_the_manifest(tmp_path: Path) -> None:
    raw = _manifest_of(build_mrbot(_project(tmp_path)))
    assert raw["cameras"] == [{"name": "wrist", "required": True, "description": "on the gripper"},
                              {"name": "env", "required": False, "description": ""}]
    assert raw["devices"] == {"required": ["camera"], "optional": ["microphone"]}
    manifest = Manifest.from_dict(raw)
    assert manifest.cameras == [CameraRole("wrist", True, "on the gripper"), CameraRole("env", False, "")]
    assert manifest.schema == "monorobot/1.0"                  # an older engine reads it and ignores the key


def test_an_app_with_no_camera_has_no_cameras_key(tmp_path: Path) -> None:
    raw = _manifest_of(build_mrbot(_project(tmp_path, "robot:\n  type: hf_so101_follower\ndevices: []\n")))
    assert "cameras" not in raw
    assert Manifest.from_dict(raw).cameras == []


@pytest.mark.parametrize(("line", "why"), [
    ('description: "' + "x" * 121 + '"', "At most 120"),
    ("description: 12", "expected a string"),
])
def test_build_refuses_a_bad_description(tmp_path: Path, line: str, why: str) -> None:
    yaml = f"robot:\n  type: hf_so101_follower\ndevices:\n  - {{name: wrist, type: camera, {line}}}\n"
    with pytest.raises(BuildError, match=why):
        build_mrbot(_project(tmp_path, yaml))


def test_build_refuses_two_cameras_of_one_role(tmp_path: Path) -> None:
    yaml = ("robot:\n  type: hf_so101_follower\ndevices:\n  - {name: wrist, type: camera}\n"
            "  - {name: wrist, type: usb_camera, required: false}\n")
    with pytest.raises(BuildError, match="names a camera role twice"):
        build_mrbot(_project(tmp_path, yaml))


def test_the_manifest_reads_cameras_it_cant_read_as_none_never_refusing_the_package() -> None:
    """The roles are only shown, so a later engine's longer line or more roles must not refuse the package."""
    base = Manifest(name="roles", version="0.1.0").to_dict()
    for bad in ([{"name": "", "required": True}], [{"name": "a", "required": "yes"}],
                [{"name": "a", "description": "x" * 200}], "wrist", [{"name": "a"}, {"name": "a"}]):
        assert Manifest.from_dict({**base, "cameras": bad}).cameras == []
    assert Manifest.from_dict({**base, "cameras": [{"name": "a"}]}).cameras == [CameraRole("a", True, "")]
    assert Manifest.from_dict({**base, "cameras": None}).cameras == []
    with pytest.raises(ManifestError):
        cameras_from_list([{"name": "a", "description": "x\ny"}])     # what build and a listing's reader use


def test_build_ignores_a_description_on_a_device_that_isnt_a_camera(tmp_path: Path) -> None:
    yaml = ('robot:\n  type: hf_so101_follower\ndevices:\n'
            '  - {name: mic, type: microphone, description: "' + "x" * 130 + '"}\n')
    raw = _manifest_of(build_mrbot(_project(tmp_path, yaml)))
    assert "cameras" not in raw and raw["devices"]["required"] == ["microphone"]


def test_a_publish_copies_them_into_the_listing_and_serve_reads_them_back() -> None:
    manifest = Manifest(name="roles", version="0.1.0", compat=Compat(robots=["hf_so101_follower"]),
                        devices=Devices(required=["camera"]), cameras=[CameraRole("wrist", True, "on the gripper")])
    fields = declared_fields(manifest)
    assert fields["cameras"] == [{"name": "wrist", "required": True, "description": "on the gripper"}]
    version = VersionEntry(version="0.1.0", mrbot_url="https://x/roles.mrbot", sha256="0" * 64, size=1,
                           extra=dict(fields))
    assert version_dict(version)["cameras"] == fields["cameras"]
    entry = AppEntry.from_dict("acme/roles", {"robots": ["hf_so101_follower"], "latest": "0.1.0",
                                              "versions": {"0.1.0": version.to_dict()}})
    declared = declared_from_listing(entry, entry.versions["0.1.0"])
    assert declared is not None and declared.cameras == fields["cameras"]
    # A listing from before the field, or with a value this engine can't read: null, never an error.
    old = VersionEntry(version="0.1.0", mrbot_url="https://x/roles.mrbot", sha256="0" * 64, size=1,
                       extra={"permissions": fields["permissions"]})
    assert version_dict(old)["cameras"] is None
    junk = VersionEntry(version="0.1.0", mrbot_url="https://x/roles.mrbot", sha256="0" * 64, size=1,
                        extra={"cameras": [{"name": 3}]})
    assert version_dict(junk)["cameras"] is None
    # A package built before roles were recorded names the camera kind and no role: the listing doesn't say.
    older = Manifest(name="roles", version="0.1.0", devices=Devices(optional=["camera"]))
    assert "cameras" not in declared_fields(older)
    assert declared_fields(Manifest(name="roles", version="0.1.0"))["cameras"] == []


def test_the_install_sheet_shows_a_manifests_cameras_and_keeps_its_digest() -> None:
    manifest = Manifest(name="roles", version="0.1.0", compat=Compat(robots=["hf_so101_follower"]),
                        devices=Devices(required=["camera"]), cameras=[CameraRole("wrist", True, "")])
    declared = declared_from_manifest(manifest)
    assert declared.cameras == [{"name": "wrist", "required": True, "description": ""}]
    assert "cameras" not in declared.fields()                  # the digest does not cover the roles
    older = Manifest(name="roles", version="0.1.0", devices=Devices(optional=["camera"]))
    assert declared_from_manifest(older).cameras is None
    assert declared_from_manifest(Manifest(name="roles", version="0.1.0")).cameras == []


def test_an_installed_apps_roles_come_from_its_robot_yaml(tmp_path: Path) -> None:
    (tmp_path / "robot.yaml").write_text(ROBOT_YAML)
    assert roles_of_folder(tmp_path) == [{"name": "wrist", "required": True, "description": "on the gripper"},
                                         {"name": "env", "required": False, "description": ""}]
    (tmp_path / "robot.yaml").write_text("robot: [")
    assert roles_of_folder(tmp_path) is None
    assert roles_of_folder(tmp_path / "missing") is None


def test_cameras_from_list_caps_the_count() -> None:
    with pytest.raises(ManifestError, match="At most 32"):
        cameras_from_list([{"name": f"c{i}"} for i in range(33)])
