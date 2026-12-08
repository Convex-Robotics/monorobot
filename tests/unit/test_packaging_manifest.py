"""Unit tests for the ``.mrbot`` manifest schema."""

from __future__ import annotations

import json

import pytest

from monorobot.packaging.manifest import (
    APP_DATA,
    AlsoUses,
    Author,
    Compat,
    Devices,
    Manifest,
    ManifestError,
    Permissions,
    WeightEntry,
)


def _sample_manifest() -> Manifest:
    return Manifest(
        name="test_app",
        version="0.1.0",
        author=Author(handle="author_x"),
        compat=Compat(robots=["hf_so101_follower"], python=">=3.12", monorobot=">=0.1"),
        devices=Devices(required=["camera"], optional=["microphone"]),
        permissions=Permissions(network=True, filesystem_write=["/tmp"], gpu="optional"),
        weights=[WeightEntry(path="weights/p.pt", size=42, sha256="a" * 64)],
        description="pick objects",
        license="MIT",
        created="2026-09-16T03:00:00+00:00",
    )


def test_round_trip_via_json() -> None:
    m = _sample_manifest()
    round_tripped = Manifest.from_json(m.to_json())
    assert round_tripped == m


def test_missing_name_rejected() -> None:
    with pytest.raises(ManifestError, match="name"):
        Manifest.from_dict({"version": "0.1"})


def test_missing_version_rejected() -> None:
    with pytest.raises(ManifestError, match="version"):
        Manifest.from_dict({"name": "app"})


V64 = "1." + "0" * 62
V65 = V64 + "1"


def test_a_version_is_at_most_64_characters() -> None:
    assert len(V64) == 64
    assert Manifest.from_dict({"name": "x", "version": V64}).version == V64
    with pytest.raises(ManifestError, match="over 64 characters"):
        Manifest.from_dict({"name": "x", "version": V65})


@pytest.mark.parametrize("version", ["1.0 beta", "-1", ".1", "1/2", "1@2", "1.0\n"])
def test_a_version_holds_only_letters_digits_dots_dashes_and_plus(version: str) -> None:
    with pytest.raises(ManifestError, match="version"):
        Manifest.from_dict({"name": "x", "version": version})


def test_remix_of_takes_a_version_of_at_most_64_characters() -> None:
    assert Manifest.from_dict({"name": "x", "version": "0.1", "remix_of": f"acme/pick@{V64}"}).remix_of.endswith(V64)
    with pytest.raises(ManifestError, match="remix_of"):
        Manifest.from_dict({"name": "x", "version": "0.1", "remix_of": f"acme/pick@{V65}"})


def test_unknown_schema_prefix_rejected() -> None:
    with pytest.raises(ManifestError, match="unknown manifest schema"):
        Manifest.from_dict({"name": "x", "version": "0.1", "schema": "otherbot/1.0"})


def test_weight_entry_missing_field_rejected() -> None:
    with pytest.raises(ManifestError, match="path"):
        WeightEntry.from_dict({"size": 1, "sha256": "abc"})


def test_defaults_when_optional_sections_absent() -> None:
    m = Manifest.from_dict({"name": "x", "version": "0.1"})
    assert m.author.handle == ""
    assert m.compat.robots == []
    assert m.devices.required == []
    assert m.permissions.network is False
    assert m.permissions.gpu == "no"
    assert m.weights == []
    assert m.schema == "monorobot/1.0"


def test_invalid_json_gives_manifest_error() -> None:
    with pytest.raises(ManifestError, match="not valid JSON"):
        Manifest.from_json("{not-json")


def test_root_must_be_object() -> None:
    with pytest.raises(ManifestError, match="root must be a JSON object"):
        Manifest.from_json("[1, 2, 3]")


@pytest.mark.parametrize(
    "bad_name",
    ["../ssh", "/etc", "a/b", "..", ".", "", "Foo_Bar", "a" * 65],
)
def test_manifest_name_rejects_unsafe(bad_name: str) -> None:
    with pytest.raises(ManifestError, match="name"):
        Manifest.from_dict({"name": bad_name, "version": "0.1"})


@pytest.mark.parametrize(
    "bad_path",
    ["/etc/passwd", "../evil", "a/../b", ".", "..", "", "a/./b"],
)
def test_weight_path_rejects_traversal(bad_path: str) -> None:
    with pytest.raises(ManifestError, match="path"):
        WeightEntry.from_dict({"path": bad_path, "size": 1, "sha256": "a" * 64})


def test_weight_sha_must_be_64_hex() -> None:
    with pytest.raises(ManifestError, match="64 hex"):
        WeightEntry.from_dict({"path": "x.pt", "size": 1, "sha256": "abc"})
    with pytest.raises(ManifestError, match="64 hex"):
        WeightEntry.from_dict({"path": "x.pt", "size": 1, "sha256": "z" * 64})


def test_weight_size_must_be_non_negative_int() -> None:
    with pytest.raises(ManifestError, match="non-negative"):
        WeightEntry.from_dict({"path": "x.pt", "size": -1, "sha256": "a" * 64})
    with pytest.raises(ManifestError, match="non-negative"):
        WeightEntry.from_dict({"path": "x.pt", "size": "42", "sha256": "a" * 64})


def test_compat_robots_must_be_list_not_string() -> None:
    """Prevent silent split of a scalar `robots: go2` into ['g','o','2']."""
    with pytest.raises(ManifestError, match="compat.robots"):
        Manifest.from_dict({"name": "app", "version": "0.1", "compat": {"robots": "go2"}})


def test_permissions_gpu_enum_enforced() -> None:
    with pytest.raises(ManifestError, match="gpu"):
        Manifest.from_dict({
            "name": "app", "version": "0.1",
            "permissions": {"gpu": "please"},
        })


def test_wrong_type_in_field_raises_manifest_error_not_attribute_error() -> None:
    with pytest.raises(ManifestError):
        Manifest.from_dict({"name": "app", "version": "0.1", "author": ["not", "a", "map"]})
    with pytest.raises(ManifestError):
        Manifest.from_dict({"name": "app", "version": "0.1", "devices": {"required": "not-a-list"}})


def test_unicode_in_manifest_round_trips() -> None:
    m = Manifest.from_dict({
        "name": "app",
        "version": "0.1",
        "description": "pickΩ objects",
        "license": "π-MIT",
        "author": {"handle": "ångström"},
    })
    round_tripped = Manifest.from_json(m.to_json())
    assert round_tripped.description == "pickΩ objects"
    assert round_tripped.license == "π-MIT"
    assert round_tripped.author.handle == "ångström"


COMMIT = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
URL = f"https://huggingface.co/acme/pick/resolve/{COMMIT}/model.safetensors"


def _with_weights(weights: list[dict], *, schema: str = "monorobot/1.1") -> dict:
    return {"schema": schema, "name": "app", "version": "0.1", "weights": weights}


def _remote(path: str = "weights/model.safetensors", **kw) -> dict:
    entry = {"path": path, "size": 1234, "sha256": "b" * 64, "url": URL}
    entry.update(kw)
    return entry


def test_bundled_only_manifests_serialize_exactly_as_before() -> None:
    m = _sample_manifest()
    text = m.to_json()
    assert m.schema == "monorobot/1.0"
    assert '"url"' not in text
    assert m.to_dict()["weights"] == [{"path": "weights/p.pt", "size": 42, "sha256": "a" * 64}]


def test_referenced_weight_round_trips_under_1_1() -> None:
    m = Manifest.from_dict(_with_weights([_remote(), {"path": "weights/cfg.json", "size": 2, "sha256": "c" * 64}]))
    assert [w.remote for w in m.weights] == [True, False]
    assert [w.path for w in m.remote_weights] == ["weights/model.safetensors"]
    assert [w.path for w in m.bundled_weights] == ["weights/cfg.json"]
    again = Manifest.from_json(m.to_json())
    assert again == m and again.to_dict()["weights"][0]["url"] == URL


def test_url_under_schema_1_0_is_refused() -> None:
    # Otherwise an old client would read it as a bundled file and a new one as referenced.
    with pytest.raises(ManifestError, match="requires manifest schema monorobot/1.1"):
        Manifest.from_dict(_with_weights([_remote()], schema="monorobot/1.0"))


def test_newer_monorobot_format_says_upgrade() -> None:
    with pytest.raises(ManifestError, match="newer monorobot .* upgrade monorobot"):
        Manifest.from_dict(_with_weights([], schema="monorobot/9.0"))


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (_remote(url=URL.replace(COMMIT, "main")), "resolve/<commit>"),
        (_remote(url=URL.replace("https://", "http://")), "must start with https://huggingface.co/"),
        (_remote(url=URL + "?download=true"), "no query"),
        (_remote(url=7), "must be a string"),
        (_remote(path="model.safetensors"), "starting with weights/"),
        (_remote(path="weights/a:b.pt"), "not a valid file or folder name"),
        (_remote(size=60_000_000_000), "at most 50000000000"),
        (_remote(size=True), "non-negative int"),
    ],
)
def test_bad_referenced_entries(entry: dict, message: str) -> None:
    with pytest.raises(ManifestError, match=message.replace("?", r"\?")):
        Manifest.from_dict(_with_weights([entry]))


def test_weight_paths_must_be_unique_as_the_filesystem_sees_them() -> None:
    dup = {"path": "Weights/Model.Safetensors", "size": 1, "sha256": "c" * 64}
    with pytest.raises(ManifestError, match="name the same file"):
        Manifest.from_dict(_with_weights([dup, _remote()]))
    nested = {"path": "weights/model.safetensors/x.pt", "size": 1, "sha256": "c" * 64}
    with pytest.raises(ManifestError, match="would live inside the file"):
        Manifest.from_dict(_with_weights([_remote(), nested]))


def test_remote_entry_count_and_total_are_bounded(monkeypatch) -> None:
    from monorobot.packaging import manifest as manifest_module

    monkeypatch.setattr(manifest_module, "MAX_REMOTE_ENTRIES", 1)
    two = [_remote(), _remote(path="weights/other.safetensors")]
    with pytest.raises(ManifestError, match="at most 1 are allowed"):
        Manifest.from_dict(_with_weights(two))
    monkeypatch.setattr(manifest_module, "MAX_REMOTE_ENTRIES", 256)
    monkeypatch.setattr(manifest_module, "MAX_REMOTE_TOTAL_BYTES", 2000)
    with pytest.raises(ManifestError, match="2000-byte limit"):
        Manifest.from_dict(_with_weights(two))


def test_control_characters_in_a_referenced_weight_path_are_refused() -> None:
    with pytest.raises(ManifestError, match="control characters"):
        Manifest.from_dict(_with_weights([_remote(path="weights/\x1b[2Jx.pt")]))


def test_bundled_only_manifests_keep_their_old_validation() -> None:
    # Without referenced weights, neither the referenced-path rules nor the cross-entry checks apply.
    weights = [{"path": "weights/A.pt", "size": 1, "sha256": "c" * 64},
               {"path": "weights/a.pt", "size": 1, "sha256": "d" * 64},
               {"path": "weights/x\u00ad.pt", "size": 1, "sha256": "e" * 64}]
    assert len(Manifest.from_dict(_with_weights(weights, schema="monorobot/1.0")).weights) == 3


LEADER = {"name": "leader", "type": "hf_so101_leader", "required": True}


def _v12(**fields) -> dict:
    data = {
        "schema": "monorobot/1.2", "name": "teleop", "version": "0.1.0",
        "compat": {"robots": ["hf_so101_follower"]}, "also_uses": [LEADER],
    }
    data.update(fields)
    return data


def test_also_uses_round_trips_under_1_2() -> None:
    m = Manifest.from_dict(_v12())
    assert m.also_uses == [AlsoUses(name="leader", type="hf_so101_leader", required=True)]
    assert m.to_dict()["also_uses"] == [LEADER]
    assert Manifest.from_json(m.to_json()) == m


def test_optional_second_robot_is_kept() -> None:
    m = Manifest.from_dict(_v12(also_uses=[dict(LEADER, required=False)]))
    assert m.also_uses[0].required is False


@pytest.mark.parametrize(
    ("also_uses", "message"),
    [
        ("leader", "expected a list"),
        (["leader"], "expected a mapping"),
        ([{"type": "hf_so101_leader", "required": True}], "missing 'name'"),
        ([{"name": "leader", "required": True}], "missing 'type'"),
        ([{"name": "leader", "type": "hf_so101_leader"}], "missing 'required'"),
        ([dict(LEADER, name="Leader")], "name must match"),
        ([dict(LEADER, name="1st")], "name must match"),
        ([dict(LEADER, name="a" * 33)], "name must match"),
        ([dict(LEADER, name="lead-er")], "name must match"),
        ([dict(LEADER, name=7)], "expected a string"),
        ([dict(LEADER, type="HF_SO101")], "must be a robot type"),
        ([dict(LEADER, type="")], "must be a robot type"),
        ([dict(LEADER, type="a" * 65)], "must be a robot type"),
        ([dict(LEADER, type="hf-so101")], "must be a robot type"),
        ([dict(LEADER, required="yes")], "required must be true or false"),
        ([dict(LEADER, required=1)], "required must be true or false"),
        ([LEADER, dict(LEADER, name="other", type="lynxmotion_al5d")], "At most 1 is allowed"),
        ([dict(LEADER, type="hf_so101_follower")], "main robot's type"),
    ],
)
def test_bad_also_uses_are_refused(also_uses, message: str) -> None:
    with pytest.raises(ManifestError, match=message):
        Manifest.from_dict(_v12(also_uses=also_uses))


def test_repeated_second_robots_are_refused(monkeypatch) -> None:
    from monorobot.packaging import manifest as manifest_module

    monkeypatch.setattr(manifest_module, "MAX_ALSO_USES", 2)
    with pytest.raises(ManifestError, match="names 'leader' twice"):
        Manifest.from_dict(_v12(also_uses=[LEADER, dict(LEADER, type="lynxmotion_al5d")]))
    with pytest.raises(ManifestError, match="lists the robot type 'hf_so101_leader' twice"):
        Manifest.from_dict(_v12(also_uses=[LEADER, dict(LEADER, name="spare")]))
    two = Manifest.from_dict(_v12(also_uses=[LEADER, {"name": "arm", "type": "lynxmotion_al5d", "required": False}]))
    assert [p.name for p in two.also_uses] == ["leader", "arm"]


@pytest.mark.parametrize("schema", ["monorobot/1.0", "monorobot/1.1"])
def test_also_uses_needs_schema_1_2(schema: str) -> None:
    # An older client ignores the key and would run the app without its second robot.
    with pytest.raises(ManifestError, match="requires manifest schema monorobot/1.2"):
        Manifest.from_dict(_v12(schema=schema))
    assert Manifest.from_dict(_v12(schema=schema, also_uses=[])).also_uses == []


def test_schema_1_2_also_reads_referenced_weights() -> None:
    m = Manifest.from_dict(_v12(weights=[_remote()]))
    assert m.schema == "monorobot/1.2"
    assert [w.url for w in m.remote_weights] == [URL]
    assert Manifest.from_json(m.to_json()) == m


@pytest.mark.parametrize(
    "value", ["", "convex-robotics/teleop@0.1.0", "Acme-2/pick_app@1.0.0+dirty", "a/b-c@0rc1"],
)
def test_good_remix_of(value: str) -> None:
    m = Manifest.from_dict({"name": "x", "version": "0.1", "remix_of": value})
    assert m.remix_of == value
    assert ("remix_of" in m.to_dict()) is bool(value)


@pytest.mark.parametrize(
    "value",
    ["teleop@0.1.0", "acme/teleop", "acme/Teleop@0.1", "acme/teleop@", "acme/teleop@.1", "ac me/x@1", "a/b@1 ", 7],
)
def test_bad_remix_of_is_refused(value) -> None:
    with pytest.raises(ManifestError, match="remix_of"):
        Manifest.from_dict({"name": "x", "version": "0.1", "remix_of": value})


def test_whats_new_is_at_most_500_characters() -> None:
    assert Manifest.from_dict({"name": "x", "version": "0.1", "whats_new": "w" * 500}).whats_new == "w" * 500
    with pytest.raises(ManifestError, match="501 characters. At most 500"):
        Manifest.from_dict({"name": "x", "version": "0.1", "whats_new": "w" * 501})
    with pytest.raises(ManifestError, match="whats_new: expected a string"):
        Manifest.from_dict({"name": "x", "version": "0.1", "whats_new": ["a"]})


def test_new_keys_are_written_only_when_set_and_after_the_old_ones() -> None:
    m = Manifest.from_dict(_v12(remix_of="acme/teleop@0.1.0", whats_new="First version."))
    keys = list(m.to_dict())
    assert keys[-4:] == ["created", "also_uses", "remix_of", "whats_new"]
    plain = _sample_manifest().to_dict()
    assert not {"also_uses", "remix_of", "whats_new"} & set(plain)


def test_a_1_0_manifest_round_trips_byte_for_byte() -> None:
    text = _sample_manifest().to_json()
    assert Manifest.from_json(text).to_json() == text
    data = json.loads(text)
    again = Manifest.from_dict({**data, "also_uses": [], "remix_of": "", "whats_new": ""})
    assert again.to_json() == text


def test_unknown_keys_are_ignored() -> None:
    m = Manifest.from_dict({"name": "x", "version": "0.1", "made_with": "a newer monorobot"})
    assert m.to_dict()["name"] == "x" and "made_with" not in m.to_dict()


def test_app_data_is_a_valid_write_permission() -> None:
    m = Manifest.from_dict({"name": "x", "version": "0.1", "permissions": {"filesystem_write": [APP_DATA]}})
    assert m.permissions.filesystem_write == ["app_data"]


# --- inputs: what an app reads from the person while it runs


def test_inputs_are_written_only_when_set_and_after_api_keys() -> None:
    from monorobot.packaging.manifest import ApiKeySlot

    plain = _sample_manifest()
    assert "inputs" not in plain.to_dict()
    with_keys = _sample_manifest()
    with_keys.api_keys = [ApiKeySlot(name="model", providers=["openrouter"], required=True)]
    with_keys.inputs = ["text"]
    data = with_keys.to_dict()
    assert data["inputs"] == ["text"]
    assert list(data)[-2:] == ["api_keys", "inputs"]
    assert Manifest.from_json(with_keys.to_json()).inputs == ["text"]


def test_an_older_manifest_without_inputs_reads_back_byte_for_byte() -> None:
    text = _sample_manifest().to_json()
    manifest = Manifest.from_json(text)
    assert manifest.inputs == []
    assert manifest.to_json() == text


@pytest.mark.parametrize(("value", "read"), [
    (["text"], ["text"]),
    (["text", "speech"], ["text", "speech"]),
    (["voice", "text"], ["text"]),          # an unknown value is dropped
    (["text", "text"], ["text"]),
    ("text", []),                            # a bad shape reads as none
    ({"text": True}, []),
    ([3, None], []),
    (None, []),
])
def test_the_inputs_reader_is_lenient(value: object, read: list[str]) -> None:
    data = _sample_manifest().to_dict()
    data["inputs"] = value
    assert Manifest.from_dict(data).inputs == read


def test_the_apps_list_carries_inputs(tmp_path) -> None:
    from monorobot.serve.apps import _described

    folder = tmp_path / "talker"
    folder.mkdir()
    manifest = _sample_manifest()
    manifest.save(folder / "manifest.json")
    assert _described(folder)[0]["inputs"] == []
    manifest.inputs = ["text"]
    manifest.save(folder / "manifest.json")
    assert _described(folder)[0]["inputs"] == ["text"]
    assert _described(tmp_path / "nothing-here")[0]["inputs"] == []
