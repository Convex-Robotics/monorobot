"""API key slots: ``[tool.monorobot] api_keys`` in both forms, the rules of the provider table, the manifest field."""

from __future__ import annotations

import json
import tarfile
import tomllib
from pathlib import Path

import pytest

from monorobot import api_keys, proc
from monorobot.cli.init import init_project
from monorobot.packaging.build import BuildError, api_keys_of_tool, build_mrbot
from monorobot.packaging.manifest import (
    MANIFEST_FILENAME,
    PEER_NAME_PATTERN,
    ApiKeySlot,
    Manifest,
    ManifestError,
    api_key_slots_from_list,
)
from monorobot.packaging.pyproject_edit import set_tool_value

pytestmark = pytest.mark.unit

LONG_FORM = """
[tool.monorobot]
network = true

[[tool.monorobot.api_keys]]
name = "model"
providers = ["anthropic", "openrouter"]
description = "Plans each move from what you type."

[[tool.monorobot.api_keys]]
name = "speech"
providers = ["openai"]
required = false
description = "Lets you talk to it. Without it, you type."

[[tool.monorobot.api_keys]]
name = "weather"
providers = ["openweather"]
env = "OPENWEATHER_KEY"
"""
LONG_FORM_JSON = [
    {"name": "model", "providers": ["anthropic", "openrouter"], "required": True,
     "description": "Plans each move from what you type."},
    {"name": "speech", "providers": ["openai"], "required": False,
     "description": "Lets you talk to it. Without it, you type."},
    {"name": "weather", "providers": ["openweather"], "required": True, "description": "", "env": "OPENWEATHER_KEY"},
]


def _project(tmp_path: Path, tool: str) -> Path:
    project = init_project("keys_app", parent=tmp_path)
    pyproject = project / "pyproject.toml"
    pyproject.write_text(pyproject.read_text() + tool)
    return project


def _manifest_of(tarball: Path) -> dict:
    with tarfile.open(tarball, "r:gz") as tar:
        stream = tar.extractfile(MANIFEST_FILENAME)
        assert stream is not None
        return json.loads(stream.read())


def _tool(text: str) -> dict:
    return tomllib.loads(text)["tool"]["monorobot"]


# --- the provider table ---------------------------------------------------------------------------------------


def test_the_slug_rule_is_the_peer_name_rule() -> None:
    assert api_keys.SLUG_PATTERN == PEER_NAME_PATTERN


@pytest.mark.parametrize("slug, env", [
    ("anthropic", "ANTHROPIC_API_KEY"), ("openrouter", "OPENROUTER_API_KEY"), ("openai", "OPENAI_API_KEY"),
    ("gemini", "GEMINI_API_KEY"), ("huggingface", "HF_TOKEN"), ("elevenlabs", "ELEVENLABS_API_KEY"),
])
def test_each_provider_has_its_usual_variable(slug: str, env: str) -> None:
    assert api_keys.env_for(slug) == env
    assert api_keys.check_env_name(env, "env") == env
    assert api_keys.env_for(slug, "MY_OWN_KEY") == "MY_OWN_KEY"


@pytest.mark.parametrize("slug, shown", [
    ("anthropic", "Anthropic"), ("openrouter", "OpenRouter"), ("gemini", "Google Gemini"),
    ("huggingface", "Hugging Face"), ("elevenlabs", "Elevenlabs"), ("open_weather", "Open weather"),
])
def test_the_name_shown(slug: str, shown: str) -> None:
    assert api_keys.provider_name(slug) == shown


@pytest.mark.parametrize("name", [
    "PATH", "HOME", "HF_HOME", "MONOROBOT_HOME", "MONOROBOT_API_KEY", "PYTHONPATH_KEY", "LD_PRELOAD_KEY",
    "DYLD_X_KEY", "UV_INDEX_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "RAS_SHELL_KEY", "TAURI_SIGNING_KEY", "SSH_AUTH_KEY",
    "XDG_RUNTIME_KEY", "LC_ALL_KEY", "MONOROBOT_GITHUB_TOKEN", "openai_api_key", "AB", "A" * 70 + "_KEY",
    "OPENAI_SECRET", "1PASSWORD_KEY",
])
def test_a_variable_the_engine_uses_or_a_bad_name_is_refused(name: str) -> None:
    with pytest.raises(api_keys.ApiKeyError):
        api_keys.check_env_name(name, "env")


def test_no_name_the_child_allowlist_passes_or_refuses_is_ever_allowed() -> None:
    for name in (*proc.ALLOWED, *proc.ALLOWED_ON_LINUX, *proc.DISPLAY_AND_BUS, *proc.REFUSED):
        with pytest.raises(api_keys.ApiKeyError):
            api_keys.check_env_name(name, "env")


@pytest.mark.parametrize("value, ok", [
    ("sk-or-v1-" + "0f1e" * 16, True), ("x" * 16, True), ("x" * 512, True), ("!~" * 8, True),
    ("x" * 15, False), ("x" * 513, False), ("has a space in it ok", False), ("tab\there-0123456789", False),
    ("é" * 20, False),
])
def test_the_key_value_rule(value: str, ok: bool) -> None:
    assert bool(api_keys.KEY_VALUE_RE.fullmatch(value)) is ok


# --- [tool.monorobot] api_keys ------------------------------------------------------------------------------------


def test_the_short_form_is_one_required_slot_per_provider() -> None:
    slots = api_keys_of_tool({"network": True, "api_keys": ["openrouter", "anthropic"]})
    assert [s.to_dict() for s in slots] == [
        {"name": "openrouter", "providers": ["openrouter"], "required": True, "description": ""},
        {"name": "anthropic", "providers": ["anthropic"], "required": True, "description": ""},
    ]


def test_the_long_form_and_a_mixed_list() -> None:
    assert [s.to_dict() for s in api_keys_of_tool(_tool(LONG_FORM))] == LONG_FORM_JSON
    mixed = _tool('[tool.monorobot]\nnetwork = true\napi_keys = ["openrouter", {name = "voice", providers = '
                  '["elevenlabs"], required = false}]\n')
    assert [s.to_dict() for s in api_keys_of_tool(mixed)] == [
        {"name": "openrouter", "providers": ["openrouter"], "required": True, "description": ""},
        {"name": "voice", "providers": ["elevenlabs"], "required": False, "description": ""},
    ]


def test_a_table_without_providers_is_named_like_its_provider() -> None:
    slot = ApiKeySlot.from_dict({"name": "gemini"})
    assert (slot.providers, slot.variables) == (["gemini"], ["GEMINI_API_KEY"])


def test_unknown_keys_in_a_slot_are_ignored() -> None:
    slot = ApiKeySlot.from_dict({"name": "model", "providers": ["anthropic"], "budget": "10 USD"})
    assert slot.to_dict() == {"name": "model", "providers": ["anthropic"], "required": True, "description": ""}


@pytest.mark.parametrize("value, words", [
    ("openrouter", "must be a list"),
    (["Open Router"], "must match"),
    ([{"name": "model", "providers": []}], "1 to 8 services"),
    ([{"name": "model", "providers": [f"p{i}" for i in range(9)]}], "1 to 8 services"),
    ([{"name": "model", "providers": ["openai", "openai"]}], "twice"),
    ([{"name": "model", "providers": ["openai"], "required": "yes"}], "true or false"),
    ([{"name": "model", "providers": ["openai"], "description": "x" * 121}], "At most 120"),
    ([{"name": "model", "providers": ["openai"], "description": "two\nlines"}], "one line"),
    ([{"name": "model", "providers": ["anthropic", "openrouter"], "env": "MODEL_API_KEY"}], "exactly one provider"),
    ([{"name": "model", "providers": ["openai"], "env": "PATH"}], "must end in _API_KEY, _TOKEN or _KEY (got 'PATH')"),
    ([{"name": "model", "providers": ["openai"], "env": "GITHUB_TOKEN"}], "uses that variable"),
    (["python"], "keeps for itself"),
    (["gh"], "keeps for itself"),
    ([{"name": "model", "providers": ["openai"]}, {"name": "model", "providers": ["anthropic"]}], "twice"),
    (["openai", {"name": "speech", "providers": ["openai"]}], "same variable"),
    ([{"name": "a", "providers": ["openai", "anthropic"]}, {"name": "b", "providers": ["anthropic", "openai"]}],
     "same variable"),
    ([{"name": "a", "providers": ["weather"], "env": "WEATHER_API_KEY"}, "weather"], "same variable"),
    ([f"p{i}" for i in range(9)], "At most 8"),
])
def test_build_refuses_a_slot_that_breaks_a_rule(value: object, words: str) -> None:
    with pytest.raises(BuildError) as caught:
        api_keys_of_tool({"network": True, "api_keys": value})
    assert words in str(caught.value)
    assert str(caught.value).startswith("`[tool.monorobot] api_keys`")


def test_a_slug_the_rule_refuses_is_fine_with_its_own_env() -> None:
    slot = api_keys_of_tool({"network": True, "api_keys": [{"name": "model", "providers": ["python"],
                                                            "env": "SNAKE_API_KEY"}]})[0]
    assert slot.variables == ["SNAKE_API_KEY"]


def test_slots_that_may_share_a_variable_are_allowed() -> None:
    slots = api_keys_of_tool({"network": True, "api_keys": [
        {"name": "planner", "providers": ["anthropic", "openrouter"]}, {"name": "vision", "providers": ["openrouter"]},
    ]})
    assert [s.name for s in slots] == ["planner", "vision"]


def test_build_refuses_api_keys_without_network() -> None:
    with pytest.raises(BuildError) as caught:
        api_keys_of_tool({"api_keys": ["openrouter"]})
    assert str(caught.value) == (
        "`[tool.monorobot] api_keys` needs network = true: an app that uses a key calls a service online")
    assert api_keys_of_tool({"api_keys": []}) == []


def test_a_build_writes_the_long_form_after_cameras(tmp_path: Path) -> None:
    project = _project(tmp_path, LONG_FORM)
    manifest = _manifest_of(build_mrbot(project))
    assert manifest["api_keys"] == LONG_FORM_JSON
    assert list(manifest)[-1] == "api_keys"
    assert manifest["permissions"]["network"] is True
    assert [s.to_dict() for s in Manifest.from_dict(manifest).api_keys] == LONG_FORM_JSON


def test_a_build_refuses_a_bad_env_and_says_what_to_write(tmp_path: Path) -> None:
    project = _project(tmp_path, '[tool.monorobot]\nnetwork = true\n[[tool.monorobot.api_keys]]\nname = "model"\n'
                                 'providers = ["openai"]\nenv = "PATH"\n')
    with pytest.raises(BuildError) as caught:
        build_mrbot(project)
    assert "`[tool.monorobot] api_keys` in pyproject.toml" in str(caught.value)
    assert "must end in _API_KEY, _TOKEN or _KEY (got 'PATH')" in str(caught.value)
    assert not (project / "dist").exists() or not list((project / "dist").glob("*.mrbot"))


def test_a_build_without_api_keys_writes_no_field(tmp_path: Path) -> None:
    project = _project(tmp_path, "")
    manifest = _manifest_of(build_mrbot(project))
    assert "api_keys" not in manifest


def test_pyproject_edit_keeps_a_long_form(tmp_path: Path) -> None:
    project = _project(tmp_path, LONG_FORM)
    pyproject = project / "pyproject.toml"
    set_tool_value(pyproject, "whats_new", "Talks now.")
    data = tomllib.loads(pyproject.read_text())["tool"]["monorobot"]
    assert data["whats_new"] == "Talks now."
    assert [s.to_dict() for s in api_keys_of_tool(data)] == LONG_FORM_JSON
    assert pyproject.read_text().count("[[tool.monorobot.api_keys]]") == 3


# --- the manifest reader --------------------------------------------------------------------------------------------


OLD_MANIFEST = {
    "schema": "monorobot/1.0", "name": "wave", "version": "0.1.0", "author": {"handle": "acme"},
    "compat": {"robots": ["sim_so101_follower"], "python": ">=3.12", "monorobot": ">=0.2.0"},
    "devices": {"required": [], "optional": []},
    "permissions": {"network": False, "filesystem_write": [], "gpu": "no"},
    "weights": [], "description": "", "license": "MIT", "created": "2026-10-01T00:00:00+00:00",
}


def test_an_older_manifest_reads_back_byte_for_byte() -> None:
    text = json.dumps(OLD_MANIFEST, indent=2, ensure_ascii=False)
    manifest = Manifest.from_json(text)
    assert manifest.api_keys == []
    assert manifest.to_json() == text


def test_the_reader_is_strict() -> None:
    for bad in (
        [{"name": "model", "providers": ["openai"], "env": "PATH"}],
        [{"name": "model", "providers": ["openai"], "env": "LD_PRELOAD_API_KEY"}],
        "openrouter",
        [{"name": "Model"}],
    ):
        with pytest.raises(ManifestError):
            Manifest.from_dict({**OLD_MANIFEST, "api_keys": bad})


def test_the_reader_keeps_the_slots_and_writes_them_back() -> None:
    data = {**OLD_MANIFEST, "api_keys": LONG_FORM_JSON}
    manifest = Manifest.from_dict(data)
    assert [s.name for s in manifest.api_keys] == ["model", "speech", "weather"]
    assert manifest.to_dict() == data


def test_slots_from_a_list_name_where_they_broke() -> None:
    with pytest.raises(ManifestError) as caught:
        api_key_slots_from_list([{"name": "x", "providers": ["openai"], "env": "PATH"}], "manifest.api_keys")
    assert "manifest.api_keys[0].env" in str(caught.value)


# --- slots_of_folder ------------------------------------------------------------------------------------------------


def test_slots_of_a_folder_read_its_manifest_first(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[tool.monorobot]\nnetwork = true\napi_keys = ["openai"]\n')
    assert [s.name for s in api_keys.slots_of_folder(tmp_path)] == ["openai"]
    (tmp_path / MANIFEST_FILENAME).write_text(json.dumps({**OLD_MANIFEST, "api_keys": LONG_FORM_JSON}))
    assert [s.name for s in api_keys.slots_of_folder(tmp_path)] == ["model", "speech", "weather"]


def test_slots_of_a_folder_with_nothing_or_something_bad(tmp_path: Path) -> None:
    assert api_keys.slots_of_folder(tmp_path) == []
    (tmp_path / "pyproject.toml").write_text('[tool.monorobot]\napi_keys = ["openai"]\n')
    with pytest.raises(api_keys.ApiKeyError):
        api_keys.slots_of_folder(tmp_path)


# --- strip_keys -------------------------------------------------------------------------------------------------


def test_strip_keys_takes_out_what_the_run_names() -> None:
    env = {"PATH": "/bin", "OPENROUTER_API_KEY": "sk-or-v1-" + "0f1e" * 16, "OPENAI_API_KEY": "kept-because-unnamed",
           api_keys.ENV_VAR: json.dumps({"model": {"provider": "openrouter", "env": "OPENROUTER_API_KEY"}})}
    api_keys.strip_keys(env)
    assert env == {"PATH": "/bin", "OPENAI_API_KEY": "kept-because-unnamed", api_keys.ENV_VAR: "{}"}


@pytest.mark.parametrize("unreadable", ["not json", "[]", '{"model": "x"}', '{"model": {"provider": "openai", '
                                        '"env": "PATH"}}'])
def test_strip_keys_fails_closed(unreadable: str) -> None:
    env = {name: "a-key-value-0123456789" for name in api_keys.known_env_names()}
    env.update({"PATH": "/bin", "WEATHER_API_KEY": "w" * 20, api_keys.ENV_VAR: unreadable})
    api_keys.strip_keys(env)
    assert env == {"PATH": "/bin", "WEATHER_API_KEY": "w" * 20, api_keys.ENV_VAR: "{}"}


def test_strip_keys_without_the_variable_sets_it_empty() -> None:
    env = {"PATH": "/bin"}
    assert api_keys.strip_keys(env) == {"PATH": "/bin", api_keys.ENV_VAR: "{}"}


def test_the_supervisors_strip_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.hal.device_supervisor import DeviceSupervisor
    from monorobot.hal.supervisor import AdapterSupervisor

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-" + "StandIn0" * 12)
    monkeypatch.setenv(api_keys.ENV_VAR, json.dumps({"model": {"provider": "anthropic", "env": "ANTHROPIC_API_KEY"}}))
    for cls in (AdapterSupervisor, DeviceSupervisor):
        supervisor = cls.__new__(cls)
        supervisor.device_kwargs = {}
        env = cls._build_env(supervisor)
        assert "ANTHROPIC_API_KEY" not in env and env[api_keys.ENV_VAR] == "{}", cls


# --- the listing, the sheet and its digest --------------------------------------------------------------------------


def _keys_manifest(slots: list[ApiKeySlot]) -> Manifest:
    from monorobot.packaging.manifest import Compat, Permissions

    return Manifest(name="tell-it", version="0.1.0", compat=Compat(robots=["hf_so101_follower"]),
                    permissions=Permissions(network=True), api_keys=slots)


MODEL = ApiKeySlot("model", ["openrouter", "anthropic"], True, "Plans each move.")


def test_a_publish_copies_the_slots_and_serve_reads_them_back() -> None:
    from monorobot.serve.api import version_dict
    from monorobot.serve.install import declared_from_listing
    from monorobot.store.catalog import AppEntry, VersionEntry, declared_fields

    fields = declared_fields(_keys_manifest([MODEL]))
    assert fields["api_keys"] == [MODEL.to_dict()]
    assert declared_fields(_keys_manifest([]))["api_keys"] == []
    version = VersionEntry(version="0.1.0", mrbot_url="https://x/t.mrbot", sha256="0" * 64, size=1, extra=fields)
    assert version_dict(version)["api_keys"] == [MODEL.to_dict()]
    entry = AppEntry.from_dict("acme/tell-it", {"robots": ["hf_so101_follower"], "latest": "0.1.0",
                                                "versions": {"0.1.0": version.to_dict()}})
    declared = declared_from_listing(entry, entry.versions["0.1.0"])
    assert declared is not None and declared.api_keys == [MODEL.to_dict()]
    # A listing from before the field, or one this engine can't read: null ("does not say"), never an error.
    old = {key: value for key, value in fields.items() if key != "api_keys"}
    for extra in (old, {**old, "api_keys": [{"name": "x", "providers": ["openai"], "env": "PATH"}]}):
        listed = VersionEntry(version="0.1.0", mrbot_url="https://x/t.mrbot", sha256="0" * 64, size=1, extra=extra)
        assert version_dict(listed)["api_keys"] is None
        entry = AppEntry.from_dict("acme/tell-it", {"robots": ["hf_so101_follower"], "latest": "0.1.0",
                                                    "versions": {"0.1.0": listed.to_dict()}})
        found = declared_from_listing(entry, entry.versions["0.1.0"])
        assert found is not None and found.api_keys is None


def test_the_digest_covers_names_providers_and_required_only_when_there_are_slots() -> None:
    from monorobot.serve.install import declared_from_manifest, digest_of

    plain = declared_from_manifest(_keys_manifest([]))
    assert "api_keys" not in plain.fields()
    assert plain.digest == digest_of({key: value for key, value in plain.fields().items()})
    speech = ApiKeySlot("speech", ["openai"], False, "Talks.", None)
    with_keys = declared_from_manifest(_keys_manifest([speech, MODEL]))
    assert with_keys.fields()["api_keys"] == [
        {"name": "model", "providers": ["anthropic", "openrouter"], "required": True},
        {"name": "speech", "providers": ["openai"], "required": False},
    ]
    assert with_keys.digest != plain.digest
    # Words and the variable don't change it; a new provider, a new slot or a required one does.
    reworded = ApiKeySlot("model", ["anthropic", "openrouter"], True, "Other words.")
    assert declared_from_manifest(_keys_manifest([speech, reworded])).digest == with_keys.digest
    for changed in (
        [speech, ApiKeySlot("model", ["openrouter", "anthropic", "gemini"])],
        [ApiKeySlot("speech", ["openai"], True), MODEL],
        [speech, MODEL, ApiKeySlot("weather", ["openweather"])],
    ):
        assert declared_from_manifest(_keys_manifest(changed)).digest != with_keys.digest
