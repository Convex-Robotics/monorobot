"""``monorobot.sdk.api_key``: the key a slot got, under serve and from a terminal, and ``monorobot start``'s part."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from monorobot import api_keys, redact
from monorobot.cli.main import _terminal_api_keys
from monorobot.packaging.manifest import ApiKeySlot
from monorobot.sdk import MissingApiKey, api_key, api_key_provider
from monorobot.sdk import api_keys as sdk_keys

pytestmark = pytest.mark.unit

OPENROUTER_KEY = "sk-or-v1-" + "3c4b5a69780f1e2d" * 4       # made up, in OpenRouter's shape
ANTHROPIC_KEY = "sk-ant-api03-" + "Zy9xW8vU7tS6rQ5pO4nM" * 4 + "AA"
TWO_SLOTS = (
    '[tool.monorobot]\nnetwork = true\n'
    'api_keys = [{name = "model", providers = ["anthropic", "openrouter"]}, '
    '{name = "speech", providers = ["openai"], required = false}]\n'
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in (*api_keys.known_env_names(), api_keys.ENV_VAR, "MONOROBOT_SERVE_REPORT"):
        monkeypatch.setenv(name, "")     # so the code's own writes to os.environ are undone after the test
        monkeypatch.delenv(name)
    monkeypatch.setattr(sdk_keys, "_filtered", False)
    monkeypatch.chdir(tmp_path)


def _under_serve(monkeypatch: pytest.MonkeyPatch, slots: dict[str, dict[str, str]]) -> None:
    monkeypatch.setenv("MONOROBOT_SERVE_REPORT", "/tmp/r_0123456789ab.report.json")
    monkeypatch.setenv(api_keys.ENV_VAR, json.dumps(slots))


def test_under_serve_a_slot_reads_its_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    _under_serve(monkeypatch, {"model": {"provider": "openrouter", "env": "OPENROUTER_API_KEY"}})
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)      # not the one the run picked
    assert api_key("model") == OPENROUTER_KEY
    assert api_key_provider("model") == "openrouter"


def test_under_serve_a_missing_slot_says_where_to_add_a_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(TWO_SLOTS)          # serve runs the app in its own folder
    _under_serve(monkeypatch, {})
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER_KEY)    # named by no slot of this run: never read
    with pytest.raises(MissingApiKey) as caught:
        api_key("model")
    assert caught.value.slot == "model"
    assert str(caught.value) == (
        'No API key for "model". Add one in Robot App Store, Settings, API keys, then run again.')
    assert api_key("model", required=False) is None
    assert api_key("openrouter", required=False) is None
    assert api_key_provider("model") is None


def test_under_serve_a_slot_the_app_never_declares_is_its_makers_problem(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(TWO_SLOTS)
    _under_serve(monkeypatch, {"model": {"provider": "anthropic", "env": "ANTHROPIC_API_KEY"}})
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    with pytest.raises(MissingApiKey) as caught:
        api_key("modle")                                         # a maker's typo: no key in Settings can fill it
    assert caught.value.slot == "modle"
    assert str(caught.value) == 'This app asks for a key it doesn\'t declare ("modle"). Tell its maker.'
    assert "Settings" not in str(caught.value)


def test_under_serve_an_installed_manifest_names_the_declared_slots(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(api_keys, "slots_of_folder",
                        lambda _path: [ApiKeySlot(name="model", providers=["openrouter"])])
    _under_serve(monkeypatch, {})
    with pytest.raises(MissingApiKey) as caught:
        api_key("model")
    assert "Settings, API keys" in str(caught.value)
    with pytest.raises(MissingApiKey) as caught:
        api_key("other")
    assert "Tell its maker" in str(caught.value)


def test_under_serve_an_unreadable_slot_list_still_points_to_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(_path: Path) -> list[ApiKeySlot]:
        raise api_keys.ApiKeyError("bad list")

    monkeypatch.setattr(api_keys, "slots_of_folder", broken)
    _under_serve(monkeypatch, {})
    with pytest.raises(MissingApiKey) as caught:
        api_key("model")
    assert "Settings, API keys" in str(caught.value)


def test_an_optional_slot_the_run_left_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    _under_serve(monkeypatch, {"model": {"provider": "anthropic", "env": "ANTHROPIC_API_KEY"}})
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    assert api_key("speech", required=False) is None
    assert api_key("model") == ANTHROPIC_KEY


def test_an_empty_variable_is_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _under_serve(monkeypatch, {"model": {"provider": "openrouter", "env": "OPENROUTER_API_KEY"}})
    monkeypatch.setenv("OPENROUTER_API_KEY", "  ")
    with pytest.raises(MissingApiKey):
        api_key("model")


def test_from_a_terminal_a_slot_named_like_a_provider_reads_its_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER_KEY)
    assert api_key("openrouter") == OPENROUTER_KEY
    assert api_key_provider("openrouter") == "openrouter"
    with pytest.raises(MissingApiKey) as caught:
        api_key("anthropic")
    assert str(caught.value) == 'No API key for "anthropic". Export ANTHROPIC_API_KEY, then run again.'


def test_from_a_terminal_the_message_names_each_providers_variable(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(TWO_SLOTS)
    with pytest.raises(MissingApiKey) as caught:
        api_key("model")
    assert str(caught.value) == (
        'No API key for "model". Export ANTHROPIC_API_KEY or OPENROUTER_API_KEY, then run again.')
    assert api_key("speech", required=False) is None


def test_nothing_set_and_a_slot_nobody_declared() -> None:
    with pytest.raises(MissingApiKey) as caught:
        api_key("Model")
    assert "declares no such slot" in str(caught.value)
    assert api_key_provider("openrouter") is None


def test_an_unreadable_list_gives_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(api_keys.ENV_VAR, "not json")
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER_KEY)
    with pytest.raises(MissingApiKey) as caught:
        api_key("openrouter")
    assert OPENROUTER_KEY not in str(caught.value)


def test_the_key_is_blanked_from_this_process_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    key = "my-own-service-key-" + "Qw7Er" * 4                  # no known shape: only the registration hides it
    _under_serve(monkeypatch, {"weather": {"provider": "openweather", "env": "OPENWEATHER_KEY"}})
    monkeypatch.setenv("OPENWEATHER_KEY", key)
    seen: list[str] = []

    class Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.append(record.getMessage())

    handler = Keep()
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        assert redact.redact(key) == key
        assert api_key("weather") == key
        assert redact.redact(key) == redact.MASK
        assert any(isinstance(f, redact.RedactingFilter) for f in handler.filters)
        logging.getLogger("weather_app").warning("calling with %s", key)
        assert seen == [f"calling with {redact.MASK}"]
        api_key("weather")
        assert sum(isinstance(f, redact.RedactingFilter) for f in handler.filters) == 1
    finally:
        root.removeHandler(handler)


# --- monorobot start from a terminal --------------------------------------------------------------------------------


def test_start_fills_each_slot_from_the_first_variable_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    import os

    (tmp_path / "pyproject.toml").write_text(TWO_SLOTS)
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER_KEY)
    monkeypatch.setenv(api_keys.ENV_VAR, json.dumps({"x": {"provider": "openai", "env": "OPENAI_API_KEY"}}))
    _terminal_api_keys(tmp_path)
    assert json.loads(os.environ[api_keys.ENV_VAR]) == {
        "model": {"provider": "openrouter", "env": "OPENROUTER_API_KEY"}}
    out = capsys.readouterr()
    text = out.out + out.err
    assert "key for model: OPENROUTER_API_KEY" in text
    assert "speech" not in text and OPENROUTER_KEY not in text
    assert redact.redact(OPENROUTER_KEY) == redact.MASK
    assert api_key("model") == OPENROUTER_KEY
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)        # the maker's first choice wins when both are set
    _terminal_api_keys(tmp_path)
    assert json.loads(os.environ[api_keys.ENV_VAR])["model"]["provider"] == "anthropic"


def test_start_warns_about_a_missing_required_key_and_still_starts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    import os

    (tmp_path / "pyproject.toml").write_text(TWO_SLOTS)
    _terminal_api_keys(tmp_path)
    assert os.environ[api_keys.ENV_VAR] == "{}"
    out = capsys.readouterr()
    assert "this app needs a key for model: export ANTHROPIC_API_KEY or OPENROUTER_API_KEY" in out.out + out.err


def test_an_app_that_declares_none_reads_openrouter_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """desk-helper, scout and show-and-tell read OPENROUTER_API_KEY themselves, then their old file."""
    import os

    (tmp_path / "pyproject.toml").write_text('[tool.monorobot]\nnetwork = true\n')
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER_KEY)
    monkeypatch.setenv(api_keys.ENV_VAR, "{}")
    _terminal_api_keys(tmp_path)
    assert api_keys.ENV_VAR not in os.environ
    assert os.environ["OPENROUTER_API_KEY"] == OPENROUTER_KEY
    assert api_key("openrouter") == OPENROUTER_KEY
    assert capsys.readouterr().out == ""


def test_start_with_slots_it_cannot_read_gives_none(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import os

    (tmp_path / "pyproject.toml").write_text('[tool.monorobot]\napi_keys = ["openrouter"]\n')   # no network
    _terminal_api_keys(tmp_path)
    assert os.environ[api_keys.ENV_VAR] == "{}"
    out = capsys.readouterr()
    assert "can't be read" in out.out + out.err


def test_the_release_notes_say_the_maker_order_counts_only_from_a_terminal() -> None:
    # Robot App Store asks which key when several match: the maker's order is a terminal rule only.
    notes = (Path(__file__).resolve().parents[2] / "docs" / "release-notes-0.3.0.md").read_text(encoding="utf-8")
    flat = " ".join(notes.split())
    assert "the first is preferred" not in flat
    assert "uses the first one whose variable is set" in flat
    assert "In Robot App Store the person picks" in flat
