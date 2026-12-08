from __future__ import annotations

import json
import logging
import secrets
import threading

import pytest

from monorobot import redact as redact_mod
from monorobot.redact import MASK, RedactingFilter, redact, register
from monorobot.serve import errors as serve_errors

HF_TOKEN = "hf_" + "aB3dE6gH9jK2mN5pQ8sT1vW4yZ7cF0iLuR"   # 37 characters, as Hugging Face makes them
# OpenRouter's documented shape: sk-or-v1- and 64 lower-case hexadecimal characters. Not a real key.
OPENROUTER_KEY = "sk-or-v1-" + "0f1e2d3c4b5a6978" * 4


@pytest.mark.parametrize("secret", [
    "ghp_" + "a1B2" * 9,
    "gho_" + "Z9y8" * 9,
    "ghu_" + "x" * 36,
    "ghs_" + "Q" * 36,
    "ghr_" + "7" * 36,
    "github_pat_11ABCDEFG0_" + "h" * 59,
    "rass_" + "Kq-9_xYz" * 5,
    HF_TOKEN,
    OPENROUTER_KEY,
    "sk-or-v1-" + "A7b9C2d4E6f8" * 2,
    "sk-or-v2-" + "0f1e2d3c4b5a6978" * 4,
    "sk-or-key-0f1e2d3c4b5a69780f1e2d3c4b5a6978",
    "sk-or-" + "Ab3_dE6-" * 4,
    # Made-up keys in the shapes of monorobot/api_keys.py's providers, never real ones.
    "sk-ant-api03-" + "aB3_dE6-gH9jK2mN5pQ8" * 4 + "AA",
    "sk-ant-admin01-" + "Zy9xW8vU7tS6rQ5pO4nM" * 4 + "AA",
    "sk-proj-" + "aB3dE6gH9jK2mN5pQ8sT1vW4yZ7c-_" * 3,
    "sk-svcacct-" + "aB3dE6gH9jK2mN5pQ8sT1vW4" * 2,
    "sk-admin-" + "aB3dE6gH9jK2mN5pQ8sT1vW4" * 2,
    "sk-" + "aB3dE6gH9jK2mN5pQ8sT1vW4yZ7cF0iLuR2xY5bN8m",
    "AIza" + "Sy" + "aB3dE6gH9jK2mN5pQ8sT1vW4yZ7c-_0iL",   # 35 after AIza
])
def test_every_secret_shape_is_blanked(secret: str) -> None:
    assert len(HF_TOKEN) == 37
    assert len(OPENROUTER_KEY) == 9 + 64
    text = f"sent {secret} to https://example.test/x?t={secret}, then {secret}."
    assert redact(text) == f"sent {MASK} to https://example.test/x?t={MASK}, then {MASK}."


def test_an_openrouter_key_inside_a_longer_line_is_blanked_and_the_rest_kept() -> None:
    line = (f'2026-10-31 07:00:01,234 INFO app: POST https://openrouter.ai/api/v1/chat/completions '
            f'headers={{"X-Api-Key": "{OPENROUTER_KEY}"}} env OPENROUTER_API_KEY={OPENROUTER_KEY};model=x')
    assert redact(line) == (f'2026-10-31 07:00:01,234 INFO app: POST https://openrouter.ai/api/v1/chat/completions '
                            f'headers={{"X-Api-Key": "{MASK}"}} env OPENROUTER_API_KEY={MASK};model=x')
    assert redact(repr(f"key:\n{OPENROUTER_KEY}")) == repr(f"key:\n{MASK}")
    assert redact(json.dumps({"err": f"bad\t{OPENROUTER_KEY}"})) == json.dumps({"err": f"bad\t{MASK}"})


# Google's shapes: one sample and one near miss each.
GOOGLE = [
    pytest.param("GOCSPX-" + "aB3_dE6-gH9jK2mN5pQ8sT1vW4y", "GOCSPX_aB3dE6gH9jK2mN5pQ8sT1vW4y", id="client-secret"),
    pytest.param("4/0AVG7fiQ" + "xY9_-" * 8, "4/0AVG7fiQxY9_-xY9_", id="auth-code"),        # 17 after 4/: a near miss
    # The code as Google's redirect carries it, percent-encoded; 17 after 4%2F is a near miss.
    pytest.param("4%2F0AVG7fiQ" + "xY9_-" * 8, "4%2F0AVG7fiQxY9_-xY9_", id="auth-code-encoded"),
    pytest.param("4%2f0AVG7fiQ" + "xY9_-" * 8, "v4%2f0AVG7fiQ" + "xY9_-" * 8, id="auth-code-encoded-lower"),
    # Google's copy-paste (OOB) codes are 4/1A..., and its version digit may change (4/0B...).
    pytest.param("4/1AX4XfWh" + "gK7_-" * 8, "4/1AX4XfWhgK7_-gK7_", id="auth-code-1A"),
    pytest.param("4/0BcD3fGh" + "jK2_-" * 8, "4/0BcD3fGhjK2_-jK2_", id="auth-code-next-version"),
    pytest.param("4%2F1AX4XfWh" + "gK7_-" * 8, "4%2F1AX4XfWhgK7_-gK7_", id="auth-code-1A-encoded"),
    pytest.param("ya29.a0AfB_byC" + "q1W.e-" * 8, "ya29a0AfB_byCq1We", id="access-token"),
    pytest.param("1//0gLmNoP" + "Qr_-" * 10, "1/0gLmNoPQr_-Qr_-", id="refresh-token"),
    pytest.param("eyJhbGciOiJSUzI1NiIsImtpZCI6IjEifQ.eyJzdWIiOiIxMDk4NzY1NDMyMSJ9.c2lnbmF0dXJlX2J5dGVz",
                 "eyJhbGciOi.eyJzdWIiOiIx", id="jwt"),                                            # two segments only
]


@pytest.mark.parametrize(("secret", "near_miss"), GOOGLE)
def test_every_google_shape_is_blanked_and_its_near_miss_left_alone(secret: str, near_miss: str) -> None:
    text = f"code={secret}&state=x and ({secret}) end"
    assert redact(text) == f"code={MASK}&state=x and ({MASK}) end"
    assert redact(f"see {near_miss} here") == f"see {near_miss} here"


def test_the_google_shapes_are_the_contracts() -> None:
    assert redact_mod.GOOGLE_PATTERNS == (
        r"GOCSPX-[A-Za-z0-9_-]+",
        r"4/[0-9][A-Za-z][0-9A-Za-z_-]{18,}",
        r"4%2[Ff][0-9][A-Za-z][0-9A-Za-z_-]{18,}",
        r"ya29\.[A-Za-z0-9_.-]+",
        r"1//[A-Za-z0-9_-]+",
        r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+",
    )
    assert set(redact_mod.GOOGLE_PATTERNS) <= set(redact_mod.PATTERNS)


@pytest.mark.parametrize("text", [
    "https://github.com/acme/wave/releases/download/v0.4/wave-hello-0.4.mrbot",
    "http://127.0.0.1:8790//v0/health",
    "the follower is at 4/5 of its range",
    "ratio 11//2",
    "/var/tmp/pytest-of-me/pytest-4/test_add_by_usb_refusals0/nothing",
    "port_gone: /tmp/pytest-4/test_a_long_enough_folder_name0 went away",
    "file%3A%2F%2F%2Ftmp%2Fpytest-4%2Ftest_add_by_usb_refusals0",
    "runs/2026-4/abcdefghijklmnopqrstuvwxyz.log",
    "4/0A",
    "runs/2026-4/a1b2c3d4e5f6g7h8i9j0k1l2.log",        # a letter, not a digit, right after "4/"
    "builds/4/12345678901234567890123",                # a digit and no letter after it: a number, not a code
])
def test_engine_text_near_the_google_shapes_is_left_alone(text: str) -> None:
    assert redact(text) == text


def test_a_bearer_credential_is_blanked_whatever_its_shape() -> None:
    assert redact("Authorization: Bearer x.y") == f"Authorization: Bearer {MASK}"
    assert redact("authorization: bearer abc.def-123/+=") == f"authorization: bearer {MASK}"
    assert redact('{"Authorization": "Bearer x.y"}') == '{"Authorization": "Bearer ' + MASK + '"}'


GITHUB_TOKEN = "ghp_" + "A1b2C3d4" * 4 + "e5F6"


GOOGLE_CODE = "4/0AVG7fiQ" + "xY9_-" * 8
GOOGLE_CODE_ENCODED = "4%2F0AVG7fiQ" + "xY9_-" * 8


@pytest.mark.parametrize(
    "secret",
    [GITHUB_TOKEN, "rass_" + "Kq-9_xYz" * 5, HF_TOKEN, GOOGLE_CODE, GOOGLE_CODE_ENCODED],
    ids=["github", "session", "hugging-face", "google-code", "google-code-encoded"],
)
@pytest.mark.parametrize("encode", [
    pytest.param(lambda s: repr("stderr:\n" + s), id="repr-newline"),
    pytest.param(lambda s: repr("cols\t" + s), id="repr-tab"),
    pytest.param(lambda s: repr("bell\x07" + s), id="repr-hex"),
    pytest.param(lambda s: json.dumps({"out": "x\n" + s}), id="json-newline"),
    pytest.param(lambda s: json.dumps("caf\u00e9" + s), id="json-unicode"),
    pytest.param(lambda s: repr("\U0001f600" + s).encode("unicode_escape").decode(), id="escaped-astral"),
    pytest.param(lambda s: "https://x-access-token%3A" + s + "@example.test", id="percent"),
    pytest.param(lambda s: "q=a%20" + s, id="percent-space"),
    pytest.param(lambda s: "code=%3D" + s, id="percent-equals"),
])
def test_a_secret_in_escaped_or_percent_encoded_text_is_blanked(secret: str, encode) -> None:
    text = encode(secret)
    assert secret in text
    assert secret not in redact(text) and MASK in redact(text)


def test_a_bearer_credential_after_an_escape_is_blanked() -> None:
    assert redact(repr("a\tBearer zz.yy")) == f"'a\\tBearer {MASK}'"
    assert redact(json.dumps({"h": "x\nBearer zz.yy"})) == '{"h": "x\\nBearer ' + MASK + '"}'


@pytest.mark.parametrize("text", [
    "hf_so101_follower",
    "the hf_so101_leader arm and hf_hub_download",
    "line one\\nhf_so101_follower",
    "%3Aghost and \\tghost_town",
    "C:\\\\new\\\\laughs_out_loud",
    "%2Fbrass_fitting",
    "commit 3f2a9c1b7e44d0a1b2c3d4e5f60718293a4b5c6d",
    "gh",
    "ghost",
    "the ghost_town app",
    "laughs_out_loud",
    "github_patch_notes",
    "brass_fitting",
    "acme/pick@0.1.0 needs gh_cli",
    "a high_score of 9",
    "sk-or-v1-0f1e2d3c",
    "the risk-or-v1-0f1e2d3c4b5a69780f1e2d3c4b5a6978 plan",
    "OpenRouter keys start with sk-or-v1- and go in OPENROUTER_API_KEY",
    "Anthropic keys start with sk-ant- and go in ANTHROPIC_API_KEY",
    "sk-ant-api03-short",
    "the task-proj-planner_and_builder_v2 module",
    "sk-" + "a" * 39,
    "AIza" + "x" * 34,
    "an OpenAI key starts with sk-proj- and a Gemini key with AIza",
    "",
])
def test_other_text_is_left_alone(text: str) -> None:
    assert redact(text) == text


def test_a_registered_value_is_blanked_wherever_it_appears() -> None:
    value = secrets.token_urlsafe(32)
    assert redact(f"key={value}") == f"key={value}"
    register(value)
    assert redact(f"key={value};again{value}") == f"key={MASK};again{MASK}"
    register(value)
    assert redact(value) == MASK


def test_short_values_are_never_registered() -> None:
    register("abc")
    register("x" * (redact_mod.MIN_EXACT_LENGTH - 1))
    register("")
    register(None)
    assert redact("abc and " + "x" * 15) == "abc and " + "x" * 15


def test_a_registered_value_that_contains_another_is_blanked_whole() -> None:
    short = "S" + secrets.token_hex(10)
    long = short + secrets.token_hex(10)
    register(short)
    register(long)
    assert redact(f"[{long}] [{short}]") == f"[{MASK}] [{MASK}]"


def test_register_and_redact_from_many_threads() -> None:
    values = [f"v{i:02d}" + secrets.token_hex(12) for i in range(40)]
    errors: list[BaseException] = []

    def worker(chunk: list[str]) -> None:
        try:
            for value in chunk:
                register(value)
                assert value not in redact(f"<{value}>")
        except BaseException as exc:  # noqa: BLE001 — reported by the main thread
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(values[i::4],)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert not errors
    assert redact(" ".join(values)) == " ".join([MASK] * len(values))


def test_the_filter_blanks_messages_and_tracebacks(caplog: pytest.LogCaptureFixture) -> None:
    value = secrets.token_urlsafe(32)
    register(value)
    logger = logging.getLogger("tests.redact")
    logger.addFilter(RedactingFilter())
    caplog.set_level(logging.DEBUG, logger="tests.redact")
    logger.warning("token %s and %s", value, HF_TOKEN)
    try:
        raise RuntimeError(f"failed with {value}")
    except RuntimeError:
        logger.exception("boom")
    assert value not in caplog.text and HF_TOKEN not in caplog.text
    assert caplog.records[0].getMessage() == f"token {MASK} and {MASK}"
    assert f"failed with {MASK}" in caplog.text


def test_serve_errors_uses_the_same_functions() -> None:
    assert serve_errors.redact is redact
    assert serve_errors.RedactingFilter is RedactingFilter


def test_a_new_engine_registers_its_token() -> None:
    from monorobot.serve.server import EngineServer

    server = EngineServer()
    try:
        assert redact(f"token={server.token}") == f"token={MASK}"
    finally:
        server.server_close()
