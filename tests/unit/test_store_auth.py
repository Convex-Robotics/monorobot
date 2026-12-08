"""``monorobot.store.auth``: resolving and storing the login."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from monorobot.store import auth
from monorobot.store.auth import (
    Credentials,
    clear_credentials,
    credentials_path,
    require_login,
    resolve_credentials,
    save_credentials,
    saved_credentials,
)
from monorobot.store.errors import AuthError


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MONOROBOT_GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("MONOROBOT_SIGNING_KEY", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    # Never touch a real gh CLI on the developer's machine.
    monkeypatch.setattr(auth, "gh_cli_token", lambda: None)


def test_nothing_configured_means_not_logged_in(tmp_path: Path) -> None:
    assert resolve_credentials(home=tmp_path) is None
    with pytest.raises(AuthError, match="not logged in, run `monorobot login`"):
        require_login(home=tmp_path)


def test_github_token_env_alone_is_not_a_login(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "actions-token")
    assert resolve_credentials(home=tmp_path) is None


def test_gh_cli_alone_is_not_a_login(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(auth, "gh_cli_token", lambda: "gh-token")
    assert resolve_credentials(home=tmp_path) is None


def test_explicit_env_token_wins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    save_credentials(Credentials(token="from-file", login="filer"), home=tmp_path)
    monkeypatch.setenv("MONOROBOT_GITHUB_TOKEN", "from-env")
    monkeypatch.setenv("MONOROBOT_SIGNING_KEY", "~/keys/ci_ed25519")
    creds = resolve_credentials(home=tmp_path)
    assert creds is not None
    assert (creds.token, creds.source) == ("from-env", "env")
    assert creds.signing_key == Path("~/keys/ci_ed25519").expanduser()
    assert creds.signing_key_registered is True


def test_saved_token_round_trip_and_permissions(tmp_path: Path) -> None:
    key = tmp_path / "monorobot_ed25519"
    path = save_credentials(
        Credentials("tok", "wizard", "token", signing_key=key, signing_key_registered=True, signing_key_managed=True),
        home=tmp_path,
    )
    assert path == credentials_path(home=tmp_path)
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(path.parent).st_mode) == 0o700

    creds = require_login(home=tmp_path)
    assert (creds.token, creds.login, creds.source) == ("tok", "wizard", "token")
    assert (creds.signing_key, creds.signing_key_registered, creds.signing_key_managed) == (key, True, True)

    assert clear_credentials(home=tmp_path) is True
    assert clear_credentials(home=tmp_path) is False
    assert resolve_credentials(home=tmp_path) is None


def test_gh_source_never_stores_the_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = save_credentials(Credentials("gh-token", "wizard", "gh"), home=tmp_path)
    assert "github_token" not in json.loads(path.read_text())

    monkeypatch.setattr(auth, "gh_cli_token", lambda: "gh-token-now")
    creds = saved_credentials(home=tmp_path)
    assert creds is not None and (creds.token, creds.source) == ("gh-token-now", "gh")

    monkeypatch.setattr(auth, "gh_cli_token", lambda: None)
    with pytest.raises(AuthError, match="no longer logged in"):
        resolve_credentials(home=tmp_path)


def test_signing_key_env_overrides_saved_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    save_credentials(Credentials("tok", "wizard", "token", signing_key=tmp_path / "saved"), home=tmp_path)
    monkeypatch.setenv("MONOROBOT_SIGNING_KEY", str(tmp_path / "override"))
    creds = resolve_credentials(home=tmp_path)
    assert creds is not None and creds.signing_key == tmp_path / "override"
    assert creds.signing_key_managed is False


def test_loose_permissions_are_tightened_on_read(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("POSIX permissions only")
    path = save_credentials(Credentials("tok", "wizard", "token"), home=tmp_path)
    os.chmod(path, 0o644)
    assert resolve_credentials(home=tmp_path) is not None
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_save_overwrites_previous_login(tmp_path: Path) -> None:
    save_credentials(Credentials("one", "a", "token"), home=tmp_path)
    save_credentials(Credentials("two", "b", "token"), home=tmp_path)
    creds = resolve_credentials(home=tmp_path)
    assert creds is not None and (creds.token, creds.login) == ("two", "b")
    assert not list(tmp_path.glob("*.tmp"))


def test_malformed_credentials_file_is_a_clear_error(tmp_path: Path) -> None:
    credentials_path(home=tmp_path).parent.mkdir(parents=True, exist_ok=True)
    credentials_path(home=tmp_path).write_text("{not json", encoding="utf-8")
    with pytest.raises(AuthError, match="not valid JSON"):
        resolve_credentials(home=tmp_path)
    credentials_path(home=tmp_path).write_text(json.dumps(["list"]), encoding="utf-8")
    with pytest.raises(AuthError, match="unexpected shape"):
        resolve_credentials(home=tmp_path)


def test_file_without_token_falls_through(tmp_path: Path) -> None:
    credentials_path(home=tmp_path).parent.mkdir(parents=True, exist_ok=True)
    credentials_path(home=tmp_path).write_text(json.dumps({"login": "x", "source": "token"}), encoding="utf-8")
    assert resolve_credentials(home=tmp_path) is None


def _github(responses: list[tuple[int, object]], calls: list[tuple[str, dict]]):
    """A fake ``request_json`` that answers device-flow calls in order and records them."""
    queue = list(responses)

    def request_json(method, url, *, payload=None, headers=None, token=None, timeout=None):
        assert token is None, "device flow must not send a token"
        calls.append((url, dict(payload or {})))
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        return status, body, {}

    return request_json


def _code(**kw) -> auth.DeviceCode:
    defaults = dict(device_code="dev", user_code="ABCD-1234", verification_uri="https://github.com/login/device",
                    interval=1, expires_in=60)
    return auth.DeviceCode(**{**defaults, **kw})


def test_the_convex_app_is_the_default_client_id() -> None:
    assert auth.DEFAULT_OAUTH_CLIENT_ID.startswith("Ov23")
    if "MONOROBOT_GITHUB_CLIENT_ID" not in os.environ:
        assert auth.GITHUB_OAUTH_CLIENT_ID == auth.DEFAULT_OAUTH_CLIENT_ID


def test_start_device_flow_asks_for_the_publishing_scopes(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(auth, "request_json", _github([(200, {
        "device_code": "dev", "user_code": "ABCD-1234", "verification_uri": "https://github.com/login/device",
        "interval": 5, "expires_in": 900,
    })], calls))
    code = auth.start_device_flow("client-1")
    assert code.user_code == "ABCD-1234" and code.interval == 5
    assert calls == [("https://github.com/login/device/code",
                      {"client_id": "client-1", "scope": "repo admin:ssh_signing_key"})]


def test_start_device_flow_reports_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "request_json", _github([(200, {"error": "device_flow_disabled"})], []))
    with pytest.raises(AuthError, match="refused to start the browser login: device_flow_disabled"):
        auth.start_device_flow("client-1")
    with pytest.raises(AuthError, match="browser login is turned off"):
        auth.start_device_flow("")


def test_poll_waits_for_approval_and_backs_off_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict]] = []
    slept: list[float] = []
    monkeypatch.setattr(auth, "request_json", _github([
        (200, {"error": "authorization_pending"}),
        (200, {"error": "slow_down"}),
        (200, {"access_token": "gho_token", "token_type": "bearer"}),
    ], calls))
    token = auth.poll_device_flow(_code(), client_id="client-1", sleep=slept.append)
    assert token == "gho_token"
    assert slept == [1, 1, 6]
    assert all(payload["device_code"] == "dev" and payload["client_id"] == "client-1" for _, payload in calls)


@pytest.mark.parametrize(("error", "message"), [
    ("access_denied", "declined in the browser"),
    ("expired_token", "code expired before it was approved"),
    ("incorrect_device_code", "GitHub refused the login"),
])
def test_poll_explains_why_a_login_failed(monkeypatch: pytest.MonkeyPatch, error: str, message: str) -> None:
    monkeypatch.setattr(auth, "request_json", _github([(200, {"error": error})], []))
    with pytest.raises(AuthError, match=message):
        auth.poll_device_flow(_code(), client_id="client-1", sleep=lambda _s: None)


def test_poll_gives_up_when_the_code_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([0.0, 0.0, 30.0, 61.0])
    monkeypatch.setattr(auth.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(auth, "request_json", _github([(200, {"error": "authorization_pending"})] * 2, []))
    with pytest.raises(AuthError, match="code expired"):
        auth.poll_device_flow(_code(), client_id="client-1", sleep=lambda _s: None)


def test_poll_rides_out_network_errors_and_server_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.store.errors import NetworkError

    slept: list[float] = []
    monkeypatch.setattr(auth, "request_json", _github([
        NetworkError("POST https://github.com/login/oauth/access_token: timed out"),
        (502, None),
        (200, {"access_token": "gho_token"}),
    ], []))
    assert auth.poll_device_flow(_code(), client_id="client-1", sleep=slept.append) == "gho_token"
    assert slept == [1, 2, 4]


def test_poll_gives_up_after_repeated_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.store.errors import NetworkError

    # A NetworkError, so serve's login job ends `offline`; the command line says the same words.
    monkeypatch.setattr(auth, "request_json", _github([NetworkError("timed out")] * 5, []))
    with pytest.raises(NetworkError, match="lost contact with GitHub during the browser login"):
        auth.poll_device_flow(_code(expires_in=10_000), client_id="client-1", sleep=lambda _s: None)


def test_an_expired_or_declined_login_has_its_own_class(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "request_json", _github([(200, {"error": "expired_token"})], []))
    with pytest.raises(auth.DeviceFlowExpired):
        auth.poll_device_flow(_code(), client_id="client-1", sleep=lambda _s: None)
    monkeypatch.setattr(auth, "request_json", _github([(200, {"error": "access_denied"})], []))
    with pytest.raises(auth.DeviceFlowDenied):
        auth.poll_device_flow(_code(), client_id="client-1", sleep=lambda _s: None)
    assert issubclass(auth.DeviceFlowExpired, AuthError) and issubclass(auth.DeviceFlowDenied, AuthError)


def test_the_key_fields_round_trip_and_a_gh_login_reads_without_gh(tmp_path: Path) -> None:
    key = tmp_path / "keys" / "monorobot_ed25519"
    save_credentials(
        Credentials("gh-token", "wizard", "gh", signing_key=key, signing_key_registered=False,
                    signing_key_managed=True, signing_key_public="ssh-ed25519 AAAAblob",
                    signing_key_needs_upload=True),
        home=tmp_path,
    )
    saved = json.loads(credentials_path(home=tmp_path).read_text())
    assert saved["signing_key_public"] == "ssh-ed25519 AAAAblob" and saved["signing_key_needs_upload"] is True
    # gh is logged out (the autouse fixture): the key fields still read, with no token.
    creds = saved_credentials(home=tmp_path, resolve_gh=False)
    assert creds is not None and creds.token == "" and creds.source == "gh"
    assert (creds.signing_key, creds.signing_key_managed, creds.signing_key_public) == (
        key, True, "ssh-ed25519 AAAAblob",
    )
    assert creds.signing_key_needs_upload is True and creds.signing_key_registered is False
    with pytest.raises(AuthError, match="no longer logged in"):
        saved_credentials(home=tmp_path)


def test_an_older_credentials_file_reads_with_no_public_half(tmp_path: Path) -> None:
    credentials_path(home=tmp_path).parent.mkdir(parents=True, exist_ok=True)
    credentials_path(home=tmp_path).write_text(json.dumps({
        "login": "wizard", "source": "token", "github_token": "tok", "signing_key": str(tmp_path / "k"),
        "signing_key_registered": True, "signing_key_managed": True,
    }), encoding="utf-8")
    creds = saved_credentials(home=tmp_path)
    assert creds is not None and creds.signing_key_public == "" and creds.signing_key_needs_upload is False


def test_poll_names_an_unexpected_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "request_json", _github([(404, {"message": "Not Found"})], []))
    with pytest.raises(AuthError, match="GitHub refused the login: Not Found"):
        auth.poll_device_flow(_code(), client_id="client-1", sleep=lambda _s: None)


def test_start_device_flow_rejects_odd_replies_and_foreign_links(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "request_json", _github([(200, {"device_code": "d", "interval": "soon"})], []))
    with pytest.raises(AuthError, match="unexpected reply"):
        auth.start_device_flow("client-1")
    monkeypatch.setattr(auth, "request_json", _github([(200, {
        "device_code": "d", "user_code": "ABCD-1234", "verification_uri": "file:///etc/passwd",
    })], []))
    assert auth.start_device_flow("client-1").verification_uri == "https://github.com/login/device"

