"""The signer-key fallback copy.

GitHub is asked first on every install; the copy of the last good answer stands in only while
GitHub limits or fails the lookup, for at most 24 hours. A check that can't be made then, or that
fails against the copy, is ``rate_limited``, never ``not_trusted``. ``signer_keys_error`` plays a busy GitHub.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from monorobot.paths import cache_root
from monorobot.serve.errors import api_error_for
from monorobot.store import github as github_module
from monorobot.store import signer_keys
from monorobot.store.auth import Credentials, save_credentials
from monorobot.store.errors import (
    GitHubError,
    NetworkError,
    NotFoundError,
    SignerKeysUnavailable,
    StoreError,
    VerifyError,
)
from monorobot.store.github import GitHubClient
from monorobot.store.http import HTTPResult
from monorobot.store.pull import pull
from monorobot.store.session import logout

from .store_api_fake import FakeStore, listing_store  # noqa: F401
from .store_helpers import FakeGitHub, local_server, make_ed25519_key, requires_sshsig  # noqa: F401
from .test_store_push_pull import _listed, _project, _push, _set_version

DAY_MS = 24 * 60 * 60 * 1000


@pytest.fixture
def gh(local_server, listing_store: FakeStore, tmp_path: Path) -> FakeGitHub:  # noqa: F811
    """A public store; wizard publishes, signing with key one."""
    fake = FakeGitHub(local_server, login="wizard")
    fake.store = listing_store  # type: ignore[attr-defined]
    (tmp_path / "keys").mkdir()
    one, one_pub = make_ed25519_key(tmp_path / "keys", "one")
    two, two_pub = make_ed25519_key(tmp_path / "keys", "two")
    fake.keys["wizard"] = [one_pub]
    fake.signing_key = one  # type: ignore[attr-defined]
    fake.key_two = (two, two_pub)  # type: ignore[attr-defined]
    return fake


def _published(gh: FakeGitHub, tmp_path: Path, version: str = "0.1.0", *, key: Path | None = None) -> Path:
    """Push and list ``wizard/demo_app`` at ``version``, signed with ``key`` (key one by default)."""
    project = tmp_path / "src" / "demo_app"
    if not project.exists():
        project = _project(tmp_path, version=version)
    else:
        _set_version(project, version)
    _listed(gh, _push(gh, project, key_path=key or gh.signing_key))  # type: ignore[attr-defined]
    return project


def _install(gh: FakeGitHub, tmp_path: Path, ref: str = "wizard/demo_app", *, apps: str = "apps", **kw):
    """``pull`` into ``<tmp>/<apps>``, with the one cache folder ``<tmp>/cache`` (the copy lives there) and the
    catalog read again each time (a version was just listed)."""
    return pull(ref, gh=gh, apps_root=tmp_path / apps, cache_dir=tmp_path / "cache", refresh=True, **kw)


def _copy(tmp_path: Path, login: str = "wizard") -> Path:
    return tmp_path / "cache" / "signer-keys" / f"{login}.json"


def _age_copy(tmp_path: Path, ms: int) -> None:
    path = _copy(tmp_path)
    data = json.loads(path.read_text())
    data["fetched_at"] -= ms
    path.write_text(json.dumps(data))


def _busy(partial: list[str] | None = None, *, status: int = 403, offline: bool = False) -> SignerKeysUnavailable:
    url = "http://127.0.0.1:9/api/users/wizard/ssh_signing_keys"
    return SignerKeysUnavailable(status, "API rate limit exceeded", url, partial=partial, offline=offline)


def _asks(gh: FakeGitHub) -> int:
    return sum(1 for c in gh.calls if c == "fetch_ssh_keys:wizard")


@requires_sshsig
def test_a_good_fetch_keeps_the_merged_keys_in_a_private_copy(gh: FakeGitHub, tmp_path: Path) -> None:
    _published(gh, tmp_path)
    before = signer_keys.now_ms()
    _install(gh, tmp_path)

    path = _copy(tmp_path)
    data = json.loads(path.read_text())
    assert (data["schema"], data["login"], data["keys"]) == (signer_keys.SCHEMA, "wizard", gh.keys["wizard"])
    assert before <= data["fetched_at"] <= signer_keys.now_ms()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


@requires_sshsig
def test_the_next_install_asks_github_first_and_refreshes_the_copy(gh: FakeGitHub, tmp_path: Path) -> None:
    _published(gh, tmp_path)
    gh.calls.clear()
    _install(gh, tmp_path)
    _age_copy(tmp_path, 60_000)
    first = json.loads(_copy(tmp_path).read_text())["fetched_at"]
    _install(gh, tmp_path, force=True)
    assert _asks(gh) == 2                                     # a fresh copy is no reason not to ask
    assert json.loads(_copy(tmp_path).read_text())["fetched_at"] > first


@requires_sshsig
def test_sign_out_keeps_the_copies(gh: FakeGitHub, tmp_path: Path) -> None:
    """In the engine's own cache folder (the test's sandboxed ``MONOROBOT_HOME``): the keys are public."""
    _published(gh, tmp_path)
    save_credentials(Credentials("gho_" + "S" * 36, "wizard", "token"))
    pull("wizard/demo_app", gh=gh, apps_root=tmp_path / "apps")
    copy = cache_root() / "signer-keys" / "wizard.json"
    assert copy.is_file()
    assert logout(keep_key=True).signed_out is True
    assert copy.is_file()


@requires_sshsig
def test_a_rate_limited_answer_uses_a_recent_copy(gh: FakeGitHub, tmp_path: Path) -> None:
    _published(gh, tmp_path)
    _install(gh, tmp_path)
    _age_copy(tmp_path, 23 * 60 * 60 * 1000)        # 23 hours: still used
    gh.signer_keys_error = _busy()
    gh.calls.clear()
    pulled = _install(gh, tmp_path, apps="again")
    assert pulled.signed is True and pulled.installed_to is not None
    assert _asks(gh) == 1                                     # GitHub was asked first
    assert any("GitHub is busy" in w and "23 hours ago" in w for w in pulled.warnings), pulled.warnings


@requires_sshsig
@pytest.mark.parametrize("status", [403, 429, 502])
def test_with_no_copy_a_busy_github_is_rate_limited_never_not_trusted(
    gh: FakeGitHub, tmp_path: Path, status: int,
) -> None:
    _published(gh, tmp_path)
    gh.signer_keys_error = _busy(status=status)
    with pytest.raises(GitHubError) as caught:
        _install(gh, tmp_path)
    assert not isinstance(caught.value, VerifyError) and caught.value.rate_limited
    error = api_error_for(caught.value).to_dict()["error"]
    assert (error["code"], api_error_for(caught.value).status) == ("rate_limited", 503)
    assert "no copy of them from the last 24 hours" in str(caught.value)
    assert not (tmp_path / "apps" / "demo_app").exists()
    assert not list((tmp_path / "cache" / "mrbot").rglob("*.mrbot"))   # the unchecked download is not kept


@requires_sshsig
def test_a_copy_over_24_hours_old_is_not_used(gh: FakeGitHub, tmp_path: Path) -> None:
    _published(gh, tmp_path)
    _install(gh, tmp_path)
    _age_copy(tmp_path, DAY_MS + 1000)
    gh.signer_keys_error = _busy()
    with pytest.raises(GitHubError) as caught:
        _install(gh, tmp_path, apps="again")
    assert api_error_for(caught.value).code == "rate_limited"


@requires_sshsig
def test_while_github_is_busy_a_package_the_copy_cant_check_is_rate_limited(gh: FakeGitHub, tmp_path: Path) -> None:
    """Newer keys may exist: the maker signed 0.2.0 with a key added after the copy was made."""
    _published(gh, tmp_path)
    _install(gh, tmp_path)                    # the copy holds key one
    two, two_pub = gh.key_two  # type: ignore[attr-defined]
    gh.keys["wizard"] = [gh.keys["wizard"][0], two_pub]
    _published(gh, tmp_path, "0.2.0", key=two)
    gh.signer_keys_error = _busy()
    with pytest.raises(GitHubError) as caught:
        _install(gh, tmp_path, "wizard/demo_app@0.2.0", apps="again")
    assert api_error_for(caught.value).code == "rate_limited"
    assert "doesn't match the keys known here" in str(caught.value)

    gh.signer_keys_error = None                               # GitHub answers: the new key works at once
    assert _install(gh, tmp_path, "wizard/demo_app@0.2.0", apps="again").signed is True


@requires_sshsig
def test_busy_github_still_counts_the_keys_page_it_answered(gh: FakeGitHub, tmp_path: Path) -> None:
    """Only the signing-keys API was limited: the fresh ``.keys`` page alone checks the package, no copy needed."""
    _published(gh, tmp_path)
    gh.signer_keys_error = _busy(partial=list(gh.keys["wizard"]))
    assert _install(gh, tmp_path).signed is True
    assert not _copy(tmp_path).exists()                       # only a good fetch makes a copy

    gh.signer_keys_error = _busy(partial=[gh.key_two[1]])  # type: ignore[attr-defined]
    with pytest.raises(GitHubError) as caught:
        _install(gh, tmp_path, apps="again")
    assert api_error_for(caught.value).code == "rate_limited"


@requires_sshsig
def test_no_answer_at_all_with_no_copy_is_offline(gh: FakeGitHub, tmp_path: Path) -> None:
    _published(gh, tmp_path)
    gh.signer_keys_error = _busy(status=0, offline=True)
    with pytest.raises(NetworkError) as caught:
        _install(gh, tmp_path)
    assert api_error_for(caught.value).code == "offline"

    gh.signer_keys_error = None
    _install(gh, tmp_path, apps="first")
    gh.signer_keys_error = _busy(status=0, offline=True)      # a copy: the install goes ahead offline
    assert _install(gh, tmp_path, apps="again").signed is True


@requires_sshsig
def test_a_release_signed_by_a_key_added_after_the_copy_was_made_installs(gh: FakeGitHub, tmp_path: Path) -> None:
    _published(gh, tmp_path)
    _install(gh, tmp_path)
    assert json.loads(_copy(tmp_path).read_text())["keys"] == gh.keys["wizard"]
    two, two_pub = gh.key_two  # type: ignore[attr-defined]
    gh.keys["wizard"] = [gh.keys["wizard"][0], two_pub]
    _published(gh, tmp_path, "0.2.0", key=two)

    pulled = _install(gh, tmp_path, "wizard/demo_app@0.2.0", replace=True)
    assert pulled.signed is True and pulled.manifest.version == "0.2.0"
    assert json.loads(_copy(tmp_path).read_text())["keys"] == gh.keys["wizard"]


@requires_sshsig
def test_a_removed_key_is_refused_once_github_answers(gh: FakeGitHub, tmp_path: Path) -> None:
    _published(gh, tmp_path)
    _install(gh, tmp_path)                    # the copy holds key one
    gh.keys["wizard"] = [gh.key_two[1]]  # type: ignore[attr-defined]   # the maker removed key one
    with pytest.raises(VerifyError) as caught:
        _install(gh, tmp_path, apps="again")
    assert api_error_for(caught.value).code == "not_trusted"
    assert json.loads(_copy(tmp_path).read_text())["keys"] == gh.keys["wizard"]   # the copy follows GitHub


def test_the_copy_is_named_by_the_login_in_lower_case(tmp_path: Path) -> None:
    path = signer_keys.remember(tmp_path, "Wizard", ["ssh-ed25519 AAAAone"])
    assert path == tmp_path / "signer-keys" / "wizard.json"
    copy = signer_keys.read_copy(tmp_path, "WIZARD")
    assert copy is not None and copy.keys == ["ssh-ed25519 AAAAone"]


@pytest.mark.parametrize("login", ["../evil", "a/b", "", "-dash", "x" * 40, "dot.ted"])
def test_a_name_that_is_not_a_github_login_is_never_cached(tmp_path: Path, login: str) -> None:
    assert signer_keys.cache_path(tmp_path, login) is None
    assert signer_keys.remember(tmp_path, login, ["ssh-ed25519 AAAAone"]) is None
    assert signer_keys.read_copy(tmp_path, login) is None
    assert not (tmp_path / "signer-keys").exists() or not list((tmp_path / "signer-keys").iterdir())


@pytest.mark.parametrize("content", [
    "not json",
    "[]",
    json.dumps({"schema": "other/1", "login": "wizard", "fetched_at": 1, "keys": []}),
    json.dumps({"schema": signer_keys.SCHEMA, "login": "someone", "fetched_at": "NOW", "keys": []}),
    json.dumps({"schema": signer_keys.SCHEMA, "login": "someone", "fetched_at": 0, "keys": ["k"]}),
    json.dumps({"schema": signer_keys.SCHEMA, "login": "wizard", "fetched_at": True, "keys": ["k"]}),
    json.dumps({"schema": signer_keys.SCHEMA, "login": "wizard", "fetched_at": 0, "keys": "k"}),
    json.dumps({"schema": signer_keys.SCHEMA, "login": "wizard", "fetched_at": 0, "keys": [1]}),
])
def test_a_damaged_or_foreign_copy_is_no_copy(tmp_path: Path, content: str) -> None:
    path = tmp_path / "signer-keys" / "wizard.json"
    path.parent.mkdir()
    path.write_text(content.replace('"fetched_at": 0', f'"fetched_at": {signer_keys.now_ms()}'))
    assert signer_keys.read_copy(tmp_path, "wizard") is None


def test_a_copy_dated_in_the_future_or_a_day_old_is_no_copy(tmp_path: Path) -> None:
    now = 10 * DAY_MS
    signer_keys.remember(tmp_path, "wizard", ["k"], clock=lambda: now)
    assert signer_keys.read_copy(tmp_path, "wizard", clock=lambda: now) is not None
    assert signer_keys.read_copy(tmp_path, "wizard", clock=lambda: now + DAY_MS - 1) is not None
    assert signer_keys.read_copy(tmp_path, "wizard", clock=lambda: now + DAY_MS) is None
    assert signer_keys.read_copy(tmp_path, "wizard", clock=lambda: now - 1) is None


def test_a_copy_that_cant_be_written_is_only_logged(tmp_path: Path) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the cache folder should be")
    assert signer_keys.remember(blocked, "wizard", ["k"]) is None


def test_lookup_merges_what_github_answered_with_the_copy(tmp_path: Path, local_server) -> None:  # noqa: F811
    fake = FakeGitHub(local_server)
    fake.keys["wizard"] = ["ssh-ed25519 AAAAone"]
    fresh = signer_keys.lookup(fake, "wizard", cache_dir=tmp_path)
    assert (fresh.keys, fresh.busy, fresh.copy_at) == (["ssh-ed25519 AAAAone"], None, None)

    fake.signer_keys_error = _busy(partial=["ssh-ed25519 AAAAtwo"])
    busy = signer_keys.lookup(fake, "wizard", cache_dir=tmp_path)
    assert busy.keys == ["ssh-ed25519 AAAAtwo", "ssh-ed25519 AAAAone"]
    assert busy.busy is fake.signer_keys_error and isinstance(busy.copy_at, int)

    fake.signer_keys_error = None
    fake.keys.clear()
    with pytest.raises(NotFoundError):                         # no such account, not "busy"
        signer_keys.lookup(fake, "ghost", cache_dir=tmp_path)


AUTH_KEY = "ssh-ed25519 AAAAauth laptop"
SIGNING_KEY = "ssh-ed25519 AAAAsigning"
LIMITED = {"X-RateLimit-Remaining": "0"}


def _client() -> GitHubClient:
    # A closed local port: nothing here may leave the machine, even if a fake below were missed.
    return GitHubClient(None, api_base="http://127.0.0.1:9/api", web_base="http://127.0.0.1:9/web",
                        upload_base="http://127.0.0.1:9/uploads")


def _github(monkeypatch: pytest.MonkeyPatch, keys_page, api) -> None:
    """``keys_page``: ``(status, headers, text)`` or an exception; ``api``: ``(status, headers, body)`` or one."""
    def request(method, url, *, headers=None, data=None, token=None, timeout=30.0, max_bytes=0):
        assert url == "http://127.0.0.1:9/web/acme.keys"
        if isinstance(keys_page, Exception):
            raise keys_page
        status, answer_headers, text = keys_page
        return HTTPResult(status, answer_headers, text.encode())

    def request_json(method, url, *, payload=None, headers=None, token=None, timeout=30.0):
        assert url == "http://127.0.0.1:9/api/users/acme/ssh_signing_keys"
        if isinstance(api, Exception):
            raise api
        status, answer_headers, body = api
        return status, body, answer_headers

    monkeypatch.setattr(github_module, "request", request)
    monkeypatch.setattr(github_module, "request_json", request_json)


def test_both_sources_answering_is_a_good_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    _github(monkeypatch, (200, {}, f"{AUTH_KEY}\n"), (200, {}, [{"id": 1, "key": SIGNING_KEY}]))
    assert _client().fetch_signer_keys("acme") == [AUTH_KEY, SIGNING_KEY]


@pytest.mark.parametrize(("status", "headers", "body"), [
    (403, LIMITED, {"message": "API rate limit exceeded for 127.0.0.1."}),
    (403, {"x-ratelimit-remaining": "0"}, {"message": "Forbidden"}),
    (403, {"Retry-After": "60"}, {"message": "You have exceeded a secondary rate limit."}),
    (403, {}, {"message": "API rate limit exceeded for 127.0.0.1."}),
    (429, {}, None),
    (500, {}, None),
    (502, {}, None),
    (503, {}, None),
])
def test_a_limited_or_failed_api_is_busy_with_the_keys_page(monkeypatch: pytest.MonkeyPatch, status, headers,
                                                            body) -> None:
    _github(monkeypatch, (200, {}, f"{AUTH_KEY}\n"), (status, headers, body))
    with pytest.raises(SignerKeysUnavailable) as caught:
        _client().fetch_signer_keys("acme")
    busy = caught.value
    assert (busy.status, busy.partial, busy.offline, busy.rate_limited) == (status, [AUTH_KEY], False, True)
    assert _client().fetch_ssh_keys("acme") == [AUTH_KEY]     # the best-effort read still answers


def test_no_answer_from_the_api_is_busy_with_the_keys_page(monkeypatch: pytest.MonkeyPatch) -> None:
    _github(monkeypatch, (200, {}, f"{AUTH_KEY}\n"), NetworkError("timed out"))
    with pytest.raises(SignerKeysUnavailable) as caught:
        _client().fetch_signer_keys("acme")
    assert (caught.value.partial, caught.value.offline) == ([AUTH_KEY], False)


@pytest.mark.parametrize(("page", "offline"), [
    ((429, {}, "Too many requests"), False),
    ((403, LIMITED, ""), False),
    ((503, {}, "Unicorn!"), False),
    (NetworkError("connection refused"), True),
])
def test_a_limited_failed_or_silent_keys_page_is_busy_with_nothing(monkeypatch: pytest.MonkeyPatch, page,
                                                                  offline: bool) -> None:
    _github(monkeypatch, page, (200, {}, [{"key": SIGNING_KEY}]))
    with pytest.raises(SignerKeysUnavailable) as caught:
        _client().fetch_signer_keys("acme")
    assert (caught.value.partial, caught.value.offline) == ([], offline)


@pytest.mark.parametrize("status", [401, 404])
def test_any_other_api_answer_leaves_its_keys_out_as_before(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    _github(monkeypatch, (200, {}, f"{AUTH_KEY}\n"), (status, {}, {"message": "Bad credentials"}))
    assert _client().fetch_signer_keys("acme") == [AUTH_KEY]


def test_no_such_account_and_other_keys_page_answers_are_not_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    _github(monkeypatch, (404, {}, "Not Found"), (200, {}, []))
    with pytest.raises(NotFoundError):
        _client().fetch_signer_keys("acme")
    _github(monkeypatch, (403, {}, "Forbidden"), (200, {}, []))
    with pytest.raises(GitHubError) as caught:
        _client().fetch_signer_keys("acme")
    assert not isinstance(caught.value, SignerKeysUnavailable) and not caught.value.rate_limited
    assert isinstance(caught.value, StoreError)


def test_the_best_effort_read_still_raises_when_the_keys_page_gets_no_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    _github(monkeypatch, NetworkError("connection refused"), (200, {}, []))
    with pytest.raises(NetworkError):
        _client().fetch_ssh_keys("acme")
    assert os.environ.get("MONOROBOT_GITHUB_TOKEN") is None   # the sandbox holds no token
