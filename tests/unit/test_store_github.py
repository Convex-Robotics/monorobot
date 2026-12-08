"""Unit tests for the real ``GitHubClient`` HTTP translation layer (responses faked at the HTTP level)."""

from __future__ import annotations

import pytest

from monorobot.store import github as github_module
from monorobot.store.errors import AuthError, GitHubError, NotFoundError
from monorobot.store.github import GitHubClient
from monorobot.store.http import HTTPResult


def _fake_json(responses):
    """responses: list of (status, body) consumed in order; records requests."""
    calls = []

    def request_json(method, url, *, payload=None, headers=None, token=None, timeout=30.0):
        calls.append((method, url, payload, dict(headers or {})))
        status, body = responses.pop(0)
        return status, body, {}

    return request_json, calls


def test_get_branch_sha_treats_409_empty_repo_as_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    request_json, _calls = _fake_json([(409, {"message": "Git Repository is empty."})])
    monkeypatch.setattr(github_module, "request_json", request_json)
    assert GitHubClient("t").get_branch_sha("o", "r", "main") is None


def test_get_branch_sha_404_and_200(monkeypatch: pytest.MonkeyPatch) -> None:
    request_json, _calls = _fake_json([(404, {"message": "Not Found"}), (200, {"object": {"sha": "abc"}})])
    monkeypatch.setattr(github_module, "request_json", request_json)
    client = GitHubClient("t")
    assert client.get_branch_sha("o", "r", "main") is None
    assert client.get_branch_sha("o", "r", "main") == "abc"


def test_other_statuses_still_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    request_json, _calls = _fake_json([(500, {"message": "boom"}), (401, {"message": "Bad credentials"})])
    monkeypatch.setattr(github_module, "request_json", request_json)
    client = GitHubClient("t")
    with pytest.raises(GitHubError, match="GitHub 500: boom"):
        client.get_branch_sha("o", "r", "main")
    with pytest.raises(AuthError, match="rejected the token"):
        client.get_user()


def test_get_user_without_token_is_an_auth_error() -> None:
    with pytest.raises(AuthError, match="not logged in"):
        GitHubClient(None).get_user()


def test_release_helpers_hit_expected_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    request_json, calls = _fake_json([
        (201, {"id": 5, "draft": True}),
        (200, {"id": 5, "draft": False}),
        (204, None),
    ])
    monkeypatch.setattr(github_module, "request_json", request_json)
    client = GitHubClient("t")
    assert client.create_release("o", "r", tag="v1", name="n", body="b", draft=True)["draft"] is True
    assert client.publish_release("o", "r", 5)["draft"] is False
    client.delete_release("o", "r", 5)
    methods = [(m, u.rsplit("/repos/o/r/", 1)[1], p) for m, u, p, _h in calls]
    assert methods[0][:2] == ("POST", "releases") and methods[0][2]["draft"] is True
    assert methods[1] == ("PATCH", "releases/5", {"draft": False})
    assert methods[2][:2] == ("DELETE", "releases/5")


@pytest.mark.parametrize(("status", "answer_headers", "body", "limited", "wait"), [
    (502, {}, {"message": "Bad Gateway"}, False, None),
    (503, {"Retry-After": "7"}, {"message": "busy"}, False, 7.0),
    (403, {"retry-after": "60"}, {"message": "You have exceeded a secondary rate limit"}, True, 60.0),
    (403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1000120"}, {"message": "Forbidden"}, True, 120.0),
    (429, {}, {"message": "Too Many Requests"}, True, None),
])
def test_a_busy_github_says_how_long_to_wait(
    monkeypatch: pytest.MonkeyPatch, status: int, answer_headers: dict, body: dict, limited: bool, wait: float | None,
) -> None:
    """A 5xx or a rate limit carries GitHub's retry-after (or the limit's reset), for a backoff."""
    def request_json(method, url, *, payload=None, headers=None, token=None, timeout=30.0):
        return status, body, answer_headers

    monkeypatch.setattr(github_module, "request_json", request_json)
    monkeypatch.setattr(github_module.time, "time", lambda: 1_000_000.0)
    with pytest.raises(GitHubError) as caught:
        GitHubClient("t").get_release_by_tag("o", "r", "v7")
    assert (caught.value.status, caught.value.rate_limited, caught.value.retry_after) == (status, limited, wait)


def test_fetch_ssh_keys_merges_authentication_and_signing_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    def request(method, url, *, headers=None, data=None, token=None, timeout=30.0, max_bytes=0):
        assert url.endswith("/acme.keys")
        return HTTPResult(200, {}, b"ssh-ed25519 AAAAauth laptop\n\nssh-rsa AAAArsa old\n")

    signing_keys = [{"id": 1, "key": "ssh-ed25519 AAAAsigning"}, {"id": 2, "key": "ssh-ed25519 AAAAauth laptop"}]
    request_json, _calls = _fake_json([(200, signing_keys)])
    monkeypatch.setattr(github_module, "request", request)
    monkeypatch.setattr(github_module, "request_json", request_json)
    keys = GitHubClient(None).fetch_ssh_keys("acme")
    assert keys == ["ssh-ed25519 AAAAauth laptop", "ssh-rsa AAAArsa old", "ssh-ed25519 AAAAsigning"]


def test_fetch_ssh_keys_survives_signing_keys_api_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def request(method, url, *, headers=None, data=None, token=None, timeout=30.0, max_bytes=0):
        return HTTPResult(200, {}, b"ssh-ed25519 AAAAauth laptop\n")

    def request_json(*_a, **_kw):
        raise github_module.NetworkError("offline")

    monkeypatch.setattr(github_module, "request", request)
    monkeypatch.setattr(github_module, "request_json", request_json)
    assert GitHubClient(None).fetch_ssh_keys("acme") == ["ssh-ed25519 AAAAauth laptop"]


def test_fetch_ssh_keys_unknown_user(monkeypatch: pytest.MonkeyPatch) -> None:
    def request(method, url, *, headers=None, data=None, token=None, timeout=30.0, max_bytes=0):
        return HTTPResult(404, {}, b"")

    monkeypatch.setattr(github_module, "request", request)
    with pytest.raises(NotFoundError, match="no GitHub user"):
        GitHubClient(None).fetch_ssh_keys("ghost")


def test_add_ssh_signing_key_maps_missing_scope_to_github_error(monkeypatch: pytest.MonkeyPatch) -> None:
    request_json, _calls = _fake_json([
        (404, {"message": "Not Found"}),
        (201, {"id": 9, "key": "ssh-ed25519 AAAA"}),
        (422, {"message": "Validation Failed", "errors": [{"message": "key is already in use"}]}),
    ])
    monkeypatch.setattr(github_module, "request_json", request_json)
    client = GitHubClient("t")
    with pytest.raises(GitHubError) as excinfo:
        client.add_ssh_signing_key(title="t", key="ssh-ed25519 AAAA")
    assert excinfo.value.status == 404 and "admin:ssh_signing_key" in str(excinfo.value)
    assert not isinstance(excinfo.value, NotFoundError)
    assert client.add_ssh_signing_key(title="t", key="ssh-ed25519 AAAA")["id"] == 9
    assert client.add_ssh_signing_key(title="t", key="ssh-ed25519 AAAA") == {}


def test_org_repo_creation_posts_to_the_org_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    request_json, calls = _fake_json([(201, {"name": "teleop", "owner": {"login": "Acme"}})])
    monkeypatch.setattr(github_module, "request_json", request_json)
    repo = GitHubClient("t").create_org_repo("acme", "teleop", description="x" * 400, private=True)
    assert repo["owner"]["login"] == "Acme"
    method, url, payload, _headers = calls[0]
    assert (method, url) == ("POST", "https://api.github.com/orgs/acme/repos")
    assert payload["private"] is True and payload["auto_init"] is True and len(payload["description"]) == 350


def test_account_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    request_json, _calls = _fake_json([
        (200, {"login": "Acme", "type": "Organization"}),
        (404, {"message": "Not Found"}),
    ])
    monkeypatch.setattr(github_module, "request_json", request_json)
    client = GitHubClient("t")
    assert client.get_account("acme") == {"login": "Acme", "type": "Organization"}
    assert client.get_account("nobody") is None


def _no_redirect(status: int, location: str | None = None):
    def request_no_redirect(method, url, *, headers=None, token=None, timeout=30.0):
        assert headers["Accept"] == "application/octet-stream" and token == "tok"
        return HTTPResult(status, {"Location": location} if location else {}, b"")

    return request_no_redirect


def test_resolve_asset_download_returns_the_signed_location_without_headers(monkeypatch) -> None:
    monkeypatch.setattr(
        github_module, "request_no_redirect",
        _no_redirect(302, "https://objects.githubusercontent.com/x?X-Amz-Signature=abc"),
    )
    url, headers = GitHubClient("tok").resolve_asset_download("https://api.github.com/repos/o/r/releases/assets/7")
    assert url.startswith("https://objects.githubusercontent.com/") and headers == {}


def test_resolve_asset_download_direct_stream_keeps_the_token_on_github_only(monkeypatch) -> None:
    monkeypatch.setattr(github_module, "request_no_redirect", _no_redirect(200))
    url, headers = GitHubClient("tok").resolve_asset_download("https://api.github.com/repos/o/r/releases/assets/7")
    assert url == "https://api.github.com/repos/o/r/releases/assets/7"
    assert headers["Authorization"] == "Bearer tok" and headers["Accept"] == "application/octet-stream"


@pytest.mark.parametrize("location", ["/relative/path", "http://insecure.example/x", "", "ftp://x/y"])
def test_resolve_asset_download_rejects_odd_redirects(monkeypatch, location: str) -> None:
    monkeypatch.setattr(github_module, "request_no_redirect", _no_redirect(302, location))
    with pytest.raises(GitHubError, match="unexpected redirect target"):
        GitHubClient("tok").resolve_asset_download("https://api.github.com/repos/o/r/releases/assets/7")


def test_resolve_asset_download_guards(monkeypatch) -> None:
    with pytest.raises(AuthError, match="private"):
        GitHubClient(None).resolve_asset_download("https://api.github.com/repos/o/r/releases/assets/7")
    with pytest.raises(GitHubError, match="not a GitHub asset API URL"):
        GitHubClient("tok").resolve_asset_download("https://evil.example/repos/o/r/releases/assets/7")
    monkeypatch.setattr(github_module, "request_no_redirect", _no_redirect(404))
    with pytest.raises(NotFoundError, match="no access"):
        GitHubClient("tok").resolve_asset_download("https://api.github.com/repos/o/r/releases/assets/7")


def test_error_message_includes_validation_details() -> None:
    body = {"message": "Validation Failed", "errors": [{"code": "already_exists", "field": "tag_name"}]}
    assert GitHubClient._message(body) == "Validation Failed — already_exists"
    assert GitHubClient._message(None) == "unexpected response"


def test_not_found_wraps_url(monkeypatch: pytest.MonkeyPatch) -> None:
    request_json, _calls = _fake_json([(404, {"message": "Not Found"})])
    monkeypatch.setattr(github_module, "request_json", request_json)
    with pytest.raises(NotFoundError, match="/repos/o/r/releases/tags/v9"):
        GitHubClient("t")._json("GET", "/repos/o/r/releases/tags/v9")
