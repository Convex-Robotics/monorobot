"""Loopback GitHub endpoint overrides (``monorobot/store/endpoints.py``): the seam the end-to-end tests use.

The overrides count only with ``MONOROBOT_TEST_SEAMS=1``. Most checks run against fakegh
(``tests/e2e/fakegh.py``) on a thread, so the store's real HTTP code talks to it as to GitHub.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import pytest

from monorobot.store import auth, endpoints
from monorobot.store import github as github_module
from monorobot.store.endpoints import API_ENV, UPLOAD_ENV, WEB_ENV
from monorobot.store.errors import GitHubError
from monorobot.store.github import GitHubClient
from monorobot.store.http import HTTPResult, request
from monorobot.store.pull import _owned_release_segments
from monorobot.store.ref import AppRef
from tests.e2e.fakegh import DEVICE_USER_CODE, FakeGH, GHState

from .store_helpers import LocalServer, local_server  # noqa: F401

MAKER = "gho_e2e_maker_0000000000"
PROXIES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
WARNING = "ignoring MONOROBOT_GITHUB_API_URL: only a loopback test server is allowed"


SwitchEnv = Callable[..., None]


@pytest.fixture(autouse=True)
def _direct(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loopback calls go straight to the fake, whatever proxy the machine has."""
    for var in PROXIES:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def seams(switch_env: SwitchEnv) -> SwitchEnv:
    switch_env(MONOROBOT_TEST_SEAMS="1")
    return switch_env


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "monorobot.switches" and r.levelno == logging.WARNING]


@pytest.fixture
def fake(tmp_path: Path):
    gh = GHState(tmp_path / "state")
    gh.user("e2e-maker")
    gh.org("convex-robotics", members=["e2e-maker"])
    gh.token(MAKER, "e2e-maker")
    gh.device(login="e2e-maker", polls_before_ok=1)
    gh.repo("convex-robotics", "teleop", private=True)
    gh.release("convex-robotics", "teleop", "v0.1.0", {"teleop-0.1.0.mrbot": b"package"}, author="e2e-maker")
    server = FakeGH(tmp_path / "state").start()
    try:
        yield server
    finally:
        server.stop()


def _point_at(seams: SwitchEnv, fake: FakeGH) -> None:
    seams(**{var: fake.base(area) for var, area in (
        (API_ENV, "api"), (WEB_ENV, "web"), (UPLOAD_ENV, "uploads"),
    )})


def _calls(fake: FakeGH) -> list[tuple[str, str, str | None]]:
    return [(c["area"], c["path"], c["auth"]) for c in fake.server.calls]


def test_unset_every_base_is_githubs_own() -> None:
    assert endpoints.api_base() == "https://api.github.com"
    assert endpoints.web_base() == "https://github.com"
    assert endpoints.upload_base() == "https://uploads.github.com"
    assert endpoints.overridden() is False
    gh = GitHubClient("tok")
    assert (gh.api_base, gh.web_base, gh.upload_base) == (
        "https://api.github.com", "https://github.com", "https://uploads.github.com",
    )
    assert auth.DEVICE_LOGIN_URL == "https://github.com/login/device"


@pytest.mark.parametrize(("value", "expected"), [
    ("http://127.0.0.1:5000/api", "http://127.0.0.1:5000/api"),
    ("http://127.0.0.1:5000/api/", "http://127.0.0.1:5000/api"),
    ("http://localhost:8080", "http://localhost:8080"),
    (" http://127.0.0.1:1/web ", "http://127.0.0.1:1/web"),
])
def test_a_loopback_test_server_is_used(seams: SwitchEnv, caplog: pytest.LogCaptureFixture,
                                        value: str, expected: str) -> None:
    for var, base in ((API_ENV, endpoints.api_base), (WEB_ENV, endpoints.web_base),
                      (UPLOAD_ENV, endpoints.upload_base)):
        seams(**{var: value})
        assert base() == expected
    gh = GitHubClient("tok")
    assert gh.api_base == gh.web_base == gh.upload_base == expected
    assert github_module.api_base() == github_module.web_base() == github_module.upload_base() == expected
    assert endpoints.overridden() is True
    assert _warnings(caplog) == []


def test_explicit_bases_still_win(seams: SwitchEnv) -> None:
    seams(**{API_ENV: "http://127.0.0.1:1/api"})
    gh = GitHubClient("tok", api_base="http://127.0.0.1:2/api/", web_base="http://127.0.0.1:2/web")
    assert (gh.api_base, gh.web_base) == ("http://127.0.0.1:2/api", "http://127.0.0.1:2/web")


@pytest.mark.parametrize("value", [
    "https://example.com",
    "http://10.0.0.1:80",
    "https://127.0.0.1:8443",            # plain http only: no certificate on a test server
    "http://127.0.0.1",                  # a port is required
    "http://127.0.0.1:0",
    "http://127.0.0.1:notaport",
    "http://user:secret@127.0.0.1:1",
    "http://127.0.0.1:1/api?x=1",
    "http://127.0.0.1:1/api#top",
    "http://127.0.0.1.example.com:80",
    "ftp://127.0.0.1:21",
    "127.0.0.1:5000",
])
def test_anything_else_is_ignored_with_one_warning(seams: SwitchEnv, caplog: pytest.LogCaptureFixture,
                                                   value: str) -> None:
    seams(**{API_ENV: value})
    assert endpoints.api_base() == "https://api.github.com"
    assert GitHubClient("tok").api_base == "https://api.github.com"
    assert endpoints.overridden() is False
    assert _warnings(caplog) == [WARNING]
    assert "secret" not in caplog.text


def test_an_empty_value_is_unset(seams: SwitchEnv, caplog: pytest.LogCaptureFixture) -> None:
    seams(**{WEB_ENV: "  "})
    assert endpoints.web_base() == "https://github.com"
    assert _warnings(caplog) == []


def test_the_device_login_follows_the_web_base(fake: FakeGH, seams: SwitchEnv) -> None:
    _point_at(seams, fake)
    code = auth.start_device_flow("e2e-client")
    assert code.user_code == DEVICE_USER_CODE
    assert code.verification_uri == f"{fake.base('web')}/login/device"
    assert auth.poll_device_flow(code, client_id="e2e-client", sleep=lambda _s: None) == MAKER
    assert [(area, path) for area, path, _ in _calls(fake)] == [
        ("web", "/login/device/code"),
        ("web", "/login/oauth/access_token"),
        ("web", "/login/oauth/access_token"),
    ]


@pytest.mark.parametrize(("web", "reply", "shown"), [
    (None, "http://127.0.0.1:9/web/login/device", "https://github.com/login/device"),
    ("http://127.0.0.1:9/web", "https://github.com/login/device", "http://127.0.0.1:9/web/login/device"),
    ("http://127.0.0.1:9/web", "http://127.0.0.1:9/webx/login/device", "http://127.0.0.1:9/web/login/device"),
])
def test_the_device_login_only_ever_links_to_the_web_base(monkeypatch: pytest.MonkeyPatch, seams: SwitchEnv,
                                                          web: str | None, reply: str, shown: str) -> None:
    if web:
        seams(**{WEB_ENV: web})
    asked: list[str] = []

    def request_json(method, url, **_kw):
        asked.append(url)
        return 200, {"device_code": "d", "user_code": "ABCD-1234", "verification_uri": reply}, {}

    monkeypatch.setattr(auth, "request_json", request_json)
    assert auth.start_device_flow("client-1").verification_uri == shown
    assert asked == [f"{web or 'https://github.com'}/login/device/code"]


def test_a_private_asset_redirects_to_the_test_servers_storage(fake: FakeGH, seams: SwitchEnv) -> None:
    _point_at(seams, fake)
    gh = GitHubClient(MAKER)
    release = gh.get_release_by_tag("convex-robotics", "teleop", "v0.1.0")
    assert release is not None
    location, headers = gh.resolve_asset_download(release["assets"][0]["url"])
    assert location.startswith(f"{fake.base('cdn')}/convex-robotics/teleop/v0.1.0/teleop-0.1.0.mrbot?")
    assert headers == {}
    assert request("GET", location).body == b"package"     # no token reaches the storage


def test_plain_http_storage_is_refused_for_githubs_own_api(monkeypatch: pytest.MonkeyPatch) -> None:
    def request_no_redirect(*_args, **_kwargs):
        return HTTPResult(302, {"Location": "http://127.0.0.1:9/cdn/o/r/v1/a.mrbot?X-Amz-Signature=e2e"}, b"")

    monkeypatch.setattr(github_module, "request_no_redirect", request_no_redirect)
    with pytest.raises(GitHubError, match="unexpected redirect target"):
        GitHubClient("tok").resolve_asset_download("https://api.github.com/repos/o/r/releases/assets/7")


def test_release_urls_under_a_web_base_with_a_path_belong_to_their_repo() -> None:
    gh = GitHubClient(None, web_base="http://127.0.0.1:9/web")
    ref = AppRef("acme", "pick")
    owned = "http://127.0.0.1:9/web/acme/pick/releases/download/v0.1.0/pick-0.1.0.mrbot"
    assert _owned_release_segments(owned, ref, gh) == [
        "", "acme", "pick", "releases", "download", "v0.1.0", "pick-0.1.0.mrbot",
    ]
    for url in (
        "http://127.0.0.1:9/acme/pick/releases/download/v0.1.0/pick-0.1.0.mrbot",
        "http://127.0.0.1:9/webx/acme/pick/releases/download/v0.1.0/pick-0.1.0.mrbot",
        "http://127.0.0.1:9/web/other/pick/releases/download/v0.1.0/pick-0.1.0.mrbot",
        "https://github.com/acme/pick/releases/download/v0.1.0/pick-0.1.0.mrbot",
    ):
        assert _owned_release_segments(url, ref, gh) is None, url


def test_a_redirect_to_another_loopback_server_drops_the_token(
    fake: FakeGH, local_server: LocalServer,  # noqa: F811
) -> None:
    local_server.canned["/hop"] = (302, {"Location": f"{fake.base('api')}/user"}, b"")
    result = request("GET", f"{local_server.url}/hop", token=MAKER)
    assert result.status == 401                    # fakegh saw no token
    assert _calls(fake) == [("api", "/user", None)]
    [(_, headers)] = local_server.requests
    assert headers.get("Authorization") == f"Bearer {MAKER}"
