"""Tests for fakegh, the fake GitHub the end-to-end tests run against."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.fakegh import DEVICE_USER_CODE, READY_PREFIX, FakeGH, GHState

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG = b'{"schema": "monorobot-catalog/1.0", "updated": "", "apps": {}}\n'   # a file in a private repo
EMPTY_STORE = {"schema": "monorobot-catalog/1.0", "updated": "", "apps": {}}
MRBOT = bytes(range(256)) * 40          # 10240 bytes
SIG = b"-----BEGIN SSH SIGNATURE-----\nfake\n-----END SSH SIGNATURE-----\n"
PUBLIC_MRBOT = b"public package bytes" * 50

# Token-shaped (20 to 255 printable characters, no space), as the fixture store's.
MAKER, MAKER_NOSCOPE = "gho_e2e_maker_0000000000", "gho_e2e_maker_noscope_00"
MAKER_PUBLIC = "gho_e2e_maker_public_000"
FRIEND, COLLAB, OTHER = "gho_e2e_friend_000000000", "gho_e2e_collab_000000000", "gho_other_maker_00000000"


def _build_state(root: Path) -> None:
    gh = GHState(root)
    gh.user("e2e-maker", name="E2E maker", keys=["ssh-ed25519 AAAAmaker e2e-maker"],
            signing_keys=["ssh-ed25519 AAAAsigning e2e-maker"])
    gh.user("e2e-friend")
    gh.user("e2e-collab")
    gh.user("other-maker", keys=["ssh-ed25519 AAAAother other-maker"])
    gh.org("convex-robotics", members=["e2e-maker"], public_members=["e2e-maker"])
    gh.token(MAKER, "e2e-maker")
    gh.token(MAKER_NOSCOPE, "e2e-maker", ["repo"])
    gh.token(MAKER_PUBLIC, "e2e-maker", ["read:user"])
    gh.token(FRIEND, "e2e-friend")
    gh.token(COLLAB, "e2e-collab")
    gh.token(OTHER, "other-maker")
    gh.device(login="e2e-maker", polls_before_ok=1)

    gh.repo("convex-robotics", "notes", private=True, collaborators=["e2e-collab"])
    gh.file("convex-robotics", "notes", "catalog.json", CATALOG)
    gh.repo("convex-robotics", "teleop", private=True, collaborators={"e2e-collab": "read"})
    gh.release("convex-robotics", "teleop", "v0.1.0",
               {"teleop-0.1.0.mrbot": MRBOT, "teleop-0.1.0.mrbot.sig": SIG}, author="e2e-maker")
    gh.release("convex-robotics", "teleop", "v0.2.0", {"teleop-0.2.0.mrbot": b"draft"}, author="e2e-maker",
               draft=True, created_at="2026-10-22T09:00:00Z")
    gh.repo("convex-robotics", "wave-hello", private=True)
    gh.stage("wave-hello", "0.2.0", owner="convex-robotics", repo="wave-hello",
             assets={"wave-hello-0.2.0.mrbot": b"wave two"}, author="e2e-maker",
             catalog_app="convex-robotics/wave-hello",
             catalog_entry={"mrbot_url": "https://example.invalid/wave-hello-0.2.0.mrbot", "notes": "Waves both ways."})
    gh.repo("other-maker", "wave-hello", private=False)
    gh.release("other-maker", "wave-hello", "v0.1.0", {"wave-hello-0.1.0.mrbot": PUBLIC_MRBOT}, author="other-maker")
    gh.file("other-maker", "wave-hello", "README.md", "# Wave hello\n")
    gh.repo("other-maker", "secret-arm", private=True, collaborators={"e2e-maker": "read"})
    gh.stage("other-maker/secret-arm", "0.2.0", owner="other-maker", repo="secret-arm",
             assets={"secret-arm-0.2.0.mrbot": b"arm two"}, author="other-maker",
             catalog_app=None, catalog_entry=None)                 # an app the store doesn't list


@pytest.fixture
def fakegh(tmp_path: Path):
    state = tmp_path / "state"
    _build_state(state)
    lines: list[str] = []
    server = FakeGH(state, log=lines.append).start()
    server.log_lines = lines  # type: ignore[attr-defined]
    try:
        yield server
    finally:
        server.stop()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def call(url: str, *, method: str = "GET", token: str | None = None, headers: dict[str, str] | None = None,
         data: bytes | None = None, opener=_DIRECT) -> tuple[int, Any, bytes]:
    """``(status, headers, body)``; redirects are returned, not followed."""
    req = urllib.request.Request(url, method=method, data=data, headers=dict(headers or {}))
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with opener.open(req, timeout=10) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


def api(fakegh: FakeGH, path: str, **kw: Any) -> tuple[int, Any, Any]:
    status, headers, body = call(f"{fakegh.base('api')}{path}", **kw)
    return status, headers, json.loads(body) if body.strip() else None


def control(fakegh: FakeGH, path: str, body: dict[str, Any] | None = None) -> Any:
    data = None if body is None else json.dumps(body).encode()
    status, _, raw = call(f"{fakegh.url}/_control/{path}", method="GET" if body is None else "POST", data=data,
                          headers={"Content-Type": "application/json"})
    assert status == 200, raw
    return json.loads(raw)


@pytest.mark.parametrize(
    ("token", "status", "permissions"),
    [
        (None, 404, None),
        (MAKER, 200, {"admin": True, "maintain": True, "push": True, "triage": True, "pull": True}),
        (MAKER_NOSCOPE, 200, {"admin": True, "maintain": True, "push": True, "triage": True, "pull": True}),
        (MAKER_PUBLIC, 404, None),              # no `repo` scope: public repositories only
        (COLLAB, 200, {"admin": False, "maintain": False, "push": False, "triage": False, "pull": True}),
        (FRIEND, 404, None),
        (OTHER, 404, None),
    ],
)
def test_private_repo_visibility(fakegh: FakeGH, token: str | None, status: int, permissions) -> None:
    got, headers, body = api(fakegh, "/repos/convex-robotics/teleop", token=token)
    assert got == status
    assert headers["X-RateLimit-Remaining"]
    if status == 200:
        assert body["private"] is True and body["full_name"] == "convex-robotics/teleop"
        assert body["owner"] == {"login": "convex-robotics", "id": body["owner"]["id"], "type": "Organization"}
        assert body["permissions"] == permissions
        assert body["default_branch"] == "main" and body["archived"] is False and body["topics"] == []
    else:
        assert body["message"] == "Not Found"


def test_collaborators_and_public_repos(fakegh: FakeGH) -> None:
    assert api(fakegh, "/repos/other-maker/secret-arm", token=MAKER)[0] == 200
    assert api(fakegh, "/repos/other-maker/secret-arm", token=FRIEND)[0] == 404
    status, _, public = api(fakegh, "/repos/other-maker/wave-hello")
    assert status == 200 and public["private"] is False and "permissions" not in public
    _, _, seen = api(fakegh, "/repos/other-maker/wave-hello", token=FRIEND)
    assert seen["permissions"]["pull"] is True and seen["permissions"]["push"] is False
    # Owners and repo names are case-insensitive, as on GitHub; the answer spells them as stored.
    status, _, body = api(fakegh, "/repos/Convex-Robotics/Teleop", token=MAKER)
    assert status == 200 and body["full_name"] == "convex-robotics/teleop"


def test_a_bad_token_is_refused_everywhere_on_the_api(fakegh: FakeGH) -> None:
    for path in ("/user", "/repos/other-maker/wave-hello", "/users/e2e-maker"):
        status, _, body = api(fakegh, path, token="gho_not_a_token")
        assert status == 401 and body["message"] == "Bad credentials"


def test_user_and_accounts(fakegh: FakeGH) -> None:
    status, _, body = api(fakegh, "/user")
    assert status == 401 and body["message"] == "Requires authentication"
    status, headers, body = api(fakegh, "/user", token=MAKER)
    assert status == 200 and body["login"] == "e2e-maker" and body["type"] == "User"
    assert headers["X-OAuth-Scopes"] == "repo, admin:ssh_signing_key"
    assert api(fakegh, "/user", token=MAKER_NOSCOPE)[1]["X-OAuth-Scopes"] == "repo"

    assert api(fakegh, "/users/convex-robotics")[2]["type"] == "Organization"
    assert api(fakegh, "/users/E2E-Maker")[2]["login"] == "e2e-maker"
    assert api(fakegh, "/users/nobody")[0] == 404
    _, _, keys = api(fakegh, "/users/e2e-maker/ssh_signing_keys")
    assert [k["key"] for k in keys] == ["ssh-ed25519 AAAAsigning e2e-maker"]
    assert api(fakegh, "/orgs/convex-robotics/public_members/e2e-maker")[0] == 204
    assert api(fakegh, "/orgs/convex-robotics/public_members/e2e-friend")[0] == 404
    assert api(fakegh, "/orgs/convex-robotics/members/e2e-maker", token=MAKER)[0] == 204
    assert api(fakegh, "/orgs/convex-robotics/members/e2e-collab", token=MAKER)[0] == 404


def test_contents_raw_and_json_with_etags(fakegh: FakeGH) -> None:
    path = f"{fakegh.base('api')}/repos/convex-robotics/notes/contents/catalog.json?ref=main"
    raw_accept = {"Accept": "application/vnd.github.raw+json", "X-GitHub-Api-Version": "2022-11-28"}
    status, headers, body = call(path, token=MAKER, headers=raw_accept)
    assert status == 200 and body == CATALOG
    etag = headers["ETag"]
    status, headers, body = call(path, token=MAKER, headers={**raw_accept, "If-None-Match": etag})
    assert status == 304 and body == b"" and headers["ETag"] == etag

    status, _, body = call(path, token=MAKER)
    info = json.loads(body)
    assert status == 200 and info["type"] == "file" and info["encoding"] == "base64"
    assert base64.b64decode(info["content"]) == CATALOG
    assert info["sha"] == hashlib.sha1(b"blob %d\x00" % len(CATALOG) + CATALOG).hexdigest()
    assert info["download_url"] is None     # private: no anonymous link

    assert call(path.replace("?ref=main", ""), token=MAKER, headers=raw_accept)[2] == CATALOG
    assert call(path.replace("catalog.json", "nope.json"), token=MAKER)[0] == 404
    assert call(path.replace("ref=main", "ref=other"), token=MAKER)[0] == 404
    assert call(path, headers=raw_accept)[0] == 404
    assert call(path, token=FRIEND, headers=raw_accept)[0] == 404
    assert call(path, token=COLLAB, headers=raw_accept)[2] == CATALOG


def test_repo_files_link_fakegh_instead_of_github(fakegh: FakeGH) -> None:
    text = b'{"repo": "https://github.com/other-maker/wave-hello", "home": "https://github.community/x"}\n'
    GHState(fakegh.server.state.root).file("other-maker", "wave-hello", "links.json", text)
    web = fakegh.base("web").encode()
    expected = text.replace(b"https://github.com/", web + b"/")
    assert call(f"{fakegh.base('raw')}/other-maker/wave-hello/main/links.json")[2] == expected
    raw = api(fakegh, "/repos/other-maker/wave-hello/contents/links.json",
              headers={"Accept": "application/vnd.github.raw+json"})
    assert raw[0] == 200 and raw[2] == json.loads(expected)
    status, _, info = api(fakegh, "/repos/other-maker/wave-hello/contents/links.json")
    assert status == 200 and base64.b64decode(info["content"]) == expected and info["size"] == len(expected)
    GHState(fakegh.server.state.root).release("other-maker", "wave-hello", "v0.9.0", {"links.json": text},
                                              author="other-maker")
    status, headers, _ = call(f"{fakegh.base('web')}/other-maker/wave-hello/releases/download/v0.9.0/links.json")
    assert status == 302 and call(headers["Location"])[2] == text


def test_releases_by_tag_and_list(fakegh: FakeGH) -> None:
    status, _, release = api(fakegh, "/repos/convex-robotics/teleop/releases/tags/v0.1.0", token=MAKER)
    assert status == 200 and release["tag_name"] == "v0.1.0" and release["draft"] is False
    assert release["author"]["login"] == "e2e-maker"
    asset = next(a for a in release["assets"] if a["name"] == "teleop-0.1.0.mrbot")
    assert asset["size"] == len(MRBOT)
    assert asset["url"] == f"{fakegh.base('api')}/repos/convex-robotics/teleop/releases/assets/{asset['id']}"
    assert asset["browser_download_url"] == (
        f"{fakegh.base('web')}/convex-robotics/teleop/releases/download/v0.1.0/teleop-0.1.0.mrbot"
    )
    assert api(fakegh, "/repos/convex-robotics/teleop/releases/tags/v0.1.0")[0] == 404     # private
    assert api(fakegh, "/repos/convex-robotics/teleop/releases/tags/v0.2.0", token=MAKER)[0] == 404   # draft

    # Drafts are listed only for accounts that can push; newest first.
    _, _, listed = api(fakegh, "/repos/convex-robotics/teleop/releases?per_page=10", token=MAKER)
    assert [r["tag_name"] for r in listed] == ["v0.2.0", "v0.1.0"] and listed[0]["draft"] is True
    _, _, listed = api(fakegh, "/repos/convex-robotics/teleop/releases?per_page=10", token=COLLAB)
    assert [r["tag_name"] for r in listed] == ["v0.1.0"]
    _, _, listed = api(fakegh, "/repos/convex-robotics/teleop/releases?per_page=1", token=MAKER)
    assert len(listed) == 1


def _asset_url(fakegh: FakeGH, name: str = "teleop-0.1.0.mrbot") -> str:
    _, _, release = api(fakegh, "/repos/convex-robotics/teleop/releases/tags/v0.1.0", token=MAKER)
    return next(a["url"] for a in release["assets"] if a["name"] == name)


def test_asset_redirects_to_the_cdn_which_refuses_a_token(fakegh: FakeGH) -> None:
    url = _asset_url(fakegh)
    status, headers, _ = call(url, token=MAKER, headers={"Accept": "application/octet-stream"})
    assert status == 302
    location = headers["Location"]
    assert location == f"{fakegh.base('cdn')}/convex-robotics/teleop/v0.1.0/teleop-0.1.0.mrbot?X-Amz-Signature=e2e"
    assert call(url, headers={"Accept": "application/octet-stream"})[0] == 404       # private, no token
    assert call(url, token=FRIEND, headers={"Accept": "application/octet-stream"})[0] == 404
    status, _, body = call(url, token=MAKER)
    assert status == 200 and json.loads(body)["name"] == "teleop-0.1.0.mrbot"

    status, headers, body = call(location)
    assert status == 200 and body == MRBOT and headers["Accept-Ranges"] == "bytes"
    status, _, body = call(location, token=MAKER)
    assert status == 400 and b"Only one auth mechanism allowed" in body
    assert call(location.split("?")[0])[0] == 403            # no signature


def test_cdn_ranges(fakegh: FakeGH) -> None:
    location = call(_asset_url(fakegh), token=MAKER, headers={"Accept": "application/octet-stream"})[1]["Location"]
    status, headers, body = call(location, headers={"Range": "bytes=0-0"})
    assert status == 206 and body == MRBOT[:1] and headers["Content-Range"] == f"bytes 0-0/{len(MRBOT)}"
    etag = headers["ETag"]
    status, headers, body = call(location, headers={"Range": "bytes=100-", "If-Range": etag})
    assert status == 206 and body == MRBOT[100:]
    assert headers["Content-Range"] == f"bytes 100-{len(MRBOT) - 1}/{len(MRBOT)}"
    assert call(location, headers={"Range": "bytes=-10"})[2] == MRBOT[-10:]
    # A changed file (another ETag) gets the whole body, as the HTTP rules say.
    status, _, body = call(location, headers={"Range": "bytes=100-", "If-Range": '"other"'})
    assert status == 200 and body == MRBOT
    assert call(location, headers={"Range": f"bytes={len(MRBOT)}-"})[0] == 416
    assert call(location, method="HEAD")[1]["Content-Length"] == str(len(MRBOT))


def test_web_keys_and_release_downloads(fakegh: FakeGH) -> None:
    status, _, body = call(f"{fakegh.base('web')}/e2e-maker.keys")
    assert status == 200 and body == b"ssh-ed25519 AAAAmaker e2e-maker\n"
    assert call(f"{fakegh.base('web')}/nobody.keys")[0] == 404

    public = f"{fakegh.base('web')}/other-maker/wave-hello/releases/download/v0.1.0/wave-hello-0.1.0.mrbot"
    status, headers, _ = call(public)
    assert status == 302 and headers["Location"].startswith(f"{fakegh.base('cdn')}/other-maker/wave-hello/")
    assert call(headers["Location"])[2] == PUBLIC_MRBOT
    private = f"{fakegh.base('web')}/convex-robotics/teleop/releases/download/v0.1.0/teleop-0.1.0.mrbot"
    assert call(private)[0] == 404
    assert call(private, token=MAKER)[0] == 404      # a download link never serves a private release


def test_raw_serves_public_repos_only(fakegh: FakeGH) -> None:
    url = f"{fakegh.base('raw')}/other-maker/wave-hello/main/README.md"
    status, headers, body = call(url)
    assert status == 200 and body == b"# Wave hello\n"
    assert call(url, headers={"If-None-Match": headers["ETag"]})[0] == 304
    private = f"{fakegh.base('raw')}/convex-robotics/notes/main/catalog.json"
    assert call(private)[0] == 404
    assert call(private, token=MAKER)[0] == 404


def _start_device(fakegh: FakeGH, *, accept_json: bool = True) -> tuple[int, dict[str, Any] | bytes]:
    headers = {"Content-Type": "application/json"}
    if accept_json:
        headers["Accept"] = "application/json"
    status, _, body = call(f"{fakegh.base('web')}/login/device/code", method="POST", headers=headers,
                           data=json.dumps({"client_id": "e2e-client", "scope": "repo"}).encode())
    return status, json.loads(body) if accept_json else body


def _poll(fakegh: FakeGH, device_code: str) -> dict[str, Any]:
    payload = {"client_id": "e2e-client", "device_code": device_code,
               "grant_type": "urn:ietf:params:oauth:grant-type:device_code"}
    status, _, body = call(f"{fakegh.base('web')}/login/oauth/access_token", method="POST",
                           headers={"Content-Type": "application/json", "Accept": "application/json"},
                           data=json.dumps(payload).encode())
    assert status == 200
    return json.loads(body)


def test_device_flow_approves_after_the_pending_polls(fakegh: FakeGH) -> None:
    status, code = _start_device(fakegh)
    assert status == 200 and code["user_code"] == DEVICE_USER_CODE
    assert code["verification_uri"] == f"{fakegh.base('web')}/login/device"
    assert (code["interval"], code["expires_in"]) == (1, 900)
    assert _poll(fakegh, code["device_code"])["error"] == "authorization_pending"
    approved = _poll(fakegh, code["device_code"])
    assert approved["access_token"] == MAKER and approved["scope"] == "repo,admin:ssh_signing_key"
    assert _poll(fakegh, "e2e-device-9999")["error"] == "incorrect_device_code"
    # GitHub's default reply is form encoded.
    status, raw = _start_device(fakegh, accept_json=False)
    assert status == 200 and b"user_code=E2E0-0001" in raw  # type: ignore[operator]


@pytest.mark.parametrize(
    ("mode", "error"), [("deny", "access_denied"), ("expire", "expired_token"), ("pending", "authorization_pending")],
)
def test_device_flow_modes(fakegh: FakeGH, mode: str, error: str) -> None:
    assert control(fakegh, "device", {"mode": mode})["mode"] == mode
    code = _start_device(fakegh)[1]
    for _ in range(3):
        assert _poll(fakegh, code["device_code"])["error"] == error  # type: ignore[index]


def test_device_control_switches_login_and_polls(fakegh: FakeGH) -> None:
    control(fakegh, "device", {"mode": "ok", "login": "e2e-friend", "polls_before_ok": 0})
    code = _start_device(fakegh)[1]
    assert _poll(fakegh, code["device_code"])["access_token"] == FRIEND  # type: ignore[index]
    status, _, body = call(f"{fakegh.url}/_control/device", method="POST", data=b'{"mode": "maybe"}')
    assert status == 400 and b"mode must be one of" in body


def test_call_log_since_and_reset(fakegh: FakeGH) -> None:
    api(fakegh, "/user", token=MAKER)
    time.sleep(0.01)
    marker = control(fakegh, "calls")["now"]       # `since` is inclusive
    api(fakegh, "/repos/convex-robotics/teleop", token=COLLAB)
    call(f"{fakegh.base('raw')}/other-maker/wave-hello/main/README.md")
    location = call(_asset_url(fakegh), token=MAKER, headers={"Accept": "application/octet-stream"})[1]["Location"]
    call(location, headers={"Range": "bytes=0-65535"})

    calls = control(fakegh, f"calls?since={marker}")["calls"]
    assert [(c["method"], c["area"], c["status"]) for c in calls] == [
        ("GET", "api", 200), ("GET", "raw", 200), ("GET", "api", 200), ("GET", "api", 302), ("GET", "cdn", 206),
    ]
    assert calls[0]["path"] == "/repos/convex-robotics/teleop" and calls[0]["auth"] == "e2e-collab"
    assert calls[1]["auth"] is None
    assert calls[-1]["range"] == "bytes=0-65535" and calls[-1]["path"].startswith("/convex-robotics/teleop/v0.1.0/")
    assert all(c["ts"] >= marker for c in calls)
    assert len(control(fakegh, "calls")["calls"]) == len(calls) + 1
    control(fakegh, "calls/reset", {})
    assert control(fakegh, "calls")["calls"] == []


def test_no_token_reaches_the_call_log_or_stderr(fakegh: FakeGH) -> None:
    api(fakegh, "/user", token=MAKER)
    api(fakegh, "/user", token="gho_not_a_token")
    api(fakegh, f"/users/{MAKER}", token=COLLAB)         # a token in a path is hidden too
    calls = control(fakegh, "calls")
    text = json.dumps(calls) + "\n".join(fakegh.log_lines)  # type: ignore[attr-defined]
    assert "gho_" not in text
    assert [c["auth"] for c in calls["calls"]] == ["e2e-maker", "invalid", "e2e-collab"]
    assert "/users/[token]" in text


def test_offline_closes_every_connection_but_control(fakegh: FakeGH) -> None:
    control(fakegh, "offline", {"on": True})
    with pytest.raises((urllib.error.URLError, http.client.HTTPException, ConnectionError)):
        call(f"{fakegh.base('api')}/user", token=MAKER)
    with pytest.raises((urllib.error.URLError, http.client.HTTPException, ConnectionError)):
        call(f"{fakegh.base('raw')}/other-maker/wave-hello/main/README.md")
    assert control(fakegh, "calls")["calls"][-1]["status"] == 0
    control(fakegh, "offline", {"on": False})
    assert api(fakegh, "/user", token=MAKER)[0] == 200


def test_rate_limit_answers_403_with_headers_then_recovers(fakegh: FakeGH) -> None:
    control(fakegh, "ratelimit", {"prefix": "/api/repos/convex-robotics/notes/contents", "count": 2})
    path = "/repos/convex-robotics/notes/contents/catalog.json"
    for _ in range(2):
        status, headers, body = api(fakegh, path, token=MAKER)
        assert status == 403 and headers["X-RateLimit-Remaining"] == "0" and headers["X-RateLimit-Reset"]
        assert "rate limit" in body["message"]
    assert api(fakegh, "/user", token=MAKER)[0] == 200       # another prefix is untouched
    assert api(fakegh, path, token=MAKER)[0] == 200
    control(fakegh, "ratelimit", {"prefix": "/api/", "count": -1})
    assert all(api(fakegh, "/user", token=MAKER)[0] == 403 for _ in range(3))
    control(fakegh, "ratelimit", {"prefix": "/api/", "count": 0})
    assert api(fakegh, "/user", token=MAKER)[0] == 200


def test_throttle_slows_the_cdn(fakegh: FakeGH) -> None:
    location = call(_asset_url(fakegh), token=MAKER, headers={"Accept": "application/octet-stream"})[1]["Location"]
    control(fakegh, "throttle", {"bytes_per_s": 20_000})
    started = time.monotonic()
    assert call(location)[2] == MRBOT
    assert time.monotonic() - started >= 0.4             # 10 kB at 20 kB/s
    control(fakegh, "throttle", {"bytes_per_s": 0})
    assert control(fakegh, "throttle", {})["bytes_per_s"] == 0


def test_publish_moves_a_staged_version_into_the_release_list_and_the_store(fakegh: FakeGH) -> None:
    path = f"{fakegh.base('store')}/v1/catalog"        # the fake store's catalog: public, no token
    raw_accept: dict[str, str] = {}
    before = call(path, headers=raw_accept)[1]["ETag"]
    assert api(fakegh, "/repos/convex-robotics/wave-hello/releases/tags/v0.2.0", token=MAKER)[0] == 404

    out = control(fakegh, "publish", {"key": "wave-hello", "version": "0.2.0"})
    assert out["published"] == {"key": "wave-hello", "version": "0.2.0", "tag": "v0.2.0",
                                "repo": "convex-robotics/wave-hello"}
    status, _, release = api(fakegh, "/repos/convex-robotics/wave-hello/releases/tags/v0.2.0", token=MAKER)
    assert status == 200 and [a["name"] for a in release["assets"]] == ["wave-hello-0.2.0.mrbot"]
    status, headers, body = call(path, headers={**raw_accept, "If-None-Match": before})
    assert status == 200 and headers["ETag"] != before
    app = json.loads(body)["apps"]["convex-robotics/wave-hello"]
    assert app["latest"] == "0.2.0" and app["versions"]["0.2.0"]["notes"] == "Waves both ways."

    # A staged release of an app the store doesn't list goes to its repo only: the catalog keeps its ETag.
    listed = call(path, headers=raw_accept)[1]["ETag"]
    out = control(fakegh, "publish", {"key": "other-maker/secret-arm", "version": "0.2.0"})
    assert out["published"] == {"key": "other-maker/secret-arm", "version": "0.2.0", "tag": "v0.2.0",
                                "repo": "other-maker/secret-arm"}
    status, _, release = api(fakegh, "/repos/other-maker/secret-arm/releases/tags/v0.2.0", token=MAKER)
    assert status == 200 and [a["name"] for a in release["assets"]] == ["secret-arm-0.2.0.mrbot"]
    assert call(path, headers={**raw_accept, "If-None-Match": listed})[0] == 304

    status, _, raw = call(f"{fakegh.url}/_control/publish", method="POST",
                          data=json.dumps({"key": "wave-hello", "version": "0.2.0"}).encode())
    assert status == 404 and b"nothing staged" in raw
    control(fakegh, "reset", {})
    assert json.loads(call(path, headers=raw_accept)[2]) == EMPTY_STORE
    assert api(fakegh, "/repos/convex-robotics/wave-hello/releases/tags/v0.2.0", token=MAKER)[0] == 404
    assert control(fakegh, "publish", {"key": "wave-hello", "version": "0.2.0"})["published"]["tag"] == "v0.2.0"


def test_catalog_patch_merges_fields_into_one_app_and_gives_a_new_etag(fakegh: FakeGH) -> None:
    path = f"{fakegh.base('store')}/v1/catalog"        # the fake store's catalog: public, no token
    raw_accept: dict[str, str] = {}
    control(fakegh, "publish", {"key": "wave-hello", "version": "0.2.0"})
    before = call(path, headers=raw_accept)[1]["ETag"]

    out = control(fakegh, "catalog-patch", {"key": "Convex-Robotics/wave-hello", "set": {"pick": "gold"}})
    assert out["patched"]["key"] == "convex-robotics/wave-hello"
    assert out["patched"]["app"]["pick"] == "gold" and out["patched"]["app"]["latest"] == "0.2.0"
    status, headers, body = call(path, headers={**raw_accept, "If-None-Match": before})
    assert status == 200 and headers["ETag"] == out["patched"]["etag"] != before
    app = json.loads(body)["apps"]["convex-robotics/wave-hello"]
    assert app["pick"] == "gold" and app["versions"]["0.2.0"]["notes"] == "Waves both ways."

    out = control(fakegh, "catalog-patch", {"key": "convex-robotics/wave-hello", "set": {"pick": None}})
    assert "pick" not in out["patched"]["app"]
    served = json.loads(call(path, headers=raw_accept)[2])
    assert "pick" not in served["apps"]["convex-robotics/wave-hello"]
    for body_, status_ in [
        ({"key": "convex-robotics/wave-hello", "set": {"versions": {}}}, 400),
        ({"key": "convex-robotics/wave-hello", "set": {}}, 400),
        ({"set": {"pick": "starter"}}, 400),
        ({"key": "convex-robotics/teleop", "set": {"pick": "starter"}}, 404),
    ]:
        status, _, raw = call(f"{fakegh.url}/_control/catalog-patch", method="POST",
                              data=json.dumps(body_).encode())
        assert status == status_, (body_, raw)
    control(fakegh, "reset", {})
    assert json.loads(call(path, headers=raw_accept)[2]) == EMPTY_STORE


def test_make_public_turns_the_repo_public_and_drops_private_from_its_listings(fakegh: FakeGH) -> None:
    path = f"{fakegh.base('store')}/v1/catalog"        # the fake store's catalog: public, no token
    raw_accept: dict[str, str] = {}
    versions = {v: {"mrbot_url": f"https://github.com/convex-robotics/wave-hello/{v}", "private": True}
                for v in ("0.1.0", "0.1.1")}
    listed = {"schema": "monorobot-catalog/1.0", "updated": "", "apps": {"convex-robotics/wave-hello": {
        "description": "", "robots": [], "repo": "", "latest": "0.1.1", "versions": versions}}}
    state = GHState(fakegh.server.state.root)
    state.store_catalog(listed)
    state.stage("convex-robotics/wave-hello", "0.3.0", owner="convex-robotics", repo="wave-hello",
                assets={"wave-hello-0.3.0.mrbot": b"wave three"}, author="e2e-maker",
                catalog_app="convex-robotics/wave-hello", catalog_entry={"mrbot_url": "x", "private": True})
    before = call(path, headers=raw_accept)[1]["ETag"]
    assert api(fakegh, "/repos/convex-robotics/wave-hello")[0] == 404          # private: hidden signed out

    out = control(fakegh, "make-public", {"key": "Convex-Robotics/wave-hello"})
    assert out["made_public"] == {"key": "Convex-Robotics/wave-hello", "repo": "convex-robotics/wave-hello",
                                  "versions": ["0.1.0", "0.1.1"], "staged": ["0.3.0"]}
    assert api(fakegh, "/repos/convex-robotics/wave-hello")[0] == 200
    status, headers, body = call(path, headers={**raw_accept, "If-None-Match": before})
    assert status == 200 and headers["ETag"] != before
    app = json.loads(body)["apps"]["convex-robotics/wave-hello"]
    assert all("private" not in v for v in app["versions"].values()), app
    control(fakegh, "publish", {"key": "convex-robotics/wave-hello", "version": "0.3.0"})
    app = json.loads(call(path, headers=raw_accept)[2])["apps"]["convex-robotics/wave-hello"]
    assert app["latest"] == "0.3.0" and app["versions"]["0.3.0"] == {"mrbot_url": "x"}

    status, _, raw = call(f"{fakegh.url}/_control/make-public", method="POST",
                          data=json.dumps({"key": "nobody/x"}).encode())
    assert status == 404, raw
    control(fakegh, "reset", {})
    assert api(fakegh, "/repos/convex-robotics/wave-hello")[0] == 404


def test_reset_clears_toggles_and_the_call_log(fakegh: FakeGH) -> None:
    control(fakegh, "ratelimit", {"prefix": "/api/", "count": -1})
    control(fakegh, "throttle", {"bytes_per_s": 10})
    control(fakegh, "repo", {"owner": "convex-robotics", "repo": "teleop", "private": False})
    control(fakegh, "reset", {})
    assert control(fakegh, "calls")["calls"] == []
    assert api(fakegh, "/repos/convex-robotics/teleop")[0] == 404        # private again
    assert api(fakegh, "/user", token=MAKER)[0] == 200


def test_repo_control_changes_visibility(fakegh: FakeGH) -> None:
    assert control(fakegh, "repo", {"owner": "convex-robotics", "repo": "teleop", "private": False}) == {
        "full_name": "convex-robotics/teleop", "private": False,
    }
    assert api(fakegh, "/repos/convex-robotics/teleop")[0] == 200
    web = f"{fakegh.base('web')}/convex-robotics/teleop/releases/download/v0.1.0/teleop-0.1.0.mrbot"
    assert call(web)[0] == 302
    status, _, _ = call(f"{fakegh.url}/_control/repo", method="POST",
                        data=json.dumps({"owner": "nobody", "repo": "x", "private": True}).encode())
    assert status == 404
    assert call(f"{fakegh.url}/_control/nope")[0] == 404


def test_the_proxy_refuses_and_records_every_outbound_request(fakegh: FakeGH) -> None:
    proxied = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": fakegh.url, "https": fakegh.url}), _NoRedirect,
    )
    with pytest.raises(urllib.error.URLError, match="403"):
        call("https://api.github.com/user?token=gho_leak", token=MAKER, opener=proxied)
    status, _, _ = call("http://example.com/path?secret=gho_leak", opener=proxied)
    assert status == 403
    assert call(f"{fakegh.base('api')}/users/e2e-maker", opener=proxied)[0] == 200

    escapes = control(fakegh, "escapes")["escapes"]
    assert [(e["method"], e["target"]) for e in escapes] == [
        ("CONNECT", "api.github.com:443"), ("GET", "http://example.com/path"),
    ]
    assert "gho_" not in json.dumps(escapes)
    control(fakegh, "reset", {})
    assert len(control(fakegh, "escapes")["escapes"]) == 2      # escapes outlive a reset


def _connect_through(proxy: FakeGH, target: str) -> tuple[int, socket.socket]:
    """``CONNECT target`` through fakegh: the answer's status and the socket (a tunnel when 200)."""
    sock = socket.create_connection(("127.0.0.1", proxy.server.port), timeout=10)
    sock.sendall(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
    head = b""
    while b"\r\n\r\n" not in head:
        chunk = sock.recv(1)
        if not chunk:
            break
        head += chunk
    return int(head.split(b" ", 2)[1]), sock


def test_allowed_hosts_are_tunnelled_and_recorded_as_allowed_never_as_escapes(tmp_path: Path) -> None:
    # A local stand-in for the package index: it echoes what it gets.
    standin = socket.create_server(("127.0.0.1", 0))

    def echo() -> None:
        conn, _ = standin.accept()
        with conn:
            while data := conn.recv(1024):
                conn.sendall(data)

    threading.Thread(target=echo, daemon=True).start()
    asked: list[tuple[str, int]] = []

    def resolve(host: str, port: int) -> socket.socket:
        asked.append((host, port))
        return socket.create_connection(standin.getsockname(), timeout=10)

    state = tmp_path / "state"
    _build_state(state)
    with FakeGH(state, allow_hosts=["example.test"], connect=resolve) as proxy:
        status, sock = _connect_through(proxy, "example.test:443")
        with sock:
            assert status == 200
            sock.sendall(b"hello through the tunnel")
            assert sock.recv(1024) == b"hello through the tunnel"
        assert asked == [("example.test", 443)]
        for target in ("other.test:443", "example.test:80"):      # another host, or another port
            status, sock = _connect_through(proxy, target)
            sock.close()
            assert status == 403
        assert control(proxy, "proxy", {"allow": False})["allow"] is False
        status, sock = _connect_through(proxy, "example.test:443")
        sock.close()
        assert status == 403 and asked == [("example.test", 443)]

        now = control(proxy, "proxy")
        assert now["hosts"] == ["example.test"] and now["allow"] is False
        assert [(a["target"], a["status"]) for a in now["allowed"]] == [("example.test:443", 200)]
        assert [e["target"] for e in control(proxy, "escapes")["escapes"]] == [
            "other.test:443", "example.test:80", "example.test:443",
        ]
        control(proxy, "reset", {})
        assert control(proxy, "proxy")["allow"] is True               # a reset allows them again
        assert len(control(proxy, "proxy")["allowed"]) == 1           # the record stays, like escapes
    standin.close()


def test_without_allow_host_nothing_is_tunnelled(fakegh: FakeGH) -> None:
    status, sock = _connect_through(fakegh, "pypi.org:443")
    sock.close()
    assert status == 403
    assert control(fakegh, "proxy") == {"allow": True, "hosts": [], "allowed": []}
    assert control(fakegh, "escapes")["escapes"][-1]["target"] == "pypi.org:443"


def test_an_empty_state_folder_serves_nothing_but_works(tmp_path: Path) -> None:
    with FakeGH(tmp_path / "empty") as server:
        assert api(server, "/users/e2e-maker")[0] == 404
        assert call(f"{server.base('raw')}/a/b/main/c")[0] == 404
        assert control(server, "info")["api"] == server.base("api")


def test_module_prints_the_ready_line_and_exits_when_stdin_closes(tmp_path: Path) -> None:
    state = tmp_path / "state"
    _build_state(state)
    env = {k: v for k, v in os.environ.items() if k not in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")}
    proc = subprocess.Popen(
        [sys.executable, "-m", "tests.e2e.fakegh", "--state", str(state), "--port", "0"],
        cwd=REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
    )
    try:
        assert proc.stdout is not None and proc.stdin is not None
        line = proc.stdout.readline().decode().strip()
        prefix, port = line.split()
        assert prefix == READY_PREFIX and int(port) > 0
        status, _, body = call(f"http://127.0.0.1:{port}/api/user", token=MAKER)
        assert status == 200 and json.loads(body)["login"] == "e2e-maker"
        proc.stdin.close()
        assert proc.wait(timeout=10) == 0
        stderr = proc.stderr.read().decode() if proc.stderr else ""
        assert "fakegh GET api /user 200 auth=e2e-maker" in stderr and "gho_" not in stderr
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_the_engines_github_client_reads_fakegh(fakegh: FakeGH, monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.store.github import GitHubClient

    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    gh = GitHubClient(MAKER, api_base=fakegh.base("api"), web_base=fakegh.base("web"),
                      upload_base=fakegh.base("uploads"))
    assert gh.get_user()["login"] == "e2e-maker"
    assert gh.get_account("convex-robotics")["type"] == "Organization"  # type: ignore[index]
    assert gh.get_repo("convex-robotics", "notes")["private"] is True  # type: ignore[index]
    release = gh.get_release_by_tag("convex-robotics", "teleop", "v0.1.0")
    assert release is not None and {a["name"] for a in release["assets"]} == {
        "teleop-0.1.0.mrbot", "teleop-0.1.0.mrbot.sig",
    }
    assert [r["tag_name"] for r in gh.list_releases("convex-robotics", "teleop")] == ["v0.2.0", "v0.1.0"]
    assert gh.fetch_ssh_keys("e2e-maker") == ["ssh-ed25519 AAAAmaker e2e-maker", "ssh-ed25519 AAAAsigning e2e-maker"]

    anonymous = GitHubClient(None, api_base=fakegh.base("api"), web_base=fakegh.base("web"))
    assert anonymous.get_repo("convex-robotics", "notes") is None
    assert gh.asset_api_prefix("convex-robotics", "teleop") in release["assets"][0]["url"]


def test_the_engines_downloader_resumes_from_the_cdn(fakegh: FakeGH, tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    from monorobot.store.download import download

    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    location = call(_asset_url(fakegh), token=MAKER, headers={"Accept": "application/octet-stream"})[1]["Location"]
    sha = hashlib.sha256(MRBOT).hexdigest()
    result = download(location, tmp_path / "teleop.mrbot", expected_sha256=sha, expected_size=len(MRBOT),
                      parallel_threshold=1024, chunk_bytes=4096, label="teleop")
    assert result.path.read_bytes() == MRBOT
    ranges = [c["range"] for c in control(fakegh, "calls")["calls"] if c["area"] == "cdn" and c["range"]]
    assert "bytes=0-0" in ranges and any(r.startswith("bytes=4096-") for r in ranges)


def test_a_broken_state_file_gives_a_500_with_the_reason(fakegh: FakeGH) -> None:
    repo_json = fakegh.server.state.root / "repos" / "other-maker" / "wave-hello" / "repo.json"
    repo_json.write_text("{not json")
    status, _, body = api(fakegh, "/repos/other-maker/wave-hello")
    assert status == 500 and "JSONDecodeError" in body["message"]
