"""Tests for fakegh's write surface and its fake store (``fakegh.py``)."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import re
import shutil
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from monorobot.store import github
from monorobot.store.catalog import Catalog
from monorobot.store.errors import GitHubError, NotFoundError
from monorobot.store.github import GitHubClient
from monorobot.store.push import push
from monorobot.store.remove import remove
from tests.e2e.fakegh import FakeGH, GHState, blob_sha
from tests.e2e.harness import FakeGHProcess
from tests.unit.store_helpers import make_ed25519_key, requires_sshsig

APPS = Path(__file__).resolve().parent / "apps"
ORG, NOTES_REPO = "convex-robotics", "notes"
PROXIES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")

# Token-shaped, as the fixture store's.
MAKER, MAKER_NOSCOPE = "gho_e2e_maker_0000000000", "gho_e2e_maker_noscope_00"
FRIEND, COLLAB, OTHER = "gho_e2e_friend_000000000", "gho_e2e_collab_000000000", "gho_other_maker_00000000"
READ_TOKEN = "gho_e2e_read_only_000000"   # a fine-grained, read-only token on every convex-robotics repo
KEY_BLOB = base64.b64encode(b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20" + bytes(range(32))).decode()


def _catalog_text(apps: dict[str, Any] | None = None) -> str:
    return json.dumps({"schema": "monorobot-catalog/1.0", "updated": "", "apps": apps or {}}, indent=2) + "\n"


def _listing(key: str, version: str = "0.1.0", *, signed: bool = True) -> dict[str, Any]:
    handle, name = key.split("/")
    base = f"https://github.com/{key}/releases/download/v{version}/{name}-{version}.mrbot"
    return {"description": f"{name}.", "robots": [], "repo": f"https://github.com/{key}", "latest": version,
            "versions": {version: {"mrbot_url": base, "sha256": "0" * 64, "size": 1,
                                   "sig_url": f"{base}.sig" if signed else None,
                                   "signed_by": handle if signed else "", "monorobot": "", "published_at": ""}}}


CATALOG = _catalog_text({"convex-robotics/middle": _listing("convex-robotics/middle")})   # a file in the notes repo


def _build_state(root: Path, *, maker_keys: tuple[str, ...] = ()) -> None:
    gh = GHState(root)
    gh.user("e2e-maker", keys=list(maker_keys), signing_keys=list(maker_keys))
    gh.user("e2e-friend")
    gh.user("e2e-collab")
    gh.user("other-maker")
    gh.user("e2e-reader")
    gh.org(ORG, members=["e2e-maker"], public_members=["e2e-maker"])
    gh.token(MAKER, "e2e-maker")
    gh.token(MAKER_NOSCOPE, "e2e-maker", ["repo"])
    gh.token(FRIEND, "e2e-friend")
    gh.token(COLLAB, "e2e-collab")
    gh.token(OTHER, "other-maker")
    gh.token(READ_TOKEN, "e2e-reader", (), read_only=True, owners=[ORG])
    gh.repo(ORG, NOTES_REPO, private=True, collaborators={"e2e-collab": "read"})
    gh.file(ORG, NOTES_REPO, "catalog.json", CATALOG)
    gh.repo(ORG, "teleop", private=True, collaborators={"e2e-collab": "write"})
    gh.file(ORG, "teleop", "README.md", "# Teleop\n")
    gh.repo("other-maker", "wave-hello", private=False)
    gh.file("other-maker", "wave-hello", "README.md", "# Wave hello\n")
    gh.repo("other-maker", "secret-arm", private=True, collaborators={"e2e-maker": "read"})
    gh.file("other-maker", "secret-arm", "README.md", "# Secret arm\n")
    gh.repo("other-maker", "empty", private=False)


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeGH]:
    for var in PROXIES:
        monkeypatch.delenv(var, raising=False)
    state = tmp_path / "state"
    _build_state(state)
    server = FakeGH(state).start()
    try:
        yield server
    finally:
        server.stop()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def call(url: str, *, method: str = "GET", token: str | None = None, headers: dict[str, str] | None = None,
         data: bytes | None = None) -> tuple[int, Any, bytes]:
    """``(status, headers, body)``; redirects are returned, not followed."""
    req = urllib.request.Request(url, method=method, data=data, headers=dict(headers or {}))
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with _DIRECT.open(req, timeout=30) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


def api(server: FakeGH | FakeGHProcess, path: str, *, method: str = "GET", token: str | None = None,
        body: Any = None, headers: dict[str, str] | None = None) -> tuple[int, Any, Any]:
    data = None if body is None else json.dumps(body).encode()
    status, got_headers, raw = call(f"{server.base('api')}{path}", method=method, token=token, data=data,
                                    headers={"Content-Type": "application/json", **(headers or {})})
    return status, got_headers, json.loads(raw) if raw.strip() else None


def control(server: FakeGH, path: str, body: dict[str, Any] | None = None) -> Any:
    data = None if body is None else json.dumps(body).encode()
    status, _, raw = call(f"{server.url}/_control/{path}", method="GET" if body is None else "POST", data=data,
                          headers={"Content-Type": "application/json"})
    assert status == 200, raw
    return json.loads(raw)


def client(server: FakeGH | FakeGHProcess, token: str | None) -> GitHubClient:
    return GitHubClient(token, api_base=server.base("api"), upload_base=server.base("uploads"),
                        web_base=server.base("web"))


def raw_file(server: FakeGH | FakeGHProcess, token: str, repo: str, path: str, ref: str = "main") -> bytes | None:
    status, _, body = call(f"{server.base('api')}/repos/{repo}/contents/{path}?ref={ref}", token=token,
                           headers={"Accept": "application/vnd.github.raw+json"})
    return body if status == 200 else None


def served(server: FakeGH, data: str | bytes) -> bytes:
    """A repo file as fakegh serves it: links to github.com point at its web area."""
    return server.server.served_file(data.encode() if isinstance(data, str) else data)


def test_repos_are_created_for_a_user_and_an_organization(fake: FakeGH) -> None:
    status, _, repo = api(fake, "/user/repos", method="POST", token=MAKER,
                          body={"name": "desk-lamp", "private": True, "auto_init": True, "description": "Points."})
    assert status == 201 and repo["full_name"] == "e2e-maker/desk-lamp" and repo["private"] is True
    assert repo["owner"]["type"] == "User" and repo["permissions"]["admin"] is True and repo["fork"] is False
    assert raw_file(fake, MAKER, "e2e-maker/desk-lamp", "README.md") == b"# desk-lamp\n\nPoints.\n"
    status, _, again = api(fake, "/user/repos", method="POST", token=MAKER, body={"name": "desk-lamp"})
    assert status == 422 and again["errors"][0]["message"] == "name already exists on this account"

    status, _, org_repo = api(fake, f"/orgs/{ORG}/repos", method="POST", token=MAKER,
                              body={"name": "sway", "private": True, "auto_init": True})
    assert status == 201 and org_repo["owner"] == {"login": ORG, "id": org_repo["owner"]["id"], "type": "Organization"}
    assert api(fake, f"/orgs/{ORG}/repos", method="POST", token=FRIEND, body={"name": "x"})[0] == 404
    assert api(fake, "/orgs/nobody/repos", method="POST", token=MAKER, body={"name": "x"})[0] == 404
    assert api(fake, "/user/repos", method="POST", body={"name": "x"})[0] == 401
    assert api(fake, "/user/repos", method="POST", token=READ_TOKEN, body={"name": "x"})[0] == 404
    assert api(fake, "/user/repos", method="POST", token=MAKER, body={"name": "bad name"})[0] == 422

    gh = client(fake, MAKER)
    gh.create_org_repo(ORG, "replay", description="Records.", private=True)
    assert gh.get_branch_sha(ORG, "replay", "main") is not None
    with pytest.raises(GitHubError) as caught:
        gh.create_org_repo(ORG, "replay", private=True)
    assert caught.value.status == 422
    # Without auto_init a repository is empty: GitHub answers 409 for its branch, which the client reads as none.
    assert api(fake, "/user/repos", method="POST", token=MAKER, body={"name": "bare"})[0] == 201
    status, _, empty = api(fake, "/repos/e2e-maker/bare/git/ref/heads/main", token=MAKER)
    assert status == 409 and empty["message"] == "Git Repository is empty."
    assert gh.get_branch_sha("e2e-maker", "bare", "main") is None


def test_visibility_needs_admin_and_every_write_needs_push(fake: FakeGH) -> None:
    teleop = f"/repos/{ORG}/teleop"
    # e2e-collab may push to teleop but is not an admin: on a private repo, 404.
    assert api(fake, teleop, method="PATCH", token=COLLAB, body={"private": False})[0] == 404
    status, _, repo = api(fake, teleop, method="PATCH", token=MAKER, body={"private": False})
    assert status == 200 and repo["private"] is False and api(fake, teleop)[0] == 200
    status, _, body = api(fake, teleop, method="PATCH", token=COLLAB, body={"private": True})
    assert status == 403 and "admin" in body["message"]
    assert api(fake, f"{teleop}/topics", method="PUT", token=COLLAB, body={"names": ["robots"]})[0] == 200

    # Anyone else: 403 on a public repo, 404 on a private one, 401 with no token.
    status, _, body = api(fake, f"{teleop}/topics", method="PUT", token=FRIEND, body={"names": ["x"]})
    assert status == 403 and "push" in body["message"]
    secret = "/repos/other-maker/secret-arm/topics"
    assert api(fake, secret, method="PUT", token=MAKER, body={"names": ["x"]})[0] == 404     # a read collaborator
    assert api(fake, secret, method="PUT", token=FRIEND, body={"names": ["x"]})[0] == 404
    assert api(fake, secret, method="PUT", body={"names": ["x"]})[0] == 401

    # A read-only token on every convex-robotics repo reads them and writes nothing.
    status, _, catalog = api(fake, f"/repos/{ORG}/{NOTES_REPO}", token=READ_TOKEN)
    assert status == 200 and catalog["permissions"]["push"] is False and catalog["permissions"]["pull"] is True
    assert raw_file(fake, READ_TOKEN, f"{ORG}/{NOTES_REPO}", "catalog.json") == served(fake, CATALOG)
    assert api(fake, "/repos/other-maker/secret-arm", token=READ_TOKEN)[0] == 404
    assert api(fake, "/repos/other-maker/wave-hello", token=READ_TOKEN)[0] == 200
    put = {"message": "x", "content": base64.b64encode(b"{}").decode(), "branch": "main"}
    assert api(fake, f"/repos/{ORG}/{NOTES_REPO}/contents/other.json", method="PUT", token=READ_TOKEN,
               body=put)[0] == 404


def test_topics_are_replaced_as_a_whole(fake: FakeGH) -> None:
    path = f"/repos/{ORG}/teleop/topics"
    assert api(fake, path, token=MAKER)[2] == {"names": []}
    assert api(fake, path, method="PUT", token=MAKER, body={"names": ["robots"]})[2] == {"names": ["robots"]}
    names = api(fake, path, token=MAKER)[2]["names"]
    status, _, body = api(fake, path, method="PUT", token=MAKER, body={"names": [*names, "monorobot-app", "robots"]})
    assert status == 200 and body == {"names": ["robots", "monorobot-app"]}
    assert api(fake, f"/repos/{ORG}/teleop", token=MAKER)[2]["topics"] == ["robots", "monorobot-app"]
    status, _, body = api(fake, path, method="PUT", token=MAKER, body={"names": ["Not A Topic"]})
    assert status == 422 and body["errors"][0]["field"] == "names"
    assert api(fake, path, token=FRIEND)[0] == 404


def test_the_users_repos_are_listed_by_affiliation_a_page_at_a_time(fake: FakeGH) -> None:
    api(fake, "/user/repos", method="POST", token=MAKER, body={"name": "desk-lamp", "private": True})
    seen: list[str] = []
    url = f"{fake.base('api')}/user/repos?affiliation=owner,organization_member&per_page=2"
    pages = 0
    while url:
        status, headers, body = call(url, token=MAKER)
        assert status == 200 and len(json.loads(body)) <= 2
        seen += [repo["full_name"] for repo in json.loads(body)]
        pages += 1
        links = dict((rel, link) for link, rel in re.findall(r'<([^>]+)>; rel="(\w+)"', headers.get("Link") or ""))
        if pages == 1:
            assert links["next"].endswith("/user/repos?affiliation=owner,organization_member&per_page=2&page=2")
            assert "last" in links and "prev" not in links
        url = links.get("next", "")
    assert pages == 2
    assert seen == [f"{ORG}/{NOTES_REPO}", f"{ORG}/teleop", "e2e-maker/desk-lamp"]

    _, _, shared = api(fake, "/user/repos?affiliation=collaborator", token=MAKER)
    assert [repo["full_name"] for repo in shared] == ["other-maker/secret-arm"]
    assert shared[0]["private"] is True and shared[0]["owner"]["login"] == "other-maker"
    assert shared[0]["permissions"]["push"] is False and shared[0]["pushed_at"]
    _, _, public = api(fake, "/user/repos?visibility=public", token=OTHER)
    assert [repo["full_name"] for repo in public] == ["other-maker/empty", "other-maker/wave-hello"]
    assert api(fake, "/user/repos")[0] == 401


def test_the_engines_client_lists_the_accounts_repos_and_adds_the_app_topic(
        fake: FakeGH, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(github, "REPOS_PER_PAGE", 2)          # two pages, through the Link header
    api(fake, "/user/repos", method="POST", token=MAKER, body={"name": "desk-lamp", "private": True})
    gh = client(fake, MAKER)
    owned = gh.list_user_repos("owner,organization_member")
    assert [repo["full_name"] for repo in owned] == [f"{ORG}/{NOTES_REPO}", f"{ORG}/teleop", "e2e-maker/desk-lamp"]
    shared = gh.list_user_repos("collaborator")
    assert [repo["full_name"] for repo in shared] == ["other-maker/secret-arm"]

    assert gh.add_topic(ORG, "teleop", "monorobot-app") == ["monorobot-app"]
    assert gh.add_topic(ORG, "teleop", "Monorobot-App") == ["monorobot-app"]     # already there: nothing written
    assert gh.get_topics(ORG, "teleop") == ["monorobot-app"]
    with pytest.raises(NotFoundError):                                           # a private repo it can't see
        client(fake, FRIEND).add_topic(ORG, "teleop", "monorobot-app")


def test_branches_files_and_the_sha_check(fake: FakeGH) -> None:
    catalog = f"/repos/{ORG}/{NOTES_REPO}"
    status, _, main = api(fake, f"{catalog}/git/ref/heads/main", token=MAKER)
    assert status == 200 and main["ref"] == "refs/heads/main"
    base = main["object"]["sha"]
    assert api(fake, f"{catalog}/git/ref/heads/main", token=MAKER)[2]["object"]["sha"] == base   # same files, same sha

    status, _, ref = api(fake, f"{catalog}/git/refs", method="POST", token=MAKER,
                         body={"ref": "refs/heads/publish/x", "sha": base})
    assert status == 201 and ref["ref"] == "refs/heads/publish/x" and ref["object"]["sha"] == base
    for body, message in [({"ref": "refs/heads/publish/x", "sha": base}, "Reference already exists"),
                          ({"ref": "refs/heads/other", "sha": "0" * 40}, "Object does not exist"),
                          ({"ref": "heads/other", "sha": base}, "Reference name is invalid")]:
        status, _, refused = api(fake, f"{catalog}/git/refs", method="POST", token=MAKER, body=body)
        assert status == 422 and refused["message"] == message

    contents = f"{catalog}/contents/catalog.json"
    _, _, info = api(fake, f"{contents}?ref=publish/x", token=MAKER)
    assert info["sha"] == blob_sha(served(fake, CATALOG))
    change = {"message": "Change", "branch": "publish/x", "content": base64.b64encode(b"{}\n").decode()}
    status, _, refused = api(fake, contents, method="PUT", token=MAKER, body=change)
    assert status == 422 and "sha" in refused["message"]
    status, _, refused = api(fake, contents, method="PUT", token=MAKER, body={**change, "sha": "0" * 40})
    assert status == 409 and refused["message"] == f"catalog.json does not match {'0' * 40}"
    status, _, done = api(fake, contents, method="PUT", token=MAKER, body={**change, "sha": info["sha"]})
    assert status == 200 and done["content"]["sha"] == blob_sha(b"{}\n") and done["commit"]["sha"] != base
    assert api(fake, f"{catalog}/git/ref/heads/publish/x", token=MAKER)[2]["object"]["sha"] == done["commit"]["sha"]
    assert raw_file(fake, MAKER, f"{ORG}/{NOTES_REPO}", "catalog.json", "publish/x") == b"{}\n"
    assert raw_file(fake, MAKER, f"{ORG}/{NOTES_REPO}", "catalog.json") == served(fake, CATALOG)  # main untouched
    status, _, _ = api(fake, f"{catalog}/contents/notes/new.md", method="PUT", token=MAKER,
                       body={"message": "Add", "branch": "publish/x", "content": base64.b64encode(b"hi").decode()})
    assert status == 201
    assert api(fake, contents, method="PUT", token=MAKER, body={**change, "branch": "nope"})[0] == 404

    status, _, moved = api(fake, f"{catalog}/git/refs/heads/publish/x", method="PATCH", token=MAKER,
                           body={"sha": base, "force": True})
    assert status == 200 and moved["object"]["sha"] == base
    assert raw_file(fake, MAKER, f"{ORG}/{NOTES_REPO}", "catalog.json", "publish/x") == served(fake, CATALOG)
    assert raw_file(fake, MAKER, f"{ORG}/{NOTES_REPO}", "notes/new.md", "publish/x") is None
    assert api(fake, f"{catalog}/git/refs/heads/nope", method="PATCH", token=MAKER,
               body={"sha": base, "force": True})[2]["message"] == "Reference does not exist"

    gh = client(fake, MAKER)
    assert gh.get_branch_sha(ORG, NOTES_REPO, "main") == base
    assert gh.get_branch_sha(ORG, NOTES_REPO, "missing") is None


def _upload_chunked(fake: FakeGH, release_id: int) -> int:
    """An upload with no ``Content-Length`` (chunked): GitHub's uploads need the length."""
    conn = http.client.HTTPConnection("127.0.0.1", fake.server.port, timeout=10)
    try:
        conn.request("POST", f"/uploads/repos/{ORG}/teleop/releases/{release_id}/assets?name=x.bin",
                     body=iter([b"abc"]), headers={"Authorization": f"Bearer {MAKER}"}, encode_chunked=True)
        return conn.getresponse().status
    finally:
        conn.close()


def test_a_release_with_two_assets_round_trips_through_the_cdn(fake: FakeGH, tmp_path: Path) -> None:
    gh = client(fake, MAKER)
    package, signature = tmp_path / "teleop-0.3.0.mrbot", tmp_path / "teleop-0.3.0.mrbot.sig"
    package.write_bytes(bytes(range(256)) * 64)
    signature.write_bytes(b"-----BEGIN SSH SIGNATURE-----\nfake\n-----END SSH SIGNATURE-----\n")

    draft = gh.create_release(ORG, "teleop", tag="v0.3.0", name="teleop 0.3.0", body="Notes.", draft=True)
    assert draft["draft"] is True and draft["tag_name"] == "v0.3.0" and draft["author"]["login"] == "e2e-maker"
    assert gh.get_release_by_tag(ORG, "teleop", "v0.3.0") is None        # a draft owns no tag yet
    uploaded = gh.upload_release_asset(ORG, "teleop", draft["id"], package, content_type="application/gzip")
    assert "/releases/download/untagged-" in uploaded["browser_download_url"]
    assert uploaded["size"] == package.stat().st_size and uploaded["content_type"] == "application/gzip"
    assert uploaded["digest"] == "sha256:" + hashlib.sha256(package.read_bytes()).hexdigest()
    gh.upload_release_asset(ORG, "teleop", draft["id"], signature)
    with pytest.raises(GitHubError) as again:
        gh.upload_release_asset(ORG, "teleop", draft["id"], signature)
    assert again.value.status == 422
    assert _upload_chunked(fake, draft["id"]) == 411
    with pytest.raises(Exception):  # noqa: B017 - a private repo: no access is a 404 (NotFoundError)
        client(fake, FRIEND).upload_release_asset(ORG, "teleop", draft["id"], package, name="other.mrbot")

    published = gh.publish_release(ORG, "teleop", draft["id"], tag="v0.3.0")
    assert published["draft"] is False and published["published_at"]
    assets = {a["name"]: a for a in published["assets"]}
    assert set(assets) == {package.name, signature.name}
    assert assets[package.name]["id"] == uploaded["id"]                  # ids survive the publish
    assert assets[package.name]["browser_download_url"].endswith(f"/releases/download/v0.3.0/{package.name}")
    found = gh.get_release_by_tag(ORG, "teleop", "v0.3.0")
    assert found is not None and found["id"] == draft["id"]
    for name, path in ((package.name, package), (signature.name, signature)):
        status, headers, _ = call(assets[name]["url"], token=MAKER, headers={"Accept": "application/octet-stream"})
        assert status == 302
        assert call(headers["Location"])[2] == path.read_bytes()
        assert call(headers["Location"], token=MAKER)[0] == 400         # the CDN refuses a token

    with pytest.raises(GitHubError) as taken:
        gh.create_release(ORG, "teleop", tag="v0.3.0", name="x", body="")
    assert taken.value.status == 422
    second = gh.create_release(ORG, "teleop", tag="v0.3.0", name="x", body="", draft=True)
    with pytest.raises(GitHubError):
        gh.publish_release(ORG, "teleop", second["id"], tag="v0.3.0")
    gh.delete_release(ORG, "teleop", second["id"])

    status, _, _ = api(fake, f"/repos/{ORG}/teleop/releases/assets/{assets[signature.name]['id']}",
                       method="DELETE", token=MAKER)
    assert status == 204
    left = gh.get_release_by_tag(ORG, "teleop", "v0.3.0")
    assert left is not None and [a["name"] for a in left["assets"]] == [package.name]
    gh.delete_release(ORG, "teleop", draft["id"])
    assert gh.get_release_by_tag(ORG, "teleop", "v0.3.0") is None

    other = client(fake, OTHER)
    release = other.create_release("other-maker", "wave-hello", tag="v0.2.0", name="w", body="")
    asset = other.upload_release_asset("other-maker", "wave-hello", release["id"], package, name="wave.mrbot")
    status, headers, _ = call(asset["browser_download_url"])
    assert status == 302 and call(headers["Location"])[2] == package.read_bytes()
    assert api(fake, "/repos/other-maker/empty/releases", method="POST", token=OTHER,
               body={"tag_name": "v1"})[0] == 422          # no commit to tag


def test_the_signing_key_needs_its_scope(fake: FakeGH) -> None:
    key = f"ssh-ed25519 {KEY_BLOB} monorobot e2e-maker"
    status, _, body = api(fake, "/user/ssh_signing_keys", method="POST", token=MAKER_NOSCOPE,
                          body={"title": "monorobot", "key": key})
    assert status == 404 and body["message"] == "Not Found"
    with pytest.raises(GitHubError) as caught:
        client(fake, MAKER_NOSCOPE).add_ssh_signing_key(title="monorobot", key=key)
    assert caught.value.status == 404                      # the engine reads it as scope_missing
    assert api(fake, "/user/ssh_signing_keys", method="POST", token=READ_TOKEN, body={"key": key})[0] == 404
    assert api(fake, "/user/ssh_signing_keys", method="POST", body={"key": key})[0] == 401

    status, _, added = api(fake, "/user/ssh_signing_keys", method="POST", token=MAKER,
                           body={"title": "monorobot (this Mac)", "key": key})
    assert status == 201 and added["key"] == f"ssh-ed25519 {KEY_BLOB}" and added["title"] == "monorobot (this Mac)"
    assert [k["key"] for k in api(fake, "/users/e2e-maker/ssh_signing_keys")[2]] == [f"ssh-ed25519 {KEY_BLOB}"]
    assert call(f"{fake.base('web')}/e2e-maker.keys")[2] == f"ssh-ed25519 {KEY_BLOB}\n".encode()
    assert client(fake, None).fetch_ssh_keys("e2e-maker") == [f"ssh-ed25519 {KEY_BLOB}"]

    status, _, body = api(fake, "/user/ssh_signing_keys", method="POST", token=MAKER, body={"key": key})
    assert status == 422 and body["errors"][0]["message"] == "key is already in use"
    assert client(fake, MAKER).add_ssh_signing_key(title="again", key=key) == {}     # the engine: already there
    status, _, body = api(fake, "/user/ssh_signing_keys", method="POST", token=MAKER, body={"key": "not a key"})
    assert status == 422 and body["errors"][0]["field"] == "key"


def _app_folder(tmp_path: Path, name: str) -> Path:
    folder = tmp_path / "robots" / name
    shutil.copytree(APPS / "plain", folder)
    pyproject = folder / "pyproject.toml"
    pyproject.write_text(pyproject.read_text().replace('name = "plain"', f'name = "{name}"'))
    return folder


def store_call(server: FakeGH, path: str, *, method: str = "GET", session: str | None = None, body: Any = None,
               headers: dict[str, str] | None = None) -> tuple[int, Any, Any]:
    """A call to fakegh's fake store, as the engine makes it (``Authorization: Bearer <session>``)."""
    data = None if body is None else json.dumps(body).encode()
    sent = {"Content-Type": "application/json", **(headers or {})}
    if session:
        sent["Authorization"] = f"Bearer {session}"
    status, got, raw = call(f"{server.base('store')}{path}", method=method, data=data, headers=sent)
    return status, got, json.loads(raw) if raw.strip() else None


def sign_in(server: FakeGH, token: str) -> str:
    status, _, answer = store_call(server, "/v1/auth/github", method="POST", body={"github_token": token})
    assert status == 200, answer
    return str(answer["session"])


def _entry(key: str, version: str = "0.1.0", *, sha: str = "0" * 64, signed: bool = True) -> dict[str, Any]:
    return _listing(key, version, signed=signed)["versions"][version] | {"sha256": sha}


def test_the_fake_store_lists_answers_its_catalog_and_takes_listings_out(fake: FakeGH) -> None:
    status, headers, empty = store_call(fake, "/v1/catalog")
    assert status == 200 and empty == {"schema": "monorobot-catalog/1.0", "updated": "", "apps": {}}
    assert store_call(fake, "/v1/catalog", headers={"If-None-Match": headers["ETag"]})[0] == 304
    assert store_call(fake, "/v1/auth/github", method="POST", body={"github_token": "gho_nobody"})[0] == 401
    assert store_call(fake, "/v1/listings", method="POST", body={})[0] == 401          # no session

    session = sign_in(fake, MAKER)
    body = {"app": f"{ORG}/lamp", "version": "0.1.0", "description": "A lamp.", "robots": ["so101"],
            "repo": f"https://github.com/{ORG}/lamp", "entry": _entry(f"{ORG}/lamp")}
    status, _, listed = store_call(fake, "/v1/listings", method="POST", session=session, body=body)
    assert status == 201 and (listed["state"], listed["already"]) == ("listed", False)
    status, _, again = store_call(fake, "/v1/listings", method="POST", session=session, body=body)
    assert status == 200 and again["already"] is True
    other = {**body, "entry": _entry(f"{ORG}/lamp", sha="1" * 64)}
    status, _, conflict = store_call(fake, "/v1/listings", method="POST", session=session, body=other)
    assert status == 409 and conflict["error"]["code"] == "conflict"
    status, _, unsigned = store_call(fake, "/v1/listings", method="POST", session=session,
                                     body={**body, "version": "0.2.0", "entry": _entry(f"{ORG}/lamp", signed=False)})
    assert status == 422 and unsigned["error"]["code"] == "listing_refused"
    status, headers2, catalog = store_call(fake, "/v1/catalog")
    assert headers2["ETag"] != headers["ETag"]
    lamp = Catalog.from_dict(catalog).get(f"{ORG}/lamp")
    assert lamp is not None and lamp.description == "A lamp." and lamp.latest == "0.1.0"
    assert lamp.repo == f"{fake.base('web')}/{ORG}/lamp"          # github.com links point at fakegh, as files do

    friend = sign_in(fake, FRIEND)
    status, _, refused = store_call(fake, "/v1/listings", method="POST", session=friend,
                                    body={**body, "version": "0.3.0"})
    assert status == 403 and refused["error"]["code"] == "forbidden"
    assert store_call(fake, f"/v1/listings/{ORG}/lamp", method="DELETE", session=friend)[0] == 403
    assert store_call(fake, f"/v1/orgs/{ORG}", session=session)[2]["error"]["code"] == "not_found"

    control(fake, "store", {"listing": "unavailable"})
    assert store_call(fake, "/v1/listings", method="POST", session=session, body=body)[0] == 503
    assert store_call(fake, f"/v1/listings/{ORG}/lamp", method="DELETE", session=session)[0] == 503
    control(fake, "store", {"listing": "live"})
    status, _, removed = store_call(fake, f"/v1/listings/{ORG}/lamp/0.1.0", method="DELETE", session=session)
    assert status == 200 and removed == {"app": f"{ORG}/lamp", "removed": ["0.1.0"], "listed": []}
    assert store_call(fake, f"/v1/listings/{ORG}/lamp", method="DELETE", session=session)[0] == 404
    assert store_call(fake, "/v1/catalog")[2]["apps"] == {}

    assert store_call(fake, "/v1/auth/logout", method="POST", session=session, body={})[0] == 204
    assert store_call(fake, "/v1/listings", method="POST", session=session, body=body)[0] == 401
    fake.server.reset()
    assert store_call(fake, "/v1/listings", method="POST", session=friend, body=body)[0] == 401   # sessions go


@requires_sshsig
def test_the_engines_push_lists_in_the_fake_store_and_remove_takes_it_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch_env,
) -> None:
    for var in PROXIES:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / "engine-home"))
    key, public = make_ed25519_key(tmp_path)
    state = tmp_path / "state"
    _build_state(state, maker_keys=(public,))
    with FakeGH(state) as fake:
        switch_env(MONOROBOT_TEST_SEAMS="1", MONOROBOT_STORE_URL=fake.base("store"))
        gh = client(fake, MAKER)
        result = push(_app_folder(tmp_path, "desk-lamp"), gh=gh, owner=ORG, key_path=key, visibility="public",
                      sleep=lambda _s: None)
        assert result.created_repo and not result.private and result.sig_url and result.signed_by == "e2e-maker"
        assert result.listed_now is True, result.catalog_note
        assert result.mrbot_url == f"{fake.base('web')}/{ORG}/desk-lamp/releases/download/v0.1.0/desk-lamp-0.1.0.mrbot"
        repo = api(fake, f"/repos/{ORG}/desk-lamp", token=MAKER)[2]
        assert repo["private"] is False and repo["owner"]["type"] == "Organization"
        assert repo["topics"] == ["monorobot-app"]                          # how My apps finds it
        release = gh.get_release_by_tag(ORG, "desk-lamp", "v0.1.0")
        assert release is not None and release["author"]["login"] == "e2e-maker"
        assert sorted(a["name"] for a in release["assets"]) == ["desk-lamp-0.1.0.mrbot", "desk-lamp-0.1.0.mrbot.sig"]
        listed = store_call(fake, "/v1/catalog")[2]["apps"]["convex-robotics/desk-lamp"]["versions"]["0.1.0"]
        assert listed["signed_by"] == "e2e-maker" and listed["sha256"] == result.sha256 and "private" not in listed

        # A version is released once: pushing it again uploads nothing and the store says it lists it already.
        again = push(_app_folder(tmp_path / "again", "desk-lamp"), gh=gh, owner=ORG, key_path=key,
                     sleep=lambda _s: None)
        assert not again.uploaded and again.sha256 == result.sha256 and again.listed_now is True

        removed = remove("convex-robotics/desk-lamp", gh=gh, delete_release=True, sleep=lambda _s: None)
        assert removed.removed_now and removed.deleted_releases == ["v0.1.0"]
        assert "convex-robotics/desk-lamp" not in store_call(fake, "/v1/catalog")[2]["apps"]
        assert gh.get_release_by_tag(ORG, "desk-lamp", "v0.1.0") is None
        calls = [c for c in fake.server.calls if c["area"] == "store"]
        assert calls and all("gho_" not in c["path"] for c in calls)
        assert {c["auth"] for c in calls if c["path"].startswith("/v1/listings")} == {"session:e2e-maker"}
