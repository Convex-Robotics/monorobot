"""``store/peek.py``: a package's manifest from one ranged read of its first 64 KB.

The packages are real ``.mrbot`` files built from the app template and served by the
Range-capable local server, so the bytes are what ``build`` writes and GitHub serves.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import os
import socket
import tarfile
from pathlib import Path

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import read_manifest
from monorobot.store.catalog import VersionEntry
from monorobot.store.peek import (
    PEEK_BYTES,
    PeekError,
    fetch_prefix,
    listed_manifest,
    manifest_from_bytes,
    manifest_from_prefix,
)

from .store_helpers import FakeGitHub, LocalServer, local_server  # noqa: F401

ASSET = "acme/pick/releases/download/v0.1.0/pick-0.1.0.mrbot"


def _header(headers: dict[str, str], name: str) -> str | None:
    return next((v for k, v in headers.items() if k.lower() == name.lower()), None)


def _package(tmp_path: Path, *, name: str = "pick", noise: int = 200_000) -> Path:
    """A built package bigger than one peek: the template app plus ``noise`` random bytes."""
    project = init_project(name, parent=tmp_path / "src")
    (project / "weights").mkdir()
    (project / "weights" / "noise.bin").write_bytes(os.urandom(noise))
    return build_mrbot(project, author_handle="acme")


def _serve(server: LocalServer, tarball: Path, rel: str = ASSET) -> str:
    dest = server.root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(tarball.read_bytes())
    return f"{server.url}/{rel}"


def _tar_gz(*members: tuple[str, bytes]) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def _manifest_json(**extra: object) -> bytes:
    return json.dumps({"schema": "monorobot/1.0", "name": "pick", "version": "0.1.0", **extra}).encode()


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_a_built_package_gives_its_manifest_from_one_ranged_read(local_server: LocalServer, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(tmp_path)
    assert tarball.stat().st_size > PEEK_BYTES
    url = _serve(local_server, tarball)

    manifest = manifest_from_prefix(url)

    assert manifest == read_manifest(tarball)
    requests = local_server.requests_for("pick-0.1.0.mrbot")
    assert len(requests) == 1
    assert _header(requests[0][1], "Range") == "bytes=0-65535"
    assert _header(requests[0][1], "Authorization") is None


def test_at_most_64_kb_are_read_even_when_the_server_ignores_the_range(
    local_server: LocalServer, tmp_path: Path,  # noqa: F811
) -> None:
    tarball = _package(tmp_path)
    url = _serve(local_server, tarball)
    local_server.support_ranges = False   # answers 200 with the whole file

    data = fetch_prefix(url)

    assert data == tarball.read_bytes()[:PEEK_BYTES]
    assert manifest_from_bytes(data) == read_manifest(tarball)
    assert len(local_server.requests_for("pick-0.1.0.mrbot")) == 1


def test_a_small_package_is_read_whole(local_server: LocalServer, tmp_path: Path) -> None:  # noqa: F811
    tarball = _package(tmp_path, noise=10)
    assert tarball.stat().st_size < PEEK_BYTES
    url = _serve(local_server, tarball)
    assert fetch_prefix(url) == tarball.read_bytes()
    assert manifest_from_prefix(url).name == "pick"


@pytest.mark.parametrize("status", [404, 403, 500])
def test_an_http_error_is_a_peek_error(local_server: LocalServer, status: int) -> None:  # noqa: F811
    local_server.canned[f"/{ASSET}"] = (status, {}, b"nope")
    with pytest.raises(PeekError, match=f"HTTP {status}"):
        manifest_from_prefix(f"{local_server.url}/{ASSET}")


def test_an_unreachable_host_is_a_peek_error() -> None:
    with pytest.raises(PeekError, match="cannot reach"):
        fetch_prefix(f"http://127.0.0.1:{_closed_port()}/{ASSET}", timeout=2.0)


def test_a_presigned_query_never_shows_in_the_error(local_server: LocalServer) -> None:  # noqa: F811
    local_server.canned[f"/{ASSET}"] = (403, {}, b"")
    with pytest.raises(PeekError) as caught:
        fetch_prefix(f"{local_server.url}/{ASSET}?X-Amz-Signature=secret")
    assert "secret" not in str(caught.value)


def test_a_package_that_does_not_start_with_the_manifest_is_refused() -> None:
    data = _tar_gz(("main.py", b"print('hi')\n"), ("manifest.json", _manifest_json()))
    with pytest.raises(PeekError, match="starts with 'main.py'"):
        manifest_from_bytes(data)


def test_the_first_member_must_be_a_file() -> None:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        info = tarfile.TarInfo("manifest.json")
        info.type = tarfile.DIRTYPE
        tar.addfile(info)
    with pytest.raises(PeekError, match="not a regular file"):
        manifest_from_bytes(out.getvalue())


def test_a_manifest_that_does_not_fit_in_the_first_bytes_is_refused() -> None:
    # Random text barely compresses, so this manifest reaches past the first 64 KB.
    filler = base64.b64encode(os.urandom(150_000)).decode()
    data = _tar_gz(("manifest.json", _manifest_json(description=filler)))
    assert len(data) > PEEK_BYTES
    with pytest.raises(PeekError):
        manifest_from_bytes(data[:PEEK_BYTES])
    assert manifest_from_bytes(data).description == filler


def test_a_manifest_monorobot_would_refuse_is_refused() -> None:
    data = _tar_gz(("manifest.json", _manifest_json(schema="monorobot/9.0")))
    with pytest.raises(PeekError, match="can't be read"):
        manifest_from_bytes(data)


@pytest.mark.parametrize("data", [
    b"",
    b"not gzip at all",
    gzip.compress(b""),
    gzip.compress(b"\x00" * 1024),     # an empty tar
    gzip.compress(b"x" * 600),         # not a tar header
])
def test_bytes_that_are_not_a_package_are_refused(data: bytes) -> None:
    with pytest.raises(PeekError):
        manifest_from_bytes(data)


def _entry(mrbot_url: str, version: str = "0.1.0") -> VersionEntry:
    return VersionEntry(version=version, mrbot_url=mrbot_url, sha256="b" * 64, size=1)


def _release(gh: FakeGitHub, tarball: Path, *, private: bool) -> dict:
    gh.add_repo("acme", "pick", private=private)
    release = gh.create_release("acme", "pick", tag="v0.1.0", name="v0.1.0", body="")
    return gh.upload_release_asset("acme", "pick", release["id"], tarball)


def test_a_public_listing_is_read_from_its_url_with_no_token(local_server: LocalServer, tmp_path: Path) -> None:  # noqa: F811
    gh = FakeGitHub(local_server)
    asset = _release(gh, _package(tmp_path), private=False)

    manifest = listed_manifest(gh, "acme", "pick", _entry(asset["browser_download_url"]))

    assert (manifest.name, manifest.version) == ("pick", "0.1.0")
    (path, headers), = local_server.requests_for("pick-0.1.0.mrbot")
    assert _header(headers, "Range") == "bytes=0-65535"
    assert _header(headers, "Authorization") is None


def test_signed_out_a_listing_is_read_without_asking_github_anything(
    local_server: LocalServer, tmp_path: Path,  # noqa: F811
) -> None:
    gh = FakeGitHub(local_server)
    asset = _release(gh, _package(tmp_path), private=False)
    gh.token = None
    gh.calls.clear()
    assert listed_manifest(gh, "acme", "pick", _entry(asset["browser_download_url"])).name == "pick"
    assert gh.calls == []


def test_a_private_listing_is_read_through_the_api_and_the_link_gets_no_token(
    local_server: LocalServer, tmp_path: Path,  # noqa: F811
) -> None:
    gh = FakeGitHub(local_server)
    gh.serve_asset_api()
    asset = _release(gh, _package(tmp_path), private=True)

    manifest = listed_manifest(gh, "acme", "pick", _entry(asset["browser_download_url"]))

    assert manifest.name == "pick"
    api = [(p, h) for p, h in local_server.requests if p.startswith("/api/repos/")]
    assert len(api) == 1
    assert _header(api[0][1], "Authorization") == f"Bearer {gh.token}"
    assert _header(api[0][1], "Accept") == "application/octet-stream"
    (path, headers), = [(p, h) for p, h in local_server.requests if p.startswith("/_private/")]
    assert _header(headers, "Range") == "bytes=0-65535"
    assert _header(headers, "Authorization") is None


def test_a_private_listing_signed_out_is_a_peek_error(local_server: LocalServer, tmp_path: Path) -> None:  # noqa: F811
    gh = FakeGitHub(local_server)
    gh.serve_asset_api()
    asset = _release(gh, _package(tmp_path), private=True)
    gh.token = None
    with pytest.raises(PeekError, match="HTTP 404"):   # GitHub hides the asset from strangers
        listed_manifest(gh, "acme", "pick", _entry(asset["browser_download_url"]))


def test_a_listing_whose_release_is_gone_is_a_peek_error(local_server: LocalServer, tmp_path: Path) -> None:  # noqa: F811
    gh = FakeGitHub(local_server)
    gh.add_repo("acme", "pick", private=True)
    url = f"{local_server.url}/{ASSET}"
    with pytest.raises(PeekError, match="cannot find the package"):
        listed_manifest(gh, "acme", "pick", _entry(url))


@pytest.mark.parametrize("url", [
    "https://example.test/acme/pick/releases/download/v0.1.0/pick-0.1.0.mrbot",   # another host
    "{base}/zed/pick/releases/download/v0.1.0/pick-0.1.0.mrbot",                  # another maker's repo
    "{base}/acme/pick/raw/main/pick-0.1.0.mrbot",                                  # not a release asset
])
def test_a_url_that_is_not_the_apps_own_release_asset_is_never_fetched(
    local_server: LocalServer, url: str,  # noqa: F811
) -> None:
    gh = FakeGitHub(local_server)
    gh.add_repo("acme", "pick")
    with pytest.raises(PeekError, match="not a release asset"):
        listed_manifest(gh, "acme", "pick", _entry(url.format(base=local_server.url)))
    assert local_server.requests == []
    assert gh.calls == []
