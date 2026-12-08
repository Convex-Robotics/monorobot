"""Private apps: pushed unlisted, made public with ``store publish``, and pulled through GitHub's API when the
store's catalog lists a version as private (as older engines listed them while the store was private).

FakeGitHub answers the release asset API from the local server (``serve_asset_api``), so the real client's
redirect handling runs: the token goes to the API URL only, never to the short-lived link it redirects to.
"""

from __future__ import annotations

import itertools
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from monorobot.packaging.install import read_manifest
from monorobot.serve.errors import api_error_for
from monorobot.store.auth import Credentials
from monorobot.store.catalog import Catalog
from monorobot.store.errors import AppPrivate, AuthError, IntegrityError, PushError, UnsignedError, VerifyError
from monorobot.store.publish import publish
from monorobot.store.pull import listed_private, refuse_private
from monorobot.store.push import catalog_version_entry
from monorobot.store.storeapi import listing_body

from .store_api_fake import FakeStore, listing_store  # noqa: F401
from .store_helpers import FakeGitHub, local_server, make_ed25519_key, requires_sshsig  # noqa: F401
from .test_store_push_pull import _listed, _project, _pull, _push, _set_version, store_of

pytestmark = requires_sshsig

PRIVATE_ASSET = Path("_private/wizard/demo_app/releases/download/v0.1.0/demo_app-0.1.0.mrbot")


@pytest.fixture
def gh(local_server, listing_store: FakeStore, tmp_path: Path) -> FakeGitHub:  # noqa: F811
    fake = FakeGitHub(local_server, login="wizard")
    fake.store = listing_store  # type: ignore[attr-defined]
    fake.serve_asset_api()
    (tmp_path / "keys").mkdir()
    key, pub = make_ed25519_key(tmp_path / "keys", "monorobot_ed25519")
    fake.keys["wizard"] = [pub]
    fake.signing_key = key  # type: ignore[attr-defined]
    return fake


def _header(headers: dict[str, str], name: str) -> str | None:
    return next((v for k, v in headers.items() if k.lower() == name.lower()), None)


def _list_privately(gh: FakeGitHub, result, project: Path) -> Catalog:
    """List the version ``result`` pushed (unlisted) as a private listing, as older engines did; the store's catalog."""
    manifest = read_manifest(project / "dist" / f"{result.name}-{result.version}.mrbot")
    entry = catalog_version_entry(
        manifest, mrbot_url=result.mrbot_url, sig_url=result.sig_url, sha256=result.sha256, size=result.size,
        signed_by=result.signed_by, private=True, published_at="2026-10-05T00:00:00+00:00",
    )
    store_of(gh)._list(listing_body(
        f"{result.handle}/{result.name}", result.version, entry, description=manifest.description,
        robots=list(manifest.compat.robots), repo=result.repo_url,
    ))
    return store_of(gh).listed()


def _push_private_listed(gh: FakeGitHub, project: Path):
    result = _push(gh, project, visibility="private")
    assert result.listed is False
    return result, _list_privately(gh, result, project)


def _listed_private_app(gh: FakeGitHub, tmp_path: Path, version: str = "0.1.0"):
    return _push_private_listed(gh, _project(tmp_path, version=version))[0]


def _clock_a_second_per_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """Push's clock moves on a second each time push reads it, so no two pushes list the same time."""
    reads = itertools.count()
    start = datetime(2026, 10, 5, tzinfo=UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return (start + timedelta(seconds=next(reads))).astimezone(tz)

    monkeypatch.setattr("monorobot.store.push.datetime", Clock)


def test_a_private_app_stays_unlisted(gh: FakeGitHub, tmp_path: Path) -> None:
    result = _push(gh, _project(tmp_path), visibility="private")
    assert result.private is True and result.listed is False
    assert store_of(gh).listing_calls() == []


def test_push_reports_its_steps(gh: FakeGitHub, tmp_path: Path) -> None:
    steps: list[str] = []
    listed = _push(gh, _project(tmp_path), visibility="public", on_step=steps.append)
    assert steps == ["pack", "release", "upload", "list"] and listed.listed is True

    steps.clear()
    shared = _push(gh, _project(tmp_path / "b", name="other_app"), visibility="private", on_step=steps.append)
    assert steps == ["pack", "release", "upload", "share"] and shared.listed is False

    steps.clear()
    _push(gh, _project(tmp_path / "c", name="third_app"), visibility="public", dry_run=True, on_step=steps.append)
    assert steps == ["pack", "release"]


def test_a_version_already_listed_reads_as_listed(
    gh: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clock_a_second_per_read(monkeypatch)       # the second push comes a second later: a listed time stays
    project = _project(tmp_path)
    _listed(gh, _push(gh, project, visibility="public"))
    again = _push(gh, project, visibility="public")   # released already: only the listing is refreshed
    assert again.uploaded is False and again.listed is True and again.listed_now is True


def test_new_version_only_refuses_a_released_version(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    _push(gh, project, visibility="private")
    uploads = [c for c in gh.calls if c.startswith("upload_asset")]
    with pytest.raises(PushError, match="already released") as caught:
        _push(gh, project, visibility="private", new_version_only=True)
    assert caught.value.reason == "already_published"
    assert [c for c in gh.calls if c.startswith("upload_asset")] == uploads
    assert _push(gh, project, visibility="private").uploaded is False   # without it


def test_make_public_lists_the_latest_version(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    _push(gh, project, visibility="private")
    _set_version(project, "0.2.0")
    _push(gh, project, visibility="private")

    steps: list[str] = []
    result = publish("wizard/demo_app", gh=gh, make_public=True, sleep=lambda _s: None, on_step=steps.append)
    assert steps == ["repo", "catalog"] and result.made_public is True
    entry = _listed(gh, result).get("wizard/demo_app")
    assert entry is not None and sorted(entry.versions) == ["0.2.0"]
    assert "private" not in entry.versions["0.2.0"].extra
    assert gh.repos[("wizard", "demo_app")]["private"] is False


def test_make_public_of_an_unsigned_release_says_not_signed(gh: FakeGitHub, tmp_path: Path) -> None:
    _push(gh, _project(tmp_path), visibility="private", sign=False)
    with pytest.raises(UnsignedError):
        publish("wizard/demo_app", gh=gh, make_public=True, sleep=lambda _s: None)
    assert gh.repos[("wizard", "demo_app")]["private"] is True


def test_a_listed_private_app_downloads_through_the_api_with_the_token(gh: FakeGitHub, tmp_path: Path) -> None:
    pushed = _listed_private_app(gh, tmp_path)
    gh.server.requests.clear()

    pulled = _pull(gh, "wizard/demo_app", tmp_path)
    assert pulled.source == "catalog" and pulled.private is True
    assert pulled.sha256 == pushed.sha256
    assert pulled.signed is True and "Good" in pulled.signature_note
    assert pulled.installed_to is not None and (pulled.installed_to / "main.py").is_file()

    api = [(p, h) for p, h in gh.server.requests if p.startswith("/api/")]
    assert sorted(p.rsplit("/", 1)[0] for p, _ in api) == ["/api/repos/wizard/demo_app/releases/assets"] * 2
    assert all(_header(h, "Authorization") == "Bearer fake-token" for _, h in api)
    assert all(_header(h, "Accept") == "application/octet-stream" for _, h in api)
    others = [(p, h) for p, h in gh.server.requests if not p.startswith("/api/")]
    assert any(p.startswith(f"/{PRIVATE_ASSET.as_posix()}?sig=") for p, _ in others)   # the redirect target
    assert all(_header(h, "Authorization") is None for _, h in others)
    assert not any(p.startswith("/wizard/") for p, _ in others)   # never the public URL


def test_the_catalog_sha_still_pins_a_private_download(gh: FakeGitHub, tmp_path: Path) -> None:
    _listed_private_app(gh, tmp_path)
    served = gh.server.root / PRIVATE_ASSET
    served.write_bytes(served.read_bytes() + b"\x00")
    with pytest.raises(IntegrityError):
        _pull(gh, "wizard/demo_app", tmp_path)
    assert not (tmp_path / "apps" / "demo_app").exists()


def test_a_private_release_without_its_listed_signature_is_refused(gh: FakeGitHub, tmp_path: Path) -> None:
    _listed_private_app(gh, tmp_path)
    release = gh.get_release_by_tag("wizard", "demo_app", "v0.1.0")
    assert release is not None
    release["assets"] = [a for a in release["assets"] if not a["name"].endswith(".sig")]
    with pytest.raises(VerifyError, match="listed as signed but its signature file is missing"):
        _pull(gh, "wizard/demo_app", tmp_path)
    assert not gh.server.requests_for(".mrbot")


def test_signed_out_a_listed_private_app_asks_to_sign_in(gh: FakeGitHub, tmp_path: Path) -> None:
    _listed_private_app(gh, tmp_path)
    gh.token = None
    gh.server.requests.clear()
    with pytest.raises(AppPrivate, match=r"^wizard/demo_app is private\. Only people its maker invited on GitHub"):
        _pull(gh, "wizard/demo_app", tmp_path / "stranger")
    assert isinstance(AppPrivate("x"), AuthError)
    assert api_error_for(AppPrivate("x")).to_dict()["error"]["code"] == "app_private"
    assert not any(p.startswith("/api/") for p, _ in gh.server.requests)   # signed out: no API call
    assert not gh.server.requests_for(".mrbot") and not gh.server.requests_for(".sig")   # nothing downloaded
    assert not (tmp_path / "stranger" / "apps" / "demo_app").exists()


def test_signed_out_every_version_of_a_private_app_is_refused(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    _push_private_listed(gh, project)
    _set_version(project, "0.2.0")
    _push_private_listed(gh, project)
    gh.token = None
    gh.server.requests.clear()
    for ref in ("wizard/demo_app@0.1.0", "wizard/demo_app@0.2.0", "wizard/demo_app@9.9.9"):
        with pytest.raises(AppPrivate):
            _pull(gh, ref, tmp_path / "stranger", install=False)
    assert gh.server.requests == []


def test_signed_out_an_older_version_still_marked_private_installs_once_the_latest_is_public(
    gh: FakeGitHub, tmp_path: Path,
) -> None:
    """The latest listed version decides: after the app went public, 0.1.0's flag doesn't count."""
    project = _project(tmp_path)
    _push_private_listed(gh, project)
    gh.set_repo_visibility("wizard", "demo_app", private=False)
    _set_version(project, "0.2.0")
    catalog = _listed(gh, _push(gh, project, visibility="public"))
    versions = catalog.get("wizard/demo_app").versions   # type: ignore[union-attr]
    assert (versions["0.1.0"].private, versions["0.2.0"].private) == (True, None)

    gh.token = None
    older = _pull(gh, "wizard/demo_app@0.1.0", tmp_path / "stranger")
    assert (older.manifest.version, older.private, older.signed) == ("0.1.0", False, True)
    assert _pull(gh, "wizard/demo_app", tmp_path / "other").manifest.version == "0.2.0"


def test_with_a_token_a_listed_private_app_installs_as_before(gh: FakeGitHub, tmp_path: Path) -> None:
    _listed_private_app(gh, tmp_path)
    pulled = _pull(gh, "wizard/demo_app@0.1.0", tmp_path)
    assert pulled.private is True and pulled.installed_to is not None


def test_listed_private_reads_the_latest_listed_version(gh: FakeGitHub, tmp_path: Path) -> None:
    project = _project(tmp_path)
    catalog = _push_private_listed(gh, project)[1]
    entry = catalog.get("wizard/demo_app")
    assert entry is not None and listed_private(entry) is True
    refuse_private(entry, token="a-token")   # signed in: nothing to refuse
    with pytest.raises(AppPrivate):
        refuse_private(entry, token=None)
    entry.versions["0.1.0"].extra.pop("private")
    assert listed_private(entry) is False
    refuse_private(entry, token=None)   # a public app: nothing to refuse


def test_pull_reports_its_steps_in_order(gh: FakeGitHub, tmp_path: Path) -> None:
    _listed_private_app(gh, tmp_path)
    steps: list[str] = []
    _pull(gh, "wizard/demo_app", tmp_path, install=False, on_step=steps.append)
    assert steps == ["download", "verify"]


@pytest.fixture
def cli(gh: FakeGitHub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeGitHub:
    creds = Credentials("fake-token", "wizard", "token", signing_key=gh.signing_key,  # type: ignore[attr-defined]
                        signing_key_registered=True)
    monkeypatch.setattr("monorobot.cli.store._client", lambda *, need_token: (gh, creds))
    return gh


def test_cli_push_has_no_list_option_any_more(cli: FakeGitHub, tmp_path: Path) -> None:
    from monorobot.cli.main import app

    project = _project(tmp_path)
    for command in (["push"], ["store", "push"]):
        result = CliRunner().invoke(app, [*command, "--private", "--list", str(project)])
        assert result.exit_code == 2, result.output
        assert "No such option: --list" in result.output
    assert cli.calls == [] and not (project / "dist").exists()


def test_cli_push_no_list_and_its_old_name_release_without_listing(cli: FakeGitHub, tmp_path: Path) -> None:
    from monorobot.cli.main import app

    project = _project(tmp_path)
    for flag, version in (("--no-list", "0.1.0"), ("--no-catalog", "0.2.0")):
        _set_version(project, version)
        result = CliRunner().invoke(app, ["push", "--public", flag, "--wait", str(project)])
        assert result.exit_code == 0, result.output
        assert "not listed in the store (--no-list)" in result.output
    assert store_of(cli).listing_calls() == []
    assert {r["tag_name"] for r in cli.releases[("wizard", "demo_app")]} == {"v0.1.0", "v0.2.0"}
    help_text = CliRunner().invoke(app, ["push", "--help"]).output
    assert "--no-list" in help_text and "--no-catalog" not in help_text and "--wait" not in help_text
