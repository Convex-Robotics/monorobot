"""Store flows (push, publish, pull, CLI) for apps whose weights are referenced on the Hugging Face Hub."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from monorobot.cli.init import init_project
from monorobot.cli.main import app
from monorobot.store.auth import Credentials
from monorobot.store.errors import StoreError
from monorobot.store.publish import publish
from monorobot.store.pull import pull
from monorobot.store.push import push

from .hub_helpers import fake_hub  # noqa: F401 — fixture
from .store_api_fake import FakeStore, listing_store  # noqa: F401
from .store_helpers import FakeGitHub, local_server, make_ed25519_key, requires_sshsig  # noqa: F401

MODEL = bytes(range(256)) * 2048           # 512 KiB
runner = CliRunner()

pytestmark = requires_sshsig


@pytest.fixture
def gh(local_server, listing_store: FakeStore, tmp_path: Path) -> FakeGitHub:  # noqa: F811
    fake = FakeGitHub(local_server, login="wizard")
    fake.store = listing_store  # type: ignore[attr-defined]
    (tmp_path / "keys").mkdir()
    key, pub = make_ed25519_key(tmp_path / "keys", "monorobot_ed25519")
    fake.keys["wizard"] = [pub]
    fake.signing_key = key  # type: ignore[attr-defined]
    return fake


def _project(tmp_path: Path, ref: str = "hf://acme/act/model.safetensors", name: str = "weights_app") -> Path:
    project = init_project(name, parent=tmp_path / "src")
    py = project / "pyproject.toml"
    py.write_text(py.read_text() + f'\n[tool.monorobot.weights]\n"weights/model.safetensors" = "{ref}"\n')
    return project


def _push(gh: FakeGitHub, source: Path, **kw):
    kw.setdefault("visibility", "public")
    kw.setdefault("key_path", gh.signing_key)  # type: ignore[attr-defined]
    return push(source, gh=gh, sleep=lambda _s: None, **kw)


def _token_file(tmp_path: Path) -> Path:
    path = tmp_path / ".hf" / "token"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("hf_test")
    return path


def _github_mutations(gh: FakeGitHub) -> list[str]:
    return [c for c in gh.calls if c.startswith(("create_repo", "create_org_repo", "create_release", "upload_asset",
                                                 "set_repo_visibility"))]


def test_public_push_with_public_weights(fake_hub, gh: FakeGitHub, tmp_path: Path) -> None:  # noqa: F811
    fake_hub.add_file("acme/act", "model.safetensors", MODEL)
    result = _push(gh, _project(tmp_path), catalog=False)
    assert result.uploaded and not result.warnings
    # The checked request was anonymous, like a stranger's install.
    assert any("Authorization" not in h for m, _p, h in fake_hub.requests if m == "HEAD")


def test_public_push_with_private_weights_is_refused_before_github_changes(
    fake_hub, gh: FakeGitHub, tmp_path: Path,  # noqa: F811
) -> None:
    fake_hub.add_file("acme/secret", "model.safetensors", MODEL, private=True)
    _token_file(tmp_path)                          # the developer can build: they have access
    message = "would be public, but weights/model.safetensors comes from acme/secret"
    with pytest.raises(StoreError, match=message) as exc:
        _push(gh, _project(tmp_path, "hf://acme/secret/model.safetensors"))
    assert "monorobot push --private" in str(exc.value) and "Nothing was published" in str(exc.value)
    assert _github_mutations(gh) == []


def test_dry_run_reports_private_weights_too(fake_hub, gh: FakeGitHub, tmp_path: Path) -> None:  # noqa: F811
    fake_hub.add_file("acme/secret", "model.safetensors", MODEL, private=True)
    _token_file(tmp_path)
    with pytest.raises(StoreError, match="private or missing Hugging Face repo"):
        _push(gh, _project(tmp_path, "hf://acme/secret/model.safetensors"), dry_run=True)


def test_private_app_with_private_weights_warns_about_collaborators(
    fake_hub, gh: FakeGitHub, tmp_path: Path,  # noqa: F811
) -> None:
    fake_hub.add_file("acme/secret", "model.safetensors", MODEL, private=True)
    _token_file(tmp_path)
    result = _push(gh, _project(tmp_path, "hf://acme/secret/model.safetensors"), visibility="private")
    assert result.private and any("collaborators also need access" in w for w in result.warnings)


def test_gated_weights_are_a_warning(fake_hub, gh: FakeGitHub, tmp_path: Path) -> None:  # noqa: F811
    fake_hub.add_file("acme/gated", "model.safetensors", MODEL, gated=True)
    _token_file(tmp_path)
    result = _push(gh, _project(tmp_path, "hf://acme/gated/model.safetensors"), catalog=False)
    assert any("gated" in w for w in result.warnings)


def test_publish_checks_weights_before_making_the_repo_public(fake_hub, gh: FakeGitHub, tmp_path: Path) -> None:  # noqa: F811
    fake_hub.add_file("acme/secret", "model.safetensors", MODEL, private=True)
    _token_file(tmp_path)
    _push(gh, _project(tmp_path, "hf://acme/secret/model.safetensors"), visibility="private")
    with pytest.raises(StoreError, match="private or missing Hugging Face repo"):
        publish("wizard/weights_app", gh=gh, make_public=True, sleep=lambda _s: None)
    assert gh.repos[("wizard", "weights_app")]["private"] is True
    assert not any(c.startswith("set_repo_visibility") for c in gh.calls)
    fake_hub.repos[("model", "acme/secret")].private = False         # the owner made the model public
    result = publish("wizard/weights_app", gh=gh, make_public=True,
                     sleep=lambda _s: None)
    assert result.made_public


def test_publish_refusal_says_the_app_would_become_public(fake_hub, gh: FakeGitHub, tmp_path: Path) -> None:  # noqa: F811
    fake_hub.add_file("acme/secret", "model.safetensors", MODEL, private=True)
    _token_file(tmp_path)
    _push(gh, _project(tmp_path, "hf://acme/secret/model.safetensors"), visibility="private")
    with pytest.raises(StoreError, match="wizard/weights_app would become public, but"):
        publish("wizard/weights_app", gh=gh, make_public=True, sleep=lambda _s: None)


def test_pushing_a_prebuilt_package_with_a_big_bundled_weight_warns(
    gh: FakeGitHub, tmp_path: Path, monkeypatch,
) -> None:
    from monorobot.packaging import build as build_module
    from monorobot.packaging.build import build_mrbot
    from monorobot.store import push as push_module

    project = init_project("big_app", parent=tmp_path / "src")
    (project / "weights").mkdir()
    (project / "weights" / "policy.pt").write_bytes(b"\x01" * 4096)
    tarball = build_mrbot(project, author_handle="wizard")
    monkeypatch.setattr(build_module, "LARGE_BUNDLED_WEIGHT_BYTES", 1024)
    monkeypatch.setattr(push_module, "LARGE_BUNDLED_WEIGHT_BYTES", 1024)
    lines: list[str] = []
    _push(gh, tarball, catalog=False, log=lines.append)
    assert any(line.startswith("warning: weights/policy.pt is") and "hf upload" in line for line in lines)


def test_pull_installs_referenced_weights_and_reinstalls_from_the_cache(
    fake_hub, gh: FakeGitHub, tmp_path: Path,  # noqa: F811
) -> None:
    fake_hub.add_file("acme/act", "model.safetensors", MODEL)
    _push(gh, _project(tmp_path), catalog=False)
    fake_hub.requests.clear()
    fake_hub.cdn.requests.clear()

    staged = pull("wizard/weights_app", gh=gh, apps_root=tmp_path / "apps", cache_dir=tmp_path / "cache",
                  install=False)
    assert staged.manifest.remote_weights and fake_hub.requests == [] and fake_hub.cdn.requests == []

    progress: list[int] = []
    result = pull("wizard/weights_app", gh=gh, apps_root=tmp_path / "apps", cache_dir=tmp_path / "cache",
                  progress=lambda d, _t: progress.append(d))
    assert (result.installed_to / "weights" / "model.safetensors").read_bytes() == MODEL
    assert progress
    fake_hub.requests.clear()
    pull("wizard/weights_app", gh=gh, apps_root=tmp_path / "apps", cache_dir=tmp_path / "cache",
         force=True)
    assert fake_hub.requests == []                      # reinstall straight from the cache


@pytest.fixture
def cli(gh: FakeGitHub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeGitHub:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("MONOROBOT_HOME", str(home / ".monorobot"))
    for var in ("MONOROBOT_GITHUB_TOKEN", "MONOROBOT_SIGNING_KEY", "GITHUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    gh.creds = Credentials("fake-token", "wizard", "token", signing_key=gh.signing_key,  # type: ignore[attr-defined]
                           signing_key_registered=True)
    monkeypatch.setattr("monorobot.cli.store._client", lambda *, need_token: (gh, gh.creds))  # type: ignore[attr-defined]
    gh.home = home  # type: ignore[attr-defined]
    return gh


def test_cli_build_lists_the_referenced_weight(fake_hub, tmp_path: Path) -> None:  # noqa: F811
    fake_hub.add_file("acme/act", "model.safetensors", MODEL)
    result = runner.invoke(app, ["build", str(_project(tmp_path))])
    assert result.exit_code == 0, result.output
    assert "weights/model.safetensors ← hf://acme/act@" in result.output
    assert "no local copy" in result.output and "not in the package" in result.output


def test_cli_pull_shows_weights_and_no_install_prefetches(fake_hub, cli: FakeGitHub, tmp_path: Path) -> None:  # noqa: F811
    fake_hub.add_file("acme/act", "model.safetensors", MODEL)
    pushed = runner.invoke(app, ["store", "push", "--public", "--no-catalog", str(_project(tmp_path))])
    assert pushed.exit_code == 0, pushed.output

    staged = runner.invoke(app, ["pull", "wizard/weights_app", "--no-install"])
    assert staged.exit_code == 0, staged.output
    assert re.search(r"weights\s+1 file from huggingface.co", staged.output)
    assert "weights included, so installing works offline" in staged.output

    tarball = next((cli.home / ".monorobot" / "cache" / "mrbot").rglob("*.mrbot"))  # type: ignore[attr-defined]
    fake_hub.cdn.requests.clear()
    installed = runner.invoke(app, ["install", str(tarball)])
    assert installed.exit_code == 0, installed.output
    assert "1 already downloaded" in installed.output
    assert "1 from Hugging Face, shared and read-only" in installed.output
    assert [r for r in fake_hub.cdn.requests if r[1].get("Range") != "bytes=0-0"] == []


def test_cli_install_failure_is_one_line(fake_hub, cli: FakeGitHub, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    fake_hub.add_file("acme/act", "model.safetensors", MODEL)
    pushed = runner.invoke(app, ["store", "push", "--public", "--no-catalog", str(_project(tmp_path))])
    assert pushed.exit_code == 0, pushed.output
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")            # Hugging Face unreachable
    result = runner.invoke(app, ["pull", "wizard/weights_app", "--yes"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)                     # no traceback
    errors = [line for line in result.output.splitlines() if line.startswith("error:")]
    assert len(errors) == 1 and "can't be reached. Nothing was changed" in errors[0]
    assert not (cli.home / ".monorobot" / "apps" / "weights_app").exists()  # type: ignore[attr-defined]
