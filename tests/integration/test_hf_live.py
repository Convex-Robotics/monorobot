"""Opt-in checks against the real Hugging Face Hub, run with ``MONOROBOT_LIVE_HF=1``.

Read-only and anonymous; downloads about 0.5 MB. They catch Hub and CDN behaviour a fake cannot model:
Xet-backed redirects, signed CDN links, Range support, renamed repos.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.parse
from pathlib import Path

import pytest

from monorobot.cli.init import init_project
from monorobot.packaging.build import build_mrbot
from monorobot.packaging.install import install_mrbot
from monorobot.packaging.remote import parse_reference
from monorobot.store import hub
from monorobot.store.download import download

pytestmark = pytest.mark.skipif(
    os.environ.get("MONOROBOT_LIVE_HF") != "1", reason="set MONOROBOT_LIVE_HF=1 to talk to huggingface.co",
)

# A tiny public test model; pytorch_model.bin (540 KB) is LFS on Xet storage.
REF = "hf://hf-internal-testing/tiny-random-bert/pytorch_model.bin"


@pytest.fixture(autouse=True)
def _real_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_ENDPOINT", raising=False)     # conftest points it at a closed port


def test_resolve_a_real_xet_backed_file() -> None:
    res = hub.resolve(parse_reference(REF))
    assert len(res.commit) == 40 and res.sha256 is not None and res.size and res.size > 100_000
    assert not res.direct
    host = urllib.parse.urlsplit(res.download_url).hostname or ""
    assert host and host != "huggingface.co"             # a CDN, reached without our (absent) token


def test_build_and_install_from_the_real_hub(tmp_path: Path) -> None:
    project = init_project("live_app", parent=tmp_path / "src")
    py = project / "pyproject.toml"
    py.write_text(py.read_text() + f'\n[tool.monorobot.weights]\n"weights/bert.bin" = "{REF}"\n')
    lines: list[str] = []
    tarball = build_mrbot(project, log=lines.append)
    dest, manifest = install_mrbot(tarball, apps_root=tmp_path / "apps", cache_dir=tmp_path / "cache")
    data = (dest / "weights" / "bert.bin").read_bytes()
    assert hashlib.sha256(data).hexdigest() == manifest.remote_weights[0].sha256
    assert manifest.remote_weights[0].url.startswith("https://huggingface.co/hf-internal-testing/tiny-random-bert/")


def test_ranged_resume_on_the_real_cdn(tmp_path: Path) -> None:
    res = hub.resolve(parse_reference(REF))
    assert res.sha256 is not None and res.size is not None
    full = download(res.download_url, tmp_path / "full", expected_sha256=res.sha256)
    data = full.path.read_bytes()
    dest = tmp_path / "blob"
    dest.with_name("blob.part").write_bytes(data[: len(data) // 2])
    dest.with_name("blob.part.json").write_text(json.dumps({
        "url": f"sha256:{res.sha256}", "size": len(data), "etag": "", "mode": "sequential", "chunk": 0, "done": [],
    }))
    again = hub.resolve(parse_reference(REF))           # a fresh signed link
    result = download(
        again.download_url, dest, expected_sha256=res.sha256, expected_size=res.size,
        resume_key=f"sha256:{res.sha256}", content_addressed=True,
    )
    assert result.resumed is True and dest.read_bytes() == data


def test_a_renamed_repo_is_followed() -> None:
    # This repo was renamed on the Hub; config.json is a small git file (no sha256 to pin).
    res = hub.resolve(parse_reference("hf://THUDM/chatglm-6b/config.json"))
    assert res.renamed_from == "THUDM/chatglm-6b" and res.ref.repo_id.lower() != "thudm/chatglm-6b"
    assert res.git_sha1 is not None and res.sha256 is None
