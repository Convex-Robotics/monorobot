"""Unit tests for ``monorobot.packaging.remote``: Hub references, pure parsing."""

from __future__ import annotations

import pytest

from monorobot.packaging.remote import (
    HFRef,
    RemoteRefError,
    check_weight_path,
    parse_pinned_url,
    parse_reference,
    path_key,
)

COMMIT = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hf://acme/pick/model.safetensors", HFRef("model", "acme/pick", "main", "model.safetensors")),
        ("hf://acme/pick@v1.2/sub/dir/model.pt", HFRef("model", "acme/pick", "v1.2", "sub/dir/model.pt")),
        (f"hf://acme/pick@{COMMIT}/model.pt", HFRef("model", "acme/pick", COMMIT, "model.pt")),
        ("hf://models/acme/pick/model.pt", HFRef("model", "acme/pick", "main", "model.pt")),
        ("hf://datasets/acme/demos@main/data/x.parquet", HFRef("dataset", "acme/demos", "main", "data/x.parquet")),
        ("hf://acme/pick@refs/pr/12/model.pt", HFRef("model", "acme/pick", "refs/pr/12", "model.pt")),
        ("hf://acme/pick@refs/convert/parquet/x.pq", HFRef("model", "acme/pick", "refs/convert/parquet", "x.pq")),
        ("hf://acme/pick@feature%2Fv2/model.pt", HFRef("model", "acme/pick", "feature/v2", "model.pt")),
        ("  hf://acme/pick/model.pt  ", HFRef("model", "acme/pick", "main", "model.pt")),
    ],
)
def test_hf_uris(text: str, expected: HFRef) -> None:
    assert parse_reference(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "https://huggingface.co/acme/pick/resolve/main/sub/model.pt",
        "https://huggingface.co/acme/pick/blob/main/sub/model.pt",
        "https://huggingface.co/acme/pick/raw/main/sub/model.pt",
        "https://hf.co/acme/pick/resolve/main/sub/model.pt?download=true",
        "https://www.huggingface.co/acme/pick/blob/main/sub/model.pt#L3",
    ],
)
def test_pasted_links_parse_to_the_same_ref(text: str) -> None:
    assert parse_reference(text) == HFRef("model", "acme/pick", "main", "sub/model.pt")


def test_pasted_links_decode_revision_and_path() -> None:
    ref = parse_reference("https://huggingface.co/datasets/acme/demos/resolve/refs%2Fpr%2F1/my%20file.pt")
    assert ref == HFRef("dataset", "acme/demos", "refs/pr/1", "my file.pt")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("hf://acme/pick", "names a repo, not a file"),
        ("hf://acme/pick@v1", "names a repo, not a file"),
        ("hf://gpt2/model.pt", "repos always include their owner"),   # 'model.pt' read as the repo name
        ("hf://gpt2", "always written with their owner"),
        ("hf://spaces/acme/demo/app.py", "Spaces aren't supported"),
        ("hf://buckets/acme/b/x", "can't be pinned"),
        ("hf://kernels/acme/k/x", "kernel repos"),
        ("hf://acme/pick/../etc/passwd", "not a valid path segment"),
        ("hf://acme/pick//model.pt", "not a valid path segment"),
        ("hf://acme/pick/model.pt?x=1", "no query"),
        ("hf://ac--me/pick/model.pt", "not a valid Hugging Face repo name"),
        ("hf://acme/pick.git/model.pt", "not a valid Hugging Face repo name"),
        ("hf://acme/pick@refs/pr/1x/model.pt", "can't tell where the revision"),
        ("hf://acme/pick@/model.pt", "not a valid revision"),
        ("https://huggingface.co/acme/pick/tree/main/sub", "points at a folder"),
        ("https://huggingface.co/acme/pick", "link to a file"),
        ("https://example.com/acme/pick/resolve/main/x.pt", "only huggingface.co links"),
        ("https://huggingface.co:8443/acme/pick/resolve/main/x.pt", "credentials or port"),
        ("https://user@huggingface.co/acme/pick/resolve/main/x.pt", "credentials or port"),
        ("https://huggingface.co/acme/pick/resolve/main/x%zz.pt", "percent-escape"),
        ("https://huggingface.co/acme/pick/commits/main/x.pt", "/resolve/ or /blob/"),
        ("acme/pick/model.pt", "expected hf://"),
        ("s3://bucket/model.pt", "expected hf://"),
    ],
)
def test_bad_references_are_explained(text: str, message: str) -> None:
    with pytest.raises(RemoteRefError, match=message.replace("?", r"\?").replace(".", r"\.")):
        parse_reference(text)


def test_non_string_reference() -> None:
    with pytest.raises(RemoteRefError, match="got dict"):
        parse_reference({"pt": "x"})


def test_canonical_url_round_trips() -> None:
    ref = HFRef("model", "acme/pick", COMMIT, "sub dir/model+v1.pt")
    url = ref.url
    assert url == f"https://huggingface.co/acme/pick/resolve/{COMMIT}/sub%20dir/model%2Bv1.pt"
    assert parse_pinned_url(url) == ref
    dataset = HFRef("dataset", "acme/demos", COMMIT, "x.parquet")
    assert parse_pinned_url(dataset.url) == dataset
    assert ref.short() == "hf://acme/pick@607a30d/sub dir/model+v1.pt"


def test_branch_revisions_are_quoted_as_one_segment() -> None:
    assert HFRef("model", "acme/pick", "refs/pr/1", "a.pt").resolve_path() == "/acme/pick/resolve/refs%2Fpr%2F1/a.pt"


@pytest.mark.parametrize(
    "url",
    [
        f"http://huggingface.co/acme/pick/resolve/{COMMIT}/model.pt",
        f"https://hf.co/acme/pick/resolve/{COMMIT}/model.pt",
        f"https://huggingface.co.evil.com/acme/pick/resolve/{COMMIT}/model.pt",
        f"https://huggingface.co@evil.com/acme/pick/resolve/{COMMIT}/model.pt",
        f"https://huggingface.co:443/acme/pick/resolve/{COMMIT}/model.pt",
        "https://huggingface.co/acme/pick/resolve/main/model.pt",
        f"https://huggingface.co/acme/pick/resolve/{COMMIT.upper()}/model.pt",
        f"https://huggingface.co/acme/pick/blob/{COMMIT}/model.pt",
        f"https://huggingface.co/spaces/acme/pick/resolve/{COMMIT}/model.pt",
        f"https://huggingface.co/acme/pick/resolve/{COMMIT}/model.pt?download=true",
        f"https://huggingface.co/acme/pick/resolve/{COMMIT}/model.pt#x",
        f"https://huggingface.co/acme/pick/resolve/{COMMIT}/%2e%2e/model.pt",
        f"https://huggingface.co/acme/pick/resolve/{COMMIT}/a%2Fb.pt",
        f"https://huggingface.co/acme/pick/resolve/{COMMIT}/a%00b.pt",
        f"https://huggingface.co/acme/pick/resolve/{COMMIT}/sub dir/model.pt",
        f"https://huggingface.co/acme/pick/resolve/{COMMIT}/sub%20dir/model%2bv1.pt",   # lowercase escape
        f"https://huggingface.co/acme/pick/resolve/{COMMIT}/model%2Ept",                 # needless escape
        f"https://huggingface.co/acme/pick/resolve/{COMMIT}//model.pt",
        f"https://huggingface.co/acme/pick/resolve/{COMMIT}/",
        f"https://huggingface.co/a--b/pick/resolve/{COMMIT}/model.pt",
        f"https://huggingface.co/acme/pick/resolve/{COMMIT}/x%zz.pt",
        "https://huggingface.co/acme/pick/resolve/" + COMMIT + "/" + "é.pt",
        "",
        42,
    ],
)
def test_manifest_urls_are_strict(url: object) -> None:
    with pytest.raises(RemoteRefError):
        parse_pinned_url(url)


@pytest.mark.parametrize("path", ["weights/model.pt", "weights/act/model.safetensors", "weights/a b/c-d_e.f"])
def test_good_remote_weight_paths(path: str) -> None:
    assert check_weight_path(path, remote=True) == path


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("policy.pt", 'did you mean "weights/policy.pt"'),
        ("models/policy.pt", "starting with weights/"),
        ("weights", "starting with weights/"),
        ("/weights/x.pt", "must be relative"),
        ("weights\\x.pt", "must be relative"),
        ("C:/weights/x.pt", "must be relative"),
        ("weights/../x.pt", "not a valid file or folder name"),
        ("weights//x.pt", "not a valid file or folder name"),
        ("weights/x:y.pt", "not a valid file or folder name"),
        ("weights/x\x1b[2J.pt", "control characters"),
        ("", "non-empty"),
    ],
)
def test_bad_remote_weight_paths(path: str, message: str) -> None:
    with pytest.raises(RemoteRefError, match=message.replace(".", r"\.").replace("(", r"\(")):
        check_weight_path(path, remote=True)


def test_bundled_paths_keep_their_old_rules() -> None:
    assert check_weight_path("weights/x:y.pt", remote=False) == "weights/x:y.pt"
    assert check_weight_path("weights/\u00adx.pt", remote=False) == "weights/\u00adx.pt"


def test_path_key_folds_case_and_normalization() -> None:
    assert path_key("Weights/Policy.PT") == path_key("weights/policy.pt")
    assert path_key("weights/cafe\u0301.pt") == path_key("weights/caf\u00e9.pt")
