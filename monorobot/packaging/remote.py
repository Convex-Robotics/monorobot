"""Weight files referenced on the Hugging Face Hub instead of bundled: parsing and validation, no network.

A developer writes ``hf://[models/|datasets/]<owner>/<name>[@<revision>]/<path>`` or pastes a huggingface.co file
link. A signed manifest stores ``https://huggingface.co/[datasets/]<owner>/<name>/resolve/<40-hex commit>/<path>``.
"""

from __future__ import annotations

import re
import unicodedata
import urllib.parse
from dataclasses import dataclass, replace

CANONICAL_ENDPOINT = "https://huggingface.co"
CANONICAL_HOST = "huggingface.co"
WEB_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co"})

# Hugging Face serves at most 50 GB per file over plain HTTPS (huggingface_hub's MAX_HTTP_DOWNLOAD_SIZE).
# Larger files need its Xet client.
MAX_REMOTE_FILE_BYTES = 50_000_000_000
MAX_REMOTE_TOTAL_BYTES = 256 * 1024**3
MAX_REMOTE_ENTRIES = 256
LARGE_BUNDLED_WEIGHT_BYTES = 100 * 1024**2
WEIGHTS_DIR = "weights"

_MAX_URL = 2048
_MAX_SEGMENT = 255
_MAX_PATH = 1024
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
# The Hub's rule: letters, digits, '_', '-', '.'; '-' and '.' may not start or end a name.
_REPO_PART_RE = re.compile(r"^[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?$")
_SPECIAL_REF_RE = re.compile(r"^refs/(?:convert/[A-Za-z0-9_.-]+|pr/[0-9]+)")
_PERCENT_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_UNSUPPORTED_TYPES = {
    "spaces": "Spaces aren't supported — reference a file in a model or dataset repo",
    "kernels": "kernel repos aren't supported — reference a file in a model or dataset repo",
    "buckets": "buckets aren't versioned and can't be pinned — use a model or dataset repo",
}
# Characters Windows refuses in file names (backslash is also its path separator).
_HOSTILE_CHARS = set('\\:*?"<>|')


class RemoteRefError(ValueError):
    pass


def _has_control(text: str) -> bool:
    return any(unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") for ch in text)


@dataclass(frozen=True)
class HFRef:
    """One file in one Hub repo at one revision."""

    repo_type: str      # "model" | "dataset"
    repo_id: str
    revision: str       # branch, tag, or 40-hex commit (decoded)
    path: str           # path inside the repo, "/"-separated (decoded)

    @property
    def pinned(self) -> bool:
        return bool(_COMMIT_RE.fullmatch(self.revision))

    def at(self, commit: str, *, repo_id: str | None = None) -> HFRef:
        return replace(self, revision=commit, repo_id=repo_id or self.repo_id)

    @property
    def repo_path(self) -> str:
        return ("datasets/" if self.repo_type == "dataset" else "") + self.repo_id

    def resolve_path(self) -> str:
        """``/<repo path>/resolve/<rev>/<path>`` with every segment percent-encoded exactly once."""
        quoted = "/".join(urllib.parse.quote(seg, safe="") for seg in self.path.split("/"))
        return f"/{self.repo_path}/resolve/{urllib.parse.quote(self.revision, safe='')}/{quoted}"

    @property
    def url(self) -> str:
        return CANONICAL_ENDPOINT + self.resolve_path()

    @property
    def repo_url(self) -> str:
        return f"{CANONICAL_ENDPOINT}/{self.repo_path}"

    def short(self) -> str:
        rev = self.revision[:7] if self.pinned else self.revision
        prefix = "datasets/" if self.repo_type == "dataset" else ""
        return f"hf://{prefix}{self.repo_id}@{rev}/{self.path}"

    def __str__(self) -> str:
        return self.short()


def _check_repo(owner: str, name: str, text: str) -> str:
    for part in (owner, name):
        ok = (
            _REPO_PART_RE.fullmatch(part) is not None
            and "--" not in part and ".." not in part and not part.endswith(".git")
        )
        if not ok:
            raise RemoteRefError(f"{text!r}: {part!r} is not a valid Hugging Face repo name")
    return f"{owner}/{name}"


def _check_repo_path(path: str, text: str) -> str:
    if not path:
        raise RemoteRefError(
            f"{text!r} names a repo, not a file — write hf://<owner>/<repo>/<file>, e.g. "
            "hf://acme/act-policy/model.safetensors (repos always include their owner; whole-repo "
            "references aren't supported yet)"
        )
    if len(path) > _MAX_PATH or _has_control(path):
        raise RemoteRefError(f"{text!r}: the file path is too long or contains control characters")
    for seg in path.split("/"):
        if seg in ("", ".", "..") or "\\" in seg or "\x00" in seg or len(seg.encode("utf-8")) > _MAX_SEGMENT:
            raise RemoteRefError(f"{text!r}: {seg!r} is not a valid path segment")
    return path


def _check_revision(rev: str, text: str) -> str:
    if not rev or len(rev) > 256 or _has_control(rev) or rev in (".", ".."):
        raise RemoteRefError(f"{text!r}: {rev!r} is not a valid revision")
    return rev


def _split_type(segments: list[str], text: str) -> tuple[str, list[str]]:
    if segments and segments[0] in ("models", "datasets"):
        return ("dataset" if segments[0] == "datasets" else "model"), segments[1:]
    if segments and segments[0] in _UNSUPPORTED_TYPES:
        raise RemoteRefError(f"{text!r}: {_UNSUPPORTED_TYPES[segments[0]]}")
    return "model", segments


def _parse_hf_uri(text: str) -> HFRef:
    body = text[len("hf://"):]
    if "?" in body or "#" in body:
        raise RemoteRefError(f"{text!r}: hf:// references take no query string or fragment")
    repo_type, segments = _split_type(body.split("/"), text)
    if len(segments) < 2 or not segments[0] or not segments[1]:
        raise RemoteRefError(
            f"{text!r}: expected hf://<owner>/<repo>/<file> — repos are always written with their owner "
            "(e.g. acme/act-policy)"
        )
    owner, name_part, rest = segments[0], segments[1], segments[2:]
    if "@" in name_part:
        name, rev_head = name_part.split("@", 1)
        revision, path = _split_revision("/".join([rev_head, *rest]), text)
    else:
        name, revision, path = name_part, "main", "/".join(rest)
    repo_id = _check_repo(owner, name, text)
    return HFRef(repo_type, repo_id, _check_revision(revision, text), _check_repo_path(path, text))


def _split_revision(rev_and_path: str, text: str) -> tuple[str, str]:
    """Split ``<revision>/<path>``. The Hub's special refs (``refs/pr/<n>``, ``refs/convert/<name>``) are taken
    whole; any other revision is one segment in which ``/`` is written ``%2F``."""
    special = _SPECIAL_REF_RE.match(rev_and_path)
    if special:
        revision, after = special.group(0), rev_and_path[special.end():]
        if after and not after.startswith("/"):
            raise RemoteRefError(f"{text!r}: can't tell where the revision {revision!r} ends")
        return revision, after[1:]
    raw_rev, _, path = rev_and_path.partition("/")
    return urllib.parse.unquote(raw_rev), path


def _parse_web_url(text: str) -> HFRef:
    try:
        parts = urllib.parse.urlsplit(text)
    except ValueError as exc:
        raise RemoteRefError(f"{text!r} is not a valid URL") from exc
    if parts.scheme not in ("https", "http") or (parts.hostname or "").lower() not in WEB_HOSTS:
        raise RemoteRefError(f"{text!r}: only huggingface.co links are supported")
    try:
        port = parts.port
    except ValueError as exc:
        raise RemoteRefError(f"{text!r} is not a valid URL") from exc
    if parts.username or parts.password or port not in (None, 443, 80):
        raise RemoteRefError(f"{text!r}: unexpected credentials or port in the link")
    if _PERCENT_RE.search(parts.path):
        raise RemoteRefError(f"{text!r}: malformed percent-escape")
    segments = parts.path.strip("/").split("/")
    repo_type, segments = _split_type(segments, text)
    if len(segments) < 5:
        raise RemoteRefError(
            f"{text!r}: link to a file, e.g. https://huggingface.co/<owner>/<repo>/resolve/main/model.safetensors"
        )
    owner, name, route, *rev_and_path = segments
    if route == "tree":
        raise RemoteRefError(f"{text!r} points at a folder — link to the file itself")
    if route not in ("resolve", "blob", "raw"):
        raise RemoteRefError(f"{text!r}: expected a /resolve/ or /blob/ link to a file")
    # The Hub's web routes write special refs verbatim (/blob/refs/pr/3/<file>).
    revision, raw_path = _split_revision("/".join(rev_and_path), text)
    path = "/".join(urllib.parse.unquote(seg) for seg in raw_path.split("/")) if raw_path else ""
    repo_id = _check_repo(owner, name, text)
    return HFRef(repo_type, repo_id, _check_revision(revision, text), _check_repo_path(path, text))


def parse_reference(text: object) -> HFRef:
    """Parse what a developer wrote in ``[tool.monorobot.weights]``."""
    if not isinstance(text, str):
        raise RemoteRefError(f"expected a string like \"hf://<owner>/<repo>/<file>\", got {type(text).__name__}")
    text = text.strip()
    if text.startswith("hf://"):
        return _parse_hf_uri(text)
    if text.startswith(("https://", "http://")):
        return _parse_web_url(text)
    raise RemoteRefError(
        f"{text!r}: expected hf://<owner>/<repo>/<file> or a https://huggingface.co/... link to the file"
    )


def parse_pinned_url(url: object) -> HFRef:
    """Parse a manifest ``url``: canonical form only, pinned to a commit, one spelling per file."""
    if not isinstance(url, str):
        raise RemoteRefError("weight url must be a string")
    if len(url) > _MAX_URL or not url.isascii() or any(ch.isspace() or ord(ch) < 0x20 for ch in url):
        raise RemoteRefError("weight url must be a short ASCII URL without whitespace")
    if not url.startswith(CANONICAL_ENDPOINT + "/") or "?" in url or "#" in url:
        raise RemoteRefError(f"weight url must start with {CANONICAL_ENDPOINT}/ and carry no query or fragment")
    if _PERCENT_RE.search(url):
        raise RemoteRefError("weight url has a malformed percent-escape")
    segments = url[len(CANONICAL_ENDPOINT) + 1:].split("/")
    repo_type = "model"
    if segments and segments[0] == "datasets":
        repo_type, segments = "dataset", segments[1:]
    if len(segments) < 5 or segments[2] != "resolve" or not _COMMIT_RE.fullmatch(segments[3]):
        raise RemoteRefError("weight url must look like https://huggingface.co/<owner>/<repo>/resolve/<commit>/<file>")
    owner, name, _route, commit, *path_segs = segments
    try:
        repo_id = _check_repo(owner, name, url)
        path = _check_repo_path("/".join(urllib.parse.unquote(seg, errors="strict") for seg in path_segs), url)
    except UnicodeDecodeError as exc:
        raise RemoteRefError("weight url path is not valid UTF-8") from exc
    if any("/" in urllib.parse.unquote(seg) for seg in path_segs):
        raise RemoteRefError("weight url path segments may not encode '/'")
    ref = HFRef(repo_type, repo_id, commit, path)
    if ref.url != url:
        raise RemoteRefError("weight url is not in canonical form")
    return ref


def check_weight_path(path: object, *, remote: bool) -> str:
    """Validate a weight path. Only referenced (``remote``) paths are checked here: bundled paths get the
    manifest's traversal check."""
    if not isinstance(path, str) or not path:
        raise RemoteRefError("weight path must be a non-empty string")
    if not remote:
        return path
    if _has_control(path):
        raise RemoteRefError(f"weight path {path!r} contains control characters")
    if len(path.encode("utf-8")) > _MAX_PATH:
        raise RemoteRefError(f"weight path {path!r} is too long")
    if path.startswith("/") or "\\" in path or re.match(r"^[A-Za-z]:", path):
        raise RemoteRefError(f"weight path {path!r} must be relative, with '/' separators")
    segments = path.split("/")
    if segments[0] != WEIGHTS_DIR or len(segments) < 2:
        if segments[0].lower() == WEIGHTS_DIR and len(segments) > 1:
            hint = f' — did you mean "{WEIGHTS_DIR}/{"/".join(segments[1:])}"?'
        elif segments[0] != WEIGHTS_DIR:
            hint = f' — did you mean "{WEIGHTS_DIR}/{path}"?'
        else:
            hint = ""
        raise RemoteRefError(f"{path!r} must be the file's path in your app, starting with {WEIGHTS_DIR}/{hint}")
    for seg in segments:
        if seg in ("", ".", "..") or len(seg.encode("utf-8")) > _MAX_SEGMENT or _HOSTILE_CHARS & set(seg):
            raise RemoteRefError(f"weight path {path!r}: {seg!r} is not a valid file or folder name")
    return path


def path_key(path: str) -> str:
    """How two weight paths compare on case- and normalization-insensitive filesystems (macOS, Windows)."""
    return unicodedata.normalize("NFC", path).casefold()


__all__ = [
    "CANONICAL_ENDPOINT",
    "CANONICAL_HOST",
    "LARGE_BUNDLED_WEIGHT_BYTES",
    "MAX_REMOTE_ENTRIES",
    "MAX_REMOTE_FILE_BYTES",
    "MAX_REMOTE_TOTAL_BYTES",
    "HFRef",
    "RemoteRefError",
    "check_weight_path",
    "parse_pinned_url",
    "parse_reference",
    "path_key",
]
