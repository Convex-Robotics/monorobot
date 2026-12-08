"""Hugging Face Hub client for referenced weights: resolve, check public access, fetch into the cache.

``HEAD <endpoint>/<repo>/resolve/<rev>/<path>`` answers a redirect carrying ``X-Repo-Commit``, ``X-Linked-Size``
and ``X-Linked-Etag`` (the sha256 of LFS/Xet files). Renamed repos and mirrors add hops first, so metadata is read
only from a response with ``X-Repo-Commit``. The token goes only to the endpoint's own origin.
"""

from __future__ import annotations

import os
import re
import stat
import time
import urllib.parse
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from monorobot.packaging.hashing import SHA256_HEX_RE, sha256_file
from monorobot.packaging.manifest import WeightEntry
from monorobot.packaging.remote import CANONICAL_ENDPOINT, HFRef, parse_pinned_url
from monorobot.store.download import DEFAULT_WORKERS, DownloadResult, Progress, download
from monorobot.store.errors import HubError, IntegrityError, NetworkError
from monorobot.store.http import HTTPResult, origin, request_no_redirect
from monorobot.units import format_size

Log = Callable[[str], None]
Sleep = Callable[[float], None]

MAX_HOPS = 5
RETRIES = 3
MAX_RETRY_WAIT_S = 30.0
HUB_TIMEOUT_S = 30.0

_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,1024}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
_RESOLVE_PATH_RE = re.compile(r"^/(?:(datasets)/)?([^/]+)/([^/]+)/resolve/")
_RATELIMIT_T_RE = re.compile(r"(?:^|[;,\s])t=([0-9]+)")
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


def endpoint() -> str:
    raw = os.environ.get("HF_ENDPOINT", "").strip()
    if not raw:
        return CANONICAL_ENDPOINT
    parts = urllib.parse.urlsplit(raw)
    if (
        parts.scheme not in ("http", "https") or not parts.hostname
        or parts.username is not None or parts.query or parts.fragment
    ):
        raise HubError("HF_ENDPOINT must be an http(s) URL such as https://huggingface.co", code="Config")
    return raw.rstrip("/")


def offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Token:
    value: str
    source: str

    def __repr__(self) -> str:
        return f"Token(source={self.source!r})"


def _expand(value: str) -> str:
    # huggingface_hub expands both ~ and $VARS.
    return os.path.expandvars(os.path.expanduser(value))


def token_path() -> Path:
    """Where ``hf auth login`` keeps the token (same lookup as huggingface_hub)."""
    explicit = os.environ.get("HF_TOKEN_PATH", "").strip()
    if explicit:
        return Path(_expand(explicit))
    home = os.environ.get("HF_HOME", "").strip()
    if not home:
        cache = os.environ.get("XDG_CACHE_HOME", "").strip() or "~/.cache"
        home = os.path.join(_expand(cache), "huggingface")
    return Path(_expand(home)) / "token"


def find_token() -> Token | None:
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(var, "").strip()
        if value:
            return _checked_token(value, var)
    path = token_path()
    try:
        with path.open("rb") as stream:
            raw = stream.read(4097)
    except OSError:
        return None
    try:
        value = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        value = "\x00"
    if not value:
        return None
    shown = str(path).replace(str(Path.home()), "~", 1)
    return _checked_token(value, shown)


def _checked_token(value: str, source: str) -> Token:
    if not _TOKEN_RE.fullmatch(value):
        raise HubError(
            f"the Hugging Face token from {source} is malformed — run `hf auth login` again (or fix {source})",
            code="TokenRejected",
        )
    return Token(value, source)


@dataclass(frozen=True)
class Resolution:
    ref: HFRef
    commit: str
    size: int | None
    sha256: str | None
    # Small files stored in git report their blob sha1 instead of a sha256.
    git_sha1: str | None
    # A short-lived signed CDN link, never shown, or the endpoint's own URL when it serves the bytes itself.
    download_url: str
    direct: bool
    renamed_from: str = ""


def _header(headers: object, name: str) -> str:
    getter = getattr(headers, "get", None)
    value = getter(name) if getter is not None else None
    return str(value).strip() if value is not None else ""


def _normalize_etag(value: str) -> str:
    value = value.strip()
    if value.startswith("W/"):
        value = value[2:]
    return value.strip('"').lower()


def _retry_after(headers: object) -> float | None:
    match = _RATELIMIT_T_RE.search(_header(headers, "RateLimit"))
    if match:
        return float(match.group(1))
    text = _header(headers, "Retry-After")
    return float(text) if text.isascii() and text.isdecimal() else None


def _is_loopback(url: str) -> bool:
    return (urllib.parse.urlsplit(url).hostname or "").lower() in _LOOPBACK


def _token_allowed(url: str) -> bool:
    """Never send a token in cleartext, except to this machine (tests, a local proxy)."""
    return urllib.parse.urlsplit(url).scheme == "https" or _is_loopback(url)


def _rejected_token(result: HTTPResult) -> bool:
    """The Hub's answer to a bad bearer: 401 that names no repo-level reason."""
    code = _header(result.headers, "X-Error-Code")
    message = _header(result.headers, "X-Error-Message").lower()
    return result.status == 401 and (not code or "invalid credentials" in message)


def _head(url: str, *, token: str | None, sleep: Sleep, timeout: float) -> HTTPResult:
    last_error: NetworkError | None = None
    result: HTTPResult | None = None
    for attempt in range(RETRIES):
        try:
            result = request_no_redirect(
                "HEAD", url, token=token, timeout=timeout, headers={"Accept-Encoding": "identity"},
            )
        except NetworkError as exc:
            last_error, result = exc, None
        else:
            if result.status != 429 and result.status < 500:
                return result
        if attempt < RETRIES - 1:
            wait = (_retry_after(result.headers) if result is not None else None) or 0.5 * (2**attempt)
            sleep(min(wait, MAX_RETRY_WAIT_S))
    if result is not None:
        return result
    raise HubError(f"can't reach Hugging Face ({last_error})", code="Offline")


def _next_url(current: str, location: str) -> str:
    if not location.isascii() or any(ch.isspace() or ord(ch) < 0x20 for ch in location):
        raise HubError("Hugging Face answered with an invalid redirect", code="Protocol")
    try:
        target = urllib.parse.urljoin(current, location)
        parts = urllib.parse.urlsplit(target)
        _ = parts.port
    except ValueError as exc:
        raise HubError("Hugging Face answered with an invalid redirect", code="Protocol") from exc
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise HubError("Hugging Face redirected to an unsupported URL", code="Protocol")
    if parts.username is not None or parts.password is not None:
        raise HubError("Hugging Face redirected to a URL with credentials", code="Protocol")
    if urllib.parse.urlsplit(current).scheme == "https" and parts.scheme != "https":
        raise HubError("Hugging Face redirected from https to plain http — refusing", code="Protocol")
    return target


def _metadata(result: HTTPResult, *, redirect: bool) -> tuple[str, int | None, str | None, str | None] | None:
    commit = _header(result.headers, "X-Repo-Commit").lower()
    if not _COMMIT_RE.fullmatch(commit):
        return None
    # On a redirect, Content-Length and ETag describe the redirect itself, never the file.
    headers = result.headers
    etag_text = _header(headers, "X-Linked-Etag") or ("" if redirect else _header(headers, "ETag"))
    size_text = _header(headers, "X-Linked-Size") or ("" if redirect else _header(headers, "Content-Length"))
    etag = _normalize_etag(etag_text)
    size = int(size_text) if size_text.isascii() and size_text.isdecimal() else None
    sha256 = etag if SHA256_HEX_RE.fullmatch(etag) else None
    sha1 = etag if sha256 is None and _SHA1_RE.fullmatch(etag) else None
    return commit, size, sha256, sha1


def _error(result: HTTPResult, ref: HFRef, token: Token | None) -> HubError:
    code = _header(result.headers, "X-Error-Code")
    status = result.status
    repo, kind = ref.repo_id, ("dataset" if ref.repo_type == "dataset" else "model")
    rev = ref.revision[:7] if ref.pinned else ref.revision
    if code == "GatedRepo":
        return HubError(
            f"{repo} is gated on Hugging Face: accept its terms at {ref.repo_url} with your account, "
            "then log in with `hf auth login` (or set HF_TOKEN)",
            code="GatedRepo", status=status,
        )
    if code == "EntryNotFound":
        return HubError(f"{repo} has no file {ref.path} at {rev}", code="EntryNotFound", status=status)
    if code == "RevisionNotFound":
        return HubError(
            f"{repo} has no branch, tag or commit named {ref.revision}", code="RevisionNotFound", status=status,
        )
    if code == "RepoNotFound" or status in (401, 404):
        if token is None:
            dataset_hint = (
                f" (For a dataset, write hf://datasets/{repo}/<file>.)" if kind == "model" and not ref.pinned else ""
            )
            return HubError(
                f"Hugging Face has no public {kind} repo {repo}. If it is private, log in once with "
                f"`hf auth login` (or set HF_TOKEN).{dataset_hint}",
                code="RepoNotFound", status=status,
            )
        if status == 401 and code != "RepoNotFound":
            return HubError(
                f"Hugging Face rejected the token from {token.source}, or has no {kind} repo {repo} — "
                "run `hf auth login` again and check the name",
                code="TokenRejected", status=status,
            )
        return HubError(
            f"Hugging Face has no {kind} repo {repo} that your account can see — check the name, "
            "or ask its owner for access",
            code="RepoNotFound", status=status,
        )
    if status == 403:
        return HubError(f"Hugging Face refused access to {repo} (HTTP 403)", code="Forbidden", status=status)
    if status == 429:
        return HubError(
            "Hugging Face rate limit reached — wait a few minutes, or log in with `hf auth login` "
            "(logged-in users get higher limits)",
            code="RateLimited", status=status,
        )
    if status >= 500:
        return HubError(
            f"Hugging Face is having trouble (HTTP {status}) — try again in a minute",
            code="Unavailable", status=status,
        )
    return HubError(f"unexpected HTTP {status} from Hugging Face for {ref.short()}", code="Protocol", status=status)


def resolve(
    ref: HFRef,
    *,
    token: Token | None = None,
    anonymous: bool = False,
    base: str | None = None,
    sleep: Sleep = time.sleep,
    timeout: float = HUB_TIMEOUT_S,
) -> Resolution:
    """Find the commit, size, sha256 and download URL of ``ref``. ``anonymous`` never sends the token."""
    base = (base or endpoint()).rstrip("/")
    base_origin = origin(base)
    base_path = urllib.parse.urlsplit(base).path.rstrip("/")
    used = None if anonymous else token
    url = base + ref.resolve_path()
    meta: tuple[str, int | None, str | None, str | None] | None = None
    repo_type, repo_id, renamed_from = ref.repo_type, ref.repo_id, ""

    for _hop in range(MAX_HOPS + 1):
        same_origin = origin(url) == base_origin
        send = used.value if (used is not None and same_origin and _token_allowed(url)) else None
        result = _head(url, token=send, sleep=sleep, timeout=timeout)
        if send is not None and _rejected_token(result):
            # A stale or expired login must not break public files: ask again without it.
            retry = _head(url, token=None, sleep=sleep, timeout=timeout)
            if retry.status < 400:
                result, used = retry, None
            elif _header(retry.headers, "X-Error-Code") in ("EntryNotFound", "RevisionNotFound", "GatedRepo"):
                raise _error(retry, ref, None)
            else:
                raise _error(result, ref, used)
        status = result.status
        if 200 <= status < 400:
            meta = _metadata(result, redirect=status >= 300) or meta
        if 300 <= status < 400:
            location = _header(result.headers, "Location")
            if not location:
                raise HubError("Hugging Face answered a redirect without a Location", code="Protocol", status=status)
            nxt = _next_url(url, location)
            next_same = origin(nxt) == base_origin
            if meta is not None and not next_same:
                return _resolution(ref, meta, repo_type, repo_id, nxt, direct=False, renamed_from=renamed_from)
            if next_same:
                path = urllib.parse.urlsplit(nxt).path
                rel = path[len(base_path):] if base_path and path.startswith(base_path) else path
                moved = _RESOLVE_PATH_RE.match(rel)
                if moved:
                    new_id = f"{urllib.parse.unquote(moved.group(2))}/{urllib.parse.unquote(moved.group(3))}"
                    if new_id != repo_id:
                        if new_id.lower() != repo_id.lower() and not renamed_from:
                            renamed_from = repo_id
                        repo_id = new_id
                        repo_type = "dataset" if moved.group(1) else "model"
            url = nxt
            continue
        if 200 <= status < 300:
            if meta is None:
                raise HubError(
                    f"{ref.short()}: the Hub didn't report which commit it served, so it can't be pinned "
                    "(is HF_ENDPOINT a plain file server?)",
                    code="Protocol", status=status,
                )
            return _resolution(ref, meta, repo_type, repo_id, url, direct=True, renamed_from=renamed_from)
        raise _error(result, ref, used if send is not None else None)
    raise HubError(f"too many redirects resolving {ref.short()}", code="Protocol")


def _resolution(
    ref: HFRef, meta: tuple[str, int | None, str | None, str | None], repo_type: str, repo_id: str,
    download_url: str, *, direct: bool, renamed_from: str,
) -> Resolution:
    commit, size, sha256, sha1 = meta
    pinned = HFRef(repo_type, repo_id, commit, ref.path)
    return Resolution(pinned, commit, size, sha256, sha1, download_url, direct, renamed_from)


def blob_path(cache_dir: Path, sha256: str) -> Path:
    if not SHA256_HEX_RE.fullmatch(sha256):
        raise ValueError("blob names are 64 lowercase hex characters")
    return cache_dir / "weights" / sha256


def cached_blob(entry: WeightEntry, cache_dir: Path, *, log: Log | None = None) -> Path | None:
    """The cached blob for ``entry`` if it is there and intact.

    Only bytes that don't hash to the blob's name are removed: a manifest that declares the wrong size
    must not evict the blob for everyone else.
    """
    blob = blob_path(cache_dir, entry.sha256)
    try:
        st = os.lstat(blob)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode) or st.st_size != entry.size:
        return None
    if log is not None and entry.size >= 256 * 1024**2:
        log(f"  checking cached {entry.path} ({format_size(entry.size)})")
    digest, _size = sha256_file(blob)
    if digest == entry.sha256:
        return blob
    try:
        blob.unlink()
    except OSError:
        pass
    return None


def fetch_weight(
    entry: WeightEntry,
    cache_dir: Path,
    *,
    token: Token | None = None,
    progress: Progress | None = None,
    log: Log | None = None,
    workers: int = DEFAULT_WORKERS,
    sleep: Sleep = time.sleep,
) -> DownloadResult:
    ref = parse_pinned_url(entry.url)
    blob = blob_path(cache_dir, entry.sha256)
    res = resolve(ref, token=token, sleep=sleep)
    if (res.sha256 is not None and res.sha256 != entry.sha256) or (res.size is not None and res.size != entry.size):
        raise IntegrityError(
            f"Hugging Face serves a different file for {entry.path} ({ref.short()}) than the publisher signed — "
            "refusing to download it"
        )

    def refresh() -> str:
        return resolve(ref, token=token, sleep=sleep).download_url

    headers: dict[str, str] = {}
    if res.direct and token is not None:
        # A mirror that serves the bytes itself needs the token for private files: same origin only.
        same = origin(res.download_url) == origin(endpoint())
        if same and _token_allowed(res.download_url):
            headers["Authorization"] = f"Bearer {token.value}"

    result = download(
        res.download_url, blob,
        expected_sha256=entry.sha256, expected_size=entry.size, max_bytes=entry.size,
        resume_key=f"sha256:{entry.sha256}", refresh_url=None if res.direct else refresh,
        label=entry.path, content_addressed=True, wait_for_lock=True,
        progress=progress, log=log, workers=workers, headers=headers,
    )
    if os.name != "nt":
        try:
            # Shared by hardlinks: an app must not rewrite it for the others.
            os.chmod(blob, 0o444)
        except OSError:
            pass
    return result


@dataclass(frozen=True)
class PublicCheck:
    entry: WeightEntry
    problem: Literal["", "private", "gated", "mismatch"]
    message: str


def check_public(entries: Iterable[WeightEntry], *, sleep: Sleep = time.sleep) -> list[PublicCheck]:
    """Resolve every referenced weight anonymously, the way other people's installs will.

    Asks huggingface.co, not a mirror in ``HF_ENDPOINT`` (a loopback endpoint is used as is).
    Network failures propagate as ``HubError``: an unverifiable check must not pass.
    """
    configured = endpoint()
    base = configured if _is_loopback(configured) else CANONICAL_ENDPOINT
    out: list[PublicCheck] = []
    for entry in entries:
        if not entry.remote:
            continue
        ref = parse_pinned_url(entry.url)
        try:
            res = resolve(ref, anonymous=True, base=base, sleep=sleep)
        except HubError as exc:
            if exc.code == "GatedRepo":
                out.append(PublicCheck(entry, "gated", f"{entry.path} comes from {ref.repo_id}, which is gated: "
                                       "everyone installing must accept its terms on Hugging Face and log in"))
                continue
            if exc.code in ("Offline", "Unavailable", "RateLimited", "Config"):
                raise
            out.append(PublicCheck(entry, "private", f"{entry.path} comes from {ref.repo_id}, which is private or "
                                   f"missing on Hugging Face ({exc})"))
            continue
        if (res.sha256 is not None and res.sha256 != entry.sha256) or (res.size is not None and res.size != entry.size):
            out.append(PublicCheck(entry, "mismatch", f"Hugging Face serves a different {entry.path} than this "
                                   f"package declares ({ref.short()})"))
            continue
        out.append(PublicCheck(entry, "", ""))
    return out


__all__ = [
    "PublicCheck",
    "Resolution",
    "Token",
    "blob_path",
    "cached_blob",
    "check_public",
    "endpoint",
    "fetch_weight",
    "find_token",
    "offline",
    "resolve",
    "token_path",
]
